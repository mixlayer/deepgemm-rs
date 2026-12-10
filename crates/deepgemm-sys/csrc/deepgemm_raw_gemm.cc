#include "deepgemm_raw_gemm.h"

#include "deepgemm_raw_runtime.h"

#include <deep_gemm/common/types.cuh>

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace deepgemm_rs {
namespace {

constexpr int kBlockK = 128;
constexpr int kSmemCapacity = 232448;
constexpr int kBlockMMultipleOf = 1;
constexpr int kBlockNMultipleOf = 1;

struct GemmLayout {
  bool swap_ab = false;
  int block_m = 1;
  int block_n = 1;
  int block_k = kBlockK;
  int cluster_m = 1;
  int cluster_n = 1;
  deepgemm_dtype_t a_dtype = DEEPGEMM_DTYPE_FP8_E4M3;

  // FP8 and TMA-unpacked MXFP4 take one byte per operand in shared memory.
  int operand_bytes() const { return a_dtype == DEEPGEMM_DTYPE_BF16 ? 2 : 1; }

  int cluster_size() const {
    return cluster_m * cluster_n;
  }
};

// Contiguous routing selects one expert per aligned M tile.
constexpr int kGroupedMAlignment = 128;

struct GemmGroups {
  int count = 1;
  int* routing = nullptr;
  deep_gemm::GemmType type = deep_gemm::GemmType::Normal;

  bool active() const { return type != deep_gemm::GemmType::Normal; }
  bool masked() const { return type == deep_gemm::GemmType::MGroupedMasked; }
  int a_groups() const { return masked() ? count : 1; }
  const char* kernel_type() const {
    if (masked()) return "GemmType::MGroupedMasked";
    return active() ? "GemmType::MGroupedContiguous" : "GemmType::Normal";
  }
};

struct StorageConfig {
  int load_block_m = 1;
  int load_block_n = 1;
  int store_block_m = 1;
  int store_block_n = 1;
  int swizzle_a_mode = 0;
  int swizzle_b_mode = 0;
  int swizzle_cd_mode = 0;
};

struct PipelineConfig {
  int smem_size = 0;
  int num_stages = 0;
};

struct LaunchConfig {
  int num_threads = 1;
  int num_tma_threads = 0;
  int num_math_threads = 0;
  int num_non_epilogue_threads = 0;
  int num_epilogue_threads = 0;
};

struct GemmConfig {
  GemmLayout layout;
  StorageConfig storage;
  PipelineConfig pipeline;
  LaunchConfig launch;
  int split_k = 1;
};

struct LayoutInfo {
  int num_waves = 0;
  int last_wave_util = 0;
  double num_cycles = 0.0;
  GemmLayout layout;
};

int64_t ceil_div_i64(int64_t value, int64_t divisor) {
  if (value < 0 || divisor <= 0) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "invalid ceil_div input");
  }
  const int64_t addend = divisor - 1;
  if (value > INT64_MAX - addend) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "ceil_div input overflowed");
  }
  return (value + addend) / divisor;
}

int64_t align_i64(int64_t value, int64_t alignment) {
  if (value < 0 || alignment <= 0) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "invalid alignment input");
  }
  const int64_t remainder = value % alignment;
  if (remainder == 0) {
    return value;
  }
  const int64_t delta = alignment - remainder;
  if (value > INT64_MAX - delta) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "alignment input overflowed");
  }
  return value + delta;
}

int as_i32(int64_t value, const char* name) {
  if (value < 0 || value > INT32_MAX) {
    throw_status(
        DEEPGEMM_STATUS_INVALID_ARGUMENT,
        std::string(name) + " must fit in a positive i32");
  }
  return static_cast<int>(value);
}

// Grouped kernels fold the expert axis into the outer dimension of a 2D TMA descriptor.
int grouped_extent(int64_t extent, int groups) {
  return as_i32(static_cast<int64_t>(as_i32(extent, "per-expert extent")) * groups, "grouped extent");
}

template <typename Tensor>
Tensor expert_matrix(Tensor tensor, int groups, bool mn_major, const char* name) {
  if (tensor.rank != 3 || tensor.shape[0] != groups) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, std::string(name) + " must have a leading expert dimension");
  }
  const int64_t rows = as_i32(tensor.shape[1], name);
  const int64_t cols = as_i32(tensor.shape[2], name);
  const int64_t expert_stride = (mn_major ? align_i64(rows, 4) : rows) * cols;
  if (groups > 1 && rows > 0 && tensor.stride[0] != expert_stride) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, std::string(name) + " has an invalid expert stride");
  }
  tensor.rank = 2;
  for (int axis = 0; axis < 2; ++axis) {
    tensor.shape[axis] = tensor.shape[axis + 1];
    tensor.stride[axis] = tensor.stride[axis + 1];
  }
  return tensor;
}

int dtype_size_checked(deepgemm_dtype_t dtype, const char* name) {
  const auto size = dtype_element_size(dtype);
  if (size <= 0 || size > INT32_MAX) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, std::string(name) + " dtype is invalid");
  }
  return static_cast<int>(size);
}

int tma_aligned_mn(int64_t mn, deepgemm_dtype_t dtype, const char* name) {
  return as_i32(get_tma_aligned_size(mn, dtype_size_checked(dtype, name)), name);
}

int64_t scale_k_divisor(int gran_k, deepgemm_dtype_t dtype) {
  const int64_t factor = dtype == DEEPGEMM_DTYPE_F32 ? 1 : 4;
  if (gran_k <= 0 || gran_k > INT64_MAX / factor) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "scale gran_k overflowed");
  }
  return static_cast<int64_t>(gran_k) * factor;
}

int ceil_div_int(int value, int divisor) {
  return as_i32(ceil_div_i64(value, divisor), "ceil_div");
}

int align_int(int value, int alignment) {
  return as_i32(align_i64(value, alignment), "alignment");
}

int get_swizzle_mode(int block_size, int elem_size) {
  for (int mode : {128, 64, 32, 16}) {
    if ((block_size * elem_size) % mode == 0) {
      return mode;
    }
  }
  throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "unsupported swizzle configuration");
  return 0;
}

bool env_enabled(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr && value[0] != '\0' && std::atoi(value) != 0;
}

void print_gemm_config_once(
    const char* arch,
    int m,
    int n,
    int k,
    int num_sms,
    const GemmConfig& config,
    const LayoutInfo& info, const GemmGroups& groups) {
  if (!env_enabled("DG_JIT_DEBUG") && !env_enabled("DG_PRINT_CONFIGS")) {
    return;
  }

  std::ostringstream key;
  key << arch << ':' << m << 'x' << n << 'x' << k << ':' << num_sms;
  key << ':' << groups.kernel_type() << ':' << groups.count;
  static std::mutex print_mutex;
  const std::lock_guard lock(print_mutex);
  static std::unordered_set<std::string> printed;
  if (!printed.insert(key.str()).second) {
    return;
  }

  std::cout
      << "DeepGEMM raw " << arch << " " << groups.kernel_type()
      << (config.layout.a_dtype == DEEPGEMM_DTYPE_BF16 ? " bf16_gemm_nt" : " fp8_gemm_nt")
      << "(m=" << m << ", n=" << n << ", k=" << k << ", num_sms=" << num_sms << "): "
      << "layout(swap_ab=" << config.layout.swap_ab
      << ", block_m=" << config.layout.block_m
      << ", block_n=" << config.layout.block_n
      << ", block_k=" << config.layout.block_k
      << ", cluster_m=" << config.layout.cluster_m
      << ", cluster_n=" << config.layout.cluster_n << "), "
      << "storage(load_m=" << config.storage.load_block_m
      << ", load_n=" << config.storage.load_block_n
      << ", store_m=" << config.storage.store_block_m
      << ", store_n=" << config.storage.store_block_n
      << ", swizzle_a=" << config.storage.swizzle_a_mode
      << ", swizzle_b=" << config.storage.swizzle_b_mode
      << ", swizzle_cd=" << config.storage.swizzle_cd_mode << "), "
      << "pipeline(stages=" << config.pipeline.num_stages
      << ", smem=" << config.pipeline.smem_size << ", split_k=" << config.split_k << "), "
      << "launch(threads=" << config.launch.num_threads
      << ", cluster=" << config.layout.cluster_size() << "), "
      << "groups=" << groups.count;
  if (info.num_waves > 0)
    std::cout << ", layout_info(waves=" << info.num_waves << ", last_wave_util="
              << info.last_wave_util << ", cycles=" << info.num_cycles << ")";
  std::cout << std::endl;
}

template <typename Tensor>
void require_tensor_rank(
    const Tensor& tensor,
    uint32_t rank,
    const char* name, bool empty = false) {
  if (tensor.rank != rank) {
    std::ostringstream message;
    message << name << " rank must be " << rank << ", got " << tensor.rank;
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, message.str());
  }
  if (!empty && tensor.data == nullptr) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, std::string(name) + " data must not be null");
  }
}

void require_dtype(
    deepgemm_dtype_t actual,
    deepgemm_dtype_t expected,
    const char* name) {
  if (actual != expected) {
    std::ostringstream message;
    message << name << " dtype must be " << expected << ", got " << actual;
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, message.str());
  }
}

template <typename Tensor>
void require_contiguous_2d(const Tensor& tensor, deepgemm_dtype_t dtype, const char* name,
                           bool allow_empty_rows = false) {
  const bool empty = allow_empty_rows && tensor.shape[0] == 0;
  require_tensor_rank(tensor, 2, name, empty);
  require_dtype(tensor.dtype, dtype, name);
  if (tensor.shape[0] < 0 || (!allow_empty_rows && tensor.shape[0] == 0) || tensor.shape[1] <= 0)
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, std::string(name) + " dimensions must be positive");
  if (!empty && (tensor.stride[0] != tensor.shape[1] || tensor.stride[1] != 1))
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, std::string(name) + " must be row-major contiguous");
}

void require_shape_2d(
    const deepgemm_tensor_t& tensor,
    int64_t rows,
    int64_t cols,
    const char* name) {
  if (tensor.shape[0] != rows || tensor.shape[1] != cols) {
    std::ostringstream message;
    message << name << " shape must be [" << rows << ", " << cols << "]";
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, message.str());
  }
}

void require_shape_2d_mut(
    const deepgemm_tensor_mut_t& tensor,
    int64_t rows,
    int64_t cols,
    const char* name) {
  if (tensor.shape[0] != rows || tensor.shape[1] != cols) {
    std::ostringstream message;
    message << name << " shape must be [" << rows << ", " << cols << "]";
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, message.str());
  }
}

void require_mn_major_scale(
    const deepgemm_tensor_t& tensor,
    int64_t mn,
    int64_t k,
    int gran_k,
    deepgemm_dtype_t dtype,
    const char* name) {
  require_tensor_rank(tensor, 2, name, mn == 0);
  require_dtype(tensor.dtype, dtype, name);
  const int64_t scale_cols = ceil_div_i64(k, scale_k_divisor(gran_k, dtype));
  const int64_t aligned_mn = get_tma_aligned_size(mn, dtype_element_size(dtype));
  // Squeezing an expert axis can normalize the unused K stride of a single
  // column. When MN is already aligned that view describes the same TMA storage.
  const bool needs_column_stride = scale_cols > 1 || mn != aligned_mn;
  if (tensor.shape[0] != mn || tensor.shape[1] != scale_cols ||
      (mn > 0 && (tensor.stride[0] != 1 || (needs_column_stride && tensor.stride[1] != aligned_mn)))) {
    std::ostringstream message;
    message << name << " must have shape [" << mn << ", " << scale_cols
            << "] and strides [1, " << aligned_mn << "]";
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, message.str());
  }
}

void require_mn_major_scale_out(
    const deepgemm_tensor_mut_t& tensor,
    int64_t mn,
    int64_t k,
    int gran_k,
    deepgemm_dtype_t dtype,
    const char* name) {
  require_tensor_rank(tensor, 2, name);
  require_dtype(tensor.dtype, dtype, name);
  const int64_t scale_cols = ceil_div_i64(k, scale_k_divisor(gran_k, dtype));
  const int64_t aligned_mn = get_tma_aligned_size(mn, dtype_element_size(dtype));
  if (tensor.shape[0] != mn || tensor.shape[1] != scale_cols ||
      tensor.stride[0] != 1 || tensor.stride[1] != aligned_mn) {
    std::ostringstream message;
    message << name << " must have shape [" << mn << ", " << scale_cols
            << "] and strides [1, " << aligned_mn << "]";
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, message.str());
  }
}

std::string transpose_fp32_code(int num_threads, int block_mn, int sf_k) {
  std::ostringstream code;
  code
      << "#include <deep_gemm/impls/smxx_layout.cuh>\n\n"
      << "using namespace deep_gemm;\n\n"
      << "static void __instantiate_kernel() {\n"
      << "    auto ptr = reinterpret_cast<void*>(&transpose_fp32<\n"
      << "        " << num_threads << ", " << block_mn << ", " << sf_k << ", 128\n"
      << "    >);\n"
      << "};\n";
  return code.str();
}

std::string transpose_and_pack_fp32_code(int num_threads, int block_mn, int sf_k) {
  std::ostringstream code;
  code
      << "#include <deep_gemm/impls/smxx_layout.cuh>\n\n"
      << "using namespace deep_gemm;\n\n"
      << "static void __instantiate_kernel() {\n"
      << "    auto ptr = reinterpret_cast<void*>(&transpose_and_pack_fp32_into_ue8m0<\n"
      << "        " << num_threads << ", " << block_mn << ", " << sf_k << ", 128, 1, false\n"
      << "    >);\n"
      << "};\n";
  return code.str();
}

std::string broadcast_transpose_fp32_code() {
  return R"(
#include <cstdint>

extern "C" __global__ void broadcast_transpose_fp32(
    const float* scale, float* transformed, uint32_t mn, uint32_t sf_k,
    uint32_t gran_mn, uint32_t aligned_mn) {
  const uint64_t linear =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t count = static_cast<uint64_t>(mn) * sf_k;
  if (linear >= count) {
    return;
  }
  scale += static_cast<uint64_t>(blockIdx.y) * (1 + (mn - 1) / gran_mn) * sf_k;
  transformed += static_cast<uint64_t>(blockIdx.y) * aligned_mn * sf_k;
  const uint32_t mn_idx = static_cast<uint32_t>(linear / sf_k);
  const uint32_t k_idx = static_cast<uint32_t>(linear % sf_k);
  transformed[static_cast<uint64_t>(k_idx) * aligned_mn + mn_idx] =
      scale[static_cast<uint64_t>(mn_idx / gran_mn) * sf_k + k_idx];
}
)";
}

std::string broadcast_transpose_and_pack_fp32_code() {
  return R"(
#include <cstdint>

extern "C" __global__ void broadcast_transpose_and_pack_fp32_into_ue8m0(
    const float* scale, uint32_t* transformed, uint32_t mn, uint32_t sf_k,
    uint32_t packed_sf_k, uint32_t gran_mn, uint32_t aligned_mn) {
  const uint64_t linear =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t count = static_cast<uint64_t>(mn) * packed_sf_k;
  if (linear >= count) {
    return;
  }
  scale += static_cast<uint64_t>(blockIdx.y) * (1 + (mn - 1) / gran_mn) * sf_k;
  transformed += static_cast<uint64_t>(blockIdx.y) * aligned_mn * packed_sf_k;
  const uint32_t mn_idx = static_cast<uint32_t>(linear / packed_sf_k);
  const uint32_t packed_k_idx = static_cast<uint32_t>(linear % packed_sf_k);
  const uint64_t input_row = static_cast<uint64_t>(mn_idx / gran_mn) * sf_k;

  uint32_t packed = 0;
#pragma unroll
  for (uint32_t lane = 0; lane < 4; ++lane) {
    const uint32_t k_idx = packed_k_idx * 4 + lane;
    if (k_idx < sf_k) {
      const uint32_t bits =
          reinterpret_cast<const uint32_t*>(scale)[input_row + k_idx];
      if ((bits & 0x807fffffu) != 0 || bits == 0 ||
          (bits & 0x7f800000u) == 0x7f800000u) {
        asm("trap;");
      }
      packed |= (bits >> 23u) << (lane * 8u);
    }
  }
  transformed[static_cast<uint64_t>(packed_k_idx) * aligned_mn + mn_idx] =
      packed;
}
)";
}

StorageConfig sm90_storage_config(const GemmLayout& layout) {
  StorageConfig storage;
  storage.load_block_m = layout.block_m;
  storage.load_block_n = layout.block_n;
  storage.store_block_m = layout.block_m;
  storage.store_block_n = layout.block_n;
  storage.swizzle_a_mode = storage.swizzle_b_mode = get_swizzle_mode(layout.block_k, layout.operand_bytes());
  storage.swizzle_cd_mode = get_swizzle_mode(storage.store_block_n, 2);
  return storage;
}

PipelineConfig sm90_pipeline_config(int k, const GemmLayout& layout, const StorageConfig& storage) {
  constexpr int kNumMaxStages = 16;
  const int smem_cd = align_int(layout.block_m * layout.block_n * 2, 1024);
  const int smem_barriers = kNumMaxStages * 8 * 2;
  const int smem_ab_per_stage = (storage.load_block_m + storage.load_block_n) * layout.block_k * layout.operand_bytes();
  const bool has_scales = layout.a_dtype != DEEPGEMM_DTYPE_BF16;
  const int smem_sfa_per_stage = has_scales ? align_int(layout.block_m * 4, 128) : 0;
  const int use_uniform_sfb = layout.block_k % layout.block_n == 0 ? 1 : 2;
  const int smem_extra_sfb = has_scales ? align_int(ceil_div_int(k, layout.block_k) * 4 * use_uniform_sfb, 8) : 0;
  const int smem_extra = smem_cd + smem_barriers + smem_extra_sfb;
  const int smem_per_stage = smem_ab_per_stage + smem_sfa_per_stage;
  const int num_stages = std::min((kSmemCapacity - smem_extra) / smem_per_stage, kNumMaxStages);
  return {smem_extra + num_stages * smem_per_stage, num_stages};
}

LaunchConfig sm90_launch_config(const GemmLayout& layout) {
  LaunchConfig launch;
  launch.num_tma_threads = 128;
  launch.num_math_threads = layout.block_m <= 64 ? 128 : 256;
  launch.num_threads = launch.num_tma_threads + launch.num_math_threads;
  return launch;
}

LayoutInfo sm90_layout_info(int m, int n, int k, int num_sms, const GemmLayout& layout) {
  const int64_t num_blocks =
      static_cast<int64_t>(ceil_div_int(m, layout.block_m)) *
      static_cast<int64_t>(ceil_div_int(n, layout.block_n));
  const int num_waves = as_i32(ceil_div_i64(num_blocks, num_sms), "SM90 waves");
  const int num_last_blocks = static_cast<int>(num_blocks % num_sms);
  const int last_wave_util = num_last_blocks == 0 ? num_sms : num_last_blocks;

  const double l2_bandwidth_per_cycle = std::min(64.0 * num_sms, 8e6 / 1.3e3);
  const double l1_bandwidth_per_cycle = 128.0 * num_sms;
  constexpr int wgmma_m = 64;
  const int elem_size_ab = layout.operand_bytes();
  constexpr int elem_size_cd = 2;

  const int64_t num_bytes_l2_ab =
      static_cast<int64_t>(k) *
      (layout.block_m / layout.cluster_n + layout.block_n / layout.cluster_m) *
      elem_size_ab;
  const int64_t num_bytes_l1_ab =
      static_cast<int64_t>(k) * (layout.block_m + layout.block_n) * elem_size_ab;
  const int64_t num_bytes_l1_tc =
      static_cast<int64_t>(k) * (std::max(wgmma_m, layout.block_m) + layout.block_n) * elem_size_ab +
      static_cast<int64_t>(layout.block_m) * layout.block_n * elem_size_cd;
  const int64_t num_bytes_l1_l2_cd =
      static_cast<int64_t>(layout.block_m) * layout.block_n * elem_size_cd;
  const double num_l2_cycles =
      (num_bytes_l2_ab + num_bytes_l1_l2_cd) * static_cast<double>(num_blocks) /
      l2_bandwidth_per_cycle;
  const double num_l1_cycles =
      (num_bytes_l1_ab + num_bytes_l1_tc + num_bytes_l1_l2_cd) *
      static_cast<double>(num_blocks) /
      l1_bandwidth_per_cycle;
  const double wave_efficiency = static_cast<double>(num_blocks) / (num_waves * num_sms);
  double num_cycles = std::max(num_l1_cycles, num_l2_cycles) / wave_efficiency;
  if (layout.cluster_size() > 1 && num_waves <= 1) {
    num_cycles = std::numeric_limits<double>::infinity();
  }
  return {num_waves, last_wave_util, num_cycles, layout};
}

std::vector<GemmLayout> sm90_layout_candidates(int m, int k, int num_sms, deepgemm_dtype_t a_dtype) {
  const bool bf16 = a_dtype == DEEPGEMM_DTYPE_BF16;
  const int block_k = bf16 ? 64 : kBlockK;
  std::vector<int> block_m_candidates = {64, 128};
  if (m <= 16) {
    block_m_candidates.push_back(16);
  }
  if (m <= 32) {
    block_m_candidates.push_back(32);
  }
  block_m_candidates.push_back(256);

  std::vector<int> block_n_candidates;
  const int step = std::lcm(16, kBlockNMultipleOf);
  const int max_block_n = bf16 ? 256 : 192;
  for (int block_n = step; block_n <= max_block_n; block_n += step) {
    block_n_candidates.push_back(block_n);
  }

  std::vector<GemmLayout> candidates;
  for (int cluster_m = 1; cluster_m <= 2; ++cluster_m) {
    for (int cluster_n = 1; cluster_n <= 2; ++cluster_n) {
      if (cluster_m * cluster_n > 2) {
        continue;
      }
      if (num_sms % (cluster_m * cluster_n) != 0) {
        continue;
      }
      for (int block_m : block_m_candidates) {
        for (int block_n : block_n_candidates) {
          if (!bf16 && block_n > kBlockK &&
              (block_n % (block_n - kBlockK) != 0 && kBlockK % (block_n - kBlockK) != 0)) {
            continue;
          }
          if (block_m > 128 && block_n > 128) {
            continue;
          }
          GemmLayout layout{false, block_m, block_n, block_k, cluster_m, cluster_n, a_dtype};
          const auto storage = sm90_storage_config(layout);
          if (storage.swizzle_a_mode % 64 != 0 || storage.swizzle_b_mode % 64 != 0) {
            continue;
          }
          const auto pipeline = sm90_pipeline_config(k, layout, storage);
          if (pipeline.num_stages < 3 ||
              (block_m * block_n < 128 * 192 && pipeline.num_stages < 4)) {
            continue;
          }
          candidates.push_back(layout);
        }
      }
    }
  }
  return candidates;
}

GemmConfig sm90_best_config(int m, int n, int k, int num_sms, LayoutInfo* selected_info,
                            deepgemm_dtype_t a_dtype = DEEPGEMM_DTYPE_FP8_E4M3) {
  const auto candidates = sm90_layout_candidates(m, k, num_sms, a_dtype);
  if (candidates.empty()) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "no SM90 GEMM heuristic candidates");
  }

  GemmLayout best_layout = candidates.front();
  LayoutInfo best_info = sm90_layout_info(m, n, k, num_sms, best_layout);
  for (size_t i = 1; i < candidates.size(); ++i) {
    const auto info = sm90_layout_info(m, n, k, num_sms, candidates[i]);
    if (info.num_cycles < best_info.num_cycles) {
      best_layout = candidates[i];
      best_info = info;
    }
  }

  GemmConfig config;
  config.layout = best_layout;
  config.storage = sm90_storage_config(best_layout);
  config.pipeline = sm90_pipeline_config(k, best_layout, config.storage);
  config.launch = sm90_launch_config(best_layout);
  *selected_info = best_info;
  return config;
}

std::pair<int, int> sm100_sf_aligned_blocks(const GemmLayout& layout) {
  if (layout.a_dtype == DEEPGEMM_DTYPE_BF16) return {0, 0};
  return {align_int(layout.block_m, 128), align_int(layout.block_n, 128)};
}

StorageConfig sm100_storage_config(const GemmLayout& layout) {
  StorageConfig storage;
  storage.load_block_m = layout.block_m / layout.cluster_n;
  storage.load_block_n = layout.block_n / layout.cluster_m;
  storage.store_block_m = layout.swap_ab ? 16 : std::min(128, layout.block_m);
  storage.store_block_n = layout.block_n;
  storage.swizzle_a_mode = storage.swizzle_b_mode = get_swizzle_mode(layout.block_k, layout.operand_bytes());
  storage.swizzle_cd_mode = get_swizzle_mode(storage.store_block_n, 2);
  return storage;
}

PipelineConfig sm100_pipeline_config(const GemmLayout& layout, const StorageConfig& storage) {
  constexpr int kNumMaxStages = 32;
  const int smem_cd = layout.swap_ab
      ? storage.store_block_m * storage.store_block_n * 2 * 2
      : storage.store_block_m * storage.swizzle_cd_mode * 2;
  const int smem_barriers = kNumMaxStages * 8 * 3 + 2 * 8 * 3 + 8;
  const int smem_tmem_ptr = 4;
  const int smem_ab_per_stage = (storage.load_block_m + storage.load_block_n) * layout.block_k * layout.operand_bytes();
  const auto [sf_block_m, sf_block_n] = sm100_sf_aligned_blocks(layout);
  const int smem_sfa_per_stage = sf_block_m * 4;
  const int smem_sfb_per_stage = sf_block_n * 4;
  const int smem_extra = smem_cd + smem_barriers + smem_tmem_ptr;
  const int smem_per_stage = smem_ab_per_stage + smem_sfa_per_stage + smem_sfb_per_stage;
  const int num_stages = std::min((kSmemCapacity - smem_extra) / smem_per_stage, kNumMaxStages);
  return {smem_extra + num_stages * smem_per_stage, num_stages};
}

LaunchConfig sm100_launch_config() {
  LaunchConfig launch;
  launch.num_threads = 256;
  launch.num_tma_threads = 32;
  launch.num_math_threads = 128;
  launch.num_non_epilogue_threads = 128;
  launch.num_epilogue_threads = 128;
  return launch;
}

LayoutInfo sm100_layout_info(int m, int n, int num_sms, const GemmLayout& layout) {
  const int64_t num_blocks =
      static_cast<int64_t>(ceil_div_int(m, layout.block_m)) *
      static_cast<int64_t>(ceil_div_int(n, layout.block_n));
  const int num_waves = as_i32(ceil_div_i64(num_blocks, num_sms), "SM100 waves");
  const int num_last_blocks = static_cast<int>(num_blocks % num_sms);
  const int last_wave_util = num_last_blocks == 0 ? num_sms : num_last_blocks;
  return {num_waves, last_wave_util, 0.0, layout};
}

bool sm100_layout_is_better(const LayoutInfo& a, const LayoutInfo& b) {
  if ((a.num_waves == 1 || b.num_waves == 1) && a.num_waves != b.num_waves) {
    return a.num_waves < b.num_waves;
  }
  if (a.layout.cluster_size() != b.layout.cluster_size()) {
    return a.layout.cluster_size() > b.layout.cluster_size();
  }
  if (a.num_waves != b.num_waves) {
    return a.num_waves < b.num_waves;
  }
  if (a.last_wave_util != b.last_wave_util) {
    return a.last_wave_util > b.last_wave_util;
  }
  const int a_extent = a.layout.block_m + a.layout.block_n;
  const int b_extent = b.layout.block_m + b.layout.block_n;
  if (a_extent != b_extent) {
    return a_extent < b_extent;
  }
  return a.layout.block_m * a.layout.block_n < b.layout.block_m * b.layout.block_n;
}

std::vector<GemmLayout> sm100_layout_candidates(int m, int n, int k, int num_sms, deepgemm_dtype_t a_dtype) {
  const int block_k = a_dtype == DEEPGEMM_DTYPE_BF16 ? 64 : kBlockK;
  std::vector<GemmLayout> candidates;
  for (int swap_ab = 0; swap_ab < 2; ++swap_ab) {
    std::vector<int> block_m_candidates;
    std::vector<int> block_n_candidates;
    if (swap_ab != 0) {
      const int step = std::lcm(16, kBlockMMultipleOf);
      for (int block_m = step; block_m <= 256; block_m += step) {
        block_m_candidates.push_back(block_m);
      }
      block_n_candidates = {128};
    } else {
      if (m <= 32) {
        block_m_candidates = {32};
      } else if (m <= 64) {
        block_m_candidates = {64};
      } else {
        block_m_candidates = {128};
      }
      if (16 % kBlockNMultipleOf == 0) {
        block_n_candidates.push_back(16);
      }
      const int step = std::lcm(32, kBlockNMultipleOf);
      const int end = k <= 256 ? 128 : 256;
      for (int block_n = step; block_n <= end; block_n += step) {
        block_n_candidates.push_back(block_n);
      }
    }

    for (int cluster_m = 1; cluster_m <= 2; ++cluster_m) {
      if (swap_ab != 0 && cluster_m > 1) {
        continue;
      }
      for (int cluster_n = 1; cluster_n <= 2; ++cluster_n) {
        if (cluster_m * cluster_n > 2) {
          continue;
        }
        if (swap_ab == 0 && cluster_n > 1) {
          continue;
        }
        if (num_sms % (cluster_m * cluster_n) != 0) {
          continue;
        }
        for (int block_m : block_m_candidates) {
          if ((block_m / cluster_n) % 8 != 0) {
            continue;
          }
          if (ceil_div_int(m, block_m) % cluster_m != 0) {
            continue;
          }
          for (int block_n : block_n_candidates) {
            if ((block_n / cluster_m) % 8 != 0) {
              continue;
            }
            if (ceil_div_int(n, block_n) % cluster_n != 0) {
              continue;
            }
            if (swap_ab != 0 && block_n != 128) {
              continue;
            }
            GemmLayout layout{swap_ab != 0, block_m, block_n, block_k, cluster_m, cluster_n, a_dtype};
            const auto [sf_block_m, sf_block_n] = sm100_sf_aligned_blocks(layout);
            const int tmem_sf_cols = sf_block_m / 32 + sf_block_n / 32;
            const int umma_n = swap_ab != 0 ? block_m : block_n;
            if (2 * umma_n + tmem_sf_cols > 512) {
              continue;
            }
            const auto storage = sm100_storage_config(layout);
            if (storage.swizzle_a_mode != 128 || storage.swizzle_b_mode != 128) {
              continue;
            }
            candidates.push_back(layout);
          }
        }
      }
    }
  }
  return candidates;
}

GemmConfig sm100_best_config(int m, int n, int k, int num_sms, LayoutInfo* selected_info,
                             deepgemm_dtype_t a_dtype = DEEPGEMM_DTYPE_FP8_E4M3) {
  const auto candidates = sm100_layout_candidates(m, n, k, num_sms, a_dtype);
  if (candidates.empty()) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "no SM100 GEMM heuristic candidates");
  }

  GemmLayout best_layout = candidates.front();
  LayoutInfo best_info = sm100_layout_info(m, n, num_sms, best_layout);
  for (size_t i = 1; i < candidates.size(); ++i) {
    const auto info = sm100_layout_info(m, n, num_sms, candidates[i]);
    if (sm100_layout_is_better(info, best_info)) {
      best_layout = candidates[i];
      best_info = info;
    }
  }

  GemmConfig config;
  config.layout = best_layout;
  config.storage = sm100_storage_config(best_layout);
  config.pipeline = sm100_pipeline_config(best_layout, config.storage);
  config.launch = sm100_launch_config();
  *selected_info = best_info;
  return config;
}

std::string sm90_fp8_gemm_1d2d_code(
    int m,
    int n,
    int k,
    const GemmConfig& config,
    int num_sms, const GemmGroups& groups) {
  std::ostringstream code;
  code
      << "#include <deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh>\n\n"
      << "using namespace deep_gemm;\n\n"
      << "static void __instantiate_kernel() {\n"
      << "    auto ptr = reinterpret_cast<void*>(&sm90_fp8_gemm_1d2d_impl<\n"
      << "        cute::UMMA::Major::K,\n"
      << "        0, " << n << ", " << k << ",\n"
      << "        " << groups.count << ",\n"
      << "        " << config.layout.block_m << ", " << config.layout.block_n << ", " << config.layout.block_k << ",\n"
      << "        " << config.storage.swizzle_a_mode << ", "
      << config.storage.swizzle_b_mode << ", " << config.storage.swizzle_cd_mode << ",\n"
      << "        " << config.pipeline.num_stages << ",\n"
      << "        " << config.launch.num_tma_threads << ", " << config.launch.num_math_threads << ",\n"
      << "        " << config.layout.cluster_size() << ", "
      << (config.layout.cluster_n > 1 ? "true" : "false") << ",\n"
      << "        " << num_sms << ", " << groups.kernel_type() << ",\n"
      << "        cutlass::bfloat16_t, 128\n"
      << "    >);\n"
      << "};\n";
  (void)m;
  return code.str();
}

std::string sm100_fp8_gemm_1d1d_code(
    int m,
    int n,
    int k,
    int gran_k_a,
    int gran_k_b,
    const GemmConfig& config,
    int num_sms,
    bool mixed_fp4, const GemmGroups& groups) {
  std::ostringstream code;
  code
      << "#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh>\n\n"
      << "using namespace deep_gemm;\n\n"
      << "static void __instantiate_kernel() {\n"
      << "    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_gemm_1d1d_impl<\n"
      << "        cute::UMMA::Major::K, cute::UMMA::Major::K,\n"
      << "        " << gran_k_a << ", " << gran_k_b << ", " << gran_k_a << ",\n"
      << "        0, " << n << ", " << k << ",\n"
      << "        " << config.layout.block_m << ", " << config.layout.block_n << ", " << config.layout.block_k << ",\n"
      << "        " << groups.count << ",\n"
      << "        " << config.storage.swizzle_a_mode << ", "
      << config.storage.swizzle_b_mode << ", " << config.storage.swizzle_cd_mode << ",\n"
      << "        " << config.pipeline.num_stages << ", 2,\n"
      << "        " << config.launch.num_non_epilogue_threads << ", "
      << config.launch.num_epilogue_threads << ",\n"
      << "        " << config.layout.cluster_size() << ", "
      << (config.layout.cluster_n > 1 ? "true" : "false") << ",\n"
      << "        " << num_sms << ",\n"
      << "        " << (config.layout.swap_ab ? "true" : "false") << ", true,\n"
      << "        " << groups.kernel_type() << ", false,\n"
      << "        cutlass::float_e4m3_t, " << (mixed_fp4 ? "cutlass::detail::float_e2m1_unpacksmem_t" : "cutlass::float_e4m3_t") << ", cutlass::bfloat16_t,\n"
      << "        epilogue::operators::Identity\n"
      << "    >);\n"
      << "};\n";
  (void)m;
  return code.str();
}

void validate_common_gemm_nt(
    const deepgemm_fp8_gemm_nt_params_t& params,
    int64_t* m_out,
    int64_t* n_out,
    int64_t* k_out, bool allow_empty_rows) {
  require_contiguous_2d(params.a, DEEPGEMM_DTYPE_FP8_E4M3, "a", allow_empty_rows);
  const bool mixed_fp4 = params.b.dtype == DEEPGEMM_DTYPE_PACKED_FP4_E2M1;
  require_contiguous_2d(params.b, mixed_fp4 ? DEEPGEMM_DTYPE_PACKED_FP4_E2M1 : DEEPGEMM_DTYPE_FP8_E4M3, "b");
  require_contiguous_2d(params.d, DEEPGEMM_DTYPE_BF16, "d", allow_empty_rows);

  const int64_t m = params.a.shape[0];
  const int64_t k = params.a.shape[1];
  const int64_t n = params.b.shape[0];
  if (mixed_fp4 ? (k % 128 != 0 || params.b.shape[1] != k / 2) : params.b.shape[1] != k) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT,
        "FP8 GEMM b must be [n, k]; packed FP4 b must be [n, k/2] with k divisible by 128");
  }
  require_shape_2d_mut(params.d, m, n, "d");
  if (n % 8 != 0) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "n must be a multiple of 8");
  }

  *m_out = m;
  *n_out = n;
  *k_out = k;
}

void launch_sm90_fp8_gemm_nt(
    const deepgemm_fp8_gemm_nt_params_t& params,
    int m,
    int n,
    int k,
    int num_sms, const GemmGroups& groups) {
  require_mn_major_scale(params.a_scale, m, k, kBlockK, DEEPGEMM_DTYPE_F32, "a_scale");
  require_contiguous_2d(params.b_scale, DEEPGEMM_DTYPE_F32, "b_scale");
  require_shape_2d(
      params.b_scale,
      ceil_div_i64(n, kBlockK),
      ceil_div_i64(k, kBlockK),
      "b_scale");
  if (m == 0) return;

  LayoutInfo layout_info;
  GemmConfig config;
  if (groups.active()) {
    config.layout = {false, kGroupedMAlignment, 128, 128, 1, 1};
    config.storage = sm90_storage_config(config.layout);
    config.pipeline = sm90_pipeline_config(k, config.layout, config.storage);
    if (config.pipeline.num_stages < 1)
      throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "grouped K exceeds SM90 shared-memory capacity");
    config.launch = sm90_launch_config(config.layout);
  } else {
    config = sm90_best_config(m, n, k, num_sms, &layout_info);
  }
  print_gemm_config_once("SM90", m, n, k, num_sms, config, layout_info, groups);

  const auto tensor_map_a = make_tma_2d_desc(
      params.a.data,
      params.a.dtype,
      k,
      grouped_extent(m, groups.a_groups()),
      config.layout.block_k,
      config.storage.load_block_m,
      as_i32(params.a.stride[0], "a stride(0)"),
      config.storage.swizzle_a_mode);
  const auto tensor_map_b = make_tma_2d_desc(
      params.b.data,
      params.b.dtype,
      k,
      grouped_extent(n, groups.count),
      config.layout.block_k,
      config.storage.load_block_n,
      as_i32(params.b.stride[0], "b stride(0)"),
      config.storage.swizzle_b_mode);
  const auto tensor_map_d = make_tma_2d_desc(
      params.d.data,
      params.d.dtype,
      n,
      grouped_extent(m, groups.a_groups()),
      config.storage.store_block_n,
      config.storage.store_block_m,
      as_i32(params.d.stride[0], "d stride(0)"),
      config.storage.swizzle_cd_mode);
  const auto tensor_map_sfa = make_tma_2d_desc(
      params.a_scale.data,
      params.a_scale.dtype,
      tma_aligned_mn(m, params.a_scale.dtype, "a_scale aligned m"),
      grouped_extent(ceil_div_i64(k, config.layout.block_k), groups.a_groups()),
      config.layout.block_m,
      1,
      tma_aligned_mn(m, params.a_scale.dtype, "a_scale stride"),
      0);

  const auto runtime = build_kernel(
      "sm90_fp8_gemm_1d2d",
      sm90_fp8_gemm_1d2d_code(
          m,
          n,
          k,
          config,
          num_sms, groups));

  LaunchArgs launch_args;
  launch_args.grid_x = num_sms;
  launch_args.num_threads = config.launch.num_threads;
  launch_args.smem_size = config.pipeline.smem_size;
  launch_args.cluster_dim = config.layout.cluster_size();
  launch_args.enable_pdl = pdl_enabled();

  auto* sfb = const_cast<float*>(reinterpret_cast<const float*>(params.b_scale.data));
  const auto shape_m_arg = static_cast<uint32_t>(m);
  const auto shape_n_arg = static_cast<uint32_t>(n);
  const auto shape_k_arg = static_cast<uint32_t>(k);

  launch_kernel(
      runtime,
      reinterpret_cast<CUstream>(params.stream),
      launch_args,
      sfb,
      groups.routing,
      shape_m_arg,
      shape_n_arg,
      shape_k_arg,
      tensor_map_a,
      tensor_map_b,
      tensor_map_d,
      tensor_map_sfa);
}

void launch_sm100_fp8_gemm_nt(
    const deepgemm_fp8_gemm_nt_params_t& params,
    int m,
    int n,
    int k,
    int num_sms, const GemmGroups& groups) {
  constexpr int gran_k_a = 128;
  const bool mixed_fp4 = params.b.dtype == DEEPGEMM_DTYPE_PACKED_FP4_E2M1;
  const int gran_k_b = mixed_fp4 ? 32 : 128;
  require_mn_major_scale(params.a_scale, m, k, gran_k_a, DEEPGEMM_DTYPE_PACKED_UE8M0, "a_scale");
  require_mn_major_scale(params.b_scale, n, k, gran_k_b, DEEPGEMM_DTYPE_PACKED_UE8M0, "b_scale");
  if (m == 0) return;

  LayoutInfo layout_info;
  GemmConfig config;
  if (groups.active()) {
    const int cluster_n = ceil_div_int(n, 128) % 2 == 0 && num_sms % 2 == 0 ? 2 : 1;
    config.layout = {true, kGroupedMAlignment, 128, 128, 1, cluster_n};
    config.storage = sm100_storage_config(config.layout);
    config.pipeline = sm100_pipeline_config(config.layout, config.storage);
    config.launch = sm100_launch_config();
  } else {
    config = sm100_best_config(m, n, k, num_sms, &layout_info);
  }
  print_gemm_config_once("SM100", m, n, k, num_sms, config, layout_info, groups);

  const auto tensor_map_a = make_tma_2d_desc(
      params.a.data,
      params.a.dtype,
      k,
      grouped_extent(m, groups.a_groups()),
      config.layout.block_k,
      config.storage.load_block_m,
      as_i32(params.a.stride[0], "a stride(0)"),
      config.storage.swizzle_a_mode);
  const auto tensor_map_b = make_tma_2d_desc(
      params.b.data,
      params.b.dtype,
      k,
      grouped_extent(n, groups.count),
      config.layout.block_k,
      config.storage.load_block_n,
      as_i32(params.b.stride[0], "b stride(0)"),
      config.storage.swizzle_b_mode);
  // The SM100 scale barrier counts the full UTCCP-aligned shared-memory tiles.
  const auto [sf_block_m, sf_block_n] =
      sm100_sf_aligned_blocks(config.layout);
  const auto tensor_map_sfa = make_tma_2d_desc(
      params.a_scale.data,
      params.a_scale.dtype,
      tma_aligned_mn(m, params.a_scale.dtype, "a_scale aligned m"),
      grouped_extent(ceil_div_i64(k, gran_k_a * 4), groups.a_groups()),
      sf_block_m,
      1,
      tma_aligned_mn(m, params.a_scale.dtype, "a_scale stride"),
      0);
  const auto tensor_map_sfb = make_tma_2d_desc(
      params.b_scale.data,
      params.b_scale.dtype,
      tma_aligned_mn(n, params.b_scale.dtype, "b_scale aligned n"),
      grouped_extent(ceil_div_i64(k, gran_k_b * 4), groups.count),
      sf_block_n,
      1,
      tma_aligned_mn(n, params.b_scale.dtype, "b_scale stride"),
      0);
  const auto tensor_map_cd = make_tma_2d_desc(
      params.d.data,
      params.d.dtype,
      n,
      grouped_extent(m, groups.a_groups()),
      config.storage.store_block_n,
      config.storage.store_block_m,
      as_i32(params.d.stride[0], "d stride(0)"),
      config.storage.swizzle_cd_mode);

  const auto runtime = build_kernel(
      "sm100_fp8_gemm_1d1d",
      sm100_fp8_gemm_1d1d_code(
          m,
          n,
          k,
          gran_k_a,
          gran_k_b,
          config,
          num_sms, mixed_fp4, groups));

  LaunchArgs launch_args;
  launch_args.grid_x = num_sms;
  launch_args.num_threads = config.launch.num_threads;
  launch_args.smem_size = config.pipeline.smem_size;
  launch_args.cluster_dim = config.layout.cluster_size();
  launch_args.enable_pdl = pdl_enabled();

  const auto shape_m_arg = static_cast<uint32_t>(m);
  const auto shape_n_arg = static_cast<uint32_t>(n);
  const auto shape_k_arg = static_cast<uint32_t>(k);

  launch_kernel(
      runtime,
      reinterpret_cast<CUstream>(params.stream),
      launch_args,
      groups.routing,
      shape_m_arg,
      shape_n_arg,
      shape_k_arg,
      deep_gemm::EpilogueOperatorArgs{},
      tensor_map_a,
      tensor_map_b,
      tensor_map_sfa,
      tensor_map_sfb,
      tensor_map_cd);
}

// Dense NT subset of SGLang's SM120ArchSpec. FP8 and MXFP4 use one byte per
// element in shared memory (TMA unpacks FP4). BF16 uses two and has no scales.
constexpr int kSm120SmemCapacity = 101376;
constexpr int kSm120MaxStages = 16;
constexpr int kSm120BarrierBytes = kSm120MaxStages * 8 * 2;

int sm120_split_k_factor(int m, int n, int k, int num_sms, const GemmLayout& layout, bool allow_split) {
  if (!allow_split) return 1;
  const int64_t tiles = static_cast<int64_t>(ceil_div_int(m, layout.block_m)) * ceil_div_int(n, layout.block_n);
  if (tiles >= num_sms / 2) return 1;
  const int k_blocks = ceil_div_int(k, layout.block_k);
  // Four packed scale bytes cover 512 K elements for the FP8 operand.
  const int sf_tile_blocks = 512 / layout.block_k;
  const int64_t mn = static_cast<int64_t>(m) * n;
  constexpr int64_t max_workspace_elements = 32 * 1024 * 1024 / sizeof(float);
  int split = static_cast<int>(ceil_div_i64(num_sms * 3 / 4, tiles));
  split = std::min(split, k_blocks / (2 * sf_tile_blocks));
  split = std::min<int64_t>(split, max_workspace_elements / mn);
  // Apply the divisibility check after all caps, so no cap can introduce
  // a split whose start is misaligned to a packed scale tile.
  while (split > 1 && (k_blocks % split != 0 || (k_blocks / split) % sf_tile_blocks != 0)) --split;
  return std::max(1, split);
}

GemmConfig sm120_best_config(int m, int n, int k, int num_sms, deepgemm_dtype_t b_dtype,
                             bool allow_split, LayoutInfo* selected_info, const GemmGroups& groups = {}) {
  const bool bf16 = b_dtype == DEEPGEMM_DTYPE_BF16;
  const int element_bytes = bf16 ? 2 : 1;
  const bool swap_ab = !groups.active() && m <= 16 && b_dtype == DEEPGEMM_DTYPE_FP8_E4M3;
  if (swap_ab) std::swap(m, n);
  const bool small_n = n <= 32;
  std::vector<int> blocks_m{128};
  if (small_n || m <= 64 ||
      (m <= 128 && static_cast<int64_t>(ceil_div_int(m, 128)) * ceil_div_int(n, 64) < num_sms / 8))
    blocks_m.push_back(64);
  std::vector<int> blocks_n = small_n ? std::vector<int>{16} : std::vector<int>{64, 128};
  if (small_n && n > 16) blocks_n.push_back(32);
  if (bf16 && !small_n) blocks_n = {32, 64, 96, 128};
  std::vector<int> blocks_k{128 / element_bytes};
  if (b_dtype != DEEPGEMM_DTYPE_PACKED_FP4_E2M1 && m >= 2048)
    blocks_k.insert(blocks_k.begin(), 64 / element_bytes);

  GemmConfig best;
  LayoutInfo best_info;
  bool found = false;
  for (int bm : blocks_m) for (int bk : blocks_k) for (int bn : blocks_n) {
    // K-major BF16 B is loaded in pairs of 8-column MMA tiles per N warp.
    if (bf16 && bm == 64 && bn % 32 != 0) continue;
    GemmConfig cfg;
    cfg.layout = {swap_ab, bm, bn, bk, 1, 1, bf16 ? DEEPGEMM_DTYPE_BF16 : DEEPGEMM_DTYPE_FP8_E4M3};
    auto& storage = cfg.storage;
    storage.load_block_m = bm;
    storage.load_block_n = bn;
    storage.store_block_m = bm;
    storage.store_block_n = bn;
    storage.swizzle_a_mode = bk * element_bytes;
    storage.swizzle_b_mode = bk * element_bytes;
    storage.swizzle_cd_mode = !groups.active() && !swap_ab && bn % 64 == 0 ? 128 : 0;
    const int scale_bytes = bf16 ? 0 : align_int(bm * 4, 128) + align_int(bn * 4, 128);
    const int per_stage = (bm + bn) * bk * element_bytes + scale_bytes;
    const auto stages = [&](int store_m) {
      const int d_bytes = storage.swizzle_cd_mode ? store_m * bn * 2 : 0;
      return std::min(kSm120MaxStages, (kSm120SmemCapacity - kSm120BarrierBytes - d_bytes) / per_stage);
    };
    if (!bf16 && storage.swizzle_cd_mode && bm > 64 && stages(64) > stages(bm))
      storage.store_block_m = 64;
    cfg.pipeline.num_stages = stages(storage.store_block_m);
    if (cfg.pipeline.num_stages < 2) continue;
    cfg.pipeline.smem_size = kSm120BarrierBytes + cfg.pipeline.num_stages * per_stage +
        (storage.swizzle_cd_mode ? storage.store_block_m * bn * 2 : 0);
    cfg.launch.num_threads = 384;
    cfg.launch.num_tma_threads = 128;
    cfg.launch.num_math_threads = 256;
    cfg.split_k = sm120_split_k_factor(m, n, k, num_sms, cfg.layout, allow_split);
    const int64_t tiles = static_cast<int64_t>(ceil_div_int(m, bm)) * ceil_div_int(n, bn) * groups.a_groups();
    const int waves = as_i32(ceil_div_i64(tiles * cfg.split_k, num_sms), "SM120 waves");
    const double tma_per_kb = per_stage * 0.07 + 120.0 / std::sqrt(cfg.pipeline.num_stages);
    const double cycles = waves * (ceil_div_int(k, bk) / cfg.split_k * tma_per_kb + 2000) +
        (cfg.split_k > 1 ? 5000.0 + 0.01 * m * static_cast<double>(n) : 0.0);
    LayoutInfo info{waves, static_cast<int>((tiles - 1) % num_sms + 1), cycles, cfg.layout};
    const bool tie = found && cycles >= best_info.num_cycles * 0.95 && cycles <= best_info.num_cycles * 1.05;
    if (!found || cycles < best_info.num_cycles * 0.95 ||
        (tie && (bn != best.layout.block_n ? bn > best.layout.block_n :
                 bk != best.layout.block_k ? bk < best.layout.block_k :
                 bm != best.layout.block_m ? bm > best.layout.block_m : cycles < best_info.num_cycles))) {
      best = cfg;
      best_info = info;
      found = true;
    }
  }
  if (!found) throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "no SM120 dense GEMM heuristic candidates");
  if (selected_info) *selected_info = best_info;
  return best;
}

uint64_t sm120_workspace_elements(int m, int n, const GemmConfig& config) {
  return config.split_k > 1 ? static_cast<uint64_t>(m) * n * config.split_k : 0;
}

void launch_sm120_fp8_fp4_gemm_nt(
    const deepgemm_fp8_gemm_nt_params_t& params, int m, int n, int k, int num_sms,
    float* workspace, uint64_t workspace_elements, const GemmGroups& groups) {
  const bool mixed_fp4 = params.b.dtype == DEEPGEMM_DTYPE_PACKED_FP4_E2M1;
  const int gran_k_b = mixed_fp4 ? 32 : 128;
  require_mn_major_scale(params.a_scale, m, k, 128, DEEPGEMM_DTYPE_PACKED_UE8M0, "a_scale");
  require_mn_major_scale(params.b_scale, n, k, gran_k_b, DEEPGEMM_DTYPE_PACKED_UE8M0, "b_scale");
  if (m == 0) return;
  LayoutInfo info;
  const auto cfg = sm120_best_config(m, n, k, num_sms, params.b.dtype, workspace != nullptr, &info, groups);
  if (cfg.split_k > 1 && reinterpret_cast<uintptr_t>(workspace) % alignof(float) != 0)
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "SM120 split-K workspace must be float-aligned");
  if (sm120_workspace_elements(m, n, cfg) > workspace_elements)
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "SM120 split-K workspace too small");
  print_gemm_config_once(mixed_fp4 ? "SM120 FP8/FP4" : "SM120", m, n, k, num_sms, cfg, info, groups);
  const bool swap = cfg.layout.swap_ab;
  const auto& a = swap ? params.b : params.a;
  const auto& b = swap ? params.a : params.b;
  const auto& sa = swap ? params.b_scale : params.a_scale;
  const auto& sb = swap ? params.a_scale : params.b_scale;
  const int original_m = m, original_n = n;
  if (swap) std::swap(m, n);
  const auto& l = cfg.layout;
  const auto& s = cfg.storage;
  const auto tensor_map_a = make_tma_2d_desc(a.data, a.dtype, k, grouped_extent(m, groups.a_groups()), l.block_k, l.block_m,
      as_i32(a.stride[0], "a stride"), s.swizzle_a_mode);
  const auto tensor_map_b = make_tma_2d_desc(b.data, b.dtype, k, grouped_extent(n, groups.count), l.block_k, l.block_n,
      as_i32(b.stride[0], "b stride"), s.swizzle_b_mode);
  const auto scale_map = [&](const deepgemm_tensor_t& scale, int mn, int gran, int block, int num_groups) {
    const int aligned = tma_aligned_mn(mn, scale.dtype, "scale aligned mn");
    return make_tma_2d_desc(scale.data, scale.dtype, aligned, grouped_extent(ceil_div_int(k, gran * 4), num_groups),
        block, 1, aligned, 0);
  };
  const auto tensor_map_sfa = scale_map(sa, m, 128, l.block_m, groups.a_groups());
  const auto tensor_map_sfb = scale_map(sb, n, gran_k_b, l.block_n, groups.count);
  // Even direct-store kernels prefetch this descriptor. Describe the real
  // output allocation, including when the logical operands were swapped.
  const auto tensor_map_d = make_tma_2d_desc(params.d.data, params.d.dtype, original_n, grouped_extent(original_m, groups.a_groups()),
      l.block_n, s.store_block_m, original_n, s.swizzle_cd_mode);

  std::ostringstream code;
  code << "#include <deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh>\n"
       << "using namespace deep_gemm;\n"
       << "static void __instantiate_kernel() {\n"
       << "  auto ptr = reinterpret_cast<void*>(&sm120_fp8_fp4_gemm_1d1d_impl<\n"
       << "    0, " << n << ", " << k << ", 128, " << gran_k_b << ", " << groups.count << ",\n"
       << "    " << l.block_m << ", " << l.block_n << ", " << l.block_k << ",\n"
       << "    " << s.swizzle_a_mode << ", " << s.swizzle_b_mode << ", " << s.swizzle_cd_mode << ", "
       << cfg.pipeline.num_stages << ", 128, 256, " << num_sms << ",\n"
       << "    " << groups.kernel_type() << ", false, cutlass::bfloat16_t, false, "
       << (mixed_fp4 ? "true" : "false") << ", false, true, false, "
       << s.store_block_m << ", " << cfg.split_k;
  if (groups.active())
    code << ", true, " << (k % l.block_k == 0 ? "true" : "false");
  code << ">);\n}\n";
  const auto runtime = build_kernel(mixed_fp4 ? "sm120_fp8_fp4_gemm_1d1d" : "sm120_fp8_gemm_1d1d", code.str());
  std::shared_ptr<KernelRuntime> reduce;
  if (cfg.split_k > 1) {
    std::ostringstream reduction_code;
    reduction_code << "#include <deep_gemm/impls/sm120_split_k_reduce.cuh>\n"
        << "using namespace deep_gemm;\nstatic void __instantiate_kernel() {\n"
        << "  auto ptr = reinterpret_cast<void*>(&sm120_split_k_reduce_impl<cutlass::bfloat16_t, "
        << cfg.split_k << ">);\n}\n";
    reduce = build_kernel("sm120_split_k_reduce", reduction_code.str());
  }
  LaunchArgs launch_args;
  launch_args.grid_x = num_sms;
  launch_args.num_threads = 384;
  launch_args.smem_size = cfg.pipeline.smem_size;
  launch_args.enable_pdl = pdl_enabled();

  auto* d = params.d.data;
  void* null = nullptr;
  const auto shape_m = static_cast<uint32_t>(m);
  const auto shape_n = static_cast<uint32_t>(n);
  const auto shape_k = static_cast<uint32_t>(k);
  const uint32_t stride_m = swap ? 1 : original_n;
  const uint32_t stride_n = swap ? original_n : 0;
  const uint32_t zero = 0;
  const auto stream = reinterpret_cast<CUstream>(params.stream);
  launch_kernel(runtime, stream, launch_args, d, null, groups.active() ? params.a.data : nullptr, null, groups.routing, null,
      cfg.split_k > 1 ? workspace : nullptr, shape_m, shape_n, shape_k, stride_m, stride_n, zero,
      tensor_map_a, tensor_map_b, tensor_map_sfa, tensor_map_sfb, tensor_map_d);
  if (reduce) {
    LaunchArgs reduction_args;
    reduction_args.grid_x = as_i32(ceil_div_i64(static_cast<int64_t>(m) * n, 256), "SM120 split-K grid");
    reduction_args.num_threads = 256;
    reduction_args.enable_pdl = pdl_enabled();
    const int reduce_stride_m = stride_m;
    const int reduce_stride_n = swap ? original_n : 1;
    launch_kernel(reduce, stream, reduction_args, d, workspace, shape_m, shape_n,
        reduce_stride_m, reduce_stride_n);
  }
}

std::string bf16_gemm_nt_code(int major, const char* kernel_name, int n, int k, int num_sms, const GemmConfig& cfg) {
  const auto& l = cfg.layout;
  const auto& s = cfg.storage;
  std::ostringstream tile, pipeline, cluster;
  tile << l.block_m << ", " << l.block_n << ", " << l.block_k << ", ";
  pipeline << s.swizzle_a_mode << ", " << s.swizzle_b_mode << ", " << s.swizzle_cd_mode << ", "
           << cfg.pipeline.num_stages << ", ";
  cluster << l.cluster_size() << ", " << std::boolalpha << (l.cluster_n > 1) << ", " << num_sms << ", ";

  std::ostringstream code;
  code << "#include <deep_gemm/impls/" << kernel_name << ".cuh>\n"
       << "using namespace deep_gemm;\nstatic void __instantiate_kernel() {\n"
       << "  auto ptr = reinterpret_cast<void*>(&" << kernel_name << "_impl<";
  if (major != 12) code << "cute::UMMA::Major::K, cute::UMMA::Major::K, ";
  code << "0, " << n << ", " << k << ", ";
  if (major == 9) {
    code << "1, " << tile.str() << pipeline.str() << cfg.launch.num_tma_threads << ", "
         << cfg.launch.num_math_threads << ", " << cluster.str() << "GemmType::Normal, false, cutlass::bfloat16_t";
  } else if (major == 10) {
    code << tile.str() << "1, " << pipeline.str() << cfg.launch.num_non_epilogue_threads << ", "
         << cfg.launch.num_epilogue_threads << ", " << cluster.str() << kGroupedMAlignment << ", "
         << std::boolalpha << l.swap_ab << ", false, GemmType::Normal, false, cutlass::bfloat16_t, "
         << "epilogue::operators::Identity, 100";
  } else {
    code << "1, " << tile.str() << pipeline.str() << cfg.launch.num_tma_threads << ", "
         << cfg.launch.num_math_threads << ", " << num_sms << ", GemmType::Normal, false, cutlass::bfloat16_t, true, "
         << (l.block_m == 64 ? 2 : 1);
  }
  code << ">);\n}\n";
  return code.str();
}

}  // namespace

void launch_bf16_gemm_nt(const deepgemm_bf16_gemm_nt_params_t& params) {
  require_contiguous_2d(params.a, DEEPGEMM_DTYPE_BF16, "a", true);
  require_contiguous_2d(params.b, DEEPGEMM_DTYPE_BF16, "b");
  require_contiguous_2d(params.d, DEEPGEMM_DTYPE_BF16, "d", true);
  const int m = as_i32(params.a.shape[0], "m");
  const int n = as_i32(params.b.shape[0], "n");
  const int k = as_i32(params.a.shape[1], "k");
  require_shape_2d(params.b, n, k, "b");
  require_shape_2d_mut(params.d, m, n, "d");
  if (k % 8 != 0 || n % 8 != 0)
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "BF16 GEMM requires K and N divisible by 8");
  const auto device = current_device_info();
  const bool sm12x = device.major == 12 && (device.minor == 0 || device.minor == 1);
  if (device.major != 9 && device.major != 10 && !sm12x)
    throw_status(DEEPGEMM_STATUS_UNSUPPORTED_ARCH, "dense BF16 GEMM requires SM90, SM100, SM120 or SM121");
  if (m == 0) return;
  if ((reinterpret_cast<uintptr_t>(params.a.data) | reinterpret_cast<uintptr_t>(params.b.data) |
       reinterpret_cast<uintptr_t>(params.d.data)) % 16 != 0)
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "BF16 GEMM requires 16-byte aligned tensor addresses");

  const int num_sms = effective_num_sms();
  LayoutInfo info;
  const char* kernel_name;
  GemmConfig cfg;
  if (device.major == 9) {
    kernel_name = "sm90_bf16_gemm";
    cfg = sm90_best_config(m, n, k, num_sms, &info, params.a.dtype);
  } else if (device.major == 10) {
    kernel_name = "sm100_bf16_gemm";
    cfg = sm100_best_config(m, n, k, num_sms, &info, params.a.dtype);
  } else {
    kernel_name = "sm120_bf16_gemm";
    cfg = sm120_best_config(m, n, k, num_sms, params.b.dtype, false, &info);
  }
  print_gemm_config_once(kernel_name, m, n, k, num_sms, cfg, info, {});
  const auto& l = cfg.layout;
  const auto& s = cfg.storage;
  const auto map_a = make_tma_2d_desc(params.a.data, params.a.dtype, k, m, l.block_k, s.load_block_m, k, s.swizzle_a_mode);
  const auto map_b = make_tma_2d_desc(params.b.data, params.b.dtype, k, n, l.block_k, s.load_block_n, k, s.swizzle_b_mode);
  const auto map_d = make_tma_2d_desc(params.d.data, params.d.dtype, n, m, s.store_block_n, s.store_block_m, n, s.swizzle_cd_mode);
  const auto runtime = build_kernel(kernel_name, bf16_gemm_nt_code(device.major, kernel_name, n, k, num_sms, cfg));
  LaunchArgs launch;
  launch.grid_x = num_sms;
  launch.num_threads = cfg.launch.num_threads;
  launch.smem_size = cfg.pipeline.smem_size;
  launch.cluster_dim = l.cluster_size();
  // BF16 kernels use ordinary stream ordering.
  const auto stream = reinterpret_cast<CUstream>(params.stream);
  const auto shape_m = static_cast<uint32_t>(m), shape_n = static_cast<uint32_t>(n), shape_k = static_cast<uint32_t>(k);
  void* null = nullptr;
  if (device.major == 9) {
    launch_kernel(runtime, stream, launch, null, shape_m, shape_n, shape_k, map_a, map_b, map_d);
  } else if (device.major == 10) {
    launch_kernel(runtime, stream, launch, null, shape_m, shape_n, shape_k,
        deep_gemm::EpilogueOperatorArgs{}, map_a, map_b, map_d);
  } else {
    launch_kernel(runtime, stream, launch, params.d.data, null, null, null, null, null,
        shape_m, shape_n, shape_k, map_a, map_b, map_d);
  }
}

void launch_fp8_gemm_transform_scale(
    const deepgemm_fp8_gemm_scale_transform_params_t& input) {
  auto params = input;
  int groups = 1;
  if (params.scale.rank == 3) {
    groups = as_i32(params.scale.shape[0], "scale groups");
    if (groups == 0 || groups > 65535)
      throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "grouped scale transform requires 1 to 65535 experts");
    params.scale = expert_matrix(params.scale, groups, false, "scale");
    params.transformed = expert_matrix(params.transformed, groups, true, "transformed");
  }
  require_contiguous_2d(params.scale, DEEPGEMM_DTYPE_F32, "scale");
  const int64_t mn = params.mn;
  const int64_t k = params.k;
  const int64_t gran_mn_i64 = params.gran_mn;
  const int64_t gran_k_i64 = params.gran_k;
  if (mn <= 0 || k <= 0 || gran_mn_i64 <= 0 || gran_mn_i64 > INT32_MAX ||
      gran_k_i64 <= 0 || gran_k_i64 > INT32_MAX) {
    throw_status(
        DEEPGEMM_STATUS_INVALID_ARGUMENT,
        "mn, k, gran_mn, and gran_k must be positive");
  }
  const int gran_mn = static_cast<int>(gran_mn_i64);
  const int gran_k = static_cast<int>(gran_k_i64);
  const int64_t sf_k = ceil_div_i64(k, gran_k);
  constexpr int kScaleVectorBytes = 16;
  const int64_t aligned_mn = align_i64(mn, kScaleVectorBytes / sizeof(float));
  if (aligned_mn > UINT32_MAX || sf_k > UINT32_MAX) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "scale dimensions must fit CUDA uint32 arguments");
  }
  require_shape_2d(params.scale, ceil_div_i64(mn, gran_mn), sf_k, "scale");

  if (params.transformed.dtype != DEEPGEMM_DTYPE_F32 &&
      params.transformed.dtype != DEEPGEMM_DTYPE_PACKED_UE8M0) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "transformed dtype must be f32 or packed UE8M0");
  }
  require_mn_major_scale_out(
      params.transformed,
      mn,
      k,
      gran_k,
      params.transformed.dtype,
      "transformed");

  const auto scale_address = reinterpret_cast<uintptr_t>(params.scale.data);
  if (scale_address % alignof(float) != 0 ||
      reinterpret_cast<uintptr_t>(params.transformed.data) % alignof(uint32_t) != 0) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "scale input and output must be 4-byte aligned");
  }

  // The tiled kernels use vector loads and 32-bit indices. The scalar kernels
  // support offset views and 64-bit indexing, including when gran_mn == 1.
  if (gran_mn != 1 || (groups > 1 && input.scale.stride[0] % 4 != 0) || scale_address % kScaleVectorBytes != 0 || sf_k > INT32_MAX / aligned_mn) {
    constexpr int num_threads = 256;
    if (mn > INT64_MAX / sf_k) {
      throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "broadcast scale element count overflowed");
    }
    const auto mn_arg = static_cast<uint32_t>(mn);
    const auto sf_k_arg = static_cast<uint32_t>(sf_k);
    const auto gran_mn_arg = static_cast<uint32_t>(gran_mn);
    const auto aligned_mn_arg = static_cast<uint32_t>(aligned_mn);
    auto* scale = const_cast<float*>(reinterpret_cast<const float*>(params.scale.data));

    LaunchArgs launch_args;
    launch_args.num_threads = num_threads;
    launch_args.grid_y = groups;

    if (params.transformed.dtype == DEEPGEMM_DTYPE_F32) {
      const int64_t count = mn * sf_k;
      launch_args.grid_x = as_i32(ceil_div_i64(count, num_threads), "broadcast grid x");
      const auto runtime = build_kernel(
          "broadcast_transpose_fp32",
          broadcast_transpose_fp32_code());
      auto* transformed = reinterpret_cast<float*>(params.transformed.data);
      launch_kernel(
          runtime,
          reinterpret_cast<CUstream>(params.stream),
          launch_args,
          scale,
          transformed,
          mn_arg,
          sf_k_arg,
          gran_mn_arg,
          aligned_mn_arg);
      return;
    }

    const int64_t packed_sf_k = ceil_div_i64(sf_k, 4);
    const int64_t count = mn * packed_sf_k;
    launch_args.grid_x = as_i32(ceil_div_i64(count, num_threads), "broadcast pack grid x");
    const auto runtime = build_kernel(
        "broadcast_transpose_and_pack_fp32_into_ue8m0",
        broadcast_transpose_and_pack_fp32_code());
    auto* transformed = reinterpret_cast<uint32_t*>(params.transformed.data);
    const auto packed_sf_k_arg = static_cast<uint32_t>(packed_sf_k);
    launch_kernel(
        runtime,
        reinterpret_cast<CUstream>(params.stream),
        launch_args,
        scale,
        transformed,
        mn_arg,
        sf_k_arg,
        packed_sf_k_arg,
        gran_mn_arg,
        aligned_mn_arg);
    return;
  }

  if (params.transformed.dtype == DEEPGEMM_DTYPE_F32) {
    constexpr int block_mn = 64;
    constexpr int num_threads = 512;
    const int smem_size = block_mn *
        as_i32(sf_k < 128 ? sf_k + (1 - (sf_k % 2)) : 129, "transpose padded sf_k") *
        static_cast<int>(sizeof(float));
    const auto runtime = build_kernel(
        "transpose_fp32",
        transpose_fp32_code(num_threads, block_mn, as_i32(sf_k, "sf_k")));
    LaunchArgs launch_args;
    launch_args.grid_x = as_i32(ceil_div_i64(mn, block_mn) * ceil_div_i64(sf_k, 128), "transpose grid x");
    launch_args.grid_y = groups;
    launch_args.num_threads = num_threads;
    launch_args.smem_size = smem_size;
    launch_args.enable_pdl = pdl_enabled();
    auto* scale = const_cast<float*>(reinterpret_cast<const float*>(params.scale.data));
    auto* transformed = reinterpret_cast<float*>(params.transformed.data);
    const auto mn_arg = static_cast<uint32_t>(mn);
    launch_kernel(
        runtime,
        reinterpret_cast<CUstream>(params.stream),
        launch_args,
        scale,
        transformed,
        mn_arg);
    return;
  }

  constexpr int block_mn = 48;
  constexpr int num_threads = 512;
  const int smem_size = block_mn * as_i32(sf_k < 128 ? sf_k : 129, "pack sf_k") * static_cast<int>(sizeof(float));
  const auto runtime = build_kernel(
      "transpose_and_pack_fp32_into_ue8m0",
      transpose_and_pack_fp32_code(num_threads, block_mn, as_i32(sf_k, "sf_k")));
  LaunchArgs launch_args;
  launch_args.grid_x = as_i32(ceil_div_i64(mn, block_mn) * ceil_div_i64(sf_k, 128), "pack grid x");
  launch_args.grid_y = groups;
  launch_args.num_threads = num_threads;
  launch_args.smem_size = smem_size;
  launch_args.enable_pdl = pdl_enabled();
  auto* scale = const_cast<float*>(reinterpret_cast<const float*>(params.scale.data));
  auto* transformed = reinterpret_cast<uint32_t*>(params.transformed.data);
  uint32_t* grouped_layout = nullptr;
  const auto mn_arg = static_cast<uint32_t>(mn);
  const uint32_t m_alignment = 0;
  launch_kernel(
      runtime,
      reinterpret_cast<CUstream>(params.stream),
      launch_args,
      scale,
      transformed,
      mn_arg,
      grouped_layout,
      m_alignment);
}

uint64_t fp8_fp4_gemm_nt_workspace_elements(int64_t m, int64_t n, int64_t k, deepgemm_dtype_t b_dtype) {
  if (m <= 0 || n <= 0 || k <= 0 || n % 8 != 0 ||
      (b_dtype != DEEPGEMM_DTYPE_FP8_E4M3 && b_dtype != DEEPGEMM_DTYPE_PACKED_FP4_E2M1))
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "invalid dense GEMM workspace dimensions or dtype");
  const bool mixed_fp4 = b_dtype == DEEPGEMM_DTYPE_PACKED_FP4_E2M1;
  if (mixed_fp4 && k % 128 != 0)
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "mixed FP8/FP4 GEMM requires K divisible by 128");
  const auto device = current_device_info();
  if (device.major == 9 || device.major == 10) {
    if (mixed_fp4 && device.major == 9)
      throw_status(DEEPGEMM_STATUS_UNSUPPORTED_ARCH, "mixed FP8/FP4 GEMM requires Blackwell");
    return 0;
  }
  if (device.major != 12 || (device.minor != 0 && device.minor != 1))
    throw_status(DEEPGEMM_STATUS_UNSUPPORTED_ARCH, "dense GEMM workspace requires SM90, SM100 or SM12x");
  const int mi = as_i32(m, "m"), ni = as_i32(n, "n"), ki = as_i32(k, "k");
  return sm120_workspace_elements(mi, ni, sm120_best_config(mi, ni, ki, effective_num_sms(),
      b_dtype, true, nullptr));
}

namespace {
void launch_gemm_nt(const deepgemm_fp8_gemm_nt_params_t& params, const GemmGroups& groups,
                    float* workspace, uint64_t workspace_elements) {
  int64_t m_i64 = 0;
  int64_t n_i64 = 0;
  int64_t k_i64 = 0;
  validate_common_gemm_nt(params, &m_i64, &n_i64, &k_i64, groups.active());
  const int m = as_i32(m_i64, "m");
  const int n = as_i32(n_i64, "n");
  const int k = as_i32(k_i64, "k");
  const int num_sms = effective_num_sms();

  const auto device = current_device_info();
  if (device.major == 9) {
    if (params.b.dtype == DEEPGEMM_DTYPE_PACKED_FP4_E2M1)
      throw_status(DEEPGEMM_STATUS_UNSUPPORTED_ARCH, "mixed FP8/FP4 GEMM requires Blackwell");
    launch_sm90_fp8_gemm_nt(params, m, n, k, num_sms, groups);
    return;
  }
  if (device.major == 10) {
    launch_sm100_fp8_gemm_nt(params, m, n, k, num_sms, groups);
    return;
  }

  if (device.major == 12 && (device.minor == 0 || device.minor == 1)) {
    launch_sm120_fp8_fp4_gemm_nt(params, m, n, k, num_sms, workspace, workspace_elements, groups);
    return;
  }

  std::ostringstream message;
  message << "FP8 GEMM supports SM90, SM100 or SM12x, got compute capability "
          << device.major << "." << device.minor;
  throw_status(DEEPGEMM_STATUS_UNSUPPORTED_ARCH, message.str());
}

void bound_grouped_routing(const deepgemm_tensor_t& routing, const deepgemm_tensor_mut_t& scratch,
                          int m, GemmGroups& groups, CUstream stream) {
  require_tensor_rank(scratch, 1, "routing scratch");
  require_dtype(scratch.dtype, DEEPGEMM_DTYPE_I32, "routing scratch");
  if (scratch.shape[0] != routing.shape[0] || scratch.stride[0] != 1 ||
      reinterpret_cast<uintptr_t>(scratch.data) % alignof(int) != 0)
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "routing scratch must match the contiguous I32 routing tensor");
  static const std::string code = R"(
extern "C" __global__ void bound_grouped_routing(const int* src, int* dst, unsigned count,
                                                int limit, bool masked) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const int value = src[i];
    dst[i] = masked ? min(max(value, 0), limit) : (value >= 0 && value < limit ? value : -1);
  }
}
)";
  const auto runtime = build_kernel("bound_grouped_routing", code);
  const auto count = static_cast<unsigned>(routing.shape[0]);
  LaunchArgs args;
  args.num_threads = 256;
  args.grid_x = ceil_div_int(count, args.num_threads);
  launch_kernel(runtime, stream, args, routing.data, scratch.data, count,
                groups.masked() ? m : groups.count, groups.masked());
  groups.routing = static_cast<int*>(scratch.data);
}
}  // namespace

void launch_fp8_gemm_nt(const deepgemm_fp8_gemm_nt_params_t& params, float* workspace, uint64_t workspace_elements) {
  launch_gemm_nt(params, {}, workspace, workspace_elements);
}

void launch_m_grouped_fp8_fp4_gemm_nt(const deepgemm_fp8_gemm_nt_params_t& input, const deepgemm_tensor_t& routing,
                                      const deepgemm_tensor_mut_t* routing_scratch) {
  auto params = input;
  GemmGroups groups;
  require_dtype(routing.dtype, DEEPGEMM_DTYPE_I32, "routing");
  groups.count = as_i32(params.b.shape[0], "expert count");
  groups.type = params.a.rank == 3 ? deep_gemm::GemmType::MGroupedMasked : deep_gemm::GemmType::MGroupedContiguous;
  groups.routing = static_cast<int*>(const_cast<void*>(routing.data));
  if (groups.count == 0 || (params.a.rank != 2 && params.a.rank != 3))
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "grouped GEMM requires experts and rank-2 or rank-3 activations");
  const int m = as_i32(params.a.shape[groups.masked() ? 1 : 0], "m");
  const int k = as_i32(params.a.shape[params.a.rank - 1], "k");
  if (k == 0 || k % 16 != 0)
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "grouped GEMM requires positive K divisible by 16");
  require_tensor_rank(routing, 1, "routing", !groups.masked() && m == 0);
  if (routing.stride[0] != 1 || routing.shape[0] != (groups.masked() ? groups.count : m) ||
      reinterpret_cast<uintptr_t>(routing.data) % alignof(int) != 0)
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "routing must be contiguous I32 with one entry per row or masked expert");
  if (m % kGroupedMAlignment != 0)
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "grouped M must be padded to a multiple of 128 rows");
  params.b = expert_matrix(params.b, groups.count, false, "b");
  params.b_scale = expert_matrix(params.b_scale, groups.count,
      params.b_scale.dtype == DEEPGEMM_DTYPE_PACKED_UE8M0, "b_scale");
  // The scheduler uses 32-bit coordinates and block indices for the flattened expert grids.
  const int total_n = grouped_extent(params.b.shape[0], groups.count);
  const int total_m = grouped_extent(m, groups.a_groups());
  const int64_t max_tiles = ceil_div_i64(total_m, 64) * ceil_div_i64(params.b.shape[0], 16);
  if (max_tiles > INT32_MAX || total_n == 0)
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "grouped GEMM has an invalid scheduler grid");
  if (groups.masked()) {
    params.a = expert_matrix(params.a, groups.count, false, "a");
    params.a_scale = expert_matrix(params.a_scale, groups.count, true, "a_scale");
    params.d = expert_matrix(params.d, groups.count, false, "d");
  }
  if (m > 0 && routing_scratch) {
    bound_grouped_routing(routing, *routing_scratch, m, groups, reinterpret_cast<CUstream>(params.stream));
  }
  launch_gemm_nt(params, groups, nullptr, 0);
}

}  // namespace deepgemm_rs
