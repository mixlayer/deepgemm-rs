#include "deepgemm_raw_mqa.h"
#include "deepgemm_raw_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>

namespace deepgemm_rs {
namespace {

constexpr char kQsaKernel[] = R"cuda(
#include <cute/arch/mma_sm80.hpp>
#include <cute/arch/mma_sm89.hpp>
#include <math_constants.h>
#include <type_traits>

using QsaMma = std::conditional_t<QSA_FP8, cute::SM89_16x8x32_F32E4M3E4M3F32_TN,
                                           cute::SM80_16x8x16_F32BF16BF16F32_TN>;
constexpr int words_per_head = QSA_HEAD_DIM / (QSA_FP8 ? 4 : 2);

// Return the physical key for an output column, or -1 for a masked logit.
__device__ long long qsa_key(long long column, int width, int start, int end,
                             const int* row_table, int table_cols, int pages, int page_size) {
    if (column >= width) return -1;
    if constexpr (QSA_PAGED) {
        if (column >= end || column / page_size >= table_cols) return -1;
        int page = row_table[column / page_size];
        if (page < 0 || page >= pages) return -1;
        return static_cast<long long>(page) * page_size + column % page_size;
    } else {
        long long key = QSA_RELATIVE ? column + start : column;
        return key >= 0 && key >= start && key < end && key < pages ? key : -1;
    }
}

extern "C" __global__ void qsa_logits(const uint32_t* q, const uint32_t* keys,
                                      const int* starts_or_table, const int* ends,
                                      float* out, int rows, int width, int pages,
                                      int page_size, int table_cols, float scale) {
    constexpr int keys_per_cta = 64;
    const long long tiles = (static_cast<long long>(width) + keys_per_cta - 1) / keys_per_cta;
    const int lane = threadIdx.x % 32;
    const int group = lane / 4;
    const int word = lane % 4;
    for (long long tile = blockIdx.x; tile < rows * tiles; tile += gridDim.x) {
        const int row = tile / tiles;
        const long long column = tile % tiles * keys_per_cta + threadIdx.x / 32 * 16 + group;
        const int start = QSA_PAGED ? 0 : starts_or_table[row];
        const int* table = QSA_PAGED && table_cols ? starts_or_table + static_cast<long long>(row) * table_cols : nullptr;
        const auto key0 = qsa_key(column, width, start, ends[row], table, table_cols, pages, page_size);
        const auto key1 = qsa_key(column + 8, width, start, ends[row], table, table_cols, pages, page_size);
        float sum0 = 0.f, sum1 = 0.f;
        if (__any_sync(0xffffffff, key0 >= 0 || key1 >= 0)) {
            // One warp computes 16 keys by 8 heads. Each four-lane group holds two
            // key rows eight positions apart. Missing heads contribute zero registers.
            #pragma unroll
            for (int head = 0; head < QSA_HEADS; head += 8) {
                float acc[4] = {};
                const auto q_offset = (static_cast<long long>(row) * QSA_HEADS + head + group) * words_per_head;
                #pragma unroll
                for (int k = 0; k < words_per_head; k += 8) {
                    const int w = k + word;
                    const uint32_t a0 = key0 < 0 ? 0 : keys[key0 * words_per_head + w];
                    const uint32_t a1 = key1 < 0 ? 0 : keys[key1 * words_per_head + w];
                    const uint32_t a2 = key0 < 0 ? 0 : keys[key0 * words_per_head + w + 4];
                    const uint32_t a3 = key1 < 0 ? 0 : keys[key1 * words_per_head + w + 4];
                    const uint32_t b0 = head + group < QSA_HEADS ? q[q_offset + w] : 0;
                    const uint32_t b1 = head + group < QSA_HEADS ? q[q_offset + w + 4] : 0;
                    QsaMma::fma(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1,
                                acc[0], acc[1], acc[2], acc[3]);
                }
                sum0 += fmaxf(acc[0], 0.f) + fmaxf(acc[1], 0.f);
                sum1 += fmaxf(acc[2], 0.f) + fmaxf(acc[3], 0.f);
            }
            #pragma unroll
            for (int offset = 2; offset > 0; offset /= 2) {
                sum0 += __shfl_down_sync(0xffffffff, sum0, offset);
                sum1 += __shfl_down_sync(0xffffffff, sum1, offset);
            }
        }
        if (word == 0) {
            float* row_out = out + static_cast<long long>(row) * width;
            if (column < width) row_out[column] = key0 < 0 ? -CUDART_INF_F : sum0 / scale;
            if (column + 8 < width) row_out[column + 8] = key1 < 0 ? -CUDART_INF_F : sum1 / scale;
        }
    }
}
)cuda";

}  // namespace

void launch_qsa_logits(const deepgemm_qsa_logits_params_t& p) {
  if ((p.dtype != DEEPGEMM_DTYPE_BF16 && p.dtype != DEEPGEMM_DTYPE_FP8_E4M3) ||
      p.mode < DEEPGEMM_QSA_ABSOLUTE || p.mode > DEEPGEMM_QSA_PAGED || p.rows < 0 || p.width < 0 || p.pages < 0 ||
      p.page_size <= 0 || p.table_cols < 0 || p.heads < 1 || p.heads > 64 ||
      (p.head_dim != 32 && p.head_dim != 64 && p.head_dim != 128 && p.head_dim != 256) ||
      !std::isfinite(p.score_scale) || p.score_scale <= 0) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "invalid QSA shape, dtype, layout, or score scale");
  }
  if (p.rows == 0 || p.width == 0) return;
  if (!p.q || !p.logits || !p.ends || (p.pages && !p.keys) ||
      ((p.mode != DEEPGEMM_QSA_PAGED || p.table_cols) && !p.starts_or_table) ||
      ((reinterpret_cast<uintptr_t>(p.q) | reinterpret_cast<uintptr_t>(p.keys)) % 4 != 0)) {
    throw_status(DEEPGEMM_STATUS_INVALID_ARGUMENT, "QSA needs valid buffers and 4-byte aligned Q and K");
  }
  const auto device = current_device_info();
  if (device.major != 9 && device.major != 10 &&
      !(device.major == 12 && (device.minor == 0 || device.minor == 1))) {
    throw_status(DEEPGEMM_STATUS_UNSUPPORTED_ARCH, "QSA requires SM90, SM100 or SM12x");
  }
  std::ostringstream code;
  code << "#define QSA_FP8 " << (p.dtype == DEEPGEMM_DTYPE_FP8_E4M3) << "\n"
       << "#define QSA_HEADS " << p.heads << "\n#define QSA_HEAD_DIM " << p.head_dim
       << "\n#define QSA_PAGED " << (p.mode == DEEPGEMM_QSA_PAGED)
       << "\n#define QSA_RELATIVE " << (p.mode == DEEPGEMM_QSA_RELATIVE) << "\n" << kQsaKernel;
  const auto runtime = build_kernel("qsa_logits", code.str());
  LaunchArgs launch;
  launch.num_threads = 128;
  launch.grid_x = static_cast<int>(std::min<int64_t>(INT32_MAX, (int64_t(p.width) + 63) / 64 * p.rows));
  launch_kernel(runtime, reinterpret_cast<CUstream>(p.stream), launch, p.q, p.keys,
                p.starts_or_table, p.ends, p.logits, p.rows, p.width, p.pages,
                p.page_size, p.table_cols, p.score_scale);
}

}  // namespace deepgemm_rs
