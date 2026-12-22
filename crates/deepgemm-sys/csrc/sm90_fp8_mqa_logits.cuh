// SM90 FP8 MQA prefill for deepgemm-rs. The TMA pipeline and head reduction
// are adapted from sgl-project/DeepGEMM v0.2.9, legacy/impls/sm90_fp8_mqa_logits.cuh.
/*
MIT License

Copyright (c) 2025 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/mma_sm90_desc.hpp>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>

namespace deepgemm_rs {

using namespace deep_gemm;

// The producer and consumers must agree on the KV tiles even when a split
// has no work. Each row's compact output starts at its own first visible key.
template <uint32_t BlockQ, uint32_t BlockKV, bool Compact>
struct Window {
    uint32_t lo[BlockQ], hi[BlockQ];
    uint32_t begin, end;
    uint32_t first_tile, tiles;

    __device__ Window(uint32_t row, uint32_t rows, uint32_t keys, uint32_t width,
                      const uint32_t* starts, const uint32_t* ends) {
        begin = keys;
        end = 0;
        #pragma unroll
        for (uint32_t i = 0; i < BlockQ; ++i) {
            const auto q = min(row + i, rows - 1);
            lo[i] = min(starts[q], keys);
            hi[i] = min(ends[q], keys);
            if constexpr (Compact) {
                hi[i] = max(lo[i], min(hi[i], lo[i] + width));
            }
            begin = min(begin, lo[i]);
            end = max(end, hi[i]);
        }

        // TMA loads KV scales at a multiple of four floats. Dense stores
        // cover entire 256-key tiles, including the last partial tile.
        begin = begin / 4 * 4;
        const auto count = math::ceil_div(max(begin, end) - begin, BlockKV);
        end = begin + count * BlockKV;
        const auto per_split = math::ceil_div(count, gridDim.y);
        const auto offset = min(blockIdx.y * per_split, count);
        first_tile = begin + offset * BlockKV;
        tiles = min(per_split, count - offset);
    }

    // All splits share the work of clearing gaps outside the scored tiles.
    // Also cover padded rows and columns in the backing allocation.
    template <typename T>
    __device__ void zero_padding(T* out, uint32_t stride) const {
        constexpr uint32_t threads = BlockKV * 2;
        const auto lane = blockIdx.y * threads + threadIdx.x;
        const auto step = gridDim.y * threads;
        #pragma unroll
        for (uint32_t i = 0; i < BlockQ; ++i) {
            auto* row = out + uint64_t(i) * stride;
            if constexpr (!Compact) {
                for (auto j = lane; j < begin; j += step)
                    row[j] = T(0);
            }
            const auto written = Compact ? hi[i] - lo[i] : end;
            for (auto j = written + lane; j < stride; j += step)
                row[j] = T(0);
        }
    }
};

// Q [rows, Heads, Dim] and KV [keys, Dim] are E4M3. Weights [rows, Heads]
// and KV scales [keys] are F32. Each CTA scores a disjoint span of keys for
// BlockQ queries, producing F32 or BF16 logits [rows, width or keys].
template <uint32_t Heads, uint32_t Dim, bool Compact, uint32_t BlockQ,
          uint32_t BlockKV, uint32_t QStages, uint32_t KVStages, typename T>
CUTLASS_GLOBAL __launch_bounds__(2 * BlockKV + 128, 1)
void sm90_fp8_mqa_logits(uint32_t rows, uint32_t keys, uint32_t width, uint32_t stride,
                         const uint32_t* starts, const uint32_t* ends, T* logits,
                         const __grid_constant__ cute::TmaDescriptor q_map,
                         const __grid_constant__ cute::TmaDescriptor kv_map,
                         const __grid_constant__ cute::TmaDescriptor scales_map,
                         const __grid_constant__ cute::TmaDescriptor weights_map) {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using FP8 = __nv_fp8_e4m3;
    using MMA = typename mma::sm90::FP8MMASelector<BlockQ * Heads>::type;
    using Tile = Window<BlockQ, BlockKV, Compact>;
    constexpr uint32_t math_threads = 2 * BlockKV;
    constexpr uint32_t q_heads = BlockQ * Heads;
    static_assert(q_heads == 128 && BlockKV == 256 && QStages >= 2);
    static_assert(Dim % MMA::K == 0 && MMA::kNumAccum == q_heads / 2);

    // Match the stage layout in launch_sm90_sm120_mqa_logits.
    extern __shared__ __align__(Dim * 8) uint8_t storage[];
    auto* q = reinterpret_cast<FP8 (*)[q_heads * Dim]>(storage);
    auto* kv = reinterpret_cast<FP8 (*)[BlockKV * Dim]>(q + QStages);
    auto* weights = reinterpret_cast<float (*)[q_heads]>(kv + KVStages);
    auto* scales = reinterpret_cast<float (*)[BlockKV]>(weights + QStages);
    auto* q_full = reinterpret_cast<Barrier*>(scales + KVStages);
    auto* q_empty = q_full + QStages;
    auto* kv_full = q_empty + QStages;
    auto* kv_empty = kv_full + KVStages;

    const bool producer = threadIdx.x / 32 == math_threads / 32 && cute::elect_one_sync();
    if (producer) {
        cute::prefetch_tma_descriptor(&q_map);
        cute::prefetch_tma_descriptor(&kv_map);
        cute::prefetch_tma_descriptor(&scales_map);
        cute::prefetch_tma_descriptor(&weights_map);
        #pragma unroll
        for (uint32_t i = 0; i < QStages; ++i) {
            q_full[i].init(1);
            q_empty[i].init(math_threads);
        }
        #pragma unroll
        for (uint32_t i = 0; i < KVStages; ++i) {
            kv_full[i].init(1);
            kv_empty[i].init(math_threads);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();
    cudaGridDependencySynchronize();

    const auto blocks = math::ceil_div(rows, BlockQ);
    uint32_t q_iter = 0, kv_iter = 0;
    if (threadIdx.x >= math_threads) {
        cutlass::arch::warpgroup_reg_dealloc<32>();
        if (!producer || blockIdx.x >= blocks)
            return;

        const auto load_q = [&](uint32_t block, uint32_t stage) {
            tma::copy<Dim, q_heads, Dim>(&q_map, q_full + stage, q[stage], 0, block * q_heads);
            tma::copy<Heads, BlockQ, 0>(&weights_map, q_full + stage, weights[stage], 0, block * BlockQ);
            q_full[stage].arrive_and_expect_tx(sizeof(q[stage]) + sizeof(weights[stage]));
        };
        load_q(blockIdx.x, 0);
        for (uint32_t b = blockIdx.x; b < blocks; b += gridDim.x) {
            const Tile tile(b * BlockQ, rows, keys, width, starts, ends);
            // Keep one Q tile in flight while the consumers process this one.
            if (b + gridDim.x < blocks) {
                ++q_iter;
                const auto stage = q_iter % QStages;
                q_empty[stage].wait((q_iter / QStages & 1) ^ 1);
                load_q(b + gridDim.x, stage);
            }
            for (uint32_t j = 0; j < tile.tiles; ++j, ++kv_iter) {
                const auto stage = kv_iter % KVStages;
                const auto key = tile.first_tile + j * BlockKV;
                kv_empty[stage].wait((kv_iter / KVStages & 1) ^ 1);
                tma::copy<Dim, BlockKV, Dim>(&kv_map, kv_full + stage, kv[stage], 0, key);
                tma::copy<BlockKV, 1, 0>(&scales_map, kv_full + stage, scales[stage], key, 0);
                kv_full[stage].arrive_and_expect_tx(sizeof(kv[stage]) + sizeof(scales[stage]));
            }
        }
        return;
    }

    cutlass::arch::warpgroup_reg_alloc<112>();
    const auto warp = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const auto lane = ptx::get_lane_idx();
    const auto key0 = warp * 16 + lane / 4;
    const auto key1 = key0 + 8;
    float accum[MMA::kNumAccum], w[BlockQ][Heads / 4];

    for (uint32_t b = blockIdx.x; b < blocks; b += gridDim.x, ++q_iter) {
        Tile tile(b * BlockQ, rows, keys, width, starts, ends);
        auto* out = logits + uint64_t(b) * BlockQ * stride;
        tile.zero_padding(out, stride);

        // The first two lanes of each group of four write one key each.
        // Give the other lanes an empty window before the inner loop.
        #pragma unroll
        for (uint32_t i = 0; i < BlockQ; ++i) {
            if constexpr (!Compact) {
                tile.lo[i] = tile.begin;
                tile.hi[i] = tile.end;
            }
            if ((lane & 2) != 0)
                tile.hi[i] = 0;
        }

        const auto qs = q_iter % QStages;
        q_full[qs].wait(q_iter / QStages & 1);
        #pragma unroll
        for (uint32_t i = 0; i < BlockQ; ++i) {
            #pragma unroll
            for (uint32_t j = 0; j < Heads / 4; ++j) {
                const auto h = (j / 2) * 8 + (lane % 4) * 2 + (j & 1);
                w[i][j] = ptx::ld_shared(weights[qs] + i * Heads + h);
            }
        }

        for (uint32_t j = 0; j < tile.tiles; ++j, ++kv_iter) {
            const auto ks = kv_iter % KVStages;
            kv_full[ks].wait(kv_iter / KVStages & 1);
            const float scale0 = ptx::ld_shared(scales[ks] + key0);
            const float scale1 = ptx::ld_shared(scales[ks] + key1);

            #pragma unroll
            for (auto& value : accum)
                ptx::warpgroup_fence_operand(value);
            ptx::warpgroup_arrive();
            #pragma unroll
            for (uint32_t k = 0; k < Dim / MMA::K; ++k) {
                const auto a = mma::sm90::make_smem_desc(
                    kv[ks] + (warp / 4) * MMA::M * Dim + k * MMA::K,
                    mma::sm90::to_swizzle_cute_type<Dim>(), 0, Dim * 8);
                const auto x = mma::sm90::make_smem_desc(
                    q[qs] + k * MMA::K, mma::sm90::to_swizzle_cute_type<Dim>(), 0, Dim * 8);
                MMA::wgmma(a, x, accum, k);
            }
            ptx::warpgroup_commit_batch();
            #pragma unroll
            for (auto& value : accum)
                ptx::warpgroup_fence_operand(value);
            ptx::warpgroup_wait<0>();

            // Order shared reads of scales and weights before TMA reuses each stage.
            cutlass::arch::fence_view_async_shared();
            kv_empty[ks].arrive();

            // Preserve the upstream FP32 reduction order. Each group of four
            // lanes produces two logits, with a single writer for each key.
            const auto key = tile.first_tile + j * BlockKV;
            #pragma unroll
            for (uint32_t i = 0; i < BlockQ; ++i) {
                const auto transform = [&](uint32_t h) {
                    return fmaxf(accum[i * (Heads / 2) + h], 0.0f) * w[i][(h / 4) * 2 + (h & 1)];
                };
                float sum[] = {transform(0), transform(1), transform(2), transform(3)};
                #pragma unroll
                for (uint32_t h = 1; h < Heads / 8; ++h) {
                    #pragma unroll
                    for (uint32_t t = 0; t < 4; ++t)
                        sum[t] += transform(h * 4 + t);
                }
                float v0 = (sum[0] + sum[1]) * scale0;
                float v1 = (sum[2] + sum[3]) * scale1;
                v0 += __shfl_xor_sync(0xffffffff, v0, 1);
                v1 += __shfl_xor_sync(0xffffffff, v1, 1);
                // Even lanes finish key0 and odd lanes finish key1. Only
                // one shuffle is needed for the second reduction step.
                float value = (lane & 1) ? v1 : v0;
                value += __shfl_xor_sync(0xffffffff, value, 2);
                const auto col = key + key0 + (lane & 1) * 8;
                if (col >= tile.lo[i] && col < tile.hi[i])
                    out[uint64_t(i) * stride + (Compact ? col - tile.lo[i] : col)] = T(value);
            }
        }
        cutlass::arch::fence_view_async_shared();
        q_empty[qs].arrive();
    }
}

} // namespace deepgemm_rs
