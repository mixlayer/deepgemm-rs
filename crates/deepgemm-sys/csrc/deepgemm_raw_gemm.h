#pragma once

#include "deepgemm_c_api.h"

namespace deepgemm_rs {

void launch_bf16_gemm_nt(const deepgemm_bf16_gemm_nt_params_t& params);

void launch_fp8_gemm_transform_scale(
    const deepgemm_fp8_gemm_scale_transform_params_t& params);

void launch_fp8_gemm_nt(
    const deepgemm_fp8_gemm_nt_params_t& params, float* workspace = nullptr, uint64_t workspace_elements = 0);

void launch_m_grouped_fp8_fp4_gemm_nt(
    const deepgemm_fp8_gemm_nt_params_t& params, const deepgemm_tensor_t& routing,
    const deepgemm_tensor_mut_t* routing_scratch);

uint64_t fp8_fp4_gemm_nt_workspace_elements(int64_t m, int64_t n, int64_t k, deepgemm_dtype_t b_dtype);

}  // namespace deepgemm_rs
