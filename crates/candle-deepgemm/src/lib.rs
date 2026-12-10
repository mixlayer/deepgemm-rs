#![deny(unsafe_op_in_unsafe_fn)]
//! Candle integration layer for DeepGEMM.

/// Candle integration error types.
pub mod error;
/// Candle dense GEMM integration.
pub mod gemm;
/// Candle M-grouped GEMM integration.
pub mod grouped_gemm;
/// Qwen4 gated residual mixing and combination.
pub mod hyperconnection;
/// Candle MQA logits integration.
pub mod mqa;
/// Qwen4 QSA scoring on packed or paged compressed keys.
pub mod qsa;
/// Candle tensor validation and CUDA pointer helpers.
pub mod tensor;

pub use deepgemm;

pub use error::{Error, Result};
pub use gemm::{
    bf16_gemm_nt, fp8_fp4_gemm_nt, fp8_fp4_gemm_nt_prepared_scales, fp8_gemm_nt,
    fp8_gemm_nt_prepared_scales, prepare_fp8_gemm_scale,
};
pub use grouped_gemm::{
    m_grouped_fp8_fp4_gemm_nt_contiguous, m_grouped_fp8_fp4_gemm_nt_contiguous_prepared_scales,
    m_grouped_fp8_fp4_gemm_nt_masked, m_grouped_fp8_fp4_gemm_nt_masked_prepared_scales,
};
pub use hyperconnection::{qwen4_hc_combine, qwen4_hc_mix, qwen4_hc_normalize};
pub use mqa::{
    MqaLogitsConfig, PagedMqaLogitsConfig, PagedMqaLogitsPlan, fp8_fp4_mqa_logits,
    fp8_fp4_paged_mqa_logits, paged_mqa_logits_plan,
};
pub use qsa::{qsa_mqa_decode, qsa_mqa_prefill};
