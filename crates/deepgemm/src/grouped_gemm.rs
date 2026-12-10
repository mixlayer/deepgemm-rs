//! Contiguous and masked M-grouped NT GEMM.

use crate::{Error, Result, TensorArg, TensorOut};

/// Alignment of expert boundaries in contiguous routing and of each masked expert's capacity.
pub const M_GROUPED_GEMM_ALIGNMENT: usize = 128;

/// M-grouped GEMM arguments with expert weights stacked along the first axis.
/// Rank 2 selects contiguous routed rows. Rank 3 selects per-expert masked rows.
#[derive(Debug, Copy, Clone)]
pub struct MGroupedGemmNtLaunch<const RANK: usize> {
    /// FP8 activations, row-major `[m, k]` or `[groups, m, k]`.
    pub a: TensorArg<RANK>,
    /// Architecture-native per-token scales, with the same leading axes as A.
    pub a_scale: TensorArg<RANK>,
    /// Row-major FP8 weights `[groups, n, k]` or packed MXFP4 `[groups, n, k/2]`.
    pub b: TensorArg<3>,
    /// One architecture-native weight scale matrix per expert.
    pub b_scale: TensorArg<3>,
    /// Contiguous I32 row expert IDs (rank-2 A) or live counts (rank-3 A).
    pub routing: TensorArg<1>,
    /// Optional contiguous I32 buffer the size of routing. When provided, the kernel
    /// bounds counts to the expert capacity and maps invalid expert IDs to padding.
    /// Without scratch the caller guarantees these bounds.
    pub routing_scratch: Option<TensorOut<1>>,
    /// Row-major BF16 output, with A's leading axes and N columns.
    pub d: TensorOut<RANK>,
    /// CUDA stream for all buffers in this launch.
    pub stream: deepgemm_sys::deepgemm_cuda_stream_t,
}

/// Runs one grouped GEMM with prepared scales. Only live output rows are defined.
///
/// # Safety
///
/// All pointers must address allocations matching their descriptions on the active
/// CUDA device until the stream completes. Output must be writable and disjoint
/// from inputs. Scratch must also be disjoint. Without scratch, row IDs must
/// be `-1` or in `0..groups`, and masked counts must be in `0..=m`.
/// For correct contiguous results each 128-row block holds a single expert's
/// live prefix followed by padding. Entire padding blocks are valid.
pub unsafe fn m_grouped_fp8_fp4_gemm_nt<const RANK: usize>(
    params: &MGroupedGemmNtLaunch<RANK>,
) -> Result<()> {
    if RANK != 2 && RANK != 3 {
        return Err(Error::InvalidArgument(
            "grouped GEMM requires rank-2 or rank-3 activations".into(),
        ));
    }
    let raw = deepgemm_sys::deepgemm_fp8_gemm_nt_params_t {
        a: params.a.to_raw()?,
        a_scale: params.a_scale.to_raw()?,
        b: params.b.to_raw()?,
        b_scale: params.b_scale.to_raw()?,
        d: params.d.to_raw()?,
        stream: params.stream,
    };
    let routing = params.routing.to_raw()?;
    let scratch = params.routing_scratch.map(|t| t.to_raw()).transpose()?;
    let status = unsafe {
        deepgemm_sys::deepgemm_m_grouped_fp8_fp4_gemm_nt(
            &raw,
            &routing,
            scratch.as_ref().map_or(core::ptr::null(), |s| s),
        )
    };
    Error::check_raw_status(status)
}
