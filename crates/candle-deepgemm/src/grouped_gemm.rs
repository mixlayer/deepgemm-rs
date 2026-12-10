//! Routed expert GEMM with contiguous or masked activations.

use candle::{DType, Tensor};
use deepgemm::{Arch, DType as KernelDType, MGroupedGemmNtLaunch, TensorArg, TensorOut};

use crate::{
    Result,
    error::invalid_arg,
    gemm::{candle_dtype_for_deepgemm, prepare_fp8_gemm_scale, tensor_spec},
    tensor::cuda::{
        ensure_dtype, ensure_rank, ensure_same_device, stream_and_device_id, tensor_ptr_by_dtype,
    },
};

/// Computes BF16 `[m, n]` from routed FP8 activations `[m, k]` and expert
/// weights `[groups, n, k]` (FP8) or `[groups, n, k/2]` (packed MXFP4).
/// Each 128-row block has a single expert's live prefix followed by optional
/// padding. Give live rows that expert's I32 ID, and padding rows `-1`.
/// Expert order is arbitrary. Out-of-range expert IDs are treated as padding.
/// Only live output rows have defined values.
///
/// Raw F32 activation scales are per token per 128 K elements. FP8 weights
/// have one scale per 128×128 block (Blackwell also accepts per-row scales).
/// MXFP4 uses per-row scales per 32 K elements and requires Blackwell.
/// Blackwell scale values, including padding, must be positive powers of two.
pub fn m_grouped_fp8_fp4_gemm_nt_contiguous(
    a: &Tensor,
    a_scale: &Tensor,
    b: &Tensor,
    b_scale: &Tensor,
    row_expert_ids: &Tensor,
) -> Result<Tensor> {
    grouped_gemm::<2>(a, a_scale, b, b_scale, row_expert_ids, false)
}

/// Computes BF16 `[groups, capacity, n]` from FP8 `[groups, capacity, k]`.
/// The I32 `masked_m[expert]` gives the length of each expert's live prefix.
/// Capacity is a multiple of 128. Counts are bounded to `0..=capacity` on
/// device. Weight shapes and scale recipes match [`m_grouped_fp8_fp4_gemm_nt_contiguous`].
pub fn m_grouped_fp8_fp4_gemm_nt_masked(
    a: &Tensor,
    a_scale: &Tensor,
    b: &Tensor,
    b_scale: &Tensor,
    masked_m: &Tensor,
) -> Result<Tensor> {
    grouped_gemm::<3>(a, a_scale, b, b_scale, masked_m, false)
}

/// Contiguous grouped GEMM with architecture-native scales. Prepare token scales
/// with [`prepare_fp8_gemm_scale`]. Hopper uses the raw FP8 block weight scales.
/// On Blackwell, prepare the stack of weight scales once and retain it across launches.
pub fn m_grouped_fp8_fp4_gemm_nt_contiguous_prepared_scales(
    a: &Tensor,
    a_scale: &Tensor,
    b: &Tensor,
    b_scale: &Tensor,
    row_expert_ids: &Tensor,
) -> Result<Tensor> {
    grouped_gemm::<2>(a, a_scale, b, b_scale, row_expert_ids, true)
}

/// Masked grouped GEMM with architecture-native activation and expert scales.
/// Layouts match [`m_grouped_fp8_fp4_gemm_nt_contiguous_prepared_scales`] with a
/// leading expert axis on the activations and their scales.
pub fn m_grouped_fp8_fp4_gemm_nt_masked_prepared_scales(
    a: &Tensor,
    a_scale: &Tensor,
    b: &Tensor,
    b_scale: &Tensor,
    masked_m: &Tensor,
) -> Result<Tensor> {
    grouped_gemm::<3>(a, a_scale, b, b_scale, masked_m, true)
}

fn grouped_gemm<const RANK: usize>(
    a: &Tensor,
    a_scale: &Tensor,
    b: &Tensor,
    b_scale: &Tensor,
    routing: &Tensor,
    prepared: bool,
) -> Result<Tensor> {
    for (name, t) in [
        ("a_scale", a_scale),
        ("b", b),
        ("b_scale", b_scale),
        ("routing", routing),
    ] {
        ensure_same_device(a, t, name)?;
    }
    ensure_dtype(a, DType::F8E4M3, "a")?;
    ensure_dtype(routing, DType::I32, "routing")?;
    ensure_rank(a, RANK, "a")?;
    ensure_rank(a_scale, RANK, "a_scale")?;
    ensure_rank(b_scale, 3, "b_scale")?;
    let (groups, n, weight_k) = b.dims3()?;
    let m = a.dims()[RANK - 2];
    let k = a.dims()[RANK - 1];
    let masked = RANK == 3;
    if groups == 0
        || n == 0
        || k == 0
        || !n.is_multiple_of(8)
        || !k.is_multiple_of(16)
        || !m.is_multiple_of(deepgemm::M_GROUPED_GEMM_ALIGNMENT)
    {
        return invalid_arg(
            "grouped GEMM needs positive groups, N and K, N divisible by 8, K by 16 and padded M by 128",
        );
    }
    if (masked && (a.dims()[0] != groups || a_scale.dims()[0] != groups))
        || b_scale.dims()[0] != groups
    {
        return invalid_arg("grouped tensors must have the same expert count");
    }
    if routing.dims1()? != (if masked { groups } else { m }) || !routing.is_contiguous() {
        return invalid_arg("routing must be contiguous with one entry per row or masked expert");
    }
    if !a.is_contiguous() || !b.is_contiguous() {
        return invalid_arg("grouped activations and expert weights must be row-major contiguous");
    }
    let (stream, device_id) = stream_and_device_id(a)?;
    let device = deepgemm::device_info()?;
    if device.device != device_id {
        return invalid_arg("grouped GEMM tensors must be on the current CUDA device");
    }
    let arch = device.arch()?;
    let b_dtype = match b.dtype() {
        DType::F8E4M3 if weight_k == k => KernelDType::Fp8E4M3,
        DType::U8 if arch == Arch::Sm90 => {
            return invalid_arg("MXFP4 expert weights require Blackwell");
        }
        DType::U8 if k.is_multiple_of(128) && weight_k == k / 2 => KernelDType::PackedFp4E2M1,
        _ => {
            return invalid_arg(
                "expert weights must be FP8 [groups,n,k] or packed MXFP4 [groups,n,k/2] with K divisible by 128",
            );
        }
    };
    let scale_dtype = if arch == Arch::Sm90 {
        KernelDType::F32
    } else {
        KernelDType::PackedUe8M0
    };
    let mixed = b_dtype == KernelDType::PackedFp4E2M1;
    let b_gran_k = if mixed { 32 } else { 128 };
    let b_gran_n = if !mixed && (arch == Arch::Sm90 || b_scale.dims()[1] != n) {
        128
    } else {
        1
    };
    let scale_type = if prepared {
        candle_dtype_for_deepgemm(scale_dtype)
    } else {
        DType::F32
    };
    ensure_dtype(a_scale, scale_type, "a_scale")?;
    ensure_dtype(b_scale, scale_type, "b_scale")?;

    let packed = prepared && arch != Arch::Sm90;
    let k_factor = if packed { 4 } else { 1 };
    let b_rows = if packed { n } else { n.div_ceil(b_gran_n) };
    if a_scale.dims()[RANK - 2..] != [m, k.div_ceil(128 * k_factor)]
        || b_scale.dims() != [groups, b_rows, k.div_ceil(b_gran_k * k_factor)]
    {
        return invalid_arg(
            "grouped GEMM scale shape does not match the activation or weight recipe",
        );
    }
    let mut output_shape = a.dims().to_vec();
    output_shape[RANK - 1] = n;
    let d = Tensor::zeros(output_shape.as_slice(), DType::BF16, a.device())?;
    if m == 0 {
        return Ok(d);
    }
    let a_scale = if prepared {
        a_scale.clone()
    } else {
        prepare_fp8_gemm_scale(a_scale, m, k, 1, 128, scale_dtype)?
    };
    let b_scale = if prepared || arch == Arch::Sm90 {
        b_scale.clone()
    } else {
        prepare_fp8_gemm_scale(b_scale, n, k, b_gran_n, b_gran_k, scale_dtype)?
    };
    // Device producers can change routing between graph replays. Bound it on
    // the launch stream before the scheduler uses it for address arithmetic.
    // SAFETY: the routing kernel initializes every entry before GEMM reads it.
    let scratch = unsafe { Tensor::empty(routing.shape(), DType::I32, a.device())? };
    {
        let tensors = [a, &a_scale, b, &b_scale, routing, &d, &scratch];
        let storage = tensors.map(Tensor::storage_and_layout);
        let ptr = |index: usize, name| {
            let (storage, layout) = &storage[index];
            tensor_ptr_by_dtype(
                storage,
                tensors[index].dtype(),
                layout.start_offset(),
                &stream,
                name,
            )
        };
        let (a_ptr, a_scale_ptr, b_ptr, b_scale_ptr, routing_ptr, d_ptr) = (
            ptr(0, "a")?,
            ptr(1, "a_scale")?,
            ptr(2, "b")?,
            ptr(3, "b_scale")?,
            ptr(4, "routing")?,
            ptr(5, "d")?,
        );
        let scratch_ptr = ptr(6, "routing scratch")?;
        let launch = MGroupedGemmNtLaunch::<RANK> {
            a: TensorArg {
                data: a_ptr.as_const_void(),
                spec: tensor_spec(a, KernelDType::Fp8E4M3, "a")?,
            },
            a_scale: TensorArg {
                data: a_scale_ptr.as_const_void(),
                spec: tensor_spec(&a_scale, scale_dtype, "a_scale")?,
            },
            b: TensorArg {
                data: b_ptr.as_const_void(),
                spec: tensor_spec(b, b_dtype, "b")?,
            },
            b_scale: TensorArg {
                data: b_scale_ptr.as_const_void(),
                spec: tensor_spec(&b_scale, scale_dtype, "b_scale")?,
            },
            routing: TensorArg {
                data: routing_ptr.as_const_void(),
                spec: tensor_spec(routing, KernelDType::I32, "routing")?,
            },
            routing_scratch: Some(TensorOut {
                data: scratch_ptr.as_mut_void(),
                spec: tensor_spec(&scratch, KernelDType::I32, "routing scratch")?,
            }),
            d: TensorOut {
                data: d_ptr.as_mut_void(),
                spec: tensor_spec(&d, KernelDType::BF16, "d")?,
            },
            stream: stream.cu_stream().cast(),
        };
        // SAFETY: device values used for addressing are bounded; native validation
        // checks the layouts. Candle owns the buffers and tracks the launch stream.
        unsafe { deepgemm::m_grouped_fp8_fp4_gemm_nt(&launch)? };
    }
    Ok(d)
}
