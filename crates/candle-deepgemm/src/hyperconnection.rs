//! Qwen4 GatedResidual operations on flattened BF16 branch tensors.

use candle::{DType, Tensor};

use crate::{
    Result, bf16_gemm_nt,
    error::invalid_arg,
    tensor::cuda::{ensure_dtype, ensure_same_device},
};

fn branch_shape(residual: &Tensor, branches: usize) -> Result<(usize, usize, usize)> {
    residual.device().as_cuda_device()?;
    ensure_dtype(residual, DType::BF16, "residual")?;
    let (rows, width) = residual.dims2()?;
    if branches == 0 || width == 0 || !width.is_multiple_of(branches) {
        return invalid_arg("residual width must be a positive multiple of the branch count");
    }
    Ok((rows, branches, width / branches))
}

/// Applies learned Gemma RMS normalization independently to each branch, in FP32.
/// Inputs are BF16 [rows, branches * hidden] and a BF16 or FP32 checkpoint weight
/// [branches * hidden]. The weight is an offset from one. Returns flattened BF16.
pub fn qwen4_hc_normalize(
    residual: &Tensor,
    weight: &Tensor,
    branches: usize,
    eps: f32,
) -> Result<Tensor> {
    let shape = branch_shape(residual, branches)?;
    ensure_same_device(residual, weight, "norm weight")?;
    if weight.dims() != [residual.dim(1)?] || !matches!(weight.dtype(), DType::BF16 | DType::F32) {
        return invalid_arg("norm weight must be a flattened BF16 or FP32 branch weight");
    }
    if !eps.is_finite() || eps <= 0.0 {
        return invalid_arg("RMS epsilon must be finite and positive");
    }
    if shape.0 == 0 {
        return Ok(residual.clone());
    }
    let x = residual.reshape(shape)?.to_dtype(DType::F32)?;
    let rms = (x.sqr()?.mean_keepdim(2)? + f64::from(eps))?.sqrt()?;
    let gain = (weight.to_dtype(DType::F32)? + 1.0)?;
    Ok(x.broadcast_div(&rms)?
        .flatten_from(1)?
        .broadcast_mul(&gain)?
        .to_dtype(DType::BF16)?)
}

fn sigmoid_bf16(x: &Tensor) -> candle::Result<Tensor> {
    (x.to_dtype(DType::F32)?.neg()?.exp()? + 1.0)?
        .recip()?
        .to_dtype(DType::BF16)
}

fn scale_branch_scores(scores: &Tensor, branches: usize) -> candle::Result<Tensor> {
    // An empty BF16 projection already has the output dtype. CUDA casts require work to launch.
    if scores.elem_count() == 0 {
        return Ok(scores.clone());
    }
    (scores.to_dtype(DType::F32)? / branches as f64)?.to_dtype(DType::BF16)
}

/// Mixes normalized branches into one BF16 [rows, hidden] block input.
/// Checkpoint weights are [rank, branches * hidden] and [branches * hidden, rank].
/// Both BF16 projections use DeepGEMM and require rank and flattened width divisible by eight.
pub fn qwen4_hc_mix(
    normalized: &Tensor,
    down: &Tensor,
    up: &Tensor,
    branches: usize,
) -> Result<Tensor> {
    let shape = branch_shape(normalized, branches)?;
    let (rank, width) = down.dims2()?;
    if width != normalized.dim(1)? || up.dims() != [width, rank] {
        return invalid_arg("HC down/up weights must have shapes [rank, width] and [width, rank]");
    }
    let down_scores = bf16_gemm_nt(normalized, down)?;
    let low = scale_branch_scores(&down_scores, branches)?.silu()?;
    let scores = bf16_gemm_nt(&low, up)?;
    if shape.0 == 0 {
        return Ok(scores.narrow(1, 0, shape.2)?);
    }
    let weighted = sigmoid_bf16(&scores)?.mul(normalized)?;
    Ok(weighted
        .reshape(shape)?
        .to_dtype(DType::F32)?
        .mean(1)?
        .to_dtype(DType::BF16)?)
}

/// Adds each gated BF16 block output to the original (unnormalized) residual.
/// The injection weight is [branches, branches * hidden]. Reuse the normalized
/// tensor from mix. Returns [rows, branches * hidden] for the next residual step.
pub fn qwen4_hc_combine(
    block: &Tensor,
    residual: &Tensor,
    normalized: &Tensor,
    inject: &Tensor,
) -> Result<Tensor> {
    let (branches, width) = inject.dims2()?;
    let shape = branch_shape(residual, branches)?;
    for (t, name) in [
        (block, "block"),
        (normalized, "normalized"),
        (inject, "inject"),
    ] {
        ensure_same_device(residual, t, name)?;
        ensure_dtype(t, DType::BF16, name)?;
    }
    if normalized.dims() != residual.dims()
        || block.dims() != [shape.0, shape.2]
        || width != residual.dim(1)?
    {
        return invalid_arg(
            "HC combine inputs must match the residual rows, hidden size, and inject width",
        );
    }
    if shape.0 == 0 {
        return Ok(residual.clone());
    }
    // Four gates are below DeepGEMM's N alignment. Accumulate the long, narrow
    // projection in FP32 and round once at the BF16 linear-layer boundary.
    let inject_scores = normalized
        .to_dtype(DType::F32)?
        .matmul(&inject.to_dtype(DType::F32)?.t()?)?
        .to_dtype(DType::BF16)?;
    let scores = scale_branch_scores(&inject_scores, branches)?;
    let gates = sigmoid_bf16(&scores)?.affine(2.0, 0.0)?.unsqueeze(2)?;
    let update = block.unsqueeze(1)?.broadcast_mul(&gates)?;
    Ok(residual.add(&update.flatten_from(1)?)?)
}
