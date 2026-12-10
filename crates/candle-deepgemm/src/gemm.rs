//! Candle CUDA bindings for dense GEMM.

use std::sync::Arc;

use candle::{
    CudaStorage, DType as CandleDType, Storage, Tensor,
    cuda::cudarc::driver::{CudaStream, DevicePtrMut},
};
use deepgemm::{
    Arch, Bf16GemmNtLaunch, DType as DeepGemmDType, Fp8GemmNtLaunch, Fp8GemmNtSpec,
    Fp8GemmScaleTransformLaunch, TensorArg, TensorOut, TensorSpec,
};

use crate::{
    Result,
    error::invalid_arg,
    tensor::cuda::{
        ensure_dtype, ensure_rank, ensure_same_device, stream_and_device_id, tensor_ptr_by_dtype,
    },
};

/// Computes `a[m,k] @ b[n,k].T` with the SM90, SM100, or SM120/SM121 DeepGEMM kernel.
/// Inputs and output are contiguous BF16. Accumulation uses FP32.
/// Both inputs must be on the current CUDA device.
/// N and K must be positive multiples of eight and input addresses 16-byte aligned.
pub fn bf16_gemm_nt(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    ensure_same_device(a, b, "b")?;
    ensure_dtype(a, CandleDType::BF16, "a")?;
    ensure_dtype(b, CandleDType::BF16, "b")?;
    let a_spec = tensor_spec(a, DeepGemmDType::BF16, "a")?;
    let b_spec = tensor_spec(b, DeepGemmDType::BF16, "b")?;
    let [m, n] = deepgemm::bf16_gemm_nt_output_shape(&a_spec, &b_spec)?;
    let (stream, device_id) = stream_and_device_id(a)?;
    let info = deepgemm::device_info()?;
    if info.device != device_id {
        return invalid_arg("BF16 GEMM tensors must be on the current CUDA device");
    }
    info.arch()?;
    if m == 0 {
        return Ok(Tensor::zeros((0, n), CandleDType::BF16, a.device())?);
    }

    let device = a.device().as_cuda_device()?;
    // SAFETY: M and N fit in i32, and the kernel writes all M*N BF16 values.
    let mut output = unsafe { device.alloc::<half::bf16>(m * n)? };
    {
        let (a_storage, a_layout) = a.storage_and_layout();
        let (b_storage, b_layout) = b.storage_and_layout();
        let a_ptr = tensor_ptr_by_dtype(
            &a_storage,
            CandleDType::BF16,
            a_layout.start_offset(),
            &stream,
            "a",
        )?;
        let b_ptr = tensor_ptr_by_dtype(
            &b_storage,
            CandleDType::BF16,
            b_layout.start_offset(),
            &stream,
            "b",
        )?;
        let (d_ptr, _write) = output.device_ptr_mut(&stream);
        let launch = Bf16GemmNtLaunch {
            a: tensor_arg(a_ptr.as_const_void(), a_spec),
            b: tensor_arg(b_ptr.as_const_void(), b_spec),
            d: TensorOut {
                data: d_ptr as *mut _,
                spec: TensorSpec::contiguous(DeepGemmDType::BF16, [m, n]),
            },
            stream: stream.cu_stream().cast(),
        };
        // SAFETY: the pointer guards order the input reads and the fresh output write on this stream.
        unsafe { deepgemm::bf16_gemm_nt(&launch)? };
    }
    Ok((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(output, device.clone())),
        (m, n),
    )
        .into())
}

/// Launches dense DeepGEMM FP8 `nt` GEMM on Candle CUDA tensors.
///
/// Computes `d = a @ b.T`.
///
/// Tensor contract:
/// - `a`: `F8E4M3 [m, k]`, row-major contiguous.
/// - `a_scale`: `F32 [m, ceil(k / 128)]`, row-major contiguous raw scales.
/// - `b`: `F8E4M3 [n, k]`, row-major contiguous. This is the logical
///   transposed RHS.
/// - `b_scale`:
///   - SM90: `F32 [ceil(n / 128), ceil(k / 128)]`, row-major contiguous
///     raw block scales.
///   - SM100/SM12x: UE8M0-compatible row-major F32 scales shaped either
///     `[n, ceil(k / 128)]` (per row) or
///     `[ceil(n / 128), ceil(k / 128)]` (128-row blocks). This function
///     prepares both operands on every call; retain prepared weight scales and
///     use [`fp8_gemm_nt_prepared_scales`] when weights are reused.
///
/// Returns `BF16 [m, n]`, row-major contiguous.
pub fn fp8_gemm_nt(a: &Tensor, a_scale: &Tensor, b: &Tensor, b_scale: &Tensor) -> Result<Tensor> {
    validate_devices(a, a_scale, b, b_scale)?;
    ensure_rank(a, 2, "a")?;
    ensure_rank(a_scale, 2, "a_scale")?;
    ensure_rank(b, 2, "b")?;
    ensure_rank(b_scale, 2, "b_scale")?;
    ensure_dtype(a, CandleDType::F8E4M3, "a")?;
    ensure_dtype(a_scale, CandleDType::F32, "a_scale")?;
    ensure_dtype(b, CandleDType::F8E4M3, "b")?;
    ensure_dtype(b_scale, CandleDType::F32, "b_scale")?;

    let m = a.dims()[0];
    let k = a.dims()[1];
    let n = b.dims()[0];
    if b.dims()[1] != k {
        return invalid_arg("b shape must be [n, k] with the same k as a");
    }

    let (_, device_id) = stream_and_device_id(a)?;
    let device_info = deepgemm::device_info()?;
    if device_info.device != device_id {
        return invalid_arg(format!(
            "a is on CUDA device {device_id}, but DeepGEMM current device is {}",
            device_info.device
        ));
    }
    let arch = device_info.arch()?;

    let a_scale_raw_spec = tensor_spec(a_scale, DeepGemmDType::F32, "a_scale")?;
    require_raw_scale(a_scale_raw_spec, [m, ceil_div(k, 128)?], "a_scale")?;

    let scale_dtype = match arch {
        Arch::Sm90 => DeepGemmDType::F32,
        Arch::Sm100 | Arch::Sm120 => DeepGemmDType::PackedUe8M0,
    };
    let a_scale_transformed = prepare_fp8_gemm_scale(a_scale, m, k, 1, 128, scale_dtype)?;

    let b_scale_tensor;
    match arch {
        Arch::Sm90 => {
            let expected = [ceil_div(n, 128)?, ceil_div(k, 128)?];
            let b_scale_spec = tensor_spec(b_scale, DeepGemmDType::F32, "b_scale")?;
            require_raw_scale(b_scale_spec, expected, "b_scale")?;
            b_scale_tensor = b_scale.clone();
        }
        Arch::Sm100 | Arch::Sm120 => {
            let b_scale_raw_spec = tensor_spec(b_scale, DeepGemmDType::F32, "b_scale")?;
            let scale_cols = ceil_div(k, 128)?;
            let gran_mn = if b_scale_raw_spec.shape == [n, scale_cols] {
                1
            } else if b_scale_raw_spec.shape == [ceil_div(n, 128)?, scale_cols] {
                128
            } else {
                return invalid_arg(format!(
                    "SM100/SM12x b_scale shape must be [{n}, {scale_cols}] or [{}, {scale_cols}], got {:?}",
                    ceil_div(n, 128)?,
                    b_scale_raw_spec.shape
                ));
            };
            b_scale_tensor =
                prepare_fp8_gemm_scale(b_scale, n, k, gran_mn, 128, DeepGemmDType::PackedUe8M0)?;
        }
    }

    fp8_gemm_nt_prepared_scales(a, &a_scale_transformed, b, &b_scale_tensor)
}

/// Computes FP8 activations × packed MXFP4 weights with raw FP32 scales.
/// A: FP8 [m,k], scales [m,k/128]; B: packed E2M1 U8 [n,k/2],
/// scales [n,k/32]. Scales must be positive UE8M0-compatible powers of two.
pub fn fp8_fp4_gemm_nt(
    a: &Tensor,
    a_scale: &Tensor,
    b: &Tensor,
    b_scale: &Tensor,
) -> Result<Tensor> {
    validate_devices(a, a_scale, b, b_scale)?;
    ensure_dtype(a, CandleDType::F8E4M3, "a")?;
    ensure_dtype(b, CandleDType::U8, "b")?;
    let (m, k) = a.dims2()?;
    let (n, packed_k) = b.dims2()?;
    if k % 128 != 0 || packed_k != k / 2 {
        return invalid_arg("packed FP4 b must be [n, k/2] with k divisible by 128");
    }
    let (_, device_id) = stream_and_device_id(a)?;
    let info = deepgemm::device_info()?;
    if info.device != device_id {
        return invalid_arg(format!(
            "a is on CUDA device {device_id}, but DeepGEMM current device is {}",
            info.device
        ));
    }
    if info.arch()? == Arch::Sm90 {
        return invalid_arg("mixed FP8/FP4 GEMM requires Blackwell");
    }
    let a_scale = prepare_fp8_gemm_scale(a_scale, m, k, 1, 128, DeepGemmDType::PackedUe8M0)?;
    let b_scale = prepare_fp8_gemm_scale(b_scale, n, k, 1, 32, DeepGemmDType::PackedUe8M0)?;
    fp8_fp4_gemm_nt_prepared_scales(a, &a_scale, b, &b_scale)
}

/// Transforms raw F32 FP8 scales into a DeepGEMM architecture-native layout.
///
/// Tensor contract:
/// - `scale`: contiguous CUDA
///   `F32 [ceil(mn / gran_mn), ceil(k / gran_k)]`.
/// - returns an F32 or packed-UE8M0 (`I32` in Candle) logical tensor with
///   shape and strides from `deepgemm::fp8_gemm_scale_layout`.
///
/// A leading expert dimension is also supported. All expert scales are transformed
/// in a single GPU launch, and each output matrix has its own aligned storage.
///
/// For packed UE8M0 output every input F32 value must already be a finite,
/// positive, exponent-only power of two. This operation changes layout and
/// broadcasts MN blocks; it does not numerically requantize weights.
pub fn prepare_fp8_gemm_scale(
    scale: &Tensor,
    mn: usize,
    k: usize,
    gran_mn: usize,
    gran_k: usize,
    transformed_dtype: DeepGemmDType,
) -> Result<Tensor> {
    ensure_dtype(scale, CandleDType::F32, "scale")?;
    let (rows, cols) = (ceil_div(mn, gran_mn)?, ceil_div(k, gran_k)?);
    let groups = match scale.dims() {
        [r, c] if (*r, *c) == (rows, cols) => None,
        [g, r, c] if *g > 0 && (*r, *c) == (rows, cols) => Some(*g),
        _ => {
            return invalid_arg(format!(
                "scale must have shape [{rows}, {cols}] or [groups, {rows}, {cols}]"
            ));
        }
    };
    if !scale.is_contiguous() {
        return invalid_arg("scale must be row-major contiguous");
    }

    let (stream, device_id) = stream_and_device_id(scale)?;
    let device_info = deepgemm::device_info()?;
    if device_info.device != device_id {
        return invalid_arg(format!(
            "scale is on CUDA device {device_id}, but DeepGEMM current device is {}",
            device_info.device
        ));
    }
    let transformed_layout = deepgemm::fp8_gemm_scale_layout(mn, k, gran_k, transformed_dtype)?;
    let (cols, aligned_mn) = (
        transformed_layout.allocation_shape[0],
        transformed_layout.allocation_shape[1],
    );
    let dtype = candle_dtype_for_deepgemm(transformed_dtype);
    match groups {
        Some(g) => {
            let out = Tensor::zeros((g, cols, aligned_mn), dtype, scale.device())?
                .transpose(1, 2)?
                .narrow(1, 0, mn)?;
            transform_scale(
                scale,
                out,
                transformed_dtype,
                [mn, k],
                [gran_mn, gran_k],
                &stream,
                deepgemm::fp8_gemm_transform_grouped_scale,
            )
        }
        None => {
            let out = Tensor::zeros((cols, aligned_mn), dtype, scale.device())?
                .transpose(0, 1)?
                .narrow(0, 0, mn)?;
            transform_scale(
                scale,
                out,
                transformed_dtype,
                [mn, k],
                [gran_mn, gran_k],
                &stream,
                deepgemm::fp8_gemm_transform_scale,
            )
        }
    }
}

/// Launches dense FP8 `nt` GEMM with architecture-native scale tensors.
///
/// Tensor contract:
/// - `a`: contiguous CUDA `F8E4M3 [m, k]`.
/// - `b`: contiguous CUDA `F8E4M3 [n, k]`.
/// - SM90 `a_scale`: transformed F32 `[m, ceil(k / 128)]`; `b_scale`:
///   contiguous checkpoint F32 `[ceil(n / 128), ceil(k / 128)]`.
/// - SM100/SM12x `a_scale` and `b_scale`: packed UE8M0 I32 tensors returned by
///   [`prepare_fp8_gemm_scale`] for logical MN sizes `m` and `n`.
/// - returns contiguous CUDA `BF16 [m, n]`.
pub fn fp8_gemm_nt_prepared_scales(
    a: &Tensor,
    a_scale: &Tensor,
    b: &Tensor,
    b_scale: &Tensor,
) -> Result<Tensor> {
    ensure_dtype(b, CandleDType::F8E4M3, "b")?;
    dense_gemm_nt_prepared_scales(a, a_scale, b, b_scale, DeepGemmDType::Fp8E4M3)
}

/// Computes FP8 × packed MXFP4 GEMM with already prepared UE8M0 scales.
/// Prepare A scales with K granularity 128 and B scales with granularity 32.
pub fn fp8_fp4_gemm_nt_prepared_scales(
    a: &Tensor,
    a_scale: &Tensor,
    b: &Tensor,
    b_scale: &Tensor,
) -> Result<Tensor> {
    ensure_dtype(b, CandleDType::U8, "b")?;
    dense_gemm_nt_prepared_scales(a, a_scale, b, b_scale, DeepGemmDType::PackedFp4E2M1)
}

fn dense_gemm_nt_prepared_scales(
    a: &Tensor,
    a_scale: &Tensor,
    b: &Tensor,
    b_scale: &Tensor,
    b_dtype: DeepGemmDType,
) -> Result<Tensor> {
    validate_devices(a, a_scale, b, b_scale)?;
    ensure_rank(a, 2, "a")?;
    ensure_rank(a_scale, 2, "a_scale")?;
    ensure_rank(b, 2, "b")?;
    ensure_rank(b_scale, 2, "b_scale")?;
    ensure_dtype(a, CandleDType::F8E4M3, "a")?;
    ensure_dtype(b, candle_dtype_for_deepgemm(b_dtype), "b")?;

    let (stream, device_id) = stream_and_device_id(a)?;
    let device_info = deepgemm::device_info()?;
    if device_info.device != device_id {
        return invalid_arg(format!(
            "a is on CUDA device {device_id}, but DeepGEMM current device is {}",
            device_info.device
        ));
    }
    let arch = device_info.arch()?;
    let scale_dtype = match arch {
        Arch::Sm90 => {
            ensure_dtype(a_scale, CandleDType::F32, "a_scale")?;
            ensure_dtype(b_scale, CandleDType::F32, "b_scale")?;
            DeepGemmDType::F32
        }
        Arch::Sm100 | Arch::Sm120 => {
            ensure_dtype(a_scale, CandleDType::I32, "a_scale")?;
            ensure_dtype(b_scale, CandleDType::I32, "b_scale")?;
            DeepGemmDType::PackedUe8M0
        }
    };

    let a_spec = tensor_spec(a, DeepGemmDType::Fp8E4M3, "a")?;
    let a_scale_spec = tensor_spec(a_scale, scale_dtype, "a_scale")?;
    let b_spec = tensor_spec(b, b_dtype, "b")?;
    let b_scale_spec = tensor_spec(b_scale, scale_dtype, "b_scale")?;
    let m = a_spec.shape[0];
    let n = b_spec.shape[0];

    let d_spec = TensorSpec {
        dtype: DeepGemmDType::BF16,
        shape: [m, n],
        strides: [
            isize::try_from(n).map_err(|_| crate::Error::Tensor("d stride overflow".into()))?,
            1,
        ],
    };
    let launch_spec = Fp8GemmNtSpec {
        a: a_spec,
        a_scale: a_scale_spec,
        b: b_spec,
        b_scale: b_scale_spec,
        d: d_spec,
    };
    let d_layout = deepgemm::fp8_gemm_nt_output_layout(&launch_spec, arch)?;
    let workspace_elements = deepgemm::fp8_fp4_gemm_nt_workspace_elements(&launch_spec)?;
    let workspace = if workspace_elements > 0 {
        // SAFETY: the split-K kernel writes all used scratch elements on the
        // launch stream before reduction. Scratch is never returned to the caller.
        Some(unsafe { Tensor::empty(workspace_elements, CandleDType::F32, a.device())? })
    } else {
        None
    };
    let d = Tensor::zeros(
        (d_layout.allocation_shape[0], d_layout.allocation_shape[1]),
        CandleDType::BF16,
        a.device(),
    )?;

    {
        let (a_storage, a_layout) = a.storage_and_layout();
        let a_ptr = tensor_ptr_by_dtype(
            &a_storage,
            CandleDType::F8E4M3,
            a_layout.start_offset(),
            &stream,
            "a",
        )?;
        let (a_scale_storage, a_scale_layout_storage) = a_scale.storage_and_layout();
        let a_scale_dtype = candle_dtype_for_deepgemm(scale_dtype);
        let a_scale_ptr = tensor_ptr_by_dtype(
            &a_scale_storage,
            a_scale_dtype,
            a_scale_layout_storage.start_offset(),
            &stream,
            "a_scale",
        )?;
        let (b_storage, b_layout) = b.storage_and_layout();
        let b_ptr = tensor_ptr_by_dtype(
            &b_storage,
            candle_dtype_for_deepgemm(b_dtype),
            b_layout.start_offset(),
            &stream,
            "b",
        )?;
        let (b_scale_storage, b_scale_layout_storage) = b_scale.storage_and_layout();
        let b_scale_dtype = candle_dtype_for_deepgemm(scale_dtype);
        let b_scale_ptr = tensor_ptr_by_dtype(
            &b_scale_storage,
            b_scale_dtype,
            b_scale_layout_storage.start_offset(),
            &stream,
            "b_scale",
        )?;
        let (d_storage, d_storage_layout) = d.storage_and_layout();
        let d_ptr = tensor_ptr_by_dtype(
            &d_storage,
            CandleDType::BF16,
            d_storage_layout.start_offset(),
            &stream,
            "d",
        )?;

        let launch = Fp8GemmNtLaunch {
            a: tensor_arg(a_ptr.as_const_void(), a_spec),
            a_scale: tensor_arg(a_scale_ptr.as_const_void(), a_scale_spec),
            b: tensor_arg(b_ptr.as_const_void(), b_spec),
            b_scale: tensor_arg(b_scale_ptr.as_const_void(), b_scale_spec),
            d: TensorOut {
                data: d_ptr.as_mut_void(),
                spec: d_layout.logical_spec(),
            },
            stream: stream.cu_stream() as *mut std::ffi::c_void,
        };

        // SAFETY: all pointers come from live Candle CUDA tensors on the launch stream,
        // and specs were validated by the DeepGEMM layout path before launch.
        let workspace_storage = workspace.as_ref().map(Tensor::storage_and_layout);
        let workspace_ptr = match &workspace_storage {
            Some((storage, layout)) => Some(tensor_ptr_by_dtype(
                storage,
                CandleDType::F32,
                layout.start_offset(),
                &stream,
                "workspace",
            )?),
            None => None,
        };
        let workspace_arg = workspace_ptr.as_ref().map(|ptr| TensorOut {
            data: ptr.as_mut_void(),
            spec: TensorSpec::contiguous(DeepGemmDType::F32, [workspace_elements]),
        });
        unsafe { deepgemm::fp8_fp4_gemm_nt(&launch, workspace_arg)? };
    }

    Ok(d)
}

fn transform_scale<const RANK: usize>(
    scale: &Tensor,
    transformed: Tensor,
    transformed_dtype: DeepGemmDType,
    [mn, k]: [usize; 2],
    [gran_mn, gran_k]: [usize; 2],
    stream: &Arc<CudaStream>,
    launch_transform: unsafe fn(&Fp8GemmScaleTransformLaunch<RANK>) -> deepgemm::Result<()>,
) -> Result<Tensor> {
    let scale_spec = tensor_spec(scale, DeepGemmDType::F32, "scale")?;
    {
        let (scale_storage, scale_layout) = scale.storage_and_layout();
        let scale_ptr = tensor_ptr_by_dtype(
            &scale_storage,
            CandleDType::F32,
            scale_layout.start_offset(),
            stream,
            "scale",
        )?;
        let (transformed_storage, transformed_storage_layout) = transformed.storage_and_layout();
        let transformed_ptr = tensor_ptr_by_dtype(
            &transformed_storage,
            candle_dtype_for_deepgemm(transformed_dtype),
            transformed_storage_layout.start_offset(),
            stream,
            "transformed",
        )?;

        let launch = Fp8GemmScaleTransformLaunch {
            scale: tensor_arg(scale_ptr.as_const_void(), scale_spec),
            transformed: TensorOut {
                data: transformed_ptr.as_mut_void(),
                spec: tensor_spec(&transformed, transformed_dtype, "transformed")?,
            },
            mn,
            k,
            gran_mn,
            gran_k,
            stream: stream.cu_stream() as *mut std::ffi::c_void,
        };

        // SAFETY: pointers come from live Candle CUDA tensors on the launch stream,
        // and specs were checked by the safe DeepGEMM wrapper.
        unsafe { launch_transform(&launch)? };
    }
    Ok(transformed)
}

fn validate_devices(a: &Tensor, a_scale: &Tensor, b: &Tensor, b_scale: &Tensor) -> Result<()> {
    for (name, tensor) in [("a_scale", a_scale), ("b", b), ("b_scale", b_scale)] {
        ensure_same_device(a, tensor, name)?;
    }
    Ok(())
}

fn require_raw_scale(spec: TensorSpec<2>, expected_shape: [usize; 2], name: &str) -> Result<()> {
    if !spec.is_contiguous() {
        return invalid_arg(format!("{name} must be row-major contiguous"));
    }
    if spec.dtype != DeepGemmDType::F32 {
        return invalid_arg(format!("{name} must have dtype F32"));
    }
    if spec.shape != expected_shape {
        return invalid_arg(format!(
            "{name} shape must be {expected_shape:?}, got {:?}",
            spec.shape
        ));
    }
    Ok(())
}

pub(crate) fn tensor_spec<const RANK: usize>(
    tensor: &Tensor,
    dtype: DeepGemmDType,
    name: &str,
) -> Result<TensorSpec<RANK>> {
    ensure_rank(tensor, RANK, name)?;
    let mut shape = [0usize; RANK];
    let mut strides = [0isize; RANK];
    for (index, dim) in tensor.dims().iter().copied().enumerate() {
        shape[index] = dim;
    }
    for (index, stride) in tensor.stride().iter().copied().enumerate() {
        strides[index] = isize::try_from(stride)
            .map_err(|_| crate::Error::Tensor(format!("{name} stride overflow")))?;
    }
    Ok(TensorSpec {
        dtype,
        shape,
        strides,
    })
}

fn tensor_arg<const RANK: usize>(
    data: *const std::ffi::c_void,
    spec: TensorSpec<RANK>,
) -> TensorArg<RANK> {
    TensorArg { data, spec }
}

pub(crate) fn candle_dtype_for_deepgemm(dtype: DeepGemmDType) -> CandleDType {
    match dtype {
        DeepGemmDType::Fp8E4M3 => CandleDType::F8E4M3,
        DeepGemmDType::PackedUe8M0 | DeepGemmDType::I32 => CandleDType::I32,
        DeepGemmDType::F32 => CandleDType::F32,
        DeepGemmDType::BF16 => CandleDType::BF16,
        DeepGemmDType::PackedFp4E2M1 | DeepGemmDType::U8 => CandleDType::U8,
    }
}

fn ceil_div(value: usize, divisor: usize) -> Result<usize> {
    if divisor == 0 {
        return invalid_arg("divisor must be positive");
    }
    value
        .checked_add(divisor - 1)
        .map(|value| value / divisor)
        .ok_or_else(|| crate::Error::Tensor("ceil_div overflowed".into()))
}

#[cfg(test)]
mod tests {
    use candle::Device;

    use super::*;

    fn cuda_device_or_skip() -> Option<Device> {
        match Device::new_cuda(0) {
            Ok(device) => Some(device),
            Err(_) => {
                println!("Skipping test: no CUDA device available");
                None
            }
        }
    }

    fn init_deepgemm() -> Result<()> {
        let root = deepgemm::source_root()
            .to_str()
            .ok_or_else(|| crate::Error::Tensor("DeepGEMM root is not UTF-8".into()))?;
        let cuda_home = std::env::var("CUDA_HOME")
            .or_else(|_| std::env::var("CUDA_PATH"))
            .unwrap_or_else(|_| "/usr/local/cuda".to_string());
        deepgemm::init(root, &cuda_home)?;
        Ok(())
    }

    fn packed_ue8m0(values: [f32; 4]) -> i32 {
        values
            .into_iter()
            .enumerate()
            .fold(0u32, |packed, (lane, value)| {
                packed | ((value.to_bits() >> 23) << (lane * 8))
            }) as i32
    }

    #[test]
    #[ignore = "requires CUDA and the DeepGEMM JIT toolchain"]
    fn prepares_compact_block_scales_for_sm100_layout() -> Result<()> {
        let Some(device) = cuda_device_or_skip() else {
            return Ok(());
        };
        init_deepgemm()?;

        let first = [0.5f32, 1.0, 2.0, 4.0];
        let second = [8.0f32, 16.0, 32.0, 64.0];
        let scales = Tensor::from_slice(
            &[first.as_slice(), second.as_slice()].concat(),
            (2, 4),
            &device,
        )?;
        let prepared =
            prepare_fp8_gemm_scale(&scales, 136, 512, 128, 128, DeepGemmDType::PackedUe8M0)?;

        assert_eq!(prepared.dtype(), CandleDType::I32);
        assert_eq!(prepared.dims(), &[136, 1]);
        assert_eq!(prepared.stride(), &[1, 136]);
        let values = prepared.contiguous()?.to_vec2::<i32>()?;
        let first_packed = packed_ue8m0(first);
        let second_packed = packed_ue8m0(second);
        assert!(values[..128].iter().all(|row| row[0] == first_packed));
        assert!(values[128..].iter().all(|row| row[0] == second_packed));
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and the DeepGEMM JIT toolchain"]
    fn prepares_wide_scales_and_contiguous_offset_views() -> Result<()> {
        let Some(device) = cuda_device_or_skip() else {
            return Ok(());
        };
        init_deepgemm()?;
        let rows = 65;
        // 518 columns cross the old packing limit and leave two lanes in the last word.
        for (cols, offset) in [(518, 0), (6, 1), (518, 1)] {
            let values: Vec<f32> = (0..offset + rows * cols)
                .map(|i| [0.5, 1.0, 2.0, 4.0, 8.0][i % 5])
                .collect();
            let scales = Tensor::from_slice(&values, values.len(), &device)?
                .narrow(0, offset, rows * cols)?
                .reshape((rows, cols))?;
            assert!(scales.is_contiguous());
            assert_eq!(scales.layout().start_offset(), offset);
            let prepare = |dtype| prepare_fp8_gemm_scale(&scales, rows, cols * 32, 1, 32, dtype);
            let transposed = prepare(DeepGemmDType::F32)?
                .contiguous()?
                .to_vec2::<f32>()?;
            let packed = prepare(DeepGemmDType::PackedUe8M0)?
                .contiguous()?
                .to_vec2::<i32>()?;

            for (row, expected) in values[offset..].chunks_exact(cols).enumerate() {
                assert_eq!(transposed[row], expected);
                for (word, group) in expected.chunks(4).enumerate() {
                    let mut lanes = [0.0; 4];
                    lanes[..group.len()].copy_from_slice(group);
                    assert_eq!(packed[row][word], packed_ue8m0(lanes));
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and the DeepGEMM JIT toolchain"]
    fn architecture_native_gemm_smoke() -> Result<()> {
        let Some(device) = cuda_device_or_skip() else {
            return Ok(());
        };
        init_deepgemm()?;
        let arch = deepgemm::device_info()?.arch()?;
        let m = 64usize;
        let n = 128usize;
        let k = 128usize;
        let one = float8::F8E4M3::from_f32(1.0);
        let a = Tensor::from_vec(vec![one; m * k], (m, k), &device)?;
        let b = Tensor::from_vec(vec![one; n * k], (n, k), &device)?;
        let a_scale = Tensor::ones((m, 1), CandleDType::F32, &device)?;
        let b_scale = Tensor::ones((1, 1), CandleDType::F32, &device)?;
        let output = if arch == Arch::Sm90 {
            fp8_gemm_nt(&a, &a_scale, &b, &b_scale)?
        } else {
            let prepared_a =
                prepare_fp8_gemm_scale(&a_scale, m, k, 1, 128, DeepGemmDType::PackedUe8M0)?;
            let prepared_b =
                prepare_fp8_gemm_scale(&b_scale, n, k, 128, 128, DeepGemmDType::PackedUe8M0)?;
            fp8_gemm_nt_prepared_scales(&a, &prepared_a, &b, &prepared_b)?
        };
        let output = output.to_dtype(CandleDType::F32)?.to_vec2::<f32>()?;
        assert!(
            output
                .iter()
                .flatten()
                .all(|value| (*value - k as f32).abs() < 1.0)
        );
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA SM120 or SM121 and the DeepGEMM JIT toolchain"]
    fn sm120_dense_gemm_tail_shapes() -> Result<()> {
        let Some(device) = cuda_device_or_skip() else {
            return Ok(());
        };
        init_deepgemm()?;
        if deepgemm::device_info()?.arch()? != Arch::Sm120 {
            return Ok(());
        }
        for (m, n, k) in [
            (1, 8, 128),
            (7, 24, 144),
            (3, 72, 384),
            (129, 136, 640),
            (2048, 64, 256),
        ] {
            let one = float8::F8E4M3::from_f32(1.0);
            let a = Tensor::from_vec(vec![one; m * k], (m, k), &device)?;
            let b = Tensor::from_vec(vec![one; n * k], (n, k), &device)?;
            let scale_cols = k.div_ceil(128);
            let scales: Vec<f32> = (0..scale_cols)
                .map(|i| if i % 2 == 0 { 1.0 } else { 2.0 })
                .collect();
            let a_scale = Tensor::from_vec(scales.repeat(m), (m, scale_cols), &device)?;
            let b_scale = Tensor::ones((n.div_ceil(128), scale_cols), CandleDType::F32, &device)?;
            let expected: f32 = (0..k).map(|kk| scales[kk / 128]).sum();
            let output = fp8_gemm_nt(&a, &a_scale, &b, &b_scale)?;
            assert_eq!(output.dims(), &[m, n]);
            assert!(
                output
                    .to_dtype(CandleDType::F32)?
                    .to_vec2::<f32>()?
                    .iter()
                    .flatten()
                    .all(|value| *value == expected)
            );
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA Blackwell and the DeepGEMM JIT toolchain"]
    fn dense_fp8_mxfp4_gemm_numerical() -> Result<()> {
        let Some(device) = cuda_device_or_skip() else {
            return Ok(());
        };
        init_deepgemm()?;
        let arch = deepgemm::device_info()?.arch()?;
        if arch == Arch::Sm90 {
            return Ok(());
        }
        for (m, n, k) in [
            (3usize, 72usize, 384usize),
            (17, 136, 640),
            // Exercises split-K on SM12x.
            (3, 64, 4096),
            // Qwen3-14B down-projection K, with small M/N tiles on SM100.
            (1, 8, 17_408),
        ] {
            let values_a: Vec<f32> = (0..m * k).map(|i| (i % 5) as f32 - 2.0).collect();
            let values_b: Vec<u8> = (0..n * k / 2)
                .map(|i| if i % 3 == 0 { 0x42 } else { 0xa2 })
                .collect();
            let a = Tensor::from_vec(
                values_a
                    .iter()
                    .map(|x| float8::F8E4M3::from_f32(*x))
                    .collect(),
                (m, k),
                &device,
            )?;
            let b = Tensor::from_vec(values_b.clone(), (n, k / 2), &device)?;
            let scales_a: Vec<f32> = (0..m * k / 128)
                .map(|i| if i % 2 == 0 { 1.0 } else { 2.0 })
                .collect();
            let scales_b: Vec<f32> = (0..n * k / 32)
                .map(|i| if i % 3 == 0 { 0.5 } else { 1.0 })
                .collect();
            let a_scale = Tensor::from_vec(scales_a.clone(), (m, k / 128), &device)?;
            let b_scale = Tensor::from_vec(scales_b.clone(), (n, k / 32), &device)?;
            let out = fp8_fp4_gemm_nt(&a, &a_scale, &b, &b_scale)?
                .to_dtype(CandleDType::F32)?
                .to_vec2::<f32>()?;
            for row in 0..m {
                for col in 0..n {
                    let mut expected = 0.0;
                    for kk in 0..k {
                        let packed = values_b[col * k / 2 + kk / 2];
                        let nibble = if kk % 2 == 0 {
                            packed & 15
                        } else {
                            packed >> 4
                        };
                        let b_val = match nibble {
                            2 => 1.0,
                            4 => 2.0,
                            10 => -1.0,
                            _ => unreachable!(),
                        };
                        expected += values_a[row * k + kk]
                            * scales_a[row * k / 128 + kk / 128]
                            * b_val
                            * scales_b[col * k / 32 + kk / 32];
                    }
                    let expected = half::bf16::from_f32(expected).to_f32();
                    assert_eq!(
                        out[row][col], expected,
                        "mixed GEMM {m}x{n}x{k} at {row},{col}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA SM12x and the DeepGEMM JIT toolchain"]
    fn sm120_gemm_split_k_numerical() -> Result<()> {
        let Some(device) = cuda_device_or_skip() else {
            return Ok(());
        };
        init_deepgemm()?;
        if deepgemm::device_info()?.arch()? != Arch::Sm120 {
            return Ok(());
        }
        let (m, n, k) = (3usize, 128usize, 4096usize);
        let spec = Fp8GemmNtSpec {
            a: TensorSpec::contiguous(DeepGemmDType::Fp8E4M3, [m, k]),
            b: TensorSpec::contiguous(DeepGemmDType::Fp8E4M3, [n, k]),
            a_scale: deepgemm::fp8_gemm_scale_layout(m, k, 128, DeepGemmDType::PackedUe8M0)?
                .logical_spec(),
            b_scale: deepgemm::fp8_gemm_scale_layout(n, k, 128, DeepGemmDType::PackedUe8M0)?
                .logical_spec(),
            d: TensorSpec::contiguous(DeepGemmDType::BF16, [m, n]),
        };
        let scratch = deepgemm::fp8_fp4_gemm_nt_workspace_elements(&spec)?;
        assert!(scratch > 0, "long-K decode should choose split-K");
        let a_values: Vec<f32> = (0..m * k).map(|i| (i % 5) as f32 - 2.0).collect();
        let b_values: Vec<f32> = (0..n * k).map(|i| (i % 7) as f32 - 3.0).collect();
        let scales: Vec<f32> = (0..m * k / 128)
            .map(|i| if i % 2 == 0 { 1.0 } else { 2.0 })
            .collect();
        let a = Tensor::from_vec(
            a_values
                .iter()
                .map(|v| float8::F8E4M3::from_f32(*v))
                .collect(),
            (m, k),
            &device,
        )?;
        let b = Tensor::from_vec(
            b_values
                .iter()
                .map(|v| float8::F8E4M3::from_f32(*v))
                .collect(),
            (n, k),
            &device,
        )?;
        let a_scale = Tensor::from_vec(scales.clone(), (m, k / 128), &device)?;
        let b_scale = Tensor::ones((n / 128, k / 128), CandleDType::F32, &device)?;
        let out = fp8_gemm_nt(&a, &a_scale, &b, &b_scale)?
            .to_dtype(CandleDType::F32)?
            .to_vec2::<f32>()?;
        for row in 0..m {
            for col in 0..n {
                let expected: f32 = (0..k)
                    .map(|kk| {
                        a_values[row * k + kk]
                            * b_values[col * k + kk]
                            * scales[row * k / 128 + kk / 128]
                    })
                    .sum();
                assert_eq!(
                    out[row][col],
                    half::bf16::from_f32(expected).to_f32(),
                    "split-K swapped GEMM at {row},{col}"
                );
            }
        }
        // Warmed kernels and prepared scales should be replayable with scratch
        // allocated and freed inside the captured stream.
        use candle::cuda::cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
        let a_scale = prepare_fp8_gemm_scale(&a_scale, m, k, 1, 128, DeepGemmDType::PackedUe8M0)?;
        let b_scale = prepare_fp8_gemm_scale(&b_scale, n, k, 128, 128, DeepGemmDType::PackedUe8M0)?;
        let stream = device.as_cuda_device()?.cuda_stream();
        stream
            .synchronize()
            .map_err(|e| crate::Error::Tensor(e.to_string()))?;
        stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL)
            .map_err(|e| crate::Error::Tensor(e.to_string()))?;
        let captured_result = fp8_gemm_nt_prepared_scales(&a, &a_scale, &b, &b_scale);
        let graph = stream
            .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
            .map_err(|e| crate::Error::Tensor(e.to_string()))?
            .expect("split-K graph must contain kernels");
        let captured = captured_result?;
        for _ in 0..2 {
            graph
                .launch()
                .map_err(|e| crate::Error::Tensor(e.to_string()))?;
            assert_eq!(captured.to_dtype(CandleDType::F32)?.to_vec2::<f32>()?, out);
        }
        Ok(())
    }
}
