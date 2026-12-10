//! Weight-free Qwen4 QSA scoring on compressed keys.

use candle::{CudaStorage, DType, Storage, Tensor, cuda::cudarc::driver::DevicePtrMut};
use deepgemm::{DType as KernelDType, QsaKeys, TensorArg, TensorOut, TensorSpec};

use crate::{
    Result,
    error::invalid_arg,
    tensor::cuda::{ensure_dtype, ensure_same_device, stream_and_device_id, tensor_ptr_by_dtype},
};

/// Scores packed keys [keys, 1, dim] against queries [rows, heads, dim].
/// The two I32 vectors delimit each row's valid compressed keys. Pass a relative width
/// to place key `row_starts[r] + j` at column j, or None to use absolute key columns.
/// Q and K must both be BF16 or both E4M3, contiguous and four-byte aligned.
/// Masked FP32 logits are negative infinity.
pub fn qsa_mqa_prefill(
    q: &Tensor,
    keys: &Tensor,
    row_starts: &Tensor,
    row_ends: &Tensor,
    relative_width: Option<usize>,
    score_scale: Option<f32>,
) -> Result<Tensor> {
    let (count, _, _) = keys.dims3()?;
    launch(
        q,
        keys,
        row_starts,
        row_ends,
        relative_width.unwrap_or(count),
        if relative_width.is_some() {
            Layout::Relative
        } else {
            Layout::Absolute
        },
        score_scale,
    )
}

/// Scores queries against the native [pages, page_size, 1, dim] QSA cache.
/// Page IDs and context lengths are I32 in compressed-key units. Returns [rows, width]
/// FP32 logits and masks every column outside the row's context. Both APIs default the
/// score divisor to sqrt(dim) and accept 1–64 heads with dim 32, 64, 128, or 256.
pub fn qsa_mqa_decode(
    q: &Tensor,
    cache: &Tensor,
    page_table: &Tensor,
    context_lens: &Tensor,
    width: usize,
    score_scale: Option<f32>,
) -> Result<Tensor> {
    launch(
        q,
        cache,
        page_table,
        context_lens,
        width,
        Layout::Paged,
        score_scale,
    )
}

#[derive(Clone, Copy)]
enum Layout {
    Absolute,
    Relative,
    Paged,
}

fn arg<const N: usize>(
    t: &Tensor,
    ptr: *const std::ffi::c_void,
    dtype: KernelDType,
) -> Result<TensorArg<N>> {
    let Ok(shape) = t.dims().try_into() else {
        return invalid_arg(format!(
            "QSA expected a rank {N} tensor, got {:?}",
            t.dims()
        ));
    };
    Ok(TensorArg {
        data: ptr,
        spec: TensorSpec::contiguous(dtype, shape),
    })
}

fn launch(
    q: &Tensor,
    keys: &Tensor,
    map: &Tensor,
    ends: &Tensor,
    width: usize,
    layout: Layout,
    scale: Option<f32>,
) -> Result<Tensor> {
    let (rows, _, _) = q.dims3()?;
    if width > i32::MAX as usize || rows > i32::MAX as usize {
        return invalid_arg("QSA rows and output width must fit in i32");
    }
    let dtype = match q.dtype() {
        DType::BF16 => KernelDType::BF16,
        DType::F8E4M3 => KernelDType::Fp8E4M3,
        _ => return invalid_arg("QSA requires native BF16 or E4M3 Q and K"),
    };
    let tensors = [q, keys, map, ends];
    let names = [
        "q",
        "keys",
        "row_starts or page_table",
        "row_ends or context_lens",
    ];
    for (t, name) in tensors.iter().zip(names) {
        ensure_same_device(q, t, name)?;
        if !t.is_contiguous() {
            return invalid_arg(format!("{name} must be contiguous"));
        }
    }
    ensure_dtype(keys, q.dtype(), "keys")?;
    ensure_dtype(map, DType::I32, names[2])?;
    ensure_dtype(ends, DType::I32, names[3])?;
    let (stream, device_id) = stream_and_device_id(q)?;
    let device = q.device().as_cuda_device()?;
    if deepgemm::device_info()?.device != device_id {
        return invalid_arg("QSA tensors must be on the current CUDA device");
    }
    let storages = tensors.map(|t| t.storage_and_layout());
    let mut inputs = Vec::with_capacity(4);
    for (i, (storage, l)) in storages.iter().enumerate() {
        inputs.push(tensor_ptr_by_dtype(
            storage,
            tensors[i].dtype(),
            l.start_offset(),
            &stream,
            names[i],
        )?);
    }
    let q_arg = arg(q, inputs[0].as_const_void(), dtype)?;
    let ends = arg(ends, inputs[3].as_const_void(), KernelDType::I32)?;
    let key_ptr = inputs[1].as_const_void();
    let map_ptr = inputs[2].as_const_void();
    let keys = match layout {
        Layout::Paged => QsaKeys::Paged {
            cache: arg(keys, key_ptr, dtype)?,
            table: arg(map, map_ptr, KernelDType::I32)?,
            lengths: ends,
        },
        Layout::Absolute | Layout::Relative => QsaKeys::Packed {
            keys: arg(keys, key_ptr, dtype)?,
            starts: arg(map, map_ptr, KernelDType::I32)?,
            ends,
            relative: matches!(layout, Layout::Relative),
        },
    };
    let Some(count) = rows
        .checked_mul(width)
        .filter(|n| *n <= isize::MAX as usize / 4)
    else {
        return invalid_arg("QSA logits allocation exceeds addressable memory");
    };
    // SAFETY: each output cell, including each masked column, is written by the kernel.
    let mut output = unsafe { device.alloc::<f32>(count)? };
    {
        let (ptr, _write) = output.device_ptr_mut(&stream);
        let out = TensorOut {
            data: ptr as *mut _,
            spec: TensorSpec::contiguous(KernelDType::F32, [rows, width]),
        };
        // SAFETY: all five buffers have stream guards and belong to this CUDA device.
        unsafe { deepgemm::qsa_logits(q_arg, keys, out, scale, stream.cu_stream().cast())? };
    }
    Ok((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(output, device.clone())),
        (rows, width),
    )
        .into())
}
