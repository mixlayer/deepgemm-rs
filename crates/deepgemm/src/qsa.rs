//! Qwen4 QSA scores over packed or paged compressed keys.

use std::ffi::c_void;

use deepgemm_sys::{DEEPGEMM_QSA_ABSOLUTE, DEEPGEMM_QSA_PAGED, DEEPGEMM_QSA_RELATIVE};

use crate::{
    DType, Error, Result, TensorArg, TensorOut, TensorSpec,
    tensor::{require_contiguous, require_dtype},
};

/// Compressed keys and the GPU metadata used to locate each query's keys.
#[derive(Debug, Copy, Clone)]
pub enum QsaKeys {
    /// Keys [tokens, 1, dim]. Each row sees [start, end). Relative output starts at start.
    Packed {
        keys: TensorArg<3>,
        starts: TensorArg<1>,
        ends: TensorArg<1>,
        relative: bool,
    },
    /// Keys [pages, page_size, 1, dim], with one page table and compressed length per row.
    Paged {
        cache: TensorArg<4>,
        table: TensorArg<2>,
        lengths: TensorArg<1>,
    },
}

fn check<const N: usize>(
    spec: &TensorSpec<N>,
    dtype: DType,
    shape: [usize; N],
    name: &str,
) -> Result<()> {
    require_dtype(spec, dtype, name)?;
    require_contiguous(spec, name)?;
    if spec.shape != shape {
        return Err(Error::InvalidArgument(format!(
            "{name} must have shape {shape:?}"
        )));
    }
    Ok(())
}

/// Computes FP32, uniformly weighted ReLU head scores from contiguous native BF16 or E4M3.
/// Masked or missing keys produce negative infinity. The divisor defaults to sqrt(head_dim).
///
/// # Safety
/// The descriptors must cover live, non-overlapping input and output storage on the current
/// CUDA device for the duration of the stream work. Q and K must be four-byte aligned.
pub unsafe fn qsa_logits(
    q: TensorArg<3>,
    keys: QsaKeys,
    logits: TensorOut<2>,
    score_scale: Option<f32>,
    stream: *mut c_void,
) -> Result<()> {
    let [rows, heads, dim] = q.spec.shape;
    let width = logits.spec.shape[1];
    require_contiguous(&q.spec, "q")?;
    check(&logits.spec, DType::F32, [rows, width], "logits")?;
    let (data, map, ends, pages, page_size, table_cols, mode) = match keys {
        QsaKeys::Packed {
            keys,
            starts,
            ends,
            relative,
        } => {
            let count = keys.spec.shape[0];
            check(&keys.spec, q.spec.dtype, [count, 1, dim], "keys")?;
            check(&starts.spec, DType::I32, [rows], "row_starts")?;
            if !relative && width != count {
                return Err(Error::InvalidArgument(
                    "absolute QSA output width must equal the key count".into(),
                ));
            }
            (
                keys.data,
                starts.data,
                ends,
                count,
                1,
                0,
                if relative {
                    DEEPGEMM_QSA_RELATIVE
                } else {
                    DEEPGEMM_QSA_ABSOLUTE
                },
            )
        }
        QsaKeys::Paged {
            cache,
            table,
            lengths,
        } => {
            let [pages, page_size, _, _] = cache.spec.shape;
            let cols = table.spec.shape[1];
            check(
                &cache.spec,
                q.spec.dtype,
                [pages, page_size, 1, dim],
                "cache",
            )?;
            check(&table.spec, DType::I32, [rows, cols], "page_table")?;
            (
                cache.data,
                table.data,
                lengths,
                pages,
                page_size,
                cols,
                DEEPGEMM_QSA_PAGED,
            )
        }
    };
    check(&ends.spec, DType::I32, [rows], "row_ends or context_lens")?;
    let size = |n: usize| {
        i32::try_from(n).map_err(|_| Error::InvalidArgument("QSA dimension exceeds i32".into()))
    };
    let params = deepgemm_sys::deepgemm_qsa_logits_params_t {
        q: q.data,
        keys: data,
        starts_or_table: map.cast(),
        ends: ends.data.cast(),
        logits: logits.data.cast(),
        rows: size(rows)?,
        heads: size(heads)?,
        head_dim: size(dim)?,
        width: size(width)?,
        pages: size(pages)?,
        page_size: size(page_size)?,
        table_cols: size(table_cols)?,
        mode,
        dtype: q.spec.dtype.to_sys(),
        score_scale: score_scale.unwrap_or_else(|| (dim as f32).sqrt()),
        stream,
    };
    // SAFETY: the caller provides storage and stream, and the layouts match the kernel.
    Error::check_raw_status(unsafe { deepgemm_sys::deepgemm_qsa_logits(&params) })
}
