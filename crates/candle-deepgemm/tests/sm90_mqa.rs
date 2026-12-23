use candle::{CpuStorage, DType, Device, Storage, Tensor, backend::BackendStorage};
use candle_deepgemm::{MqaLogitsConfig, Result, deepgemm, fp8_fp4_mqa_logits};

#[test]
#[ignore = "requires Hopper CUDA and the DeepGEMM JIT toolchain"]
fn split_kv_preserves_dense_and_compact_row_windows() -> Result<()> {
    let device = Device::new_cuda(0)?;
    deepgemm::init(
        deepgemm::source_root().to_str().unwrap(),
        &std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into()),
    )?;
    if deepgemm::device_info()?.arch()? != deepgemm::Arch::Sm90 {
        return Ok(());
    }

    // Cover a long split, an empty tile, and a partial tile with fewer KV
    // blocks than splits. One SM forces reuse of both Q and KV stages.
    let starts = [
        7i32, 395, 3149, 4099, 256, 256, 256, 256, 12337, 12345, 12369,
    ];
    let ends = [
        10724i32, 1408, 11068, 12413, 256, 256, 256, 256, 12339, 12345, 12599,
    ];
    let rows = starts.len();
    let keys = 12599;
    let lo = Tensor::new(&starts, &device)?;
    let hi = Tensor::new(&ends, &device)?;
    let longest = (ends[0] - starts[0]) as usize;
    let one = float8::F8E4M3::from_f32(1.0);
    for (heads, dim, dtype, sms) in [
        (32, 128, DType::F32, 0),
        (64, 64, DType::BF16, 0),
        (32, 32, DType::F32, 1),
    ] {
        deepgemm::set_num_sms(sms)?;
        let q = Tensor::from_vec(vec![one; rows * heads * dim], (rows, heads, dim), &device)?;
        let kv = Tensor::from_vec(vec![one; keys * dim], (keys, dim), &device)?;
        let weights = Tensor::ones((rows, heads), DType::F32, &device)?;
        // Distinguish adjacent keys and 256-key tile offsets even in BF16.
        let score = |key: usize| (key % 251 + 1) as f32;
        let scales = (0..keys)
            .map(|key| score(key) / (heads * dim) as f32)
            .collect();
        let scales = Tensor::from_vec(scales, keys, &device)?;
        for (width, clean_logits) in [(0, false), (0, true), (longest, false)] {
            let config = MqaLogitsConfig {
                clean_logits,
                max_seqlen_k: width,
                logits_dtype: dtype,
            };
            let logits = fp8_fp4_mqa_logits(&q, None, &kv, &scales, &weights, &lo, &hi, config)?;
            // Read the entire allocation so initcheck sees the row and column
            // padding hidden by the narrow Candle view.
            let stride = logits.stride()[0];
            let (storage, _) = logits.storage_and_layout();
            let Storage::Cuda(storage) = &*storage else {
                unreachable!()
            };
            let backing = match storage.to_cpu_storage()? {
                CpuStorage::F32(data) => data,
                CpuStorage::BF16(data) => data.into_iter().map(f32::from).collect(),
                _ => unreachable!(),
            };
            let cols = logits.dim(1)?;
            for (row, padded) in backing.chunks_exact(stride).take(rows).enumerate() {
                let values = &padded[..cols];
                let start = starts[row] as usize;
                let end = ends[row] as usize;
                if clean_logits {
                    assert!(
                        values[..start]
                            .iter()
                            .chain(&values[end..])
                            .all(|&x| x == f32::NEG_INFINITY)
                    );
                } else if width > 0 {
                    assert!(padded[end - start..].iter().all(|&x| x == 0.0));
                } else {
                    // The dense kernel writes whole tiles shared by neighboring rows.
                    // The kernel must zero both gaps outside that span.
                    let block = 128 / heads;
                    let first = row / block * block;
                    let group = first..rows.min(first + block);
                    let left = *starts[group.clone()].iter().min().unwrap() as usize / 4 * 4;
                    let end = *ends[group].iter().max().unwrap() as usize;
                    let right = left + (end - left).div_ceil(256) * 256;
                    assert!(values[..left].iter().all(|&x| x == 0.0));
                    assert!(padded[right..].iter().all(|&x| x == 0.0));
                }
                let offset = if width == 0 { start } else { 0 };
                for key in start..end {
                    assert_eq!(
                        values[offset + key - start],
                        score(key),
                        "row {row}, key {key}, width {width}"
                    );
                }
            }
        }
    }
    deepgemm::set_num_sms(0)?;
    Ok(())
}
