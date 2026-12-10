use candle::{DType, Device, Tensor};
use candle_deepgemm::{
    Result, deepgemm, qsa_mqa_decode, qsa_mqa_prefill, qwen4_hc_combine, qwen4_hc_mix,
    qwen4_hc_normalize,
};
use half::bf16;

fn gpu() -> Result<Device> {
    let device = Device::new_cuda(0)?;
    deepgemm::init(
        deepgemm::source_root().to_str().unwrap(),
        &std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into()),
    )?;
    Ok(device)
}

fn check_scores(scores: Tensor, expected: impl Fn(usize, usize) -> f32) -> Result<()> {
    for (i, row) in scores.to_vec2::<f32>()?.into_iter().enumerate() {
        for (j, value) in row.into_iter().enumerate() {
            let reference = expected(i, j);
            assert!(
                value == reference || (value - reference).abs() <= 1e-5,
                "row {i} column {j}: {value} vs {reference}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA and the DeepGEMM JIT toolchain"]
fn qsa_scores_packed_relative_and_paged_native_keys() -> Result<()> {
    let d = gpu()?;
    let rows = 5;
    let (pages, page_size) = (7, 16);
    let count = pages * page_size;
    let start = [0i32, 13, 23, 23, 96];
    let end = [0i32, 14, 41, 99, 112];
    let lengths = [0i32, 1, 15, 17, 41];
    let table = [-1i32, -1, -1, 5, -1, -1, 3, -1, -1, 2, 5, -1, 4, 1, 6];
    let starts = Tensor::new(&start, &d)?;
    let ends = Tensor::new(&end, &d)?;
    let lens = Tensor::new(&lengths, &d)?;
    let blocks = Tensor::from_slice(&table, (rows, 3), &d)?;
    // Four heads is the Qwen4-35B-A3B checkpoint. Nine exercises a partial second MMA.
    for (heads, dim) in [(4, 128), (9, 256), (1, 32), (64, 64)] {
        let qv: Vec<f32> = (0..rows * heads * dim)
            .map(|i| ((i * 13 + i / 11) % 23) as f32 * 0.125 - 1.375)
            .collect();
        let kv: Vec<f32> = (0..count * dim)
            .map(|i| ((i * 7 + i / 13) % 19) as f32 * 0.125 - 1.125)
            .collect();
        let score = |r: usize, k: usize| -> f32 {
            (0..heads)
                .map(|h| {
                    (0..dim)
                        .map(|a| qv[(r * heads + h) * dim + a] * kv[k * dim + a])
                        .sum::<f32>()
                        .max(0.0)
                })
                .sum::<f32>()
        };
        for dtype in [DType::BF16, DType::F8E4M3] {
            let tensor = |values: &[f32], shape| match dtype {
                DType::F8E4M3 => Tensor::from_vec(
                    values
                        .iter()
                        .map(|v| float8::F8E4M3::from_f32(*v))
                        .collect(),
                    shape,
                    &d,
                ),
                _ => Tensor::from_slice(values, shape, &d)?.to_dtype(dtype),
            };
            let q = tensor(&qv, (rows, heads, dim))?;
            let k = tensor(&kv, (count, 1, dim))?;
            let full = qsa_mqa_prefill(&q, &k, &starts, &ends, None, None)?;
            check_scores(full, |r, j| {
                if (start[r]..end[r]).contains(&(j as i32)) {
                    score(r, j) / (dim as f32).sqrt()
                } else {
                    f32::NEG_INFINITY
                }
            })?;
            let rel = qsa_mqa_prefill(&q, &k, &starts, &ends, Some(71), Some(2.0))?;
            check_scores(rel, |r, j| {
                if (j as i32) < end[r] - start[r] {
                    score(r, j + start[r] as usize) / 2.0
                } else {
                    f32::NEG_INFINITY
                }
            })?;
            let cache = k.reshape((pages, page_size, 1, dim))?;
            let dec = qsa_mqa_decode(&q, &cache, &blocks, &lens, 65, Some(4.0))?;
            check_scores(dec, |r, j| {
                if j < lengths[r] as usize {
                    score(
                        r,
                        table[r * 3 + j / page_size] as usize * page_size + j % page_size,
                    ) / 4.0
                } else {
                    f32::NEG_INFINITY
                }
            })?;
            let no_queries = q.narrow(0, 0, 0)?;
            assert_eq!(
                qsa_mqa_decode(
                    &no_queries,
                    &cache,
                    &blocks.narrow(0, 0, 0)?,
                    &lens.narrow(0, 0, 0)?,
                    65,
                    None
                )?
                .dims(),
                &[0, 65]
            );
            let empty_cache = cache.narrow(0, 0, 0)?;
            let empty_table = Tensor::zeros((rows, 0), DType::I32, &d)?;
            check_scores(
                qsa_mqa_decode(&q, &empty_cache, &empty_table, &lens, 13, None)?,
                |_, _| f32::NEG_INFINITY,
            )?;
            assert!(qsa_mqa_decode(&q, &cache, &blocks, &lens, 1, Some(0.0)).is_err());
            assert_eq!(
                qsa_mqa_prefill(&q, &k, &starts, &ends, Some(0), None)?.dims(),
                &[rows, 0]
            );
        }
    }
    Ok(())
}

fn round(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
#[ignore = "requires CUDA and the DeepGEMM JIT toolchain"]
fn qwen4_gated_residual_five_branch_scaling() -> Result<()> {
    let d = gpu()?;
    let (branches, hidden, rank) = (5, 8, 8);
    let width = branches * hidden;
    let input = Tensor::ones((1, width), DType::BF16, &d)?;
    let block = Tensor::ones((1, hidden), DType::BF16, &d)?;
    // The down and injection projections round to 5.25. A BF16 reciprocal of five changes both gates.
    let down = Tensor::full(bf16::from_f32(67.0 / 512.0), (rank, width), &d)?;
    let inject = down.narrow(0, 0, branches)?;
    let up = Tensor::full(bf16::from_f32(1.0 / rank as f32), (width, rank), &d)?;
    let mixed = qwen4_hc_mix(&input, &down, &up, branches)?;
    let combined = qwen4_hc_combine(&block, &input, &input, &inject)?;

    let score = round(5.25 / branches as f32);
    let low = round(score * sigmoid(score));
    let expected_mix = bf16::from_f32(sigmoid(low));
    let expected_combine = bf16::from_f32(1.0 + 2.0 * round(sigmoid(score)));
    assert_eq!(mixed.to_vec2::<bf16>()?, [vec![expected_mix; hidden]]);
    assert_eq!(combined.to_vec2::<bf16>()?, [vec![expected_combine; width]]);
    Ok(())
}

#[test]
#[ignore = "requires CUDA and the DeepGEMM JIT toolchain"]
fn qwen4_gated_residual_matches_bf16_reference() -> Result<()> {
    let d = gpu()?;
    for (rows, hidden, rank) in [(5, 16, 8), (2, 2048, 256)] {
        let branches = 4;
        let width = branches * hidden;
        let values = |n, m, spacing: f32| {
            (0..n)
                .map(|i: usize| {
                    round(((i * 7 + i / 5) % m) as f32 * spacing - (m / 2) as f32 * spacing)
                })
                .collect::<Vec<_>>()
        };
        let x = values(rows * width, 23, 0.125);
        let down = values(rank * width, 17, 0.015625);
        let up = values(width * rank, 13, 0.125);
        let inject = values(branches * width, 19, 0.0625);
        let block = values(rows * hidden, 11, 0.25);
        let norm = values(width, 13, 0.03125);
        let tensor = |v: &[f32], shape| Tensor::from_slice(v, shape, &d)?.to_dtype(DType::BF16);
        let xt = tensor(&x, (rows, width))?;
        let down_t = tensor(&down, (rank, width))?;
        let up_t = tensor(&up, (width, rank))?;
        let inject_t = tensor(&inject, (branches, width))?;
        let block_t = tensor(&block, (rows, hidden))?;
        let norm_t = Tensor::from_slice(&norm, width, &d)?.to_dtype(if width == 8192 {
            DType::BF16
        } else {
            DType::F32
        })?;
        let z = qwen4_hc_normalize(&xt, &norm_t, branches, 1e-6)?;
        let mixed = qwen4_hc_mix(&z, &down_t, &up_t, branches)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        let combined = qwen4_hc_combine(&block_t, &xt, &z, &inject_t)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        let normalized = z.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        let dot = |a: &[f32], b: &[f32]| round(a.iter().zip(b).map(|(x, y)| x * y).sum());
        for r in 0..rows {
            let residual = &x[r * width..(r + 1) * width];
            let mut expected_z = Vec::new();
            for (branch, slice) in residual.chunks_exact(hidden).enumerate() {
                let rms = (slice.iter().map(|v| v * v).sum::<f32>() / hidden as f32 + 1e-6).sqrt();
                expected_z.extend(
                    slice
                        .iter()
                        .enumerate()
                        .map(|(i, v)| round(v / rms * (1.0 + norm[branch * hidden + i]))),
                );
            }
            assert_eq!(normalized[r], expected_z);
            let low: Vec<_> = down
                .chunks_exact(width)
                .map(|w| {
                    let v = round(dot(&expected_z, w) / branches as f32);
                    round(v * sigmoid(v))
                })
                .collect();
            let gates: Vec<_> = up
                .chunks_exact(rank)
                .map(|w| round(sigmoid(dot(&low, w))))
                .collect();
            for i in 0..hidden {
                let mean = round(
                    (0..branches)
                        .map(|h| round(gates[h * hidden + i] * expected_z[h * hidden + i]))
                        .sum::<f32>()
                        / branches as f32,
                );
                assert!((mixed[r][i] - mean).abs() <= 0.004, "mix row {r} col {i}");
            }
            for (h, w) in inject.chunks_exact(width).enumerate() {
                let gate = 2.0 * round(sigmoid(round(dot(&expected_z, w) / branches as f32)));
                for i in 0..hidden {
                    let added =
                        round(residual[h * hidden + i] + round(block[r * hidden + i] * gate));
                    assert!(
                        (combined[r][h * hidden + i] - added).abs() <= 0.008,
                        "combine row {r} branch {h} col {i}"
                    );
                }
            }
        }
        let empty = xt.narrow(0, 0, 0)?;
        let normed = qwen4_hc_normalize(&empty, &norm_t, branches, 1e-6)?;
        assert_eq!(
            qwen4_hc_mix(&normed, &down_t, &up_t, branches)?.dims(),
            &[0, hidden]
        );
        assert_eq!(
            qwen4_hc_combine(&block_t.narrow(0, 0, 0)?, &empty, &normed, &inject_t)?.dims(),
            &[0, width]
        );
    }
    Ok(())
}
