use candle::{DType, Device, Tensor};
use candle_deepgemm::{Result, bf16_gemm_nt, deepgemm};
use half::bf16;

#[test]
#[ignore = "requires a CUDA GPU and the DeepGEMM JIT toolchain"]
fn bf16_gemm_nt_matches_cpu() -> Result<()> {
    let device = Device::new_cuda_with_stream(0)?;
    deepgemm::init(
        deepgemm::source_root().to_str().unwrap(),
        &std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into()),
    )?;
    let b = Tensor::zeros((8, 8), DType::BF16, &device)?;
    assert_eq!(bf16_gemm_nt(&b.narrow(0, 0, 0)?, &b)?.dims(), &[0, 8]);

    // Include partial MMA and TMA tiles, and K large enough to wrap the pipeline.
    // Both inputs have a nonzero row offset.
    for (m, n, k) in [
        (1, 8, 8),
        (7, 24, 72),
        (33, 104, 136),
        (17, 136, 4104),
        (137, 208, 152),
        (2051, 88, 72),
        (32769, 40, 8),
    ] {
        let av: Vec<_> = (0..(m + 1) * k)
            .map(|i| bf16::from_f32(((i / k * 7 + i % k * 3) % 23) as f32 * 0.25 - 2.75))
            .collect();
        let bv: Vec<_> = (0..(n + 1) * k)
            .map(|i| bf16::from_f32(((i / k * 11 + i % k * 5) % 31) as f32 * 0.125 - 1.875))
            .collect();
        let a = Tensor::from_slice(&av, (m + 1, k), &device)?.narrow(0, 1, m)?;
        let b = Tensor::from_slice(&bv, (n + 1, k), &device)?.narrow(0, 1, n)?;
        let d = bf16_gemm_nt(&a, &b)?;
        assert_eq!(d.dtype(), DType::BF16);
        assert_eq!(d.dims(), &[m, n]);
        assert!(d.is_contiguous());
        let got = d.to_vec2::<bf16>()?;
        for (row, (xs, actual)) in av[k..].chunks_exact(k).zip(&got).enumerate() {
            for (col, ys) in bv[k..].chunks_exact(k).enumerate() {
                let dot: f32 = xs
                    .iter()
                    .zip(ys)
                    .map(|(x, y)| x.to_f32() * y.to_f32())
                    .sum();
                assert_eq!(
                    actual[col],
                    bf16::from_f32(dot),
                    "({row},{col}) for {m}x{n}x{k}"
                );
            }
        }
    }

    let unaligned = Tensor::zeros(65, DType::BF16, &device)?
        .narrow(0, 1, 64)?
        .reshape((8, 8))?;
    assert!(
        bf16_gemm_nt(&unaligned, &b)
            .unwrap_err()
            .to_string()
            .contains("aligned")
    );
    assert!(bf16_gemm_nt(&b, &b.t()?).is_err());
    assert!(bf16_gemm_nt(&b, &b.narrow(0, 0, 7)?).is_err());
    assert!(bf16_gemm_nt(&b.to_dtype(DType::F32)?, &b).is_err());
    Ok(())
}
