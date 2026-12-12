use candle::{Device, Tensor};
use candle_deepgemm::{
    PagedMqaLogitsConfig, Result, deepgemm, fp8_fp4_paged_mqa_logits, paged_mqa_logits_plan,
};

#[test]
#[ignore = "requires Blackwell CUDA and the DeepGEMM JIT toolchain"]
fn paged_mqa_varlen_pairs_singletons_and_empty_requests() -> Result<()> {
    let d = Device::new_cuda(0)?;
    deepgemm::init(
        deepgemm::source_root().to_str().unwrap(),
        &std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into()),
    )?;
    if !matches!(
        deepgemm::device_info()?.arch()?,
        deepgemm::Arch::Sm100 | deepgemm::Arch::Sm120
    ) {
        return Ok(());
    }
    let (heads, dim, page, pages) = (16, 128, 64, 6);
    let ids = [17i32, 17, 4, 4, 4, 21, 36, 36];
    let rows = ids.len();
    let indices = Tensor::new(&ids, &d)?;
    let lens = [63i32, 131, 0, 0, 65, 0, 129, 180];
    let blocks = [
        [5i32, 1, 4],
        [5, 1, 4],
        [2, 5, 0],
        [2, 5, 0],
        [2, 5, 0],
        [0, 1, 2],
        [0, 3, 2],
        [0, 3, 2],
    ];
    let table = Tensor::new(&blocks, &d)?;
    let weights: Vec<_> = (0..rows)
        .flat_map(|r| std::iter::repeat_n((r + 1) as f32, heads))
        .collect();
    let weights = Tensor::from_vec(weights, (rows, heads), &d)?;
    let scales = Tensor::from_vec(vec![0x7f7f7f7fi32; rows * heads], (rows, 1, heads), &d)?;
    for fp4 in [false, true] {
        let bytes = if fp4 { dim / 2 } else { dim };
        let shape = (rows, 1, heads, bytes);
        let q = if fp4 {
            Tensor::from_vec(vec![0x22u8; rows * heads * bytes], shape, &d)?
        } else {
            Tensor::from_vec(
                vec![float8::F8E4M3::from_f32(1.0); rows * heads * bytes],
                shape,
                &d,
            )?
        };
        let mut fused = Vec::new();
        for p in 0..pages {
            for t in 0..page {
                let v = (p + t) % 3;
                fused.extend(std::iter::repeat_n(
                    if fp4 {
                        [0x22, 0x44, 0x66][v]
                    } else {
                        [0x38, 0x40, 0x48][v]
                    },
                    bytes,
                ));
            }
            for _ in 0..page {
                fused.extend(if fp4 {
                    0x7f7f7f7fi32.to_le_bytes()
                } else {
                    1.0f32.to_le_bytes()
                });
            }
        }
        let cache = Tensor::from_vec(fused, (pages, page, 1, bytes + 4), &d)?;
        for lengths in [lens, [0; 8]] {
            let ctx = Tensor::from_slice(&lengths, (rows, 1), &d)?;
            let plan = paged_mqa_logits_plan(&ctx, Some(&indices), page)?;
            let out = fp8_fp4_paged_mqa_logits(
                &q,
                fp4.then_some(&scales),
                &cache,
                &weights,
                &ctx,
                &table,
                &plan,
                Some(&indices),
                PagedMqaLogitsConfig::new(192),
            )?;
            for (r, result) in out.to_vec2::<f32>()?.iter().enumerate() {
                for (j, &v) in result.iter().take(lengths[r] as usize).enumerate() {
                    let phys = blocks[r][j / page] as usize;
                    let expected = (heads * dim * (r + 1) * (1 << ((phys + j % page) % 3))) as f32;
                    assert_eq!(v, expected, "fp4={fp4} row {r} column {j}");
                }
            }
        }
    }
    Ok(())
}
