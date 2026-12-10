use candle::{DType, Device, Tensor, Var};
use candle_deepgemm::{
    Result,
    deepgemm::{self, Arch},
    m_grouped_fp8_fp4_gemm_nt_contiguous, m_grouped_fp8_fp4_gemm_nt_contiguous_prepared_scales,
    m_grouped_fp8_fp4_gemm_nt_masked, m_grouped_fp8_fp4_gemm_nt_masked_prepared_scales,
    prepare_fp8_gemm_scale,
};

fn init_cuda(device: Device) -> Result<Device> {
    deepgemm::init(
        deepgemm::source_root().to_str().unwrap(),
        &std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into()),
    )?;
    Ok(device)
}

fn fp8_tensor(f32s: &[f32], shape: &[usize], device: &Device) -> Result<Tensor> {
    let data = f32s
        .iter()
        .map(|v| float8::F8E4M3::from_f32(*v))
        .collect::<Vec<_>>();
    Ok(Tensor::from_vec(data, shape, device)?)
}

#[test]
#[ignore = "requires a CUDA GPU and the DeepGEMM JIT toolchain"]
fn m_grouped_routing_and_scales_match_cpu() -> Result<()> {
    let dev = init_cuda(Device::new_cuda_with_stream(0)?)?;
    let arch = deepgemm::device_info()?.arch()?;
    let (groups, n) = (3usize, 136usize);
    for masked in [false, true] {
        let m = if masked { 256 } else { 512 };
        let total_m = if masked { groups * m } else { m };
        let ids: Vec<i32> = (0..m)
            .map(|r| match r {
                0..=4 => 2,
                256..=383 => 0,
                384..=473 => 1,
                _ => -1,
            })
            .collect();
        let counts = [0i32, 139, 1];
        let routing = if masked {
            Tensor::new(&counts, &dev)?
        } else {
            Tensor::from_slice(&ids, m, &dev)?
        };
        for (mixed, k, per_row) in [
            (false, 640usize, false),
            (false, 144, false),
            (false, 640, true),
            (true, 640, true),
        ] {
            let a_shape = if masked {
                vec![groups, m, k]
            } else {
                vec![m, k]
            };
            let av: Vec<f32> = (0..total_m * k)
                .map(|i| ((i / k + i % k * 3) % 7) as f32 - 3.)
                .collect();
            let a = fp8_tensor(&av, &a_shape, &dev)?;
            let ak = k.div_ceil(128);
            let sa: Vec<f32> = (0..total_m * ak)
                .map(|i| [0.5, 1., 2.][(i / (m * ak) + i / ak + i % ak) % 3])
                .collect();
            let sa_shape = if masked {
                vec![groups, m, ak]
            } else {
                vec![m, ak]
            };
            let a_scale = Tensor::from_slice(&sa, sa_shape.as_slice(), &dev)?;
            let weight_pattern = |g: usize, col: usize, kk: usize| (2 * g + col + kk % 29) % 4;
            let b = if mixed {
                // E2M1 nibbles, low nibble first, encode 0.5, 1.0, -1.5, and -2.0.
                let bits = [0x1, 0x2, 0xb, 0xc];
                let data = (0..groups * n * k / 2)
                    .map(|i| {
                        let r = i / (k / 2);
                        let kk = i % (k / 2) * 2;
                        bits[weight_pattern(r / n, r % n, kk)]
                            | (bits[weight_pattern(r / n, r % n, kk + 1)] << 4)
                    })
                    .collect::<Vec<u8>>();
                Tensor::from_vec(data, (groups, n, k / 2), &dev)?
            } else {
                let data = (0..groups * n * k)
                    .map(|i| weight_pattern(i / (n * k), i / k % n, i % k) as f32 - 1.)
                    .collect::<Vec<_>>();
                fp8_tensor(&data, &[groups, n, k], &dev)?
            };
            let gran_n = if per_row { 1 } else { 128 };
            let gran_k = if mixed { 32 } else { 128 };
            let (bn, bk) = (n.div_ceil(gran_n), k.div_ceil(gran_k));
            let sb: Vec<f32> = (0..groups * bn * bk)
                .map(|i| [0.25, 0.5, 1., 2.][(i / (bn * bk) + i / bk % bn + i % bk) % 4])
                .collect();
            let b_scale = Tensor::from_slice(&sb, (groups, bn, bk), &dev)?;
            let out = if masked {
                m_grouped_fp8_fp4_gemm_nt_masked(&a, &a_scale, &b, &b_scale, &routing)
            } else {
                m_grouped_fp8_fp4_gemm_nt_contiguous(&a, &a_scale, &b, &b_scale, &routing)
            };
            if mixed && arch == Arch::Sm90 {
                assert!(out.unwrap_err().to_string().contains("Blackwell"));
                continue;
            }
            if per_row && arch == Arch::Sm90 {
                assert!(out.unwrap_err().to_string().contains("scale shape"));
                continue;
            }
            let out = out?;
            assert_eq!(out.dtype(), DType::BF16);
            assert_eq!(
                out.dims(),
                if masked {
                    vec![groups, m, n]
                } else {
                    vec![m, n]
                }
            );
            let actual = out.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
            for row in 0..total_m {
                let expert = if masked {
                    if row % m >= counts[row / m] as usize {
                        continue;
                    }
                    row / m
                } else {
                    if ids[row] < 0 {
                        continue;
                    }
                    ids[row] as usize
                };
                for col in [0, 7, 63, 64, 127, 128, 135] {
                    let expected: f32 = (0..k)
                        .map(|kk| {
                            let idx = weight_pattern(expert, col, kk);
                            let weight = if mixed {
                                [0.5, 1., -1.5, -2.][idx]
                            } else {
                                idx as f32 - 1.
                            };
                            av[row * k + kk]
                                * sa[row * ak + kk / 128]
                                * weight
                                * sb[(expert * bn + col / gran_n) * bk + kk / gran_k]
                        })
                        .sum();
                    assert_eq!(
                        actual[row * n + col],
                        half::bf16::from_f32(expected).to_f32(),
                        "masked={masked} mixed={mixed} k={k} expert={expert} row={row} col={col}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA GPU and the DeepGEMM JIT toolchain"]
fn m_grouped_graph_reads_updated_routing() -> Result<()> {
    check_routing_replay(init_cuda(Device::new_cuda(0)?)?)?;
    let dev = init_cuda(Device::new_cuda_with_stream(0)?)?;
    let stream = dev.as_cuda_device()?.cuda_stream();
    // All tensors in this test belong to this one stream. Cross-stream event
    // tracking would make capture wait on events recorded outside the graph.
    unsafe { stream.context().disable_event_tracking() };
    check_routing_replay(dev)
}

fn check_routing_replay(dev: Device) -> Result<()> {
    use candle::cuda::cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
    let arch = deepgemm::device_info()?.arch()?;
    let (g, m, n, k) = (3, 128, 64, 128);
    let a = fp8_tensor(&vec![1.; g * m * k], &[g, m, k], &dev)?;
    let bv: Vec<f32> = (0..g * n * k).map(|i| (1 + i / (n * k)) as f32).collect();
    let b = fp8_tensor(&bv, &[g, n, k], &dev)?;
    let scale_type = if arch == Arch::Sm90 {
        deepgemm::DType::F32
    } else {
        deepgemm::DType::PackedUe8M0
    };
    let sa = prepare_fp8_gemm_scale(
        &Tensor::ones((g, m, 1), DType::F32, &dev)?,
        m,
        k,
        1,
        128,
        scale_type,
    )?;
    let sb = Tensor::ones((g, 1, 1), DType::F32, &dev)?;
    let sb = if arch == Arch::Sm90 {
        sb
    } else {
        prepare_fp8_gemm_scale(&sb, n, k, 128, 128, scale_type)?
    };
    let counts = Var::from_tensor(&Tensor::new(&[0i32, 0, 0], &dev)?)?;
    let ids = Var::from_tensor(&Tensor::zeros(m, DType::I32, &dev)?)?;
    let (rows, row_scales) = (a.get(0)?, sa.get(0)?);
    let run = || -> Result<_> {
        Ok((
            m_grouped_fp8_fp4_gemm_nt_masked_prepared_scales(&a, &sa, &b, &sb, &counts)?,
            m_grouped_fp8_fp4_gemm_nt_contiguous_prepared_scales(
                &rows,
                &row_scales,
                &b,
                &sb,
                &ids,
            )?,
        ))
    };
    run()?;
    let stream = dev.as_cuda_device()?.cuda_stream();
    stream.synchronize().unwrap();
    stream
        .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .unwrap();
    let out = run();
    let graph = stream
        .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
    let (out, routed_out) = out?;
    let graph = graph.unwrap().unwrap();
    for (live, expert) in [([0, 0, 0], 2i32), ([2, 0, 1], 0), ([-10, 2, 9999], 1)] {
        ids.set(&Tensor::full(expert, m, &dev)?)?;
        counts.set(&Tensor::new(&live, &dev)?)?;
        graph.launch().unwrap();
        let routed = routed_out
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        assert!(routed.iter().all(|&v| v == (expert + 1) as f32 * k as f32));
        let vals = out.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        for (e, count) in live.into_iter().enumerate() {
            if count <= 0 {
                assert_eq!(vals[e * m * n], 0.);
            } else {
                let last = (count as usize).min(m) - 1;
                assert_eq!(vals[(e * m + last) * n + n - 1], ((e + 1) * k) as f32);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA GPU and the DeepGEMM JIT toolchain"]
fn m_grouped_validates_expert_layouts_and_empty_batches() -> Result<()> {
    let dev = init_cuda(Device::new_cuda(0)?)?;
    let (g, m, n, k) = (2usize, 128usize, 32usize, 128usize);
    let b = fp8_tensor(&vec![1.; g * n * k], &[g, n, k], &dev)?;
    let sb = Tensor::ones((g, 1, 1), DType::F32, &dev)?;
    let a = fp8_tensor(&vec![1.; m * k], &[m, k], &dev)?;
    let sa = Tensor::ones((m, 1), DType::F32, &dev)?;
    let ids = Tensor::zeros(m, DType::I32, &dev)?;
    let run = |a: &Tensor, sa: &Tensor, b: &Tensor, sb: &Tensor, ids: &Tensor| {
        m_grouped_fp8_fp4_gemm_nt_contiguous(a, sa, b, sb, ids)
    };
    let a0 = a.narrow(0, 0, 0)?;
    let out = run(&a0, &sa.narrow(0, 0, 0)?, &b, &sb, &ids.narrow(0, 0, 0)?)?;
    assert_eq!(out.dims(), [0, n]);
    assert!(run(&a, &sa, &b, &sb, &ids.narrow(0, 0, 1)?).is_err());
    assert!(run(&a, &sa, &b, &sb, &ids.to_dtype(DType::F32)?).is_err());
    assert!(run(&a, &sa, &b, &sb.narrow(0, 0, 1)?, &ids).is_err());
    assert!(
        run(
            &a.narrow(0, 0, 127)?,
            &sa.narrow(0, 0, 127)?,
            &b,
            &sb,
            &ids.narrow(0, 0, 127)?
        )
        .is_err()
    );
    let padded = fp8_tensor(&vec![1.; g * (n + 8) * k], &[g, n + 8, k], &dev)?.narrow(1, 0, n)?;
    assert!(run(&a, &sa, &padded, &sb, &ids).is_err());
    let invalid_ids = Tensor::full(i32::MAX, m, &dev)?;
    run(&a, &sa, &b, &sb, &invalid_ids)?;
    let masked_a = fp8_tensor(&vec![1.; g * m * k], &[g, m, k], &dev)?;
    let masked_sa = Tensor::ones((g, m, 1), DType::F32, &dev)?;
    let counts = Tensor::zeros(g, DType::I32, &dev)?;
    let out = m_grouped_fp8_fp4_gemm_nt_masked(
        &masked_a.narrow(1, 0, 0)?.contiguous()?,
        &masked_sa.narrow(1, 0, 0)?.contiguous()?,
        &b,
        &sb,
        &counts,
    )?;
    assert_eq!(out.dims(), [g, 0, n]);
    assert!(m_grouped_fp8_fp4_gemm_nt_masked(&masked_a, &masked_sa, &b, &sb, &ids).is_err());
    dev.synchronize()?;
    Ok(())
}

#[test]
#[ignore = "requires a CUDA GPU and the DeepGEMM JIT toolchain"]
fn m_grouped_scale_preparation_pads_each_expert_independently() -> Result<()> {
    let dev = init_cuda(Device::new_cuda(0)?)?;
    let (g, mn, k) = (3usize, 5usize, 384usize);
    for gran_mn in [1usize, 2] {
        let rows = mn.div_ceil(gran_mn);
        let src = (0..g * rows * 3)
            .map(|i| (1u32 << (i % 5)) as f32)
            .collect::<Vec<_>>();
        let raw = Tensor::from_slice(&src, (g, rows, 3), &dev)?;
        let floats = prepare_fp8_gemm_scale(&raw, mn, k, gran_mn, 128, deepgemm::DType::F32)?;
        let packed =
            prepare_fp8_gemm_scale(&raw, mn, k, gran_mn, 128, deepgemm::DType::PackedUe8M0)?;
        assert_eq!(floats.stride(), &[24, 1, 8]);
        assert_eq!(packed.stride(), &[8, 1, 8]);
        let floats = floats.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        let packed = packed.contiguous()?.flatten_all()?.to_vec1::<i32>()?;
        for e in 0..g {
            for row in 0..mn {
                let base = (e * rows + row / gran_mn) * 3;
                let values = &src[base..base + 3];
                let offset = (e * mn + row) * 3;
                assert_eq!(&floats[offset..offset + 3], values);
                let word = values
                    .iter()
                    .enumerate()
                    .fold(0u32, |p, (i, v)| p | ((v.to_bits() >> 23) << (8 * i)));
                assert_eq!(packed[e * mn + row] as u32, word);
            }
        }
    }
    Ok(())
}
