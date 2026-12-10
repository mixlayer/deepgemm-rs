# deepgemm-rs

Work-in-progress Rust and Candle bindings for [DeepSeek DeepGEMM](https://github.com/deepseek-ai/DeepGEMM).

This project bundles [SGLang's DeepGEMM fork](https://github.com/sgl-project/DeepGEMM), pinned to [v0.2.9](https://github.com/sgl-project/DeepGEMM/tree/v0.2.9) (`d66c3ada7739c496c23638f93e0b3b3ec761adf0`). The native binding remains PyTorch-free and uses its own CUDA JIT runtime.

### Crates

- `crates/deepgemm-sys`: C ABI, C++ runtime shim, DeepGEMM source discovery, CUDA driver/JIT integration.
- `crates/deepgemm`: Candle-independent Rust validation, layout calculators, launch descriptors, and error handling.
- `crates/candle-deepgemm`: Candle CUDA tensor integration and ergonomic tensor-returning APIs.

## DeepGEMM

DeepGEMM is DeepSeek's CUDA kernel library for modern LLM primitives. Upstream covers FP8/FP4/BF16 GEMMs, grouped GEMMs, Mega MoE, HyperConnection, and attention/indexer kernels. Unlike a conventional Rust crate that links precompiled CUDA objects, DeepGEMM is built around runtime code generation: it emits specialized CUDA/C++ source for the concrete operation, shape, dtype, and GPU architecture, compiles it with the CUDA toolchain, loads it through the CUDA driver API, and caches the result.

The upstream design matters for bindings because kernel selection is not just a Rust enum. It depends on the active CUDA device, SM architecture, tensor-map descriptors, shared-memory sizing, dtype combinations, and template parameters that are materialized into generated CUDA source.

### JIT Compilation Model

DeepGEMM uses JIT compilation so it can specialize kernels for the exact runtime case instead of shipping a large matrix of precompiled kernels.

This has a few practical consequences:

- First launch for a new kernel configuration may compile CUDA code.
- Later launches reuse the compiled kernel from the DeepGEMM cache.
- The runtime needs a readable DeepGEMM source checkout because generated kernels include upstream headers.
- The runtime needs a CUDA toolkit compiler, not only the CUDA driver.
- Kernel dispatch must happen close to the C++/CUDA layer, where generated source, TMA descriptors, and launch attributes are assembled.

In this wrapper, Rust does not reimplement DeepGEMM's JIT. The C++ shim in `deepgemm-sys` generates the same style of specialized wrapper source, invokes the CUDA compiler, loads the resulting CUDA library with the driver API, and launches the selected kernel on a caller-provided stream.

By default the JIT cache is:

```text
$HOME/.deepgemm_rs
```

Set `DG_JIT_CACHE_DIR` to override it.

## CUDA Toolchain Integration

There are two separate CUDA requirements:

- Build time: Cargo compiles a small C++ shim and needs CUDA headers such as `cuda.h`.
- Runtime: DeepGEMM JIT compilation needs a CUDA toolkit with `nvcc`.

`deepgemm-sys` discovers CUDA headers from:

1. `CUDA_HOME`
2. `CUDA_PATH`
3. `/usr/local/cuda`

It checks both `include/` and `targets/*/include/`.

The runtime compiler path is discovered from the configured CUDA home. Use `CUDA_HOME` or `CUDA_PATH` if the toolkit is not installed at `/usr/local/cuda`.

Recommended CUDA versions follow upstream DeepGEMM:

- SM90 and SM100: CUDA 12.9 or newer.
- SM120 and SM121: CUDA toolkit with support for the `sm_120f` family target (validated with CUDA 13.0).

## DeepGEMM Source Checkout

The default source root is the vendored submodule:

```text
crates/deepgemm-sys/vendor/DeepGEMM
```

Initialize it with nested submodules:

```bash
git submodule update --init --recursive
```

To develop against another checkout of the **same compatible SGLang DeepGEMM revision**:

```bash
DEEPGEMM_ROOT=/path/to/DeepGEMM cargo check --workspace
```

The build script validates the required DeepGEMM headers plus nested CUTLASS and DeepJIT submodules. The runtime source tree must match the build-time kernel ABI. Clear the JIT cache or use a fresh `DG_JIT_CACHE_DIR` when experimenting with modified headers. The new release uses a different cache key from the old DeepSeek pin.

## Runtime Controls

The `deepgemm` crate exposes:

- `deepgemm::device_info()`
- `deepgemm::num_sms()`
- `deepgemm::set_num_sms(...)`
- `deepgemm::set_pdl(...)`
- `deepgemm::init(...)`

The wrapper also honors `DG_JIT_CACHE_DIR` for compiled-kernel caching.

## API Layers

### `deepgemm-sys`

This is the raw C ABI layer. It exposes status codes, FFI structs, and native functions. It is intentionally pointer-based and does not know about Candle or PyTorch.

### `deepgemm`

This layer validates explicit tensor specs:

- dtype
- rank
- shape
- element strides
- output layout and padded row stride
- architecture constraints

It takes raw CUDA pointers in `TensorArg` / `TensorOut`, computes required layouts, and forwards launches to the C ABI.

### `candle-deepgemm`

This layer accepts Candle CUDA tensors, extracts stream-safe CUDA pointers, maps Candle dtypes into DeepGEMM dtypes, allocates padded output tensors, and returns logical Candle views.

## Kernel Status

| Kernel surface | SM90 | SM100 | SM120/SM121 | Notes |
| --- | --- | --- | --- | --- |
| Dense BF16 GEMM NT | Implemented | Implemented | Implemented | BF16 inputs and output, FP32 accumulation |
| Dense FP8 GEMM NT | Implemented | Implemented | Implemented | SM100/SM12x use packed UE8M0 scales |
| Dense FP8 × MXFP4 GEMM NT | Unsupported | Implemented | Implemented | Packed E2M1 weights, per-32 K UE8M0 scales |
| M-grouped FP8 GEMM NT | Implemented | Implemented | Implemented | Contiguous routed rows and per-expert masked batches |
| M-grouped FP8 × MXFP4 GEMM NT | Unsupported | Implemented | Implemented | Same routing layouts with packed E2M1 expert weights |
| Dense FP8 MQA logits | Implemented | Implemented | Implemented | Legacy attention contract |
| Dense FP4 MQA logits | Rejected | Implemented | Implemented | SM12x requires head dimension 128 |
| Paged MQA metadata | Implemented | Implemented | Implemented | SM12x uses 64-token pages, fixed `next_n` of 1 or 2 |
| Paged FP8 MQA logits | Implemented | Implemented | Implemented | Matching legacy metadata and logits kernels |
| Paged FP4 MQA logits | Rejected | Implemented | Implemented | SM12x requires head dimension 128 |
| Other GEMMs, Mega MoE, HyperConnection | Not bound | Not bound | Not bound | Available upstream where supported |

All implemented operations are exposed through the safe Rust and Candle APIs.
SM12x dense and paged MQA support 16, 32, or 64 heads, FP32 weights, and FP32 or BF16 logits. FP8 head dimensions are 32, 64, or 128. SM12x paged MQA currently supports fixed-length requests only. SM12x dense FP8 GEMM selects tiles and pipeline depth using the fork's dense NT heuristics, swaps FP8 operands for small-M decode, and uses split-K when the selected plan benefits from it. The Candle API allocates scratch on the launch stream; low-level Rust callers can query `fp8_fp4_gemm_nt_workspace_elements` and supply FP32 scratch to `fp8_fp4_gemm_nt` (without scratch, split-K is disabled).

For dense FP8 × MXFP4 GEMM on SM100/SM12x, `candle_deepgemm::fp8_fp4_gemm_nt` accepts FP8 A `[m, k]` and packed E2M1 U8 B `[n, k/2]`, with `k` divisible by 128. FP32 scales must represent UE8M0-compatible powers of two, with one scale per 128 logical K elements for A and per 32 for B. Use `fp8_fp4_gemm_nt_prepared_scales` when reusing prepared scales. This is the MXFP4 format, not NVFP4.

### Dense BF16 GEMM

On SM90, SM100, SM120 and SM121, `candle_deepgemm::bf16_gemm_nt(&a, &weight)` computes `A[m,k] @ weight[n,k].T` and returns a contiguous BF16 tensor shaped `[m,n]`. Pass row-major BF16 inputs on the current CUDA device. N and K must be positive multiples of eight and the data pointers must be 16-byte aligned. M can be zero or end in a partial tile. This entry point selects the fork's custom kernel and requires no scales or scratch.

### Grouped expert GEMM

Use `m_grouped_fp8_fp4_gemm_nt_contiguous` for FP8 activations `[m, k]` already arranged by expert. Each 128-row block contains one expert’s live rows followed by optional padding. Supply a contiguous I32 vector of `m` expert IDs with `-1` for padding. Use `m_grouped_fp8_fp4_gemm_nt_masked` for activations `[experts, capacity, k]` and a CUDA I32 vector holding the live row count for each expert. Both layouts use a multiple of 128 for the stored row count or capacity. Output has the same leading dimensions as the activations and ends in `n` BF16 values. Consume only live rows.

Stack FP8 weights as `[experts, n, k]` or Blackwell MXFP4 weights as `[experts, n, k/2]`. The raw-scale APIs use the dense scale recipes per expert. On Blackwell, `prepare_fp8_gemm_scale` can pack all experts’ weight scales in one launch. Keep that tensor and use the corresponding `_prepared_scales` entry point on subsequent batches. Hopper takes the original FP32 block weight scales and transformed FP32 activation scales.

## Development

Common checks:

```bash
cargo fmt --all --check
cargo check --workspace
cargo test --workspace
# Numerical GPU tests (run serially; requires CUDA and nvcc)
cargo test -p candle-deepgemm -- --ignored --test-threads=1
```

Useful environment variables:

```bash
CUDA_HOME=/usr/local/cuda
DEEPGEMM_ROOT=/path/to/DeepGEMM
DG_JIT_CACHE_DIR=/tmp/deepgemm-rs-cache
```
