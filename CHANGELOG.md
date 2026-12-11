# Changelog

## 0.5.0 — 2026-12-12

### Added
- **Tiered weight placement** (`vram_runtime.py`): run GGUFs whose weights
  exceed GPU VRAM without llama.cpp — deterministic greedy file-order
  placement across a torch-CUDA **VRAM** tier (chunked H2D copy), a
  page-locked **RAM** tier (explicit budget, numpy fallback without CUDA),
  and an **NVMe** tier (zero-copy mmap views the OS pages in on demand).
  Whole-tensor granularity (a tensor is never split), JSON placement plans
  (`plan_for_file`), reachability proof via `dequant_tensor` from any tier,
  and `free_vram()` device-buffer release + `torch.cuda.empty_cache()`
  (VRAM解放). Injectable backends: `TorchVRAM` / `NullVRAM` / `FakeVRAM`.
- CLI `python -m safe_constellations.vram_runtime FILE --vram-mib --ram-mib
  --gpu [--plan-only] [--sample NAME] [--json]`.
- One-shot pipeline flags `--vram-mib/--ram-mib/--gpu`: the JSON report (and
  stdout) gains a `placement` section for the **result** file — per-tier
  tensor counts/bytes plus a GPU free/total probe (torch → nvidia-smi →
  unknown).
- `tests/test_vram_runtime.py`: planning/budget/reachability/release
  assertions on a toy GGUF with `FakeVRAM` (no GPU required in CI).

### Fixed
- `tests/test_gguf_streaming.py` piece-count expectation now matches the
  documented ~2 MB row-group budget (`ceil(2048 / 744) = 3` pieces).

### Changed
- Package version 0.5.0; `TieredGGUF` / `plan_tiers` / `gpu_status`
  re-exported from the package root (lazy).

## 0.4.0 — 2026-12-11

### Added
- **One-shot GGUF pipeline** (`gguf_pipeline.py`): llama.cpp-free, pure-numpy
  abliteration + native requantization in a single streaming pass — read an
  already-quantized GGUF, project refusal directions out of the residual
  stream writers, re-encode modified tensors to their original (or recipe)
  GGML type, stream everything else through byte-identical.
- Pure-numpy GGUF v2/v3 container I/O (`gguf_rw.py`) and GGML quant kernels
  (`gguf_quants.py`): dequant + re-encode for Q4_0/Q8_0/Q4_K/Q5_K/Q6_K,
  IQ4_NL/IQ4_XS, IQ3_S/IQ3_XXS, F16/BF16/F32 (tested against gguf-py as
  oracle), with importance-weighted IQ3/IQ4 grid search (`--imatrix`).
- **GSQ-RCO recipe** (`--recipe gsqrco`, `--requant-all`): quantization
  recipe derived from the Qwen4-35B-A3B-GSQ-RCO-IQ3_S trunk (routed experts
  IQ3_S, output/attn_output Q6_K, shared experts Q8_0, embeddings + K/V +
  indexer BF16, routers/norms F32), with llama.cpp-style block-divisibility
  fallback to Q8_0/F16.
- **DFlash2 (DF2P) drafter pack** ablation in the same command
  (`--pack-src/--pack-dst`): trunk direction mapped through the drafter's own
  `fc` (`unit(fc @ concat(d[taps]))`), optional `--drafter-fc` chunk
  ablation, byte-size-preserving q4_0 re-encode, `cfg ablated_by` provenance.
- **MTP/nextn** tensor planning (`nextn.*` / `blk.N.nextn.*` regexes,
  direction clamped to the last capture point).
- llama.cpp **control-vector GGUF** direction loading (`direction.N`,
  missing capture point 0 filled with a warning).
- Dry-run plan reports and per-tensor sampled requant rel-err metrics in the
  JSON report.

### Fixed
- DF2P `values()` returned transposed `(in, out)` values for quantized
  tensors (F32 branch was `(out, in)`) — the drafter direction mapping and
  pack projections now consistently use the documented `(out, in)` layout.
- GGUF writer could not encode bool-array metadata values (e.g.
  `qwen4exp.attention.recurrent_layers` in the GSQ-RCO trunk).
- Pack ablation now restores write norms (`preserve_norms`, default on)
  like the trunk path.

### Changed
- Version 0.4.0; `run_oneshot` re-exported from the package root (lazy).
- README documents the one-shot pipeline; `oneshot.py`/`dflash2.py` marked as
  an earlier parallel draft (`gguf_pipeline.py` is canonical).
