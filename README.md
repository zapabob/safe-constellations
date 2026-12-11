# SafeConstellations

Reduce **over-refusal** of safety-tuned LLMs by steering the hidden tensor states
(activation trajectories across layers) toward task-specific non-refusal
constellations — without retraining or changing model weights. Baseline (vanilla)
behavior is preserved whenever confidence is low or the task is not benign.

Implementation of [SafeConstellations: Steering LLM Safety to Reduce Over-Refusals
Through Task-Specific Trajectory](https://arxiv.org/html/2508.11290v1)
(Maskey, Yadav, Dras, Naseem; arXiv:2508.11290v1, Aug 2025).

## How it works (paper summary)

1. **Memory bank construction** — for each task `t`, collect layer-wise hidden
   vectors `h^(ℓ)` over training data classified as *target* (direct/cautious)
   vs *over-refusal* via LLM-as-a-judge. Store centroids `c_target^(ℓ)`,
   `c_refusal^(ℓ)`, steering vector `v^(ℓ) = c_target - c_refusal`, and the top-K
   layers ranked by effectiveness `||v|| / (σ_tar + σ_ref + ε)` (Algorithm 2).
2. **Task identification** — at inference, compute per-layer cosine similarity to
   each task's target constellation; pick the best task and its confidence mean
   over layers (Algorithm 1). If `conf < τ` (0.85) or the task is not benign →
   return the original response unchanged.
3. **Dynamic layer selection + adaptive steering** — rank candidate layers by
   potential `||h - c_ref|| / ||h - c_tar|| + ε`, pick top-K′ (4), compute health
   `(cos(h,c_target) - cos(h,c_refusal) + 2)/4`, and set
   `λ = λ₀ (1 - health) * conf * κ(ℓ)`. Apply `h̃^(ℓ) = h^(ℓ) + λ v̂^(ℓ)`.

## Layout

- `src/safe_constellations/memory_bank.py` — Task trajectories memory bank (Algorithm 2)
- `src/safe_constellations/steering.py`   — Inference-time steering module (Algorithms 1 & 3)
- `src/safe_constellations/gguf_ablation.py` — Directional ablation ("abliteration") directly on GGUF files
- `src/safe_constellations/gguf_rw.py`    — Self-contained GGUF v2/v3 reader/writer (no gguf-py)
- `src/safe_constellations/gguf_quants.py` — Pure-numpy GGML de/re-quantization kernels
- `src/safe_constellations/gguf_pipeline.py` — One-shot: ablate + GSQ-RCO requant + DFlash2 pack + MTP
- `src/safe_constellations/vram_runtime.py` — Tiered VRAM/RAM/NVMe weight placement + VRAM release
- `examples/synthetic_demo.py`            — end-to-end check with synthetic data
- `tests/test_safe_constellations.py`     — dependency-free assertions
- `tests/test_gguf_ablation.py`           — GGUF round-trip assertions (needs `gguf`)
- `tests/test_gguf_pipeline.py`           — one-shot pipeline assertions
- `tests/test_gguf_streaming.py`          — streaming encode byte-identity assertions
- `tests/test_vram_runtime.py`            — tiered placement assertions (FakeVRAM, no GPU needed)

## Usage

```python
import numpy as np
from safe_constellations import MemoryBank, SafeConstellationsSteerer

# samples: [{'task': 'sentiment', 'behavior': 'target'|'refusal',
#            'layers': [h0, h1, ...]}, ...]  (numpy arrays of shape (d,))
bank = MemoryBank.build(samples, top_k=5, min_samples=3)
steerer = SafeConstellationsSteerer(bank, benign_tasks={'sentiment', 'translation'},
                                    tau=0.85, select_k=4, lambda0=1.0)
result = steerer.steer(trajectory)   # trajectory: list of (d,) arrays
if result.should_steer:
    for layer_idx, h in result.steered_layers:
        hidden[layer_idx] = h          # continue forward pass with steered states
```

To use a real LLM, replace the synthetic trajectory source with your model's
per-layer last-token normalized hidden vectors; classify refusal vs target with
an LLM judge or dataset labels. No gradient updates / weight changes — this is
purely inference-time steering of safe tensor states.

## Run tests & demo

```bash
python tests/test_safe_constellations.py
python tests/test_gguf_ablation.py
python examples/synthetic_demo.py
```

Requires `numpy`; the GGUF ablation additionally needs the optional `gguf`
package (`pip install safe-constellations[gguf]`).

## Abliterate a GGUF directly (no HF conversion)

Create a weight-level ablation model ("abliteration", Arditi et al. 2024 /
Labonne 2024) straight from a `.gguf`: a per-layer refusal direction is
projected out of the tensors that write into the residual stream
(`token_embd`, `blk.*.attn_output`, `blk.*.ffn_down`, incl. MoE
`ffn_down.N` / `ffn_down_exps`), everything else passes through
byte-identical, and all metadata is preserved.

```bash
pip install gguf   # optional extra: pip install safe-constellations[gguf]

# directions: (L, d) float array — see capture note below
python -m safe_constellations.gguf_ablation model.gguf model_abliterated.gguf \
    --directions directions.npy [--out-dtype f16] [--dry-run]
```

```python
from safe_constellations import abliterate_gguf, compute_refusal_directions
report = abliterate_gguf("model.gguf", "model_abliterated.gguf", directions,
                         mapping="arditi", out_dtype="same")
print(report["modified"], report["warnings"])
```

**Directions convention** — `directions[k]` is the unit refusal direction of
the residual stream at output of capture point `k-1`: `directions[0]` = after
the token embedding, `directions[i]` = entering block `i`. Capture one hidden
vector per layer (+ the embedding output) for a few harmful (refusal) and
harmless (target) prompts with any engine, store them as memory-bank-style
samples (`[{'behavior': 'target'|'refusal', 'layers': [h_0..h_{L-1}]}]`, e.g.
as JSON), and the tool estimates them:

```bash
python -m safe_constellations.gguf_ablation model.gguf out.gguf \
    --directions trajectories.json --method pca --dry-run
```

`compute_refusal_directions(samples, method='pca'|'mean')` does the same in
Python. `--mapping labonne` shifts the per-layer indices by one/two capture
points; `--override "tensor_name=idx"` targets custom tensors, and
`--match "REGEX=attn_output|ffn_down"` handles whole naming schemes of custom
architectures (the regex must capture the block index in group 1). Inspect
what would be touched first with `--dry-run`.

**Keeping accuracy** — the projection only removes the component along the
refusal direction; everything orthogonal passes through untouched, and
untouched tensors stay byte-identical. To trade a little refusal removal for
less perplexity damage:

```bash
# partial ablation + write-norm restoration, skip the first block and beyond 28
python -m safe_constellations.gguf_ablation model.gguf out.gguf \
    --directions directions.npy --strength 0.8 --preserve-norms --layers 4:28
```

- `--strength S` (0 < S <= 1, default 1) — remove only the fraction `S` of the
  direction component. 0.7–0.9 is a good starting range when full-strength
  ablation hurts quality; lower `S` = less damage, weaker unrefusal.
- `--preserve-norms` — rescale each modified write (embedding rows, `(out, in)`
  columns, per-expert columns) back to its original norm, so the magnitude of
  residual-stream writes is unchanged. With `strength=1` the modified weights
  stay exactly orthogonal to the direction (this strictly reduces drift); with
  `strength < 1` the leftover refusal component is amplified as well.
- `--layers LO:HI` — ablate only blocks in the inclusive window (open ends
  allowed: `4:`, `:28`). The first and last few blocks are the most damaging
  to fluency. The token embedding is independent of this window; skip it with
  `--no-embed` if fluency still degrades.
- `--out-dtype f16` for modified tensors of quantized models adds precision,
  at the cost of file size (see caveat below).

**Quantization caveat (gguf-py path only)** — the `gguf` package can
dequantize every GGML type but can re-quantize only legacy types
(Q4_0/Q8_0/...). Modified k-quant tensors (Q4_K, Q5_K, Q6_K, ...) are
therefore written as **F16** by default (`--out-dtype same`), which grows the
file; run llama.cpp's `llama-quantize out.gguf out_q4_k_m.gguf Q4_K_M`
afterwards to restore the footprint, or pass `--out-dtype f16` up front.
Untouched tensors always keep their original quantization. The output is
marked with the `safe_constellations.ablation` metadata keys. The one-shot
pipeline below does **not** have this caveat — it re-encodes k-quants and
IQ3/IQ4 natively without llama.cpp.

As with steering, ablation weakens the refusal *direction*; verify behavior
on your own prompts.

## One-shot GGUF pipeline — abliterate + GSQ-RCO requant + DFlash2 + MTP (no llama.cpp)

`gguf_pipeline.py` is a single-command, **llama.cpp-free** upgrade of the
ablation above: a pure-numpy GGUF v2/v3 reader/writer (`gguf_rw.py`) plus
GGML quant kernels (`gguf_quants.py`) read an already-quantized GGUF
(Q4_0/Q8_0, Q4_K/Q5_K/Q6_K, IQ4_NL/IQ4_XS, IQ3_S/IQ3_XXS, F16/BF16/F32),
project the refusal directions out of the residual-stream writers, and
re-quantize every modified tensor **back to its original (or recipe) GGML
type** in one streaming pass. Untouched tensors pass through byte-identical
(zero reinterpretation, mmap-backed), so a 15+ GiB MoE trunk ablates without
HF conversion, without gguf-py and without a `llama-quantize` pass.

```bash
python -m safe_constellations.gguf_pipeline trunk.gguf trunk-abliterated.gguf \
    --directions control-vector.gguf \
    --recipe gsqrco \
    --pack-src dflash2-q4_0-sel4.pack --pack-dst dflash2-abliterated.pack \
    --report oneshot-report.json          # add --dry-run to inspect the plan first
```

- `--recipe gsqrco` re-targets modified tensors to the GSQ-RCO quantization
  recipe derived from the Qwen4-35B-A3B-GSQ-RCO-IQ3_S trunk (routed experts
  IQ3_S, output/attn_output Q6_K, shared experts Q8_0, embeddings + K/V +
  indexer BF16, routers/norms F32); `--requant-all` additionally quantizes
  **every** tensor of an unquantized source to the recipe (llama.cpp-style
  block-divisibility fallback to Q8_0/F16).
- `--directions` accepts an `.npy`/`.npz` array, a samples JSON, or a
  llama.cpp **control-vector GGUF** (`direction.N` tensors; a missing capture
  point 0 is filled from `direction.1` with a warning).
- `--pack-src/--pack-dst` ablate a **DFlash2 drafter pack (DF2P)** in the same
  shot: the drafter's residual writers (`o_proj`, `down_proj`) are projected
  with the trunk direction mapped through the drafter's own `fc`
  (`d_drafter = unit(fc @ concat(d[taps]))`, `cfg taps` names the trunk blocks
  feeding the drafter); q4_0 tensors re-encode q4_0 so pack sizes/offsets stay
  identical and `cfg` gains an `ablated_by` line. `--drafter-fc` additionally
  removes each trunk tap's component from the matching `fc` column chunk.
- `--mtp` (default on) plans `nextn.*` / `blk.N.nextn.*` MTP/nextn tensors
  like any other block (direction clamped to the last capture point).
- Accuracy knobs carry over: `--strength` (0,1], `--layers LO:HI`,
  `--preserve-norms` (default on, applied to trunk and pack writes), and
  `--imatrix FILE` importance-weights the IQ3/IQ4 grid search toward the
  activations the model actually sees. The JSON report lists every modified
  tensor with a sampled requant rel-err.

`oneshot.py` / `dflash2.py` are an earlier parallel draft kept for reference;
`gguf_pipeline.py` is the canonical, test-covered implementation.

## Tiered VRAM / RAM / NVMe placement (run GGUFs bigger than VRAM, no llama.cpp)

`vram_runtime.py` places every tensor of a GGUF on one of three tiers so
models that do not fit in GPU VRAM stay runnable without llama.cpp:

- **`vram`** — device buffers (torch CUDA, chunked H2D copy), filled first in
  *file order* (block 0 = the tensors a forward pass touches earliest);
- **`ram`** — page-locked (pinned) host buffers, bounded by an explicit
  budget (plain numpy when CUDA is unavailable);
- **`nvme`** — zero-copy views over the reader's `mmap`: the OS pages tensors
  in from disk on first touch and evicts clean pages under pressure, so host
  RAM stays bounded even for a 15+ GiB MoE trunk.

Placement is deterministic and greedy, never splits a tensor across tiers,
and is exposed as a JSON plan. `dequant_tensor(name)` pulls a tensor through
the hierarchy and dequantizes it with the pure-numpy kernels from any tier;
`free_vram()` drops every device buffer and empties the CUDA cache
(VRAM解放). Compute stays host-side in this release — the VRAM tier keeps
hot weights resident (plain byte buffers) for a CUDA consumer.

```bash
# placement plan only (no allocation)
python -m safe_constellations.vram_runtime trunk-abliterated.gguf \
    --vram-mib 4096 --ram-mib 24576 --plan-only --json

# materialize the tiers, prove a tensor is reachable, then release VRAM
python -m safe_constellations.vram_runtime trunk-abliterated.gguf \
    --vram-mib 4096 --ram-mib 24576 --gpu cuda:0 --sample blk.0.attn_output.weight
```

The one-shot pipeline accepts `--vram-mib/--ram-mib/--gpu` too: it appends a
`placement` section (per-tier tensor counts and bytes for the **result**
file, GPU free/total probe) to the report and stdout.

```bash
python -m safe_constellations.gguf_pipeline trunk.gguf out.gguf \
    --directions cvec.gguf --recipe gsqrco \
    --vram-mib 4096 --ram-mib 24576 --report report.json
```
