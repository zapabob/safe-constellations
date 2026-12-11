"""One-shot GGUF pipeline — abliterate + GSQ-RCO requantize + DFlash2 pack + MTP.

Pure numpy: uses ``gguf_rw`` (self-contained GGUF v2/v3 container I/O) and
``gguf_quants`` (dequantize / requantize kernels) only. No gguf-py, no
llama.cpp, no HF conversion. One command reads a GGUF, applies directional
ablation ("abliteration") to the tensors that write into the residual stream,
re-quantizes every modified tensor back to its original GGML type (or a
GSQ-RCO recipe type), streams everything else through byte-identical, and
writes a finished GGUF.

Accuracy retention
------------------
* untouched tensors are copied with zero reinterpretation (byte-identical,
  zero-copy streaming from the source mmap);
* tensors whose target type equals their current type pass through untouched
  even in ``--requant-all`` mode (no requantization loss at all);
* modified tensors keep their original quantization type when an encoder
  exists (Q4_0/Q8_0/BF16/F16/F32, Q4_K/Q5_K/Q6_K, IQ4_NL/IQ4_XS, IQ3_S/
  IQ3_XXS) so the GSQ-RCO footprint survives without a llama-quantize pass;
* optional ``--imatrix FILE`` (llama.cpp imatrix GGUF) importance-weights the
  IQ3/IQ4 grid search toward the activations the model actually sees;
* the classic accuracy knobs carry over from gguf_ablation: ``strength``,
  ``layer_range``, ``preserve_norms`` (default on), ``mapping``.

MTP / nextn
-----------
Tensors of multi-token-prediction layers are planned like any other block:
``blk.{N}.attn_output`` / ``blk.{N}.ffn_down*`` for ``N >= block_count - 1``
match the standard regex already; ``nextn.{N}.*`` / ``blk.{N}.nextn.*``
variants are added as regex overrides when ``--mtp`` (default on). Their
direction index is clamped to the last capture point, matching the
``min(k, last)`` rule of :func:`gguf_ablation.plan_ablation`. The
``nextn_predict_layers`` KV (when present) is passed through untouched.

DFlash2 (DF2P drafter packs)
----------------------------
``--pack-src X.pack --pack-dst Y.pack`` ablates the DFlash2 drafter in the
same one-shot run so the drafter stays consistent with the ablated trunk
(speculative-decode acceptance survives a trunk ablation only if the drafter
sees the same residual distribution). The DF2P container is parsed directly:
``DF2P`` magic, u32 version, u32 header length, a ``cfg <key> <value>`` /
``t <name> <dtype> <ne0> <ne1> <offset> <nbytes>`` text table, then a raw
payload region. The drafter's residual-writing tensors (``self_attn.o_proj``,
``mlp.down_proj`` by default) are projected with the trunk direction mapped
through the drafter's own ``fc`` projection:
``d_drafter = unit(fc @ concat(d[tap_1..tap_m]))`` where ``cfg taps`` names
the trunk blocks feeding the drafter. ``--drafter-fc`` additionally removes
each trunk tap's refusal component from the matching 2048-wide column chunk
of ``fc`` (embed convention). Everything else passes through; q4_0 tensors
are re-encoded q4_0 so sizes/offsets stay identical.
"""
from __future__ import annotations

import json
import os
import re
import struct
import sys
from collections import deque
from pathlib import Path

import numpy as np

from .gguf_ablation import (
    EPS,
    _dot_cols,
    _dot_rows,
    _orthogonalize,
    _unit,
    compute_refusal_directions,
    parse_layer_range,
    plan_ablation,
)
from .gguf_quants import (
    BF16, F16, F32, Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, IQ3_XXS, IQ3_S, IQ4_NL,
    IQ4_XS,
    BLOCK_ELEMS, TYPE_SIZE,
    dequant_blocks, dequant_raw,
    quantize_bf16, quantize_f16, quantize_iq3_s, quantize_iq3_xxs,
    quantize_iq4_nl, quantize_iq4_xs, quantize_q4_0, quantize_q4_k,
    quantize_q5_k, quantize_q6_k, quantize_q8_0,
)
from .gguf_rw import (
    GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_0,
    GGUF_MAGIC, KV_ARRAY, KV_BOOL, KV_FLOAT32, KV_STRING, KV_UINT32,
    GGUFReader, GGUFWriter, ggml_type_name,
)

__all__ = ["run_oneshot", "load_directions_any", "load_importance",
           "recipe_type_for", "DF2P_PACK", "main"]

# ggml type ids mirrored from gguf_rw
Q4_1, Q5_0, Q5_1 = 3, 6, 7
Q2_K, Q3_K = 10, 11
IQ2_XXS, IQ2_XS, IQ1_S = 16, 17, 19
IQ2_S, IQ1_M = 22, 29

_PIPELINE_VERSION = "0.5.0"
_ENCODE_CHUNK = 8192          # 256-elem blocks per encoder call (plain/32)
_ENC_256_SERIAL = 1024        # 256-family serial chunks (~150 MB scratch)
_POOL_TASK_BLOCKS = 2048      # 256-family blocks per pool task (~2 MB)
_POOL_WINDOW = 24             # in-flight pool tasks (bounded memory)
_METRIC_BLOCKS = 4096         # blocks sampled for the requant error metric

# quant types we can dequantize + re-encode with gguf_quants
_ENC_32 = {Q4_0: quantize_q4_0, Q8_0: quantize_q8_0, IQ4_NL: quantize_iq4_nl}
_ENC_256 = {Q4_K: quantize_q4_k, Q5_K: quantize_q5_k, Q6_K: quantize_q6_k,
            IQ4_XS: quantize_iq4_xs, IQ3_S: quantize_iq3_s,
            IQ3_XXS: quantize_iq3_xxs}
_ENC_PLAIN = {F32: None, F16: quantize_f16, BF16: quantize_bf16}
_DEQUANTABLE = set(_ENC_32) | set(_ENC_256) | set(_ENC_PLAIN)

# IQ-grid types whose encoder honors importance weights
_WEIGHTED = {IQ3_S, IQ3_XXS}

# fallback when a modified tensor's original type has no encoder
_FALLBACK = {IQ2_XXS: IQ3_XXS, IQ2_XS: IQ3_XXS, IQ2_S: IQ3_XXS,
             IQ1_S: IQ3_XXS, IQ1_M: IQ3_XXS}

# elements per block for quant targets (divisibility check, llama.cpp-style
# fallback: a tensor whose element count is not divisible by the target block
# size is re-targeted to Q8_0 (then F16) instead of raising)
_REQ_BS = {Q4_0: 32, Q8_0: 32, IQ4_NL: 32, Q4_K: 256, Q5_K: 256, Q6_K: 256,
           IQ4_XS: 256, IQ3_S: 256, IQ3_XXS: 256}

# GSQ-RCO recipe: role-family regex (first match wins) -> ggml type.
# Derived from the Qwen4-35B-A3B GSQ-RCO-IQ3_S trunk: routed experts at
# ~3-bit grid quants, shared experts / hyper-connections at Q8_0, output at
# Q6_K, embeddings + K/V + indexer + PLE at BF16, routers and norms at F32.
_GSQRCO_RECIPE = (
    (r"^(?:token_embd)\.weight$", BF16),
    (r"^output\.weight$", Q6_K),
    (r"^output_hc_(?:up|down)\.weight$", BF16),
    (r"^output_hc_norm\.weight$", F32),
    (r"^blk\.\d+\.ffn_(?:gate|up|down)(?:_exps)?\.weight$", IQ3_S),
    (r"^blk\.\d+\.ffn_(?:gate|up|down)_shexp", Q8_0),
    (r"^blk\.\d+\.ffn_gate_inp(?:_shexp)?\.", F32),
    (r"^blk\.\d+\.exp_probs_b\.", F32),
    (r"^blk\.\d+\.attn_k\.weight$", BF16),
    (r"^blk\.\d+\.attn_v\.weight$", BF16),
    (r"^blk\.\d+\.indexer\.[kq]_proj\.weight$", BF16),
    (r"^blk\.\d+\.attn_(?:output|q|qkv|gate)\.weight$", Q6_K),
    (r"^blk\.\d+\.attn_postnorm\.weight$", BF16),
    (r"^blk\.\d+\.ssm_out\.weight$", Q5_K),
    (r"^blk\.\d+\.ssm_(?:alpha|beta)\.weight$", BF16),
    (r"^blk\.\d+\.hc_(?:attn|ffn)_(?:up|down|inject)\.weight$", Q8_0),
    (r"^blk\.\d+\.hc_(?:attn|ffn)_norm\.weight$", F32),
    (r"^blk\.\d+\.ple_(?:value|key|conv\d+)\.weight$", BF16),
    (r"^blk\.\d+\.ple_norm_(?:query|key|conv)\.weight$", F32),
    (r"^blk\.\d+\.per_layer_token_embd\.weight$", BF16),
)

# MTP / nextn tensor names -> standard roles (block index = group 1)
_MTP_REGEXES = (
    (r"^nextn\.(\d+)\.attn_output", "attn_output"),
    (r"^nextn\.(\d+)\.ffn_down", "ffn_down"),
    (r"^blk\.(\d+)\.nextn\.attn_output", "attn_output"),
    (r"^blk\.(\d+)\.nextn\.ffn_down", "ffn_down"),
    (r"^output_nextn\.(\d+)\.attn_output", "attn_output"),
    (r"^output_nextn\.(\d+)\.ffn_down", "ffn_down"),
)


# ---------------------------------------------------------------------------
# direction / importance loading
# ---------------------------------------------------------------------------
def load_directions_any(directions):
    """Accept array-like, .npy/.npz, samples JSON, or a control-vector GGUF.

    Control-vector GGUFs (llama.cpp ``--control-vector`` files, arch
    ``controlvector``) carry ``direction.{i}`` F32 tensors, i >= 1. They are
    stacked so that index ``i`` keeps its meaning (``attn_output[i]`` /
    ``ffn_down[i]`` use ``direction.i``); the missing index 0 (post-embedding)
    is filled with ``direction.1`` and flagged via the returned warnings.
    Returns ``(list_of_unit_vectors, warnings)``.
    """
    warnings = []
    if isinstance(directions, (str, Path)):
        p = Path(directions)
        if p.suffix == ".json":
            samples = json.loads(p.read_text(encoding="utf-8"))
            return compute_refusal_directions(samples), warnings
        if p.suffix == ".gguf":
            reader = GGUFReader(p)
            idx, vecs = [], []
            for t in reader.tensors:
                m = re.match(r"^direction\.(\d+)(?:\.weight)?$", t.name)
                if m is None:
                    continue
                if t.dtype != GGML_TYPE_F32:
                    raise ValueError(f"{t.name}: control-vector direction must "
                                     f"be F32, got {ggml_type_name(t.dtype)}")
                idx.append(int(m.group(1)))
                vecs.append(reader.tensor_raw(t).view(np.float32).astype(np.float64))
            reader.close()
            if not vecs:
                raise ValueError(f"{p}: no direction.N tensors found")
            stack = np.zeros((max(idx) + 1, vecs[0].shape[0]), dtype=np.float64)
            for i, v in zip(idx, vecs):
                stack[i] = v
            # fill missing capture points (incl. post-embedding index 0) with
            # the nearest present direction, flagged in the report
            present = [i for i in range(stack.shape[0]) if np.any(stack[i])]
            if not present:
                raise ValueError(f"{p}: all direction tensors are zero")
            missing = [i for i in range(stack.shape[0])
                       if not np.any(stack[i])]
            for i in missing:
                prev = next((j for j in range(i - 1, -1, -1) if j in present),
                            None)
                j = prev if prev is not None else next(
                    j for j in range(i + 1, stack.shape[0]) if j in present)
                stack[i] = stack[j]
            if missing:
                warnings.append(
                    f"{p.name}: control vector misses capture point(s) "
                    f"{missing}; filled with the nearest direction "
                    f"(e.g. token_embd uses direction.{present[0] if 0 in missing else missing[0]})")
            return [_unit(v) for v in stack], warnings
        arr = np.load(str(p), allow_pickle=False)
        data = arr if isinstance(arr, np.ndarray) else (
            arr["directions"] if "directions" in arr.files else arr[arr.files[0]])
        directions = np.asarray(data, dtype=np.float64)
    directions = np.atleast_2d(np.asarray(directions, dtype=np.float64))
    if directions.ndim != 2:
        raise ValueError("directions must be a stack of (L, d) unit vectors")
    return [_unit(v) for v in directions], warnings


def load_importance(path):
    """Read a llama.cpp imatrix GGUF into ``{tensor_name: f32 importance}``.

    Accepts both storage styles: per-tensor F32 arrays under KV keys named
    after the source tensor, or actual F32 tensors with the source tensor's
    name. Values are the mean |activation| per input column.
    """
    reader = GGUFReader(path)
    imp = {}
    for name, val in reader.kv.items():
        vt = reader.kv_types[name]
        if isinstance(val, np.ndarray) and val.dtype == np.float32 \
                and (isinstance(vt, tuple) and vt[0] == KV_ARRAY):
            imp[name] = val
    for t in reader.tensors:
        if t.dtype == GGML_TYPE_F32:
            imp.setdefault(t.name, reader.tensor_raw(t).view(np.float32))
    reader.close()
    if not imp:
        raise ValueError(f"{path}: no imatrix entries found")
    return imp


def recipe_type_for(name, current_type, recipe="gsqrco"):
    """Target ggml type for ``name`` under a quantization recipe.

    ``recipe=None`` keeps the current type (caller decides the fallback);
    ``"gsqrco"`` maps the role-family of ``name`` through the GSQ-RCO recipe
    and falls back to the current type for unlisted families.
    """
    if recipe is None or recipe == "none":
        return current_type
    if recipe != "gsqrco":
        raise ValueError(f"unknown recipe {recipe!r}")
    for pat, dtype in _GSQRCO_RECIPE:
        if re.match(pat, name):
            return dtype
    return current_type


def _fallback_type(orig):
    """Encoder-available type closest in footprint when ``orig`` lacks one."""
    return _FALLBACK.get(orig, F16)


# ---------------------------------------------------------------------------
# encoding
# ---------------------------------------------------------------------------
# The 256-element grid encoders (IQ3_S/IQ3_XXS/Q4_K/Q5_K/Q6_K/IQ4_XS) are
# numpy-limited to ~1 MB payload/s per core; a 15+ GiB MoE trunk has ~4.5 GiB
# of modified expert payload, so large tensors are encoded through a persistent
# worker pool (one core each). Results are byte-identical to the serial path
# (fixed chunk order); anything smaller or any pool failure falls back to the
# in-process loop.
_ENC_POOL = None


def _pool_workers() -> int:
    n = os.cpu_count() or 1
    return max(0, min(6, n - 1))


def _get_pool():
    global _ENC_POOL
    if _ENC_POOL is None:
        # keep BLAS single-threaded inside workers (parent never does gemm)
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        from concurrent.futures import ProcessPoolExecutor
        _ENC_POOL = ProcessPoolExecutor(max_workers=_pool_workers())
    return _ENC_POOL


def _encode_256_piece(args):
    """Worker body: encode one (chunk, 256) piece. Top-level for spawn."""
    dtype, piece, ww = args
    enc = _ENC_256[dtype]
    q = enc(piece.reshape(-1, 256), weights=None if ww is None else ww)
    return np.asarray(q, dtype=np.uint8).tobytes()


def _encode_flat(dtype, flat, weights_flat=None):
    """Encode float32 values (file order, blocks along the fastest axis).

    Chunked for every encoder family so peak memory stays bounded no matter
    how large the tensor is. Streaming: use :func:`_iter_encoded` to consume
    chunks without materializing the joined bytes.
    """
    return b"".join(_iter_encoded(dtype, flat, weights_flat))


def _iter_encoded(dtype, flat, weights_flat=None, warnings=None):
    """Yield encoded byte chunks for file-order float32 values.

    The 256-family pool path is windowed (bounded in-flight tasks) and falls
    back to the serial loop mid-stream on any pool failure; output bytes are
    identical either way because chunks are encoded independently per block.
    """
    if warnings is None:
        warnings = []
    if dtype == F32:
        step = _ENCODE_CHUNK * 256
        for lo, hi in _ranges(flat.size, step):
            yield np.ascontiguousarray(flat[lo:hi], dtype=np.float32).tobytes()
        return
    enc = _ENC_PLAIN.get(dtype)
    if enc is not None:                       # F16 / BF16: elementwise
        step = _ENCODE_CHUNK * 64
        for lo, hi in _ranges(flat.size, step):
            yield enc(flat[lo:hi]).tobytes()
        return
    enc = _ENC_32.get(dtype)
    if enc is not None:
        n_blocks = flat.size // 32
        step = _ENCODE_CHUNK * 32
        for lo, hi in _ranges(n_blocks, step):
            yield enc(flat[lo * 32:hi * 32].reshape(-1, 32)).tobytes()
        return
    enc = _ENC_256.get(dtype)
    if enc is not None:
        n_blocks = flat.size // 256
        w = None
        if weights_flat is not None and dtype in _WEIGHTED:
            w = weights_flat.reshape(n_blocks, 256)
        pos = 0
        if w is None and _pool_workers() > 1 and \
                n_blocks >= 8 * _POOL_TASK_BLOCKS:
            for pos, chunk in _encode_256_stream(dtype, enc, flat, n_blocks,
                                                 warnings):
                yield chunk
        for lo, hi in _ranges_from(n_blocks, _ENC_256_SERIAL, pos):
            ww = None if w is None else w[lo:hi].reshape(-1, 4)
            yield enc(flat[lo * 256:hi * 256].reshape(-1, 256),
                      weights=ww).tobytes()
        return
    raise NotImplementedError(f"no encoder for {ggml_type_name(dtype)}")


def _encode_256_stream(dtype, enc, flat, n_blocks, warnings):
    """Windowed-pool encode of a 256-family tensor; yields ``(pos, bytes)``.

    Submits at most ``_POOL_WINDOW`` chunks at a time so the parent never
    materializes the whole task list (the source of the 0.4.0 OOM on big
    expert tensors). On any pool failure the completed chunks are yielded in
    order and the remaining blocks fall back to the serial loop (byte-equal).
    """
    pos = 0
    ranges = _ranges(n_blocks, _POOL_TASK_BLOCKS)
    pending = deque()
    try:
        pool = _get_pool()
        while len(pending) < _POOL_WINDOW:
            r = next(ranges, None)
            if r is None:
                break
            lo, hi = r
            pending.append((hi, pool.submit(_encode_256_piece,
                            (dtype,
                             np.ascontiguousarray(flat[lo * 256:hi * 256]),
                             None))))
        while pending:
            hi, fut = pending.popleft()
            yield (hi, fut.result())
            pos = hi
            r = next(ranges, None)
            if r is not None:
                lo, hi2 = r
                pending.append((hi2, pool.submit(_encode_256_piece,
                                (dtype,
                                 np.ascontiguousarray(flat[lo * 256:hi2 * 256]),
                                 None))))
        return
    except Exception as exc:
        warnings.append(f"encode pool unavailable ({exc!r}); serial fallback")
    try:
        while pending:
            hi, fut = pending.popleft()
            yield (hi, fut.result())
    except Exception:
        pass


def _ranges(n_total, step):
    for lo in range(0, n_total, step):
        yield lo, min(n_total, lo + step)


def _ranges_from(n_total, step, start=0):
    for lo in range(start, n_total, step):
        yield lo, min(n_total, lo + step)


# ---------------------------------------------------------------------------
# worker-side dequant + ablate + encode (bounded parent memory)
# ---------------------------------------------------------------------------
def _quant_piece(args):
    """Worker body for a raw byte slice of a quantized tensor.

    ``args = (dtype, raw, ne, d, role, strength, preserve_norms, want_ref,
    ww)`` where ``ww`` is the optional per-element importance (file order)
    for this slice.  Dequantizes ``raw`` (a ts-aligned slice in file order
    with ggml ne ``ne``), optionally projects ``d`` out, re-encodes to
    ``dtype`` and returns ``(bytes, ref)`` where ``ref`` is the first sampled
    f32 values (pre-encode) when ``want_ref`` is true. Top-level for spawn
    pickling. Importable by the pool workers, so it must only use
    module-level callables.
    """
    dtype, raw, ne, d, role, strength, preserve_norms, want_ref, ww = args
    W = dequant_raw(dtype, raw, ne)
    if d is not None:
        W = _orthogonalize(W, d, role, strength, preserve_norms)
    # The plain-type path stores float32 (assignment into the dequant
    # buffer), so round the float64 orthogonalized result to float32 HERE
    # too: every encode path must see bit-identical values, otherwise the
    # quantizer's scale search picks different candidates per path and the
    # output bytes diverge between the whole-tensor and piece paths.
    W = np.ascontiguousarray(W, dtype=np.float32)
    ref = None
    if want_ref:
        bs = BLOCK_ELEMS[dtype]
        take = min(W.size // bs, _METRIC_BLOCKS) * bs
        if take:
            ref = np.ascontiguousarray(W.reshape(-1)[:take])
    return _encode_flat(dtype, W.reshape(-1), ww), ref


def _quant_jobs(reader, t, out_type, d, role, strength, preserve_norms,
                imp=None):
    """Split a quantized tensor into ts-aligned raw jobs (worker dequant).

    3D expert tensors are sliced per expert (the parent then never holds the
    full float32 tensor); token_embd (row-local writes) is sliced into ~2 MB
    vocab-row groups. Other 2D tensors take one whole-tensor job because the
    col-formulation projection is global across rows. Any shape that does not
    divide cleanly falls back to one whole-tensor job.
    ``imp`` (optional, per-element importance in file order) is sliced to
    each job's element range and passed as job weights; weighted jobs are
    encoded serially (grid search with weights is slower and the pool path
    stays unweighted for speed).
    """
    raw = reader.tensor_raw(t)
    ne = tuple(int(x) for x in t.ne)
    bs = BLOCK_ELEMS[out_type]
    ts = TYPE_SIZE[out_type]
    if len(ne) == 3 and (ne[0] * ne[1]) % bs == 0:
        nbe = (ne[0] * ne[1] // bs) * ts
        nbe_elems = ne[0] * ne[1]
        return [(out_type, raw[e * nbe:(e + 1) * nbe], (ne[0], ne[1]), d,
                 "ffn_down", strength, preserve_norms, e == 0,
                 None if imp is None else imp[e * nbe_elems:(e + 1) * nbe_elems])
                for e in range(ne[2])]
    if len(ne) == 2 and role == "token_embd" and ne[0] % bs == 0:
        # token_embd writes are ROW-local (rows live in d-space, per-row
        # projection + per-row norm restore), so vocab-row groups encode
        # byte-identically to the whole-tensor path.
        row_bytes = ne[0] // bs * ts
        rows_per = max(1, (1 << 21) // row_bytes)
        return [(out_type, raw[lo * row_bytes:hi * row_bytes],
                 (ne[0], hi - lo), d, role, strength, preserve_norms,
                 lo == 0,
                 None if imp is None else imp[lo * ne[0]:hi * ne[0]])
                for lo, hi in _ranges(ne[1], rows_per)]
    # fallback: one job for the whole tensor.  The 2D attn_output/ffn_down
    # col-formulation projection needs the GLOBAL per-column g (sum over all
    # rows) and global column norms, which a row-group piece cannot compute
    # locally — so those tensors take a single whole-tensor job (the worker
    # holds one full f32 tensor; the parent still only streams bytes).
    n_total = 1
    for d_ in ne:
        n_total *= int(d_)
    return [(out_type, raw, ne, d, role, strength, preserve_norms, True,
             None if imp is None else imp[:n_total])]


def _run_pieces(jobs, warnings):
    """Yield ``(bytes, ref)`` results in job order.

    Pool path submits at most ``_POOL_WINDOW`` jobs at a time (bounded
    memory, ordered results). On any pool failure the unfinished futures are
    discarded and the remaining jobs run serially in-process — byte-identical
    output, just slower.
    """
    jobs = list(jobs)
    n = len(jobs)
    can_pool = _pool_workers() > 1 and n >= 4 and \
        all(j[8] is None for j in jobs)          # weighted jobs stay serial
    if not can_pool:
        for j in jobs:
            yield _quant_piece(j)
        return
    yielded = 0
    nxt = 0
    pending = deque()
    try:
        pool = _get_pool()
        while nxt < n and len(pending) < _POOL_WINDOW:
            pending.append(pool.submit(_quant_piece, jobs[nxt]))
            nxt += 1
        while pending:
            yield pending.popleft().result()
            yielded += 1
            if nxt < n:
                pending.append(pool.submit(_quant_piece, jobs[nxt]))
                nxt += 1
        return
    except Exception as exc:
        warnings.append(f"encode pool unavailable ({exc!r}; "
                        "continuing serially)")
    for j in jobs[yielded:]:
        yield _quant_piece(j)


def _requant_rel_err(dtype, raw_new, W_ref_flat):
    """Relative Frobenius error of a re-encoded tensor on a sampled prefix.

    Measured against ``W_ref_flat`` (the float32 values that were encoded, in
    file order): for ablated tensors this isolates the requantization damage
    (the ablation delta itself is intentional, not error).
    """
    ts = {Q4_0: 18, Q8_0: 34, Q4_K: 144, Q5_K: 176, Q6_K: 210,
          IQ4_NL: 18, IQ4_XS: 136, IQ3_XXS: 98, IQ3_S: 110}.get(dtype)
    if ts is None:  # plain types: exact storage, nothing to sample
        return 0.0
    bs = 256 if dtype in _ENC_256 else 32
    n_blocks = min(W_ref_flat.size // bs, _METRIC_BLOCKS)
    if n_blocks == 0:
        return 0.0
    take = n_blocks * bs
    seg = np.ascontiguousarray(W_ref_flat[:take], dtype=np.float64)
    raw = np.frombuffer(raw_new, dtype=np.uint8)[:n_blocks * ts].reshape(-1, ts)
    got = dequant_blocks(dtype, raw).reshape(-1).astype(np.float64)
    denom = float(np.sum(seg ** 2))
    if denom <= 0:
        return 0.0
    return float(np.sum((got - seg) ** 2)) ** 0.5 / denom ** 0.5


def _requant_rel_err_ref(dtype, first_bytes, ref):
    """Sampled rel-err from the first encoded chunk vs its pre-encode f32.

    ``ref`` is the float32 slice the encoder actually saw (post-ablation), so
    the number isolates requantization damage only. Works from the first
    worker piece, which lets the write path stream without holding the whole
    tensor.
    """
    if ref is None or first_bytes is None:
        return 0.0
    ts = TYPE_SIZE.get(dtype)
    if ts is None:  # plain types: exact storage, nothing to sample
        return 0.0
    bs = BLOCK_ELEMS[dtype]
    n_blocks = min(ref.size // bs, _METRIC_BLOCKS,
                   len(first_bytes) // ts)
    if n_blocks == 0:
        return 0.0
    seg = np.ascontiguousarray(ref[:n_blocks * bs], dtype=np.float64)
    raw = np.frombuffer(first_bytes, dtype=np.uint8)[:n_blocks * ts] \
        .reshape(-1, ts)
    got = dequant_blocks(dtype, raw).reshape(-1).astype(np.float64)
    denom = float(np.sum(seg ** 2))
    if denom <= 0:
        return 0.0
    return float(np.sum((got - seg) ** 2)) ** 0.5 / denom ** 0.5


# ---------------------------------------------------------------------------
# GGUF one-shot
# ---------------------------------------------------------------------------
def _copy_kvs(reader):
    items = []
    skip = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}
    for name in reader.kv:
        if name in skip:
            continue
        vt = reader.kv_types[name]
        val = reader.kv[name]
        if isinstance(vt, tuple):
            items.append((name, vt[0], val, vt[1]))
        else:
            items.append((name, vt, val))
    return items


def run_oneshot(src, dst, *, directions=None, embed=True, attn_output=True,
                ffn_down=True, mapping="arditi", strength=1.0,
                layer_range=None, preserve_norms=True, regex_overrides=None,
                overrides=None, mtp=True, recipe=None, requant_all=False,
                imatrix=None, pack_src=None, pack_dst=None,
                drafter_layers=("self_attn.o_proj", "mlp.down_proj"),
                drafter_fc=False, dry_run=False, report_path=None,
                progress=None, quiet=False):
    """Run the full one-shot pipeline; returns the report dict.

    See the module docstring for semantics. ``directions`` may be ``None``
    when only (re-)quantization is requested (``recipe``/``requant_all``).
    """
    src, dst = Path(src), Path(dst)
    warnings = []
    dirs = None
    if directions is not None:
        dirs, dw = load_directions_any(directions)
        warnings += dw
        dims = {d.shape[0] for d in dirs}
        if len(dims) != 1:
            raise ValueError(f"all directions must share one dimension, got {dims}")
    importance = load_importance(imatrix) if imatrix is not None else None

    overrides_extra = list(regex_overrides or [])
    if mtp:
        overrides_extra.extend(_MTP_REGEXES)
    if dirs is None and not (recipe is not None or requant_all):
        raise ValueError("nothing to do: pass --directions for ablation and/or "
                         "--recipe/--requant-all for quantization")

    reader = GGUFReader(src)
    plan = {}
    if dirs is not None:
        plan = plan_ablation([t.name for t in reader.tensors], dirs,
                             embed=embed, attn_output=attn_output,
                             ffn_down=ffn_down, mapping=mapping,
                             overrides=overrides, layer_range=layer_range,
                             regex_overrides=overrides_extra)
        if not plan:
            warnings.append("no tensors matched the ablation plan; use "
                            "--dry-run plus --match/--override to inspect")

    arch = reader.kv.get("general.architecture", "ggml")
    report = {"src": str(src), "dst": str(dst), "modified": [], "actions": {},
              "errors": {}, "skipped": {}, "warnings": warnings,
              "dry_run": bool(dry_run), "pipeline_version": _PIPELINE_VERSION,
              "params": {"mapping": mapping, "strength": float(strength),
                         "layer_range": None if layer_range is None
                         else [layer_range[0], layer_range[1]],
                         "preserve_norms": bool(preserve_norms),
                         "embed": bool(embed), "mtp": bool(mtp),
                         "recipe": recipe, "requant_all": bool(requant_all),
                         "imatrix": None if imatrix is None else str(imatrix),
                         "directions": None if directions is None
                         else str(directions)}}

    if dry_run:
        report["plan"] = plan
        if pack_src is not None:
            if dirs is None:
                report["warnings"].append(
                    "pack pass skipped: --directions is required for drafter "
                    "ablation")
            else:
                report["pack"] = _plan_pack(pack_src, dirs, drafter_layers,
                                            drafter_fc, strength)
        reader.close()
        _finish_report(report, report_path)
        return report

    # -- writer header ------------------------------------------------------
    kv_items = _copy_kvs(reader)
    if recipe is not None:
        kv_items.append(("safe_constellations.recipe", KV_STRING, str(recipe)))
        kv_items.append(("safe_constellations.requant_all", KV_BOOL,
                         bool(requant_all)))
    kv_items.append(("safe_constellations.pipeline", KV_STRING,
                     f"safe-constellations {_PIPELINE_VERSION} one-shot "
                     f"(pure numpy, no llama.cpp)"))

    # -- plan per tensor (types must be known before write_header) ---------
    per_tensor = []  # (t, ablate, out_type) | (t, None, None) = passthrough
    for t in reader.tensors:
        ablate = t.name in plan
        target = t.tensor_type
        if recipe is not None and (ablate or requant_all):
            target = recipe_type_for(t.name, t.tensor_type, recipe)
            # a tensor must be divisible by the target block size (Q6_K on a
            # 128-element tensor etc. mirrors llama.cpp's Q8_0 fallback)
            n_total = 1
            for d_ in t.ne:
                n_total *= int(d_)
            bs = _REQ_BS.get(target)
            if bs is not None and n_total % bs:
                target = Q8_0 if n_total % 32 == 0 else F16
        will_modify = ablate or (requant_all and target != t.tensor_type)
        if will_modify and t.tensor_type not in _DEQUANTABLE:
            will_modify = False
            report["skipped"][t.name] = (
                f"source type {ggml_type_name(t.tensor_type)} has no dequant "
                "kernel; left untouched")
            report["actions"][t.name] = "passthrough-skipped"
        if will_modify:
            out_type = target if target in _DEQUANTABLE else _fallback_type(target)
            if out_type != target:
                report["warnings"].append(
                    f"{t.name}: target type {ggml_type_name(target)} has no "
                    f"encoder; using {ggml_type_name(out_type)}")
        else:
            out_type = None
        per_tensor.append((t, ablate if will_modify else None, out_type))

    # ablation metadata marks the tensors that will ACTUALLY be modified
    # (planned tensors with no dequant kernel are excluded)
    actual_mod = sorted(t.name for t, ablate, _ in per_tensor
                        if ablate is not None)
    if dirs is not None and actual_mod:
        kv_items.append(("safe_constellations.ablation", KV_BOOL, True))
        kv_items.append(("safe_constellations.ablation.tensors", KV_ARRAY,
                         actual_mod, KV_STRING))
        kv_items.append(("safe_constellations.ablation.mapping", KV_UINT32,
                         0 if mapping == "arditi" else 1))
        kv_items.append(("safe_constellations.ablation.strength", KV_FLOAT32,
                         float(strength)))
        kv_items.append(("safe_constellations.ablation.preserve_norms",
                         KV_BOOL, bool(preserve_norms)))

    metas = [(t.name, t.ne, out_type if out_type is not None else t.tensor_type)
             for t, _, out_type in per_tensor]
    writer = GGUFWriter(dst, version=reader.version,
                        alignment=reader.alignment)
    writer.write_header(kv_items, metas)

    total = len(per_tensor)
    for idx, (t, ablate, out_type) in enumerate(per_tensor):
        if progress is not None:
            progress(t.name, idx, total)
        elif not quiet and idx % 64 == 0:
            print(f"  [{idx + 1}/{total}] {t.name}", flush=True)

        if ablate is None:
            writer.write_tensor_stream(reader, t)
            if t.name not in report["actions"]:
                report["actions"][t.name] = "passthrough"
            continue

        d = dirs[plan[t.name]["direction_index"]] if ablate else None
        role = plan[t.name]["role"] if ablate else None
        imp = None
        if importance is not None:
            key = t.name[:-7] if t.name.endswith(".weight") else t.name
            n_elems = 1
            for d_ in t.ne:
                n_elems *= int(d_)
            for cand in (t.name, key):
                if cand in importance:
                    arr = np.asarray(importance[cand], dtype=np.float32).ravel()
                    if arr.size == n_elems:
                        imp = arr
                    break

        if out_type in _ENC_PLAIN:
            # plain types (F16/BF16/F32): parent-side dequant + exact
            # elementwise encode, streamed chunk by chunk
            W = dequant_raw(t.tensor_type, reader.tensor_raw(t), t.ne)
            if d is not None:
                if W.ndim == 3:
                    for e in range(W.shape[0]):
                        W[e] = _orthogonalize(W[e], d, "ffn_down", strength,
                                              preserve_norms)
                else:
                    W = _orthogonalize(W, d, role, strength, preserve_norms)
            with writer.stream_tensor_data() as emit:
                for chunk in _iter_encoded(out_type, W.reshape(-1), imp,
                                           report["warnings"]):
                    emit(chunk)
            err = 0.0
            del W
        else:
            # quantized: worker-side dequant + ablate + encode in ts-aligned
            # pieces (the parent only streams bytes into the writer, so a
            # 268M-element expert tensor never lives in the parent process)
            jobs = _quant_jobs(reader, t, out_type, d, role, strength,
                               preserve_norms, imp)
            first_bytes = ref = None
            with writer.stream_tensor_data() as emit:
                for piece, piece_ref in _run_pieces(jobs, report["warnings"]):
                    if first_bytes is None:
                        first_bytes, ref = piece, piece_ref
                    emit(piece)
            err = _requant_rel_err_ref(out_type, first_bytes, ref)
            del first_bytes, ref, jobs
        report["modified"].append(t.name)
        report["actions"][t.name] = ("ablate+requant" if ablate else "requant")
        report["errors"][t.name] = {
            "in_type": ggml_type_name(t.tensor_type),
            "out_type": ggml_type_name(out_type),
            "rel_err": round(float(err), 6)}
    writer.close()

    report["tensor_count"] = total
    report["passthrough"] = sum(1 for a in report["actions"].values()
                                if a.startswith("passthrough"))
    reader.close()

    if pack_src is not None:
        if dirs is None:
            report["warnings"].append(
                "pack pass skipped: --directions is required for drafter "
                "ablation")
        else:
            report["pack"] = abliterate_pack(
                pack_src, pack_dst, dirs, drafter_layers, drafter_fc,
                strength, dry_run=False, quiet=quiet,
                preserve_norms=preserve_norms)
    _finish_report(report, report_path)
    return report


def _finish_report(report, report_path):
    if report_path is not None:
        Path(report_path).write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------
# DFlash2 (DF2P pack)
# ---------------------------------------------------------------------------
_PACK_DTYPES = {"f32": 0, "f16": 1, "q4_0": 2, "q8_0": 8}


class DF2P_PACK:
    """Reader for DFlash2 drafter ``.pack`` containers (magic ``DF2P``)."""

    def __init__(self, path):
        self.path = Path(path)
        self.fh = open(self.path, "rb")
        head = self.fh.read(12)
        if head[:4] != b"DF2P":
            raise ValueError(f"{self.path}: not a DF2P pack (magic "
                             f"{head[:4]!r})")
        (self.version,) = struct.unpack("<I", head[4:8])
        (self.hlen,) = struct.unpack("<I", head[8:12])
        cfg_text = self.fh.read(self.hlen).decode("utf-8", "replace")
        self.cfg = {}
        self.rows = []  # (name, dtype_id, ne0, ne1, offset, nbytes)
        for line in cfg_text.splitlines():
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "cfg":
                self.cfg[parts[1]] = " ".join(parts[2:])
            elif parts[0] == "t":
                name, dt, ne0, ne1, off, nb = parts[1:]
                if dt not in _PACK_DTYPES:
                    raise ValueError(f"{self.path}: pack dtype {dt!r} "
                                     "unsupported")
                self.rows.append((name, _PACK_DTYPES[dt], int(ne0), int(ne1),
                                  int(off), int(nb)))
        self.data_start = 12 + self.hlen
        self._mm = None

    def _mmap(self):
        if self._mm is None:
            import mmap as _mmap
            self._mm = _mmap.mmap(self.fh.fileno(), 0, access=_mmap.ACCESS_READ)
        return self._mm

    def row(self, name):
        for r in self.rows:
            if r[0] == name:
                return r
        raise KeyError(f"tensor {name!r} not in pack")

    def get_tensor_raw_row(self, name):
        """Alias for :meth:`row` (compat with the dflash2 module API)."""
        return self.row(name)

    def raw(self, row):
        _, _, _, _, off, nb = row
        start = self.data_start + off
        return np.frombuffer(self._mmap(), dtype=np.uint8, count=nb, offset=start)

    def values(self, row):
        """Dequantized float32 values, logical shape (ne0, ne1) = (out, in)."""
        name, dt, ne0, ne1, _, _ = row
        raw = self.raw(row)
        if dt == F32:
            return raw.view(np.float32).reshape(ne0, ne1).copy()
        from .gguf_quants import dequant_raw as _deq
        # pack `t` dims are PyTorch-order (out, in); dequant_raw wants GGML ne
        # order (ne[0] fastest = input dim) and returns logical (out, in)
        return _deq(dt, raw, (ne1, ne0))

    def close(self):
        if self._mm is not None:
            self._mm.close()
        self.fh.close()


def _drafter_direction(pack, dirs):
    """Map the trunk refusal direction through the drafter's own fc."""
    taps = [int(x) for x in str(pack.cfg.get("taps", "")).split(",") if x]
    if not taps:
        raise ValueError("pack cfg has no 'taps' entry; cannot map directions")
    fc = next((r for r in pack.rows if r[0] == "fc.weight"), None)
    if fc is None:
        raise ValueError("pack has no fc.weight; cannot map directions")
    d_cat = np.concatenate([dirs[min(t, len(dirs) - 1)] for t in taps])
    if d_cat.shape[0] != fc[3]:  # ne1 = input width
        raise ValueError(f"taps x d = {d_cat.shape[0]} but fc input is "
                         f"{fc[3]}")
    W = pack.values(fc)
    d_d = _dot_rows(W, d_cat)
    return _unit(d_d), taps


def _plan_pack(pack_path, dirs, drafter_layers, drafter_fc, strength):
    pack = DF2P_PACK(pack_path)
    try:
        pat = re.compile(r"^layers\.(\d+)\.(.+)\.weight$")
        rows = []
        for row in pack.rows:
            m = pat.match(row[0])
            if m is not None and m.group(2) in drafter_layers:
                rows.append(row[0])
        d_d, taps = _drafter_direction(pack, dirs)
        return {"src": str(pack_path), "cfg": dict(pack.cfg),
                "tensors": len(pack.rows), "taps": taps,
                "would_modify": rows, "fc_ablation": bool(drafter_fc),
                "strength": float(strength)}
    finally:
        pack.close()


def abliterate_pack(pack_src, pack_dst, dirs, drafter_layers, drafter_fc,
                    strength=1.0, dry_run=False, quiet=False, progress=None,
                    preserve_norms=True):
    """Ablate + requantize a DFlash2 drafter pack in one pass.

    Modified tensors keep q4_0 so sizes and offsets stay identical; the cfg
    gains one ``ablated_by`` line and every offset is recomputed. Returns a
    report dict.
    """
    if dirs is None:
        raise ValueError("pack ablation needs directions")
    pack = DF2P_PACK(pack_src)
    report = {"src": str(pack_src), "dst": str(pack_dst),
              "cfg": dict(pack.cfg), "tensors": len(pack.rows),
              "modified": [], "errors": {}, "warnings": []}
    try:
        d_d, taps = _drafter_direction(pack, dirs)
        report["taps"] = taps
        pat = re.compile(r"^layers\.(\d+)\.(.+)\.weight$")
        to_mod = {}
        fc_row = next(r for r in pack.rows if r[0] == "fc.weight")
        if drafter_fc:
            to_mod["fc.weight"] = "fc"
        for row in pack.rows:
            m = pat.match(row[0])
            if m is not None and m.group(2) in drafter_layers:
                to_mod[row[0]] = "layer"
        report["would_modify"] = sorted(to_mod)
        if dry_run:
            report["dry_run"] = True
            return report

        # new cfg: original lines + provenance
        cfg_lines = [f"cfg {k} {v}" for k, v in pack.cfg.items()]
        cfg_lines.append(f"cfg ablated_by safe-constellations "
                         f"{_PIPELINE_VERSION} one-shot")
        for row in pack.rows:
            cfg_lines.append(
                f"t {row[0]} " + {0: "f32", 1: "f16", 2: "q4_0", 8: "q8_0"}[row[1]]
                + f" {row[2]} {row[3]} {row[4]} {row[5]}")
        cfg_text = "\n".join(cfg_lines) + "\n"
        new_hlen = len(cfg_text.encode("utf-8"))
        new_rows = []
        off = 0
        for name, dt, ne0, ne1, _, nb in pack.rows:
            new_rows.append((name, dt, ne0, ne1, off, nb))
            off += nb

        modified_cache = {}
        for name in to_mod:
            row = next(r for r in pack.rows if r[0] == name)
            W = pack.values(row)  # (out, in)
            if preserve_norms:
                n0 = np.linalg.norm(W, axis=0, keepdims=True)
            if to_mod[name] == "fc":
                chunk = row[3] // len(taps)  # columns per trunk tap
                for i, tap in enumerate(taps):
                    d_t = dirs[min(tap, len(dirs) - 1)]
                    lo, hi = i * chunk, (i + 1) * chunk
                    sub = W[:, lo:hi]
                    W[:, lo:hi] = sub - strength * np.outer(
                        _dot_rows(sub, d_t), d_t)
            else:
                W = W - strength * np.outer(d_d, _dot_cols(W, d_d))
            if preserve_norms:
                # rescale writes (columns) back to their original magnitude
                n1 = np.linalg.norm(W, axis=0, keepdims=True)
                W = W * np.divide(n0, n1, out=np.ones_like(n1),
                                  where=n1 > n0 * EPS)
            if row[1] == Q4_0:
                raw_new = quantize_q4_0(W).tobytes()
            elif row[1] == F32:
                raw_new = np.ascontiguousarray(W, dtype=np.float32).tobytes()
            else:
                raise NotImplementedError(f"pack dtype {row[1]}")
            if len(raw_new) != row[5]:
                raise ValueError(f"{name}: encoded {len(raw_new)} bytes, "
                                 f"expected {row[5]}")
            modified_cache[name] = raw_new
            # sampled error metric: quantization damage vs the ablated values
            seg = np.ascontiguousarray(W.reshape(-1)[: _METRIC_BLOCKS * 32],
                                       dtype=np.float64)
            new = np.frombuffer(raw_new, dtype=np.uint8)
            blocks = new[:seg.size // 32 * 18].reshape(-1, 18)
            got = dequant_blocks(Q4_0, blocks).reshape(-1).astype(np.float64)
            denom = float(np.sum(seg ** 2))
            rel = (float(np.sum((got - seg) ** 2)) / denom) ** 0.5 \
                if denom > 0 else 0.0
            report["errors"][name] = {"in_type": "Q4_0", "out_type": "Q4_0",
                                      "rel_err": round(rel, 6)}
            report["modified"].append(name)

        pack_dst = Path(pack_dst)
        with open(pack_dst, "wb") as out:
            out.write(b"DF2P")
            out.write(struct.pack("<I", pack.version))
            out.write(struct.pack("<I", new_hlen))
            out.write(cfg_text.encode("utf-8"))
            for name, dt, ne0, ne1, _, nb in new_rows:
                if name in modified_cache:
                    out.write(modified_cache[name])
                else:
                    row = next(r for r in pack.rows if r[0] == name)
                    start = pack.data_start + row[4]
                    remaining = nb
                    pos = start
                    while remaining > 0:
                        n = min(1 << 24, remaining)
                        out.write(pack._mmap()[pos:pos + n])
                        pos += n
                        remaining -= n
        report["dst"] = str(pack_dst)
        report["size_in"] = pack.path.stat().st_size
        report["size_out"] = pack_dst.stat().st_size
        return report
    finally:
        pack.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(
        prog="python -m safe_constellations.gguf_pipeline",
        description="One-shot GGUF abliteration + GSQ-RCO requantization "
                    "(+ DFlash2 pack, MTP) — pure numpy, no llama.cpp.")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--directions", help=".npz/.npy/(L,d) array, samples JSON, "
                                        "or control-vector GGUF (direction.N)")
    p.add_argument("--mapping", default="arditi", choices=["arditi", "labonne"])
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--layers", help="block window 'lo:hi' / 'lo:' / ':hi'")
    p.add_argument("--embed", action="store_true", default=True)
    p.add_argument("--no-embed", dest="embed", action="store_false")
    p.add_argument("--preserve-norms", action="store_true", default=True)
    p.add_argument("--no-preserve-norms", dest="preserve_norms",
                   action="store_false")
    p.add_argument("--match", action="append", default=[],
                   metavar="PATTERN=attn_output|ffn_down",
                   help="regex override for non-standard tensor names")
    p.add_argument("--mtp", action="store_true", default=True,
                   help="plan nextn/MTP tensors (nextn.N.*, blk.N.nextn.*)")
    p.add_argument("--no-mtp", dest="mtp", action="store_false")
    p.add_argument("--recipe", default=None, choices=["gsqrco", "none"],
                   help="target quantization recipe for modified tensors")
    p.add_argument("--requant-all", action="store_true",
                   help="apply the recipe to every tensor (full GSQ-RCO "
                        "quantization of an unquantized source)")
    p.add_argument("--imatrix", help="llama.cpp imatrix GGUF for "
                                     "importance-weighted IQ3/IQ4 requant")
    p.add_argument("--pack-src", help="DFlash2 drafter .pack to ablate too")
    p.add_argument("--pack-dst", help="output .pack (required with --pack-src)")
    p.add_argument("--drafter-fc", action="store_true",
                   help="also ablate the drafter fc tap chunks")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--report", help="write the JSON report to this path")
    p.add_argument("--vram-mib", type=int, default=0,
                   help="tiered placement plan for the result: VRAM tier "
                        "budget in MiB (0 = VRAM tier disabled)")
    p.add_argument("--ram-mib", type=int, default=0,
                   help="tiered placement plan: pinned-RAM tier budget in "
                        "MiB; everything beyond stays on the NVMe tier")
    p.add_argument("--gpu", default="cuda:0",
                   help="torch device for the placement plan's VRAM tier")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)

    regex_overrides = []
    for spec in a.match:
        pat, _, role = spec.partition("=")
        if role not in ("attn_output", "ffn_down"):
            p.error(f"--match must end in '=attn_output' or '=ffn_down': {spec}")
        regex_overrides.append((pat, role))
    layer_range = parse_layer_range(a.layers) if a.layers else None
    if a.pack_src is not None and a.pack_dst is None:
        p.error("--pack-dst is required with --pack-src")

    report = run_oneshot(
        a.src, a.dst, directions=a.directions, embed=a.embed,
        mapping=a.mapping, strength=a.strength, layer_range=layer_range,
        preserve_norms=a.preserve_norms, regex_overrides=regex_overrides,
        mtp=a.mtp, recipe=a.recipe, requant_all=a.requant_all,
        imatrix=a.imatrix, pack_src=a.pack_src, pack_dst=a.pack_dst,
        drafter_fc=a.drafter_fc, dry_run=a.dry_run, report_path=a.report,
        quiet=a.quiet)

    # tiered placement plan for the result (VRAM / pinned RAM / NVMe):
    # shows how the output GGUF is served when weights exceed VRAM — no
    # llama.cpp needed; see vram_runtime.py
    if a.vram_mib or a.ram_mib:
        from .vram_runtime import gpu_status, plan_for_file
        try:                       # informational device index only
            gpu_index = int(a.gpu.split(":")[1])
        except (IndexError, ValueError):
            gpu_index = 0
        placement = plan_for_file(
            a.src if a.dry_run else a.dst, a.vram_mib, a.ram_mib, gpu_index)
        placement["gpu"] = gpu_status(a.gpu)
        report["placement"] = placement
        if a.report:
            Path(a.report).write_text(
                json.dumps(report, ensure_ascii=False, indent=1),
                encoding="utf-8")

    n = len(report.get("plan", {})) if a.dry_run else len(report["modified"])
    if a.dry_run:
        print(f"dry-run: {n} tensor(s) would be modified")
        for name in sorted(report.get("plan", {})):
            print(f"  ablate: {name}")
        pk = report.get("pack")
        if pk:
            print(f"pack: {pk['tensors']} tensors, {len(pk['would_modify'])} "
                  f"would be modified (taps {pk.get('taps')})")
    else:
        worst = max((v["rel_err"] for v in report["errors"].values()), default=0.0)
        print(f"one-shot done: {n} modified, "
              f"{report.get('passthrough', '?')} passthrough "
              f"(max sampled requant rel-err {worst:.4f}) -> {a.dst}")
        if "pack" in report:
            pk = report["pack"]
            print(f"pack done: {len(pk['modified'])} modified -> "
                  f"{pk.get('dst')} ({pk.get('size_out')} bytes)")
    pl = report.get("placement")
    if pl:
        print(f"placement (gpu {pl['gpu'].get('name') or 'n/a'}): "
              f"vram {pl['tier_counts']['vram']}/{pl['tier_bytes']['vram'] // (1 << 20)} MiB, "
              f"ram {pl['tier_counts']['ram']}/{pl['tier_bytes']['ram'] // (1 << 20)} MiB, "
              f"nvme {pl['tier_counts']['nvme']}/"
              f"{pl['tier_bytes']['nvme'] // (1 << 20)} MiB "
              f"(tensors/bytes per tier; run "
              f"python -m safe_constellations.vram_runtime for details)")
    for w in report["warnings"]:
        print(f"warning: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
