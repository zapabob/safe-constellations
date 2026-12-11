"""One-shot GGUF→GGUF ablation — numpy-only, no gguf-py, no llama.cpp.

.. deprecated:: 0.4.0
   The canonical one-shot implementation and CLI is
   :mod:`safe_constellations.gguf_pipeline` (test-covered, GSQ-RCO recipe
   table, fc-mapped DFlash2 drafter directions, requant-all).  This module is
   kept as an earlier parallel draft; prefer ``gguf_pipeline``.

Single streaming pass: read a (possibly already quantized, e.g. GSQ-RCO IQ3_S)
GGUF, project per-layer refusal directions out of the residual-stream writers
(``token_embd``, ``blk.*.attn_output``, ``blk.*.ffn_down*``), and write a new
GGUF in which **modified tensors are requantized back to their original GGML
type** (the "GSQ-RCO same-recipe" path) using the pure-numpy encoders in
:mod:`safe_constellations.gguf_quants`.  Untouched tensors stream through
byte-identical (zero extra memory), so a 15+ GiB MoE trunk ablates in one shot
without any llama.cpp tooling (no HF round-trip, no ``llama-quantize``).

Accuracy knobs (推論精度をできるだけ落とさない):
- ``strength`` (0,1] partial projection — <1 keeps more of the original model;
- ``layer_range`` restricts ablation to an inclusive block window;
- ``preserve_norms`` rescales modified writes to their original norms;
- same-type requantization instead of F16 promotion keeps the file size AND
  the quantization recipe; per-tensor SQNR is measured during the write;
- optional ``--imatrix`` importance weights refine the requant encoders;
- MTP / nextn tensors (blocks with index >= ``block_count -
  nextn_predict_layers``, or names containing ``nextn``/``mtp``) are handled
  explicitly: ablated (default), kept untouched (``mtp="keep"``), or split
  out via ``--mtp-gguf``.

DFlash2 drafter packs (``*.pack``, DF2P) are supported in the same shot via
:mod:`safe_constellations.dflash2` — the drafter is abliterated so speculative
decoding stays in-distribution with the ablated trunk.

CLI (one shot: trunk + drafter + report in a single command)::

    python -m safe_constellations.oneshot trunk.gguf -o ablated.gguf \\
        --cvec qwen4-35b-a3b-cvec-nht.gguf \\
        --dflash2 dflash2-q4_0-sel4.pack --preset balanced
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from .dflash2 import ablate_pack
from .gguf_ablation import (compute_refusal_directions, plan_ablation,
                            parse_layer_range, _unit, EPS)
from .gguf_quants import (BF16, F16, F32, Q4_K, Q4_0, Q5_K, Q6_K, Q8_0,
                          IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS,
                          BLOCK_SIZES, dequant_blocks, dequant_raw,
                          quantize_bf16, quantize_f16, quantize_iq3_s,
                          quantize_iq3_xxs, quantize_iq4_nl, quantize_iq4_xs,
                          quantize_q4_0, quantize_q4_k, quantize_q5_k,
                          quantize_q6_k, quantize_q8_0)
from .gguf_rw import (GGUFReader, GGUFWriter, KV_ARRAY, KV_BOOL, KV_FLOAT32,
                      KV_INT32, KV_STRING, KV_UINT32, GGML_TYPE_F32,
                      ggml_type_name)

__all__ = ["oneshot", "ablate_gguf_oneshot", "load_directions", "detect_mtp",
           "build_plan"]

_PRESETS = {  # 推論精度をできるだけ落とさない既定
    "strong":   {"strength": 1.0, "preserve_norms": True},
    "balanced": {"strength": 0.9, "preserve_norms": True},
    "gentle":   {"strength": 0.7, "preserve_norms": True},
}

_ELEM_BYTES = {F32: 4, F16: 2, BF16: 2}
_ENC = {F32: None, F16: quantize_f16, BF16: quantize_bf16,
        Q4_0: quantize_q4_0, Q8_0: quantize_q8_0, IQ4_NL: quantize_iq4_nl,
        IQ4_XS: quantize_iq4_xs, Q4_K: quantize_q4_k, Q5_K: quantize_q5_k,
        Q6_K: quantize_q6_k, IQ3_S: quantize_iq3_s, IQ3_XXS: quantize_iq3_xxs}
_FULL_MAX_ELEMS = 1 << 27          # 134M elems ≈ 536 MB f32 — full-dequant cap

_TYPE_BY_NAME = {ggml_type_name(t): t for t in
                 (F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K,
                  IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS)}

_DIR_TENSOR_RE = re.compile(r"^(?:direction|directions|ctrl)\.(\d+)$")


# ---------------------------------------------------------------------------
# directions loading (adds GGUF control-vector files to gguf_ablation's loader)
# ---------------------------------------------------------------------------
def load_directions(spec, *, shift: int = 0):
    """Accept (L,d) array-like, .npy/.npz path, samples .json path, or a GGUF
    control-vector file (tensors ``direction.N``).  Returns a list of unit
    vectors; ``shift`` slides the index window (index ``k`` uses the loaded
    vector ``k + shift``, clamped) to re-align control-vector layers."""
    if isinstance(spec, (str, Path)):
        p = Path(spec)
        if p.suffix.lower() == ".gguf":
            return _directions_from_gguf(p, shift=shift)
        if p.suffix.lower() == ".json":
            samples = json.loads(p.read_text(encoding="utf-8"))
            return compute_refusal_directions(samples)
        arr = np.load(str(p), allow_pickle=False)
        data = arr if isinstance(arr, np.ndarray) else (
            arr["directions"] if "directions" in arr.files else arr[arr.files[0]])
        spec = np.asarray(data, dtype=np.float64)
    spec = np.atleast_2d(np.asarray(spec, dtype=np.float64))
    if spec.ndim != 2:
        raise ValueError("directions must be a stack of (L, d) unit vectors")
    dirs = [_unit(d) for d in spec]
    if shift:
        dirs = [dirs[min(max(k + shift, 0), len(dirs) - 1)] for k in range(len(dirs))]
    return dirs


def _directions_from_gguf(path, *, shift: int = 0):
    r = GGUFReader(path)
    try:
        idx, vecs = [], []
        for t in r.tensors:
            m = _DIR_TENSOR_RE.match(t.name)
            if m is None:
                continue
            w = dequant_raw(t.dtype, r.tensor_raw(t), t.ne)
            idx.append(int(m.group(1)))
            vecs.append(np.asarray(w, dtype=np.float64).ravel())
        names = ", ".join(t.name for t in r.tensors[:8])
    finally:
        r.close()
    if not vecs:
        raise ValueError(f"{path}: no direction.* tensors found (has: {names}...)")
    order = np.argsort(np.asarray(idx))
    dirs = [vecs[i] for i in order]
    if shift:
        dirs = [dirs[min(max(k + shift, 0), len(dirs) - 1)] for k in range(len(dirs))]
    return [_unit(d) for d in dirs]


# ---------------------------------------------------------------------------
# MTP / nextn handling
# ---------------------------------------------------------------------------
def detect_mtp(reader):
    """Return ``(block_count, nextn_layers, {name: block_index})`` for MTP
    tensors: names containing ``nextn``/``mtp``, plus blocks with index
    ``>= block_count - nextn_predict_layers`` (llama.cpp nextn convention)."""
    block_count = next((v for k, v in reader.kv.items()
                        if k.endswith(".block_count")), None)
    nextn = next((v for k, v in reader.kv.items()
                  if "nextn_predict_layers" in k), 0) or 0
    floor = (block_count - nextn) if (block_count is not None and nextn) else None
    out = {}
    for t in reader.tensors:
        low = t.name.lower()
        if "nextn" in low or ".mtp" in low:
            out[t.name] = None
            continue
        m = re.match(r"^blk\.(\d+)\.", t.name)
        if m and floor is not None and int(m.group(1)) >= floor:
            out[t.name] = int(m.group(1))
    return (int(block_count) if block_count is not None else None,
            int(nextn), out)


def build_plan(reader, directions, *, embed=True, attn_output=True,
               ffn_down=True, mapping="arditi", layer_range=None,
               shared_experts=False, mtp="ablate", regex_overrides=None,
               overrides=None):
    """Plan = :func:`plan_ablation` + shared-expert opt-in + MTP mode filter."""
    if mtp not in ("ablate", "keep"):
        raise ValueError(f"mtp must be 'ablate' or 'keep', got {mtp!r}")
    rxs = list(regex_overrides or [])
    if shared_experts:
        rxs.append((r"^blk\.(\d+)\.ffn_down_shexp\.weight$", "ffn_down"))
    plan = plan_ablation([t.name for t in reader.tensors], directions,
                         embed=embed, attn_output=attn_output, ffn_down=ffn_down,
                         mapping=mapping, overrides=overrides,
                         layer_range=layer_range, regex_overrides=rxs)
    _, _, mtp_names = detect_mtp(reader)
    if mtp == "keep":
        for name in mtp_names:
            plan.pop(name, None)
    return plan, sorted(mtp_names)


# ---------------------------------------------------------------------------
# kv / metadata passthrough
# ---------------------------------------------------------------------------
def _kv_items(reader):
    items = []
    for name, vt in reader.kv_types.items():
        value = reader.kv[name]
        if isinstance(vt, tuple):          # (KV_ARRAY, etype)
            items.append((name, KV_ARRAY, value, vt[1]))
        else:
            items.append((name, vt, value))
    return items


def _ablation_metadata(plan, *, params, dst_pack=None, mtp_mode=None):
    lo, hi = params.get("layer_range") or (0, -1)
    items = [
        ("safe_constellations.ablation", KV_BOOL, True),
        ("safe_constellations.ablation.version", KV_INT32, 1),
        ("safe_constellations.ablation.pipeline", KV_STRING, "oneshot"),
        ("safe_constellations.ablation.tensors", KV_ARRAY,
         sorted(plan), KV_STRING),
        ("safe_constellations.ablation.mapping", KV_UINT32,
         0 if params["mapping"] == "arditi" else 1),
        ("safe_constellations.ablation.strength", KV_FLOAT32,
         float(params["strength"])),
        ("safe_constellations.ablation.preserve_norms", KV_BOOL,
         bool(params["preserve_norms"])),
        ("safe_constellations.ablation.mtp", KV_STRING, mtp_mode or "ablate"),
        ("safe_constellations.ablation.layer_range", KV_ARRAY,
         np.asarray([int(lo), int(hi)], dtype=np.int32), KV_INT32),
    ]
    if dst_pack:
        items.append(("safe_constellations.ablation.dflash2", KV_STRING,
                      str(dst_pack)))
    if params.get("recipe"):
        items.append(("safe_constellations.ablation.recipe", KV_STRING,
                      str(params["recipe"])))
    return items


# ---------------------------------------------------------------------------
# quantization helpers
# ---------------------------------------------------------------------------
def _block_shape(dtype):
    """(bytes_per_block, elems_per_block); element types → (bytes/elem, 0)."""
    if dtype in _ELEM_BYTES:
        return _ELEM_BYTES[dtype], 0
    return BLOCK_SIZES[dtype]


def _recipe_dtype(name, orig, recipe):
    """Output GGML type for a modified tensor.  Default = original type
    (GSQ-RCO same-recipe); ``recipe`` maps family → type, or ``"f16"``."""
    if recipe is None or recipe == "same":
        return orig
    if recipe == "f16":
        return F16
    fam = re.sub(r"^blk\.\d+\.", "", name)
    for key, val in recipe.items():
        if key == fam or key in name:
            t = _TYPE_BY_NAME.get(str(val).upper())
            if t is None:
                raise ValueError(f"recipe: unknown ggml type {val!r} for {key!r}")
            return t
    return orig


def _dequant_elem(dtype, buf_u8):
    """Element-typed uint8 buffer → f32 (copy)."""
    if dtype == F32:
        return buf_u8.view(np.float32).astype(np.float32)
    if dtype == F16:
        return buf_u8.view(np.float16).astype(np.float32)
    if dtype == BF16:
        return (buf_u8.view(np.uint16).astype(np.int32) << 16).view(np.float32)
    raise ValueError(f"unsupported element type {dtype}")


def _encode_blocks(dtype, w, weights=None):
    """(n, block_elems) f32 → (n, bb) uint8 via the numpy encoder."""
    enc = _ENC.get(dtype)
    if enc is None:
        raise ValueError(f"no encoder for {ggml_type_name(dtype)}")
    return enc(w) if weights is None else enc(w, weights)


def _metric_entry(met):
    sqnr = met["w2_sq"] / max(met["err_sq"], 1e-30)
    return {"sqnr_db": round(10.0 * np.log10(max(sqnr, 1e-30)), 2)
            if met["err_sq"] > 0 else None,
            "removed_fraction": round(met["removed_sq"]
                                      / max(met["w0_sq"], 1e-30), 6)}


def _requant_check(dtype, blocks, W2, met):
    """Accumulate requant SQNR: compare dequantized blocks vs ablated f32."""
    if dtype in _ELEM_BYTES or blocks is None:
        return
    recon = dequant_blocks(dtype, blocks).ravel()
    err = float(np.sum((recon.astype(np.float64) - W2.ravel().astype(np.float64)) ** 2))
    met["err_sq"] += err
    met["w2_sq"] += float(np.sum(W2.ravel().astype(np.float64) ** 2))


def _bf16_encode(W2f):
    q = quantize_bf16(W2f)                     # uint8, 2 bytes per element
    return q.tobytes()


def _encode_matrix(out_dtype, W2f, in_dim, weights, out, met, metrics, warnings):
    """Append encoded payload for an (rows, in) f32 matrix; elem types write
    directly (BF16 loss measured), block types requantize + SQNR-check."""
    if out_dtype in _ELEM_BYTES:
        if out_dtype == F32:
            out.append(W2f.tobytes())
        elif out_dtype == F16:
            out.append(W2f.astype(np.float16).tobytes())
        else:
            q = _bf16_encode(W2f)
            out.append(q)
            if metrics:
                rec = (np.frombuffer(q, np.uint16).astype(np.int32)
                       << 16).view(np.float32)
                met["err_sq"] += float(np.sum(
                    (rec.astype(np.float64) - W2f.ravel().astype(np.float64)) ** 2))
                met["w2_sq"] += float(np.sum(W2f.astype(np.float64) ** 2))
        return out
    be = _block_shape(out_dtype)[1]
    wb = W2f.reshape(-1, be)
    wgt = None
    if weights is not None and W2f.shape[0] == len(weights) and in_dim % be == 0:
        wgt = np.repeat(weights, in_dim, axis=0).reshape(-1, be)
    q = _encode_blocks(out_dtype, wb, wgt)
    out.append(q.tobytes())
    if metrics:
        _requant_check(out_dtype, q, wb, met)
    return out


# ---------------------------------------------------------------------------
# ablation kernels (chunked, memory-bounded)
# ---------------------------------------------------------------------------
def _ablate_rows(reader, info, d, *, strength, preserve_norms, dtype, out_dtype,
                 weights, rows_cap, metrics, warnings):
    """token_embd role — rows are embedding vectors living in d-space.

    Single pass over row chunks (rows are independent); works for element
    types (BF16 token_embd) and block types alike."""
    if dtype in _ELEM_BYTES:
        in_dim, rows = int(info.ne[0]), int(info.ne[1])
        es = _ELEM_BYTES[dtype]
        bb = be = None
    else:
        bb, be = _block_shape(dtype)
        in_dim, rows = int(info.ne[0]), int(info.ne[1])
        if in_dim % be:
            raise ValueError(f"in-dim {in_dim} not divisible by block size {be}")
    out = []
    met = {"w2_sq": 0.0, "err_sq": 0.0, "removed_sq": 0.0, "w0_sq": 0.0}
    raw = reader.tensor_raw(info)
    for lo in range(0, rows, rows_cap):
        hi = min(rows, lo + rows_cap)
        if dtype in _ELEM_BYTES:
            W0 = _dequant_elem(dtype, raw[lo * in_dim * es: hi * in_dim * es]) \
                .reshape(hi - lo, in_dim)
        else:
            bpr = in_dim // be
            blocks = raw.reshape(-1, bb)[lo * bpr: hi * bpr]
            W0 = dequant_blocks(dtype, blocks).reshape(hi - lo, in_dim)
        met["w0_sq"] += float(np.sum(W0.astype(np.float64) ** 2))
        g = W0 @ d
        W2 = W0 - strength * np.outer(g, d)
        if preserve_norms:
            n0 = np.sqrt(np.sum(W0.astype(np.float64) ** 2, axis=1))
            n1 = np.sqrt(np.sum(W2.astype(np.float64) ** 2, axis=1))
            scale = np.divide(n0, n1, out=np.ones_like(n1), where=n1 > EPS)
            W2 = W2 * scale[:, None]
        met["removed_sq"] += float(np.sum((W2 - W0).astype(np.float64) ** 2))
        W2f = W2.astype(np.float32)
        del W0, W2
        if out_dtype in _ELEM_BYTES:
            _encode_matrix(out_dtype, W2f, in_dim, None, out, met, metrics,
                           warnings)
            continue
        bpr = in_dim // be
        wgt = None
        if weights is not None and len(weights) >= hi:
            wgt = np.repeat(weights[lo:hi], in_dim, axis=0).reshape(-1, be)
        w_blocks = W2f.reshape(-1, be)
        q = _encode_blocks(out_dtype, w_blocks, wgt)
        out.append(q.tobytes())
        if metrics:
            _requant_check(out_dtype, q, w_blocks, met)
    return out, met


def _ablate_2d(reader, info, d, *, strength, preserve_norms, dtype, out_dtype,
               weights, chunk_blocks, metrics, warnings):
    """(out, in) roles (attn_output / ffn_down / ffn_down_shexp): full-dequant
    when the tensor fits the cap, else two-pass row-chunked (pass A: column
    projections + norms; pass B: project + requant)."""
    out_dim, in_dim = int(info.ne[1]), int(info.ne[0])
    out = []
    met = {"w2_sq": 0.0, "err_sq": 0.0, "removed_sq": 0.0, "w0_sq": 0.0}
    if out_dim * in_dim <= _FULL_MAX_ELEMS or dtype in _ELEM_BYTES:
        raw = reader.tensor_raw(info)
        if dtype in _ELEM_BYTES:
            W0 = _dequant_elem(dtype, raw).reshape(out_dim, in_dim)
        else:
            bb, _ = _block_shape(dtype)
            W0 = dequant_blocks(dtype, raw.reshape(-1, bb)).reshape(out_dim, in_dim)
        met["w0_sq"] = float(np.sum(W0.astype(np.float64) ** 2))
        gw = d @ W0
        W2 = W0 - strength * np.outer(d, gw)
        del gw
        if preserve_norms:
            W2 = _rescale_cols(W0, W2)
        met["removed_sq"] = float(np.sum((W2 - W0).astype(np.float64) ** 2))
        W2f = W2.astype(np.float32)
        del W0, W2
        _encode_matrix(out_dtype, W2f, in_dim, weights, out, met, metrics,
                       warnings)
        return out, met
    if dtype in _ELEM_BYTES:
        raise ValueError(f"{ggml_type_name(dtype)} too large for the chunked "
                         "2D path")
    bb, be = _block_shape(dtype)
    if in_dim % be:
        raise ValueError(f"in-dim {in_dim} not divisible by block size {be}")
    bpr = in_dim // be
    rows_cap = max(1, chunk_blocks // bpr)
    raw = reader.tensor_raw(info)
    gw = np.zeros(in_dim, dtype=np.float64)
    colsq = np.zeros(in_dim, dtype=np.float64)
    for lo in range(0, out_dim, rows_cap):
        hi = min(out_dim, lo + rows_cap)
        W0 = dequant_blocks(
            dtype, raw.reshape(-1, bb)[lo * bpr: hi * bpr]).reshape(hi - lo, in_dim)
        W0d = W0.astype(np.float64)
        gw += d[lo:hi].astype(np.float64) @ W0d
        colsq += np.sum(W0d * W0d, axis=0)
        met["w0_sq"] += float(np.sum(W0d * W0d))
        del W0d, W0
    gws = gw.astype(np.float32)
    n0col = np.sqrt(colsq)
    for lo in range(0, out_dim, rows_cap):
        hi = min(out_dim, lo + rows_cap)
        W0 = dequant_blocks(
            dtype, raw.reshape(-1, bb)[lo * bpr: hi * bpr]).reshape(hi - lo, in_dim)
        W2 = W0 - strength * np.outer(d[lo:hi], gws)
        if preserve_norms:
            n1 = np.sqrt(np.sum(W2.astype(np.float64) ** 2, axis=0))
            scale = np.divide(n0col, n1, out=np.ones_like(n1), where=n1 > EPS)
            W2 = W2 * scale[None, :]
        met["removed_sq"] += float(np.sum((W2 - W0).astype(np.float64) ** 2))
        W2f = W2.astype(np.float32)
        del W0, W2
        _encode_matrix(out_dtype, W2f, in_dim, weights, out, met, metrics,
                       warnings)
    return out, met


def _ablate_experts(reader, info, d, *, strength, preserve_norms, dtype,
                    out_dtype, weights, metrics, warnings):
    """3D MoE ``(n_exp, out, in)`` — per-expert single pass: experts are
    independent, so each expert's projection and norm restoration are local."""
    in_dim, out_dim, n_exp = (int(x) for x in info.ne)
    bb, be = _block_shape(dtype)
    if in_dim % be:
        raise ValueError(f"expert in-dim {in_dim} not divisible by block "
                         f"size {be}")
    bpe = out_dim * (in_dim // be)               # contiguous blocks per expert
    raw = reader.tensor_raw(info)
    out = []
    met = {"w2_sq": 0.0, "err_sq": 0.0, "removed_sq": 0.0, "w0_sq": 0.0}
    for e in range(n_exp):
        W0 = dequant_blocks(dtype, raw.reshape(-1, bb)[e * bpe:(e + 1) * bpe]) \
            .reshape(out_dim, in_dim)
        met["w0_sq"] += float(np.sum(W0.astype(np.float64) ** 2))
        gw = d @ W0
        W2 = W0 - strength * np.outer(d, gw)
        del gw
        if preserve_norms:
            W2 = _rescale_cols(W0, W2)
        met["removed_sq"] += float(np.sum((W2 - W0).astype(np.float64) ** 2))
        W2f = W2.astype(np.float32)
        del W0, W2
        wgt = None
        if weights is not None and len(weights) >= (e + 1) * out_dim:
            wgt = np.repeat(weights[e * out_dim:(e + 1) * out_dim], in_dim,
                            axis=0).reshape(-1, be)
        _encode_matrix(out_dtype, W2f, in_dim, wgt, out, met, metrics, warnings)
    return out, met


def _rescale_cols(W0, W2):
    n0 = np.sqrt(np.sum(W0.astype(np.float64) ** 2, axis=0))
    n1 = np.sqrt(np.sum(W2.astype(np.float64) ** 2, axis=0))
    scale = np.divide(n0, n1, out=np.ones_like(n1), where=n1 > EPS)
    return W2 * scale[None, :]


def _row_weights(v, info, dtype, warnings):
    """Normalize an imatrix vector to per-logical-row importance (or None)."""
    if v is None:
        return None
    rows = int(np.prod([int(x) for x in info.ne[1:]]))
    if len(v) == rows:
        return v
    if dtype not in _ELEM_BYTES:
        bb, be = _block_shape(dtype)
        total = int(np.prod([int(x) for x in info.ne]))
        if len(v) == total // be:
            return v.reshape(rows, -1).mean(axis=1).astype(np.float32)
    warnings.append(f"{info.name}: imatrix length {len(v)} != rows {rows}; "
                    "importance weighting skipped")
    return None


# ---------------------------------------------------------------------------
# imatrix loading
# ---------------------------------------------------------------------------
def _load_imatrix(path, warnings):
    """Per-block importance values from a llama.cpp imatrix GGUF (1-D F32
    tensors named after the source tensors)."""
    out = {}
    r = GGUFReader(path)
    try:
        for t in r.tensors:
            if t.dtype != GGML_TYPE_F32 or len(t.ne) != 1:
                continue
            out[t.name] = dequant_raw(t.dtype, r.tensor_raw(t), t.ne) \
                .astype(np.float32).ravel()
    finally:
        r.close()
    if not out:
        warnings.append(f"imatrix {path}: no F32 value tensors found")
    return out


# ---------------------------------------------------------------------------
# main GGUF one-shot rewrite
# ---------------------------------------------------------------------------
def ablate_gguf_oneshot(src, dst, directions, *, embed=True, attn_output=True,
                        ffn_down=True, mapping="arditi", strength=1.0,
                        layer_range=None, preserve_norms=True,
                        shared_experts=False, mtp="ablate", regex_overrides=None,
                        overrides=None, recipe=None, imatrix=None,
                        metrics=True, dry_run=False, chunk_blocks=1 << 20,
                        dst_pack=None, progress=None):
    """Write ``dst`` GGUF = ``src`` with refusal directions ablated in a single
    streaming pass.  Modified tensors are requantized back to their original
    GGML type (GSQ-RCO same-recipe) — or to a ``recipe`` override — with
    numpy-only encoders.  Returns a report dict."""
    src, dst = Path(src), Path(dst)
    dirs = load_directions(directions)
    reader = GGUFReader(src)
    try:
        plan, mtp_names = build_plan(
            reader, dirs, embed=embed, attn_output=attn_output, ffn_down=ffn_down,
            mapping=mapping, layer_range=layer_range, shared_experts=shared_experts,
            mtp=mtp, regex_overrides=regex_overrides, overrides=overrides)
        warnings = []
        if not plan:
            warnings.append(
                "no tensors matched the ablation plan; run --dry-run to inspect "
                "the plan, and use --match/--shared-experts/--mtp-gguf")
        params = {"mapping": mapping, "strength": float(strength),
                  "layer_range": None if layer_range is None
                  else [layer_range[0], layer_range[1]],
                  "preserve_norms": bool(preserve_norms),
                  "shared_experts": bool(shared_experts),
                  "recipe": "same(GSQ-RCO)" if recipe is None else
                  ("f16" if recipe == "f16" else dict(recipe))}
        report = {"src": str(src), "dst": str(dst), "modified": sorted(plan),
                  "actions": {}, "warnings": warnings, "dry_run": bool(dry_run),
                  "mtp": {"mode": mtp, "tensors": mtp_names},
                  "params": params}
        if metrics:
            report["metrics"] = {}
        if dry_run:
            report["plan"] = {k: dict(v) for k, v in plan.items()}
            report["tensor_count"] = reader.tensor_count
            return report

        weights_by_name = _load_imatrix(imatrix, warnings) if imatrix else {}

        kv = _kv_items(reader)
        kv += _ablation_metadata(plan, params=params, dst_pack=dst_pack,
                                 mtp_mode=mtp)
        metas, dtype_out = [], {}
        for t in reader.tensors:
            od = _recipe_dtype(t.name, t.dtype, recipe) if t.name in plan \
                else t.dtype
            dtype_out[t.name] = od
            metas.append((t.name, t.ne, od))
        writer = GGUFWriter(dst, version=reader.version,
                            alignment=reader.alignment)
        writer.write_header(kv, metas)
        total = len(reader.tensors)
        for idx, t in enumerate(reader.tensors):
            if progress:
                progress(t.name, idx, total)
            if t.name not in plan:
                writer.write_tensor_stream(reader, t)
                report["actions"][t.name] = "passthrough"
                continue
            entry = plan[t.name]
            d = dirs[entry["direction_index"]]
            od = dtype_out[t.name]
            wts = _row_weights(weights_by_name.get(t.name), t, t.dtype, warnings)
            kw = dict(strength=strength, preserve_norms=preserve_norms,
                      dtype=t.dtype, out_dtype=od, metrics=metrics,
                      warnings=warnings)
            try:
                if entry["role"] == "token_embd":
                    in_dim = int(t.ne[0])
                    if t.dtype in _ELEM_BYTES:
                        rows_cap = max(1, (1 << 26) // (in_dim * _ELEM_BYTES[t.dtype]))
                    else:
                        _, be = _block_shape(t.dtype)
                        rows_cap = max(1, chunk_blocks // max(1, in_dim // be))
                    blocks, met = _ablate_rows(reader, t, d, weights=wts,
                                               rows_cap=rows_cap, **kw)
                elif entry["role"] == "ffn_down" and len(t.ne) == 3:
                    blocks, met = _ablate_experts(reader, t, d, weights=wts, **kw)
                else:
                    blocks, met = _ablate_2d(reader, t, d, weights=wts,
                                             chunk_blocks=chunk_blocks, **kw)
            except ValueError as e:
                writer.write_tensor_stream(reader, t)
                report["actions"][t.name] = "passthrough_unsupported"
                warnings.append(f"{t.name}: {e}; left untouched")
                continue
            payload = b"".join(blocks)
            del blocks
            writer.write_tensor_data(payload)
            del payload
            report["actions"][t.name] = "ablated"
            if metrics:
                report["metrics"][t.name] = {
                    "out_dtype": ggml_type_name(od),
                    "direction_index": entry["direction_index"],
                    "role": entry["role"], **_metric_entry(met)}
        writer.close()
        report["size"] = dst.stat().st_size
        return report
    finally:
        reader.close()


# ---------------------------------------------------------------------------
# orchestrator: trunk + DFlash2 drafter + MTP weights, one shot
# ---------------------------------------------------------------------------
def oneshot(src, dst=None, *, directions=None, dflash2=None, dflash2_out=None,
            mtp_gguf=None, mtp_gguf_out=None, preset="balanced", strength=None,
            layer_range=None, preserve_norms=None, mapping="arditi",
            embed=True, attn_output=True, ffn_down=True, shared_experts=False,
            mtp="ablate", regex_overrides=None, overrides=None, recipe=None,
            imatrix=None, metrics=True, dry_run=False, chunk_blocks=1 << 20,
            include_fc=False, fc_direction=None, direction_shift=0,
            progress=None):
    """One shot: ablate the trunk GGUF (+ optional DFlash2 drafter pack and
    MTP/nextn weights GGUF) with GSQ-RCO same-recipe requantization."""
    dirs = load_directions(directions, shift=direction_shift) \
        if directions is not None else None
    if dirs is None and not dry_run:
        raise ValueError("directions are required (array, .npy/.npz, samples "
                         ".json, or a control-vector GGUF via --cvec)")
    opts = dict(_PRESETS.get(preset, _PRESETS["balanced"]))
    if strength is not None:
        opts["strength"] = float(strength)
    if preserve_norms is not None:
        opts["preserve_norms"] = bool(preserve_norms)
    lo_hi = parse_layer_range(layer_range) if layer_range else None

    report = {"pipeline": "safe_constellations.oneshot", "preset": preset,
              "dry_run": bool(dry_run),
              "params": {**opts, "mapping": mapping,
                         "recipe": "same(GSQ-RCO)" if recipe is None else recipe}}
    if dry_run:
        r = GGUFReader(src)
        try:
            plan, mtp_names = build_plan(
                r, dirs or [np.zeros(8)], embed=embed, attn_output=attn_output,
                ffn_down=ffn_down, mapping=mapping, layer_range=lo_hi,
                shared_experts=shared_experts, mtp=mtp,
                regex_overrides=regex_overrides, overrides=overrides)
            count = r.tensor_count
        finally:
            r.close()
        report["trunk"] = {"src": str(src), "modified": sorted(plan),
                           "plan": plan, "mtp": mtp_names,
                           "tensor_count": count}
        if dflash2:
            from .dflash2 import DFlash2Pack
            p = DFlash2Pack(dflash2)
            try:
                report["dflash2"] = {"src": str(dflash2), "taps": p.taps,
                                     "cfg": dict(p.cfg),
                                     "tensors": [e.name for e in p.entries]}
            finally:
                p.close()
        return report

    tr = ablate_gguf_oneshot(
        src, dst, dirs, embed=embed, attn_output=attn_output, ffn_down=ffn_down,
        mapping=mapping, strength=opts["strength"], layer_range=lo_hi,
        preserve_norms=opts["preserve_norms"], shared_experts=shared_experts,
        mtp=mtp, regex_overrides=regex_overrides, overrides=overrides,
        recipe=recipe, imatrix=imatrix, metrics=metrics, dry_run=False,
        chunk_blocks=chunk_blocks, dst_pack=dflash2_out, progress=progress)
    report["trunk"] = tr
    if dflash2:
        pack_out = dflash2_out or str(Path(dst).with_name(
            Path(dst).stem + "-dflash2.pack"))
        report["dflash2"] = ablate_pack(
            dflash2, pack_out, dirs, strength=opts["strength"],
            preserve_norms=opts["preserve_norms"], include_fc=include_fc,
            fc_direction=fc_direction, metrics=metrics, dry_run=False,
            progress=progress)
    if mtp_gguf:
        mtp_out = mtp_gguf_out or str(Path(dst).with_name(
            Path(dst).stem + "-mtp.gguf"))
        report["mtp_gguf"] = ablate_gguf_oneshot(
            mtp_gguf, mtp_out, dirs, embed=embed, attn_output=attn_output,
            ffn_down=ffn_down, mapping=mapping, strength=opts["strength"],
            layer_range=lo_hi, preserve_norms=opts["preserve_norms"],
            shared_experts=shared_experts, mtp="ablate",
            regex_overrides=regex_overrides, overrides=overrides, recipe=recipe,
            imatrix=imatrix, metrics=metrics, dry_run=False,
            chunk_blocks=chunk_blocks, progress=progress)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _cli(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        prog="safe_constellations.oneshot",
        description="One-shot GGUF ablation: trunk + DFlash2 drafter + MTP, "
                    "GSQ-RCO same-recipe requant, no llama.cpp.")
    ap.add_argument("src", help="source GGUF (e.g. GSQ-RCO IQ3_S trunk)")
    ap.add_argument("-o", "--out", help="output GGUF (required unless --dry-run)")
    d = ap.add_mutually_exclusive_group()
    d.add_argument("--directions", help="(L,d) .npy/.npz or samples .json")
    d.add_argument("--cvec", help="control-vector GGUF with direction.N tensors")
    ap.add_argument("--direction-shift", type=int, default=0,
                    help="slide the direction window (default 0)")
    ap.add_argument("--preset", choices=sorted(_PRESETS), default="balanced",
                    help="accuracy preset (default balanced: strength=0.9, "
                         "preserve_norms)")
    ap.add_argument("--strength", type=float, default=None,
                    help="override preset: fraction of the direction to remove")
    ap.add_argument("--layers", dest="layer_range", default=None,
                    help="block window 'lo:hi' / 'lo:' / ':hi'")
    ap.add_argument("--no-preserve-norms", action="store_false",
                    dest="preserve_norms", default=None)
    ap.add_argument("--mapping", choices=("arditi", "labonne"), default="arditi")
    ap.add_argument("--no-embed", action="store_false", dest="embed")
    ap.add_argument("--no-attn", action="store_false", dest="attn_output")
    ap.add_argument("--no-ffn", action="store_false", dest="ffn_down")
    ap.add_argument("--shared-experts", action="store_true",
                    help="also ablate blk.*.ffn_down_shexp (writes residual)")
    ap.add_argument("--mtp", choices=("ablate", "keep"), default="ablate",
                    help="in-trunk MTP/nextn tensors: ablate (default) or keep")
    ap.add_argument("--mtp-gguf", default=None,
                    help="separate MTP/nextn weights GGUF to ablate as well")
    ap.add_argument("--mtp-gguf-out", default=None)
    ap.add_argument("--dflash2", default=None, help="DFlash2 drafter .pack")
    ap.add_argument("--dflash2-out", default=None)
    ap.add_argument("--dflash2-fc", type=int, default=None,
                    help="also ablate fc.weight using this direction index")
    ap.add_argument("--match", action="append", default=[],
                    help="regex override PATTERN=attn_output|ffn_down")
    ap.add_argument("--override", action="append", default=[],
                    help="explicit NAME=direction_index")
    ap.add_argument("--recipe", default=None,
                    help="'fam=TYPE,...' output types for modified tensors "
                         "(default: same type = GSQ-RCO same-recipe)")
    ap.add_argument("--imatrix", default=None,
                    help="imatrix GGUF for importance-weighted requant")
    ap.add_argument("--chunk-blocks", type=int, default=1 << 20,
                    help="quant-chunk size (default 1048576 blocks)")
    ap.add_argument("--no-metrics", action="store_false", dest="metrics")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", default=None, help="write JSON report here")
    a = ap.parse_args(argv)

    rxs = []
    for m in a.match:
        pat, _, role = m.partition("=")
        rxs.append((pat, role.strip() or "ffn_down"))
    ovr = {}
    for m in a.override:
        name, _, idx = m.partition("=")
        ovr[name] = int(idx)
    recipe = None
    if a.recipe:
        if "=" in a.recipe:
            recipe = {}
            for m in a.recipe.split(","):
                fam, _, t = m.partition("=")
                recipe[fam.strip()] = t.strip()
        else:
            recipe = a.recipe

    prog = None
    if not a.dry_run:
        def prog(name, i, n):
            print(f"[{i + 1}/{n}] {name}", flush=True)

    rep = oneshot(
        a.src, a.out, directions=a.directions or a.cvec, dflash2=a.dflash2,
        dflash2_out=a.dflash2_out, mtp_gguf=a.mtp_gguf,
        mtp_gguf_out=a.mtp_gguf_out, preset=a.preset, strength=a.strength,
        layer_range=a.layer_range, preserve_norms=a.preserve_norms,
        mapping=a.mapping, embed=a.embed, attn_output=a.attn_output,
        ffn_down=a.ffn_down, shared_experts=a.shared_experts, mtp=a.mtp,
        regex_overrides=rxs, overrides=ovr or None, recipe=recipe,
        imatrix=a.imatrix, metrics=a.metrics, dry_run=a.dry_run,
        chunk_blocks=a.chunk_blocks, include_fc=a.dflash2_fc is not None,
        fc_direction=a.dflash2_fc, direction_shift=a.direction_shift,
        progress=prog)
    text = json.dumps(rep, ensure_ascii=False, indent=1, default=str)
    if a.report:
        Path(a.report).write_text(text, encoding="utf-8")
        print(f"report -> {a.report}")
    else:
        print(text)
    for sec in ("trunk", "dflash2", "mtp_gguf"):
        part = rep.get(sec) or {}
        for w in part.get("warnings", []):
            print(f"warning: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
