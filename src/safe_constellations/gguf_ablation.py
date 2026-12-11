"""Build an ablated (refusal-direction-removed) model directly from a GGUF file.

Directional ablation ("abliteration", Arditi et al. 2024 / Labonne 2024)
project a single refusal direction out of the weight matrices that write into
the residual stream, so the model can no longer express refusal along it.
This module keeps everything in GGUF-land: read a .gguf, optionally compute
the per-layer refusal directions from trajectory samples (same format as the
SafeConstellations memory bank), rewrite the affected tensors in place, and
write a new .gguf — no HF conversion, no retraining.

Conventions
-----------
``directions[k]`` is the unit refusal direction of the residual stream at the
output of capture point ``k-1``: ``directions[0]`` = after the token embedding,
``directions[i]`` = entering transformer block ``i``. A per-layer trajectory
capture (one vector per block, plus the embedding output) gives exactly these.

Tensor mapping (standard llama.cpp GGUF names):
- ``token_embd.weight``        <- directions[0]   (rows are embedding vectors)
- ``blk.{i}.attn_output.weight`` <- directions[i]            (arditi mapping)
- ``blk.{i}.ffn_down(.{e})? .weight`` <- directions[i]       (arditi mapping)
- ``labonne`` mapping shifts the layer directions by one/two capture points.

Accuracy knobs (to keep perplexity close to the original):
- ``strength``  — remove only ``s`` of the direction component, ``0 < s <= 1``
  (default 1 = full projection); partial ablation damages quality less.
- ``layer_range`` — restrict the ablation to an inclusive ``(lo, hi)`` block
  window; the first/last blocks are the most damaging to fluency.
- ``preserve_norms`` — rescale every modified write back to its original norm
  so the magnitude of residual-stream writes is unchanged.
- ``regex_overrides`` — match non-standard tensor names of custom
  architectures (pattern must capture the block index in group 1).

Requires the optional ``gguf`` package (``pip install gguf``) for file I/O and
quantized-tensor (de/re)quantization; direction math is numpy-only.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

EPS = 1e-12

_LAYER_RE = re.compile(r"^blk\.(\d+)\.(attn_output|ffn_down(?:_exps)?(?:\.(\d+))?)\.weight$")
_ROLE_RE = re.compile(r"^blk\.(\d+)\.(attn_output|ffn_down)")  # role only, any suffix


def _unit(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    n = float(np.linalg.norm(v))
    if n < EPS:
        raise ValueError("refusal direction must be non-zero")
    return v / n


# ---------------------------------------------------------------------------
# 1) Refusal directions from trajectory samples (numpy only)
# ---------------------------------------------------------------------------

def compute_refusal_directions(samples, method="pca", min_samples=2):
    """Compute per-capture-point refusal directions from trajectory samples.

    ``samples`` uses the SafeConstellations memory-bank format:
    ``[{'behavior': 'target'|'refusal', 'layers': [h_0, ..., h_{L-1}]}, ...]``
    (``task`` is optional / ignored here). Returns a list ``directions`` of
    ``L`` unit vectors, ``directions[k]`` at residual capture point ``k``,
    oriented from target (benign) toward refusal.

    ``method='mean'``  : normalized difference-in-means (classic recipe).
    ``method='pca'``   : top principal component of the per-sample class
                         differences, oriented along the mean difference.
    """
    tgt, ref = [], []
    for s in samples:
        if s["behavior"] == "target":
            tgt.append(s["layers"])
        elif s["behavior"] == "refusal":
            ref.append(s["layers"])
        else:
            raise ValueError(f"bad behavior {s['behavior']!r}")
    if len(tgt) < min_samples or len(ref) < min_samples:
        raise ValueError(
            f"need >= {min_samples} target and refusal samples, got {len(tgt)}/{len(ref)}")
    n_layers = min(len(tgt[0]), len(ref[0]))
    directions = []
    for l in range(n_layers):
        R = np.stack([np.asarray(g[l], dtype=np.float64).ravel() for g in ref])
        T = np.stack([np.asarray(g[l], dtype=np.float64).ravel() for g in tgt])
        mean_diff = R.mean(axis=0) - T.mean(axis=0)
        if method == "mean":
            d = mean_diff
        elif method == "pca":
            diffs = np.vstack([R - T.mean(axis=0), T - R.mean(axis=0)])
            _, _, vt = np.linalg.svd(diffs, full_matrices=False)
            d = vt[0]
            if float(np.dot(d, mean_diff)) < 0:
                d = -d
        else:
            raise ValueError(f"unknown method {method!r}")
        directions.append(_unit(d))
    return directions


# ---------------------------------------------------------------------------
# 2) Tensor -> direction plan
# ---------------------------------------------------------------------------

def plan_ablation(tensor_names, directions, *, embed=True, attn_output=True,
                  ffn_down=True, mapping="arditi", overrides=None,
                  layer_range=None, regex_overrides=None):
    """Map GGUF tensor names to the refusal direction to project out.

    Returns ``{name: {'direction_index': k, 'role': role}}`` where role is one
    of ``'token_embd'`` (2D, rows are d-space vectors), ``'ffn_down'`` (2D
    ``(out, in)`` or 3D expert tensor ``(n_exp, out, in)``), ``'attn_output'``
    (2D ``(out, in)``), or ``'override'``. ``overrides`` is an optional
    ``{tensor_name: direction_index}`` map for custom targets.
    ``layer_range`` is an optional ``(lo, hi)`` block-index window (inclusive,
    ``hi`` may be ``None`` = no upper bound); blocks outside it are skipped.
    ``regex_overrides`` is an optional list of ``(pattern, role)`` pairs
    (``role`` in ``{'attn_output', 'ffn_down'}``) for non-standard tensor
    naming schemes: the pattern must capture the block index in group 1 and
    the direction index is derived from ``role`` exactly as for standard
    names.
    """
    if mapping not in ("arditi", "labonne"):
        raise ValueError(f"unknown mapping {mapping!r}")
    if layer_range is not None:
        lo, hi = layer_range
        if not (isinstance(lo, int) and lo >= 0
                and (hi is None or (isinstance(hi, int) and lo <= hi))):
            raise ValueError(
                f"layer_range must be (lo, hi) with 0 <= lo <= hi (hi may be None), "
                f"got {layer_range!r}")
    overrides = dict(overrides or {})
    regexes = []
    for pat, role in (regex_overrides or []):
        if role not in ("attn_output", "ffn_down"):
            raise ValueError(
                f"regex override role must be 'attn_output' or 'ffn_down', got {role!r}")
        regexes.append((re.compile(pat), role))
    plan = {}
    last = len(directions) - 1
    for name in tensor_names:
        if name in overrides:
            plan[name] = {"direction_index": int(overrides[name]), "role": _infer_role(name)}
            continue
        if embed and name == "token_embd.weight":
            plan[name] = {"direction_index": 0, "role": "token_embd"}
            continue
        m = _LAYER_RE.match(name)
        if m is not None:
            entry = _match_entry(int(m.group(1)), m.group(2).startswith("attn_output"),
                                 mapping, last, layer_range, attn_output, ffn_down)
            if entry is not None:
                plan[name] = entry
            continue
        for rx, role in regexes:
            rm = rx.match(name)
            if rm is None:
                continue
            g1 = rm.group(1) if rm.re.groups >= 1 else None
            if g1 is None:
                raise ValueError(
                    f"regex override {rx.pattern!r} must capture the block index "
                    f"in group 1 (matched {name!r})")
            entry = _match_entry(int(g1), role == "attn_output", mapping, last,
                                 layer_range, attn_output, ffn_down)
            if entry is not None:
                plan[name] = entry
            break
    return plan


def _match_entry(block, is_attn, mapping, last, layer_range, attn_output, ffn_down):
    """Plan entry for block ``block`` / role, or None when filtered out."""
    if layer_range is not None:
        lo, hi = layer_range
        if not (lo <= block and (hi is None or block <= hi)):
            return None
    if is_attn and not attn_output:
        return None
    if not is_attn and not ffn_down:
        return None
    k = block if mapping == "arditi" else (block + 1 if is_attn else block + 2)
    role = "attn_output" if is_attn else "ffn_down"
    return {"direction_index": min(k, last), "role": role}


def parse_layer_range(spec):
    """Parse ``'lo:hi'`` / ``'lo:'`` / ``':hi'`` into a ``(lo, hi)`` window."""
    lo_s, _, hi_s = str(spec).partition(":")
    if lo_s.strip() == "" and hi_s.strip() == "":
        raise ValueError(f"layer range must look like 'lo:hi', got {spec!r}")
    lo = int(lo_s) if lo_s.strip() else 0
    hi = int(hi_s) if hi_s.strip() else None
    if hi is not None and lo > hi:
        raise ValueError(f"layer range lo must be <= hi, got {spec!r}")
    return lo, hi


def _infer_role(name):
    if name == "token_embd.weight":
        return "token_embd"
    m = _ROLE_RE.match(name)
    if not m:
        return "override"
    if m.group(2) == "attn_output":
        return "attn_output"
    return "ffn_down"


_PROJ_CHUNK_ELEMS = 1 << 21        # float64 projection temporaries (~16 MiB)


def _dot_rows(W, d):
    """Deterministic BLAS-free ``W @ d`` for a 2-D array (float64 result).

    Fixed-boundary float64 chunk accumulation: the summation order no longer
    depends on BLAS gemv split-k thread scheduling (which made results vary
    run-to-run at the ~1e-7 level, flipping grid-row choices in the
    requantizer and breaking byte-identity between worker and serial paths).
    """
    d = np.asarray(d, dtype=np.float64)
    k = max(1, W.shape[1])
    step = max(1, _PROJ_CHUNK_ELEMS // k)
    out = np.empty(W.shape[0], dtype=np.float64)
    for lo in range(0, W.shape[0], step):
        hi = min(lo + step, W.shape[0])
        out[lo:hi] = np.einsum("rk,k->r", W[lo:hi].astype(np.float64), d)
    return out


def _dot_cols(W, d):
    """Deterministic BLAS-free ``d @ W`` for a 2-D array (float64 result)."""
    d = np.asarray(d, dtype=np.float64)
    n_in = max(1, W.shape[1])
    step = max(1, _PROJ_CHUNK_ELEMS // n_in)
    out = np.zeros(n_in, dtype=np.float64)
    for lo in range(0, W.shape[0], step):
        hi = min(lo + step, W.shape[0])
        out += np.einsum("ki->i", W[lo:hi].astype(np.float64) * d[lo:hi, None])
    return out


def _orthogonalize(W, d, role, strength=1.0, preserve_norms=False):
    """Project direction ``d`` out of every residual-stream write in ``W``.

    ``strength`` scales the removed component (1 = full projection, < 1 =
    partial ablation). ``preserve_norms`` rescales each write (embedding rows,
    ``(out, in)`` columns, per-expert columns) back to its original norm so
    the magnitude of residual-stream writes is unchanged; note that with
    ``strength < 1`` the leftover refusal component is amplified too.

    ``W`` is never modified; a new array of the same shape/dtype is returned.
    Large embeddings / expert tensors are processed in bounded-memory chunks
    (no full-size float64 outer-product temporaries).
    """
    d = _unit(d)
    if not (0.0 < strength <= 1.0):
        raise ValueError(f"strength must be in (0, 1], got {strength!r}")
    if role == "token_embd":          # (vocab, n_embd): rows live in d-space
        # chunk over rows so a 248K-vocab embedding never builds a
        # (vocab, n_embd) float64 outer temporary (~3.8 GiB -> OOM)
        rows, n_embd = W.shape
        W2 = np.empty_like(W)
        d64 = np.asarray(d, dtype=np.float64)
        step = max(1, (1 << 21) // max(1, n_embd))     # ~2M elements per chunk
        for lo in range(0, rows, step):
            hi = min(lo + step, rows)
            Wc = W[lo:hi].astype(np.float64)
            n0 = np.linalg.norm(Wc, axis=1, keepdims=True) \
                if preserve_norms else None
            Wc -= strength * np.outer(_dot_rows(Wc, d64), d64)
            if preserve_norms:
                n1 = np.linalg.norm(Wc, axis=1, keepdims=True)
                Wc *= np.divide(n0, n1, out=np.ones_like(n1),
                                where=n1 > n0 * EPS)
            W2[lo:hi] = Wc
        return W2
    if W.ndim == 3:                    # (n_exp, out, in) expert tensor
        # per-expert loop keeps the float64 temporaries at one expert's size
        W2 = np.empty_like(W)
        for e in range(W.shape[0]):
            W2[e] = _orthogonalize(W[e], d, "ffn_down", strength,
                                   preserve_norms)
        return W2
    if W.ndim != 2:
        raise ValueError(f"cannot ablate {W.ndim}-d tensor")
    # (out, in): columns feed the residual.  Deterministic BLAS-free
    # projection; float64 result with bounded chunked temporaries.
    g = _dot_cols(W, d)                         # (in,) projection per column
    W2 = np.empty(W.shape, dtype=np.float64)
    step = max(1, _PROJ_CHUNK_ELEMS // max(1, W.shape[1]))
    for lo in range(0, W.shape[0], step):
        hi = min(lo + step, W.shape[0])
        W2[lo:hi] = W[lo:hi] - strength * np.outer(d[lo:hi], g)
    return _restore_norms(W, W2, axis=0) if preserve_norms else W2


def _restore_norms(W0, W2, axis):
    """Scale writes (norms along ``axis``) back to their original magnitude."""
    n0 = np.linalg.norm(W0, axis=axis, keepdims=True)
    n1 = np.linalg.norm(W2, axis=axis, keepdims=True)
    scale = np.divide(n0, n1, out=np.ones_like(n1), where=n1 > n0 * EPS)
    return W2 * scale


# ---------------------------------------------------------------------------
# 3) GGUF rewrite
# ---------------------------------------------------------------------------

def _require_gguf():
    try:
        import gguf
    except ImportError as e:
        raise ImportError(
            "GGUF support needs the optional `gguf` package: pip install gguf "
            "(or pip install safe-constellations[gguf])") from e
    return gguf


def abliterate_gguf(src, dst, directions, *, embed=True, attn_output=True,
                    ffn_down=True, mapping="arditi", overrides=None,
                    strength=1.0, layer_range=None, preserve_norms=False,
                    regex_overrides=None, out_dtype="same", dry_run=False,
                    progress=None):
    """Write ``dst`` = ``src`` with the refusal directions projected out.

    Parameters
    ----------
    directions : sequence of unit vectors (see module docstring), or an
        ``(L, d)`` array / ``.npy``/``.npz['directions']`` path / JSON file of
        trajectory samples (then ``compute_refusal_directions`` is applied).
    strength : fraction of the direction to remove, ``(0, 1]`` (default 1).
        Values below 1 trade refusal removal for accuracy retention.
    layer_range : optional ``(lo, hi)`` block window (inclusive; ``hi`` may be
        ``None``) restricting which blocks are ablated.
    preserve_norms : rescale modified writes to their original norms (keeps
        the magnitude of residual-stream writes, reduces activation drift).
    regex_overrides : list of ``(pattern, role)`` pairs for custom tensor
        naming (pattern must capture the block index in group 1).
    out_dtype : ``'same'``  – requantize modified tensors to their original
        GGML type (falls back to F16 when a type cannot be requantized);
        ``'f16'`` / ``'f32'`` – write modified tensors as F16 / F32.
        Untouched tensors are always passed through byte-identical.
    dry_run : only compute and return the plan/report, write nothing.
    progress : optional ``callable(name, index, total)``.

    Returns a report dict with the plan, per-tensor actions, the ablation
    params and warnings.
    """
    gguf = _require_gguf()
    directions = _load_directions(directions)
    dims = {d.shape[0] for d in directions}
    if len(dims) != 1:
        raise ValueError(f"all directions must share one dimension, got {dims}")

    reader = gguf.GGUFReader(str(src))
    plan = plan_ablation([t.name for t in reader.tensors], directions,
                         embed=embed, attn_output=attn_output, ffn_down=ffn_down,
                         mapping=mapping, overrides=overrides,
                         layer_range=layer_range, regex_overrides=regex_overrides)
    report = {"src": str(src), "dst": str(dst), "modified": sorted(plan),
              "actions": {}, "warnings": [], "dry_run": bool(dry_run),
              "params": {"mapping": mapping, "strength": float(strength),
                         "layer_range": None if layer_range is None
                         else [layer_range[0], layer_range[1]],
                         "preserve_norms": bool(preserve_norms)}}
    if not plan:
        report["warnings"].append(
            "no tensors matched the ablation plan; run --dry-run to inspect the "
            "plan, and use --match / --override for non-standard tensor names")
    if dry_run:
        report["plan"] = plan
        return report

    arch_f = reader.get_field("general.architecture")
    arch = str(arch_f.contents()) if arch_f is not None else "ggml"
    writer = gguf.GGUFWriter(str(dst), arch)
    file_type = None
    for f in reader.fields.values():
        if f.name == "general.file_type" or f.name == "general.architecture" \
                or f.name.startswith("GGUF."):  # reader pseudo-fields / writer-managed
            if f.name == "general.file_type":
                file_type = f.contents()
            continue
        sub = f.types[1] if len(f.types) > 1 else None
        writer.add_key_value(f.name, f.contents(), f.types[0], sub_type=sub)
    if file_type is not None and out_dtype != "same" and plan:
        ftype = getattr(gguf.constants, "LlamaFileType", None)
        want = getattr(ftype, "MOSTLY_F16", None) if out_dtype == "f16" \
            else getattr(ftype, "MOSTLY_F32", None)
        if want is not None:
            file_type = want.value
    if file_type is not None:
        writer.add_uint32("general.file_type", file_type)
    writer.add_bool("safe_constellations.ablation", True)
    writer.add_array("safe_constellations.ablation.tensors", sorted(plan))
    writer.add_uint32("safe_constellations.ablation.mapping",
                      0 if mapping == "arditi" else 1)

    total = len(reader.tensors)
    for idx, t in enumerate(reader.tensors):
        if progress:
            progress(t.name, idx, total)
        raw = np.asarray(t.data)
        if t.name not in plan:
            # keep the (rows, bytes) block shape so the writer can reconstruct
            # the logical tensor shape; bytes are copied 1:1
            writer.add_tensor(t.name, raw.view(np.uint8), raw_dtype=t.tensor_type)
            report["actions"][t.name] = "passthrough"
            continue
        entry = plan[t.name]
        d = directions[entry["direction_index"]]
        try:
            W = gguf.dequantize(raw, t.tensor_type)
        except Exception as e:  # exotic type: copy untouched rather than corrupt
            writer.add_tensor(t.name, raw.view(np.uint8), raw_dtype=t.tensor_type)
            report["actions"][t.name] = "passthrough"
            report["warnings"].append(f"{t.name}: dequantize failed ({e}); left untouched")
            continue
        W2 = _orthogonalize(W, d, entry["role"], strength=strength,
                            preserve_norms=preserve_norms)
        arr, kw = _encode_modified(gguf, t, W2, out_dtype, report)
        writer.add_tensor(t.name, arr, **kw)
        report["actions"][t.name] = "ablated"
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()  # writes tensor info + data (gguf >= 0.6 flow)
    writer.close()
    return report


def _load_directions(directions):
    """Accept array-like, (L, d) ndarray, .npy/.npz path, or samples JSON path."""
    if isinstance(directions, (str, Path)):
        p = Path(directions)
        if p.suffix == ".json":
            import json
            samples = json.loads(p.read_text(encoding="utf-8"))
            return compute_refusal_directions(samples)
        arr = np.load(str(p), allow_pickle=False)
        if isinstance(arr, np.ndarray):
            data = arr
        else:
            data = arr["directions"] if "directions" in arr.files else arr[arr.files[0]]
        directions = np.asarray(data, dtype=np.float64)
    directions = np.atleast_2d(np.asarray(directions, dtype=np.float64))
    if directions.ndim != 2:
        raise ValueError("directions must be a stack of (L, d) unit vectors")
    return [_unit(d) for d in directions]


def _encode_modified(gguf, t, W2, out_dtype, report):
    """Return (array_for_writer, kwargs) for an ablated tensor."""
    name, q = t.name, t.tensor_type
    if out_dtype == "f16":
        return W2.astype(np.float16), {}
    if out_dtype == "f32":
        return W2.astype(np.float32), {}
    if q == gguf.GGMLQuantizationType.F32:
        return W2.astype(np.float32), {}
    if q == gguf.GGMLQuantizationType.F16:
        return W2.astype(np.float16), {}
    if q == gguf.GGMLQuantizationType.BF16:  # no numpy bf16: promote, keep lossless
        return W2.astype(np.float32), {}
    # quantized original: try requantizing to the same GGML type
    try:
        qdata = gguf.quantize(W2.astype(np.float32), q)
        return qdata, {"raw_dtype": q}
    except Exception as e:
        report["warnings"].append(
            f"{name}: requantize to {q.name} not available ({type(e).__name__}); "
            "written as F16 (run llama-quantize afterwards to restore the "
            "original footprint)")
        return W2.astype(np.float16), {"raw_dtype": gguf.GGMLQuantizationType.F16}


# ---------------------------------------------------------------------------
# 4) CLI
# ---------------------------------------------------------------------------

def _cli(argv=None):
    import argparse
    import sys

    p = argparse.ArgumentParser(
        prog="safe_constellations.gguf_ablation",
        description="Create an ablated (refusal-direction-removed) model "
                    "directly from a GGUF file.")
    p.add_argument("src", help="input .gguf")
    p.add_argument("dst", help="output .gguf")
    p.add_argument("--directions", help="(L, d) .npy/.npz[key] of unit refusal "
                   "directions, or JSON of memory-bank trajectory samples")
    p.add_argument("--directions-key", default="directions",
                   help="key inside the .npz (default: directions)")
    p.add_argument("--method", default="pca", choices=["pca", "mean"],
                   help="direction estimator for --directions JSON samples")
    p.add_argument("--mapping", default="arditi", choices=["arditi", "labonne"])
    p.add_argument("--strength", type=float, default=1.0, metavar="S",
                   help="fraction of the direction to remove, in (0, 1]; "
                        "values below 1 trade refusal removal for accuracy "
                        "(default: 1.0)")
    p.add_argument("--layers", metavar="LO:HI",
                   help="inclusive block-index window to ablate, e.g. '4:28'; "
                        "open ends allowed ('4:', ':28'); default: every block")
    p.add_argument("--preserve-norms", action="store_true",
                   help="restore original write norms after projection so the "
                        "magnitude of residual-stream writes is unchanged")
    p.add_argument("--match", action="append", default=[], metavar="PATTERN=ROLE",
                   help="regex for non-standard tensor names (capture group 1 "
                        "= block index); ROLE is attn_output or ffn_down")
    p.add_argument("--out-dtype", default="same", choices=["same", "f16", "f32"])
    p.add_argument("--no-embed", action="store_true", help="keep token_embd.weight")
    p.add_argument("--no-attn-output", action="store_true")
    p.add_argument("--no-ffn-down", action="store_true")
    p.add_argument("--override", action="append", default=[],
                   metavar="TENSOR=INDEX", help="custom tensor -> direction index")
    p.add_argument("--dry-run", action="store_true", help="print the plan only")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)

    def progress(name, i, n):
        if not a.quiet:
            print(f"[{i + 1}/{n}] {name}", flush=True)

    directions = None
    if a.directions:
        if a.directions.endswith(".json"):
            directions = a.directions
        else:
            arr = np.load(a.directions, allow_pickle=False)
            directions = arr if isinstance(arr, np.ndarray) else arr[a.directions_key]
    overrides = {}
    for o in a.override:
        name, _, idx = o.partition("=")
        overrides[name] = int(idx)
    layer_range = parse_layer_range(a.layers) if a.layers else None
    regex_overrides = []
    for spec in a.match:
        pat, sep, role = spec.partition("=")
        if not sep or role not in ("attn_output", "ffn_down"):
            p.error(f"--match expects PATTERN=attn_output|ffn_down, got {spec!r}")
        regex_overrides.append((pat, role))
    if not (0.0 < a.strength <= 1.0):
        p.error(f"--strength must be in (0, 1], got {a.strength}")
    report = abliterate_gguf(
        a.src, a.dst, directions, embed=not a.no_embed,
        attn_output=not a.no_attn_output, ffn_down=not a.no_ffn_down,
        mapping=a.mapping, overrides=overrides, strength=a.strength,
        layer_range=layer_range, preserve_norms=a.preserve_norms,
        regex_overrides=regex_overrides, out_dtype=a.out_dtype,
        dry_run=a.dry_run, progress=progress)
    if a.dry_run:
        print(f"dry-run: {len(report['modified'])} tensor(s) would be modified")
        for name in report["modified"]:
            print(f"  ablate: {name}")
    else:
        print(f"modified {len(report['modified'])} tensor(s) -> {a.dst}")
        prm = report.get("params") or {}
        extra = []
        if prm.get("strength", 1.0) != 1.0:
            extra.append(f"strength={prm['strength']}")
        if prm.get("layer_range"):
            lo, hi = prm["layer_range"]
            extra.append(f"layers={lo}:{'' if hi is None else hi}")
        if prm.get("preserve_norms"):
            extra.append("preserve_norms")
        if extra:
            print("params: " + ", ".join(extra))
    for w in report["warnings"]:
        print(f"warning: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(_cli(sys.argv[1:]))
