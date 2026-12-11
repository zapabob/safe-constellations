"""DFlash2 drafter pack (``*.pack``, DF2P v1) reader/writer + one-shot ablation.

.. deprecated:: 0.4.0
   The canonical DF2P reader/pack ablation lives in
   :mod:`safe_constellations.gguf_pipeline` (``DF2P_PACK`` /
   ``abliterate_pack``) with fc-mapped drafter directions.  This module is
   kept as an earlier parallel draft (its ``write_pack`` helper is still
   handy for building test packs).

DF2P container layout (all little-endian):

    magic b"DF2P" | u32 version | u32 hlen | hlen bytes UTF-8 cfg text | payload

``cfg`` text lines: ``cfg <key> <value>`` (drafter hyper-parameters, e.g.
``cfg taps 19,23,27,31,35``) and one ``t <name> <dtype> <ne0> <ne1> <offset>
<nbytes>`` line per tensor.  Offsets are *payload-relative*; the payload starts
at ``12 + hlen`` and tensors are tightly packed (no alignment).

The ``t`` dims are PyTorch-order ``(out_features, in_features)`` and the
payload is row-major over ``(out, in)`` with quant blocks running along the
input dim — the same ``(out, in)`` convention the GGUF ablation math uses, so
``blk.N.attn_output``-style projections apply directly.  Q4_0 blocks are
requantized to Q4_0 (byte-size preserving) so the pack header/cfg stays
byte-identical after an ablation; untouched tensors stream through untouched.
"""
from __future__ import annotations

import mmap
import struct
from pathlib import Path

import numpy as np

from .gguf_ablation import _orthogonalize
from .gguf_quants import Q4_0, dequant_blocks, quantize_q4_0

DF2P_MAGIC = b"DF2P"
_HLEN_ALIGN = 4096          # observed: header region padded so 12+hlen == 8192

_DTYPES = {"Q4_0": Q4_0, "F32": 0, "F16": 1}   # subset used by DF2P packs


class PackTensor:
    __slots__ = ("name", "dtype", "dims", "offset", "nbytes", "index")

    def __init__(self, name, dtype, dims, offset, nbytes, index):
        self.name = name
        self.dtype = dtype              # "Q4_0" | "F32" | ...
        self.dims = tuple(int(d) for d in dims)   # (out, in) PyTorch order
        self.offset = int(offset)       # payload-relative
        self.nbytes = int(nbytes)
        self.index = int(index)

    @property
    def ne(self):                      # ggml ne order (reversed)
        return tuple(reversed(self.dims))

    def __repr__(self):  # pragma: no cover
        return (f"PackTensor({self.name!r}, {self.dtype}, dims={self.dims}, "
                f"offset={self.offset}, nbytes={self.nbytes})")


class DFlash2Pack:
    """Lazy DF2P pack reader (mmap-backed payload)."""

    def __init__(self, path):
        self.path = Path(path)
        self.fh = open(self.path, "rb")
        magic = self.fh.read(4)
        if magic != DF2P_MAGIC:
            raise ValueError(f"{self.path}: not a DF2P pack (magic {magic!r})")
        self.version, hlen = struct.unpack("<II", self.fh.read(8))
        cfg_bytes = self.fh.read(hlen)
        self.cfg_bytes = cfg_bytes
        self.cfg_text = cfg_bytes.decode("utf-8", errors="replace")
        self.payload_base = 12 + hlen
        self.fh.seek(0, 2)
        self.size = self.fh.tell()
        self.cfg: dict[str, str] = {}
        self.cfg_lines: list[str] = []
        self.entries: list[PackTensor] = []
        for line in self.cfg_text.splitlines():
            line = line.strip()
            if not line:
                continue
            self.cfg_lines.append(line)
            parts = line.split()
            if parts[0] == "cfg" and len(parts) >= 3:
                self.cfg[parts[1]] = " ".join(parts[2:])
            elif parts[0] == "t" and len(parts) >= 7:
                self.entries.append(PackTensor(
                    parts[1], parts[2].upper(), (int(parts[3]), int(parts[4])),
                    int(parts[5]), int(parts[6]), len(self.entries)))
        self._mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)

    # -- accessors ----------------------------------------------------------
    def get_tensor(self, name: str) -> PackTensor:
        for e in self.entries:
            if e.name == name:
                return e
        raise KeyError(f"tensor {name!r} not found in {self.path.name}")

    def tensor_raw(self, entry: PackTensor) -> np.ndarray:
        """Zero-copy uint8 view of the raw payload for ``entry``."""
        return np.frombuffer(self._mm, dtype=np.uint8, count=entry.nbytes,
                             offset=self.payload_base + entry.offset)

    def copy_payload_to(self, entry: PackTensor, out_fh, chunk: int = 1 << 26):
        pos = self.payload_base + entry.offset
        remaining = entry.nbytes
        while remaining > 0:
            n = min(chunk, remaining)
            out_fh.write(self._mm[pos:pos + n])
            pos += n
            remaining -= n

    @property
    def taps(self) -> list[int]:
        """Source trunk blocks tapped by the drafter layers, from ``cfg taps``."""
        raw = self.cfg.get("taps", "")
        return [int(x) for x in raw.split(",") if x.strip().isdigit()]

    @property
    def hidden(self) -> int:
        return int(self.cfg.get("hidden", "0"))

    def close(self):
        try:
            self._mm.close()
        finally:
            self.fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _check_entry(e: PackTensor, warnings: list[str]) -> None:
    numel = e.dims[0] * e.dims[1]
    if e.dtype == "Q4_0":
        want = (numel // 32) * 18
    elif e.dtype == "F32":
        want = numel * 4
    else:
        warnings.append(f"{e.name}: unsupported dtype {e.dtype} (left untouched)")
        return
    if want != e.nbytes:
        warnings.append(
            f"{e.name}: nbytes {e.nbytes} != expected {want} for {e.dtype} {e.dims}")


def _pack_role_map(pack: DFlash2Pack, *, include_fc: bool,
                   fc_direction: int | None):
    """Map pack tensors -> (role, drafter layer index) for ablatable weights."""
    roles = {}
    for e in pack.entries:
        name = e.name
        if name == "fc.weight" and include_fc:
            roles[e.name] = ("fc", None)
            continue
        parts = name.split(".")
        if len(parts) >= 4 and parts[0] == "layers" and parts[1].isdigit():
            layer = int(parts[1])
            rest = ".".join(parts[2:])
            if rest == "self_attn.o_proj.weight":
                roles[e.name] = ("attn_output", layer)
            elif rest == "mlp.down_proj.weight":
                roles[e.name] = ("ffn_down", layer)
    return roles


def ablate_pack(src, dst, directions, *, strength=1.0, preserve_norms=False,
                include_fc=False, fc_direction=None, layer_map=None,
                dry_run=False, metrics=True, progress=None):
    """Write ``dst`` pack = ``src`` pack with refusal directions projected out.

    ``directions`` is the trunk-level per-block direction stack (see
    :mod:`safe_constellations.oneshot`).  Drafter layer ``i`` uses direction
    ``layer_map[i]`` (default: ``cfg taps[i]`` — the trunk block the drafter
    layer taps; clamped to the last available direction).

    ``fc.weight`` (the tap combiner, ``(hidden, taps*hidden)``) is left intact
    unless ``include_fc=True`` + ``fc_direction`` index is given.

    Q4_0 tensors are requantized to Q4_0 (same byte size) so the DF2P header
    — including the packed tensor table and every payload offset — stays
    byte-identical; F32/norm tensors and everything unmatched stream through.
    Returns a report dict.
    """
    from .oneshot import load_directions  # lazy: avoids import cycle

    dirs = load_directions(directions)
    pack = DFlash2Pack(src)
    try:
        taps = pack.taps
        roles = _pack_role_map(pack, include_fc=include_fc,
                               fc_direction=fc_direction)
        warnings: list[str] = []
        for e in pack.entries:
            _check_entry(e, warnings)
        plan = {}
        for name, (role, layer) in roles.items():
            if role == "fc":
                k = int(fc_direction) if fc_direction is not None else 0
                plan[name] = {"role": "attn_output", "direction_index": k,
                              "layer": None}
                continue
            k = (layer_map or {}).get(layer, taps[layer] if layer < len(taps)
                                      else layer)
            k = min(int(k), len(dirs) - 1)
            plan[name] = {"role": role, "direction_index": k, "layer": layer}
        report = {"src": str(src), "dst": str(dst), "format": "DF2P",
                  "version": pack.version, "taps": taps,
                  "modified": sorted(plan), "actions": {}, "warnings": warnings,
                  "dry_run": bool(dry_run),
                  "params": {"strength": float(strength),
                             "preserve_norms": bool(preserve_norms),
                             "include_fc": bool(include_fc),
                             "fc_direction": fc_direction,
                             "layer_map": layer_map or "taps"}}
        if metrics:
            report["metrics"] = {}
        if dry_run:
            report["plan"] = {k: {kk: vv for kk, vv in v.items()}
                              for k, v in plan.items()}
            return report

        # header: byte-identical (requant keeps byte sizes); rebuild only if a
        # size ever changes (not in the Q4_0/Q4_0 path)
        out = open(dst, "wb")
        try:
            out.write(DF2P_MAGIC)
            out.write(struct.pack("<II", pack.version, len(pack.cfg_bytes)))
            out.write(pack.cfg_bytes)
            offset = 0
            for idx, e in enumerate(pack.entries):
                if progress:
                    progress(e.name, idx, len(pack.entries))
                if e.offset != offset:
                    raise ValueError(
                        f"pack payload gap at {e.name!r}: expected offset "
                        f"{offset}, found {e.offset} (non-contiguous pack)")
                offset += e.nbytes
                if e.name not in plan or e.dtype != "Q4_0":
                    pack.copy_payload_to(e, out)
                    report["actions"][e.name] = "passthrough"
                    continue
                entry = plan[e.name]
                d = dirs[entry["direction_index"]]
                m = e.nbytes // 18
                raw = pack.tensor_raw(e).reshape(m, 18)
                W0 = dequant_blocks(Q4_0, raw)          # (m, 32) f32
                out_d, out_in = e.dims
                if out_in % 32 or (m * 32) != out_d * out_in:
                    pack.copy_payload_to(e, out)
                    report["actions"][e.name] = "passthrough"
                    warnings.append(
                        f"{e.name}: layout not block-aligned ({e.dims}); "
                        "left untouched")
                    continue
                W0 = W0.reshape(out_d, out_in)
                W2 = _orthogonalize(W0, d, entry["role"], strength=strength,
                                    preserve_norms=preserve_norms)
                q = quantize_q4_0(W2).reshape(m, 18)
                out.write(q.tobytes())
                report["actions"][e.name] = "ablated"
                if metrics:
                    wq = dequant_blocks(Q4_0, q).reshape(out_d, out_in)
                    err = float(np.sum((wq - W2).astype(np.float64) ** 2))
                    ref = float(np.sum(W2.astype(np.float64) ** 2)) + 1e-30
                    report["metrics"][e.name] = {
                        "dtype": "Q4_0",
                        "sqnr_db": round(10.0 * np.log10(ref / max(err, 1e-30)), 2),
                        "direction_index": entry["direction_index"],
                        "role": entry["role"]}
        finally:
            out.close()
        report["payload_bytes"] = offset
        report["size"] = Path(dst).stat().st_size
        return report
    finally:
        pack.close()


def write_pack(path, version: int, cfg_lines, tensors) -> int:
    """Build a DF2P pack from scratch (test helper).

    ``cfg_lines``: list of ``'cfg <k> <v>'`` strings; ``tensors``: iterable of
    ``(name, dtype_str, dims, raw_bytes)`` in payload order.  ``t ...`` lines
    are generated with tight sequential offsets.  Returns the payload base.
    """
    lines = list(cfg_lines)
    offset = 0
    for name, dtype, dims, raw in tensors:
        lines.append(f"t {name} {dtype} {dims[0]} {dims[1]} {offset} {len(raw)}")
        offset += len(raw)
    text = "\n".join(lines) + "\n"
    cfg = text.encode("utf-8")
    hlen = -(-len(cfg) // _HLEN_ALIGN) * _HLEN_ALIGN
    cfg = cfg + b"\x00" * (hlen - len(cfg))
    with open(path, "wb") as fh:
        fh.write(DF2P_MAGIC)
        fh.write(struct.pack("<II", version, hlen))
        fh.write(cfg)
        for _, _, _, raw in tensors:
            fh.write(raw)
    return 12 + hlen
