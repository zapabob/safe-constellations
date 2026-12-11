"""Tiered weight placement for GGUF — VRAM / pinned RAM / NVMe, no llama.cpp.

Runs a GGUF whose weights do not fit in GPU VRAM by placing every tensor on
one of three tiers:

* ``vram`` — device buffers (torch CUDA, chunked H2D copy). Hot weights stay
  resident; future CUDA compute paths can consume them directly.
* ``ram``  — page-locked host buffers when CUDA is available (pinned), plain
  numpy otherwise. Bounded by an explicit budget.
* ``nvme`` — zero-copy views over the reader's ``mmap``. The OS pages tensors
  in from NVMe on first touch and evicts clean pages under pressure, so host
  RAM stays bounded even for multi-GiB models (Qwen4-35B trunk: 15.47 GiB on
  a 16 GiB GPU).

Placement is deterministic and greedy in *file order* (block 0 first, i.e.
the tensors a forward pass touches earliest), at whole-tensor granularity —
a tensor is never split across tiers. A tensor that no longer fits the VRAM
budget falls to RAM; one that no longer fits the RAM budget falls to NVMe.

Compute in this release stays host-side (pure-numpy ``gguf_quants`` kernels):
``dequant_tensor(name)`` pulls a tensor through the hierarchy (device → host,
NVMe → mmap) and dequantizes it to float32 from any tier. ``free_vram()``
drops every device buffer and empties the CUDA cache (VRAM解放). No
llama.cpp, no gguf-py, no HF conversion anywhere.

CLI::

    py -m safe_constellations.vram_runtime MODEL.gguf --vram-mib 4096 \
        --ram-mib 8192 --gpu cuda:0 [--plan-only] [--sample NAME] [--json]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .gguf_quants import dequant_raw
from .gguf_rw import GGUFReader

TIER_VRAM, TIER_RAM, TIER_NVME = "vram", "ram", "nvme"
_H2D_CHUNK = 1 << 26          # 64 MiB per host->device copy chunk
_NVIDIA_SMI_TIMEOUT = 10      # seconds


# ---------------------------------------------------------------------------
# VRAM backends (injectable: tests use FakeVRAM, CPU-only hosts use NullVRAM)
# ---------------------------------------------------------------------------
class NullVRAM:
    """CPU-only mode: no device allocation at all (VRAM tier is disabled)."""

    def __init__(self, device=None):
        self.device = device

    def available(self):
        return False

    def alloc(self, nbytes):  # pragma: no cover - never called in cpu mode
        raise RuntimeError("NullVRAM cannot allocate (VRAM tier disabled)")

    def to_numpy(self, handle):  # pragma: no cover
        raise RuntimeError("NullVRAM has no buffers")

    def free_all(self):
        return 0

    def used(self):
        return 0

    def empty_cache(self):
        return None

    def free_bytes(self):
        return None


class FakeVRAM:
    """Accounting-only backend for tests: no real device memory."""

    def __init__(self, device="fake:0", free_mib=8192):
        self.device = device
        self.free_mib = free_mib
        self.buffers = {}
        self._next = 0
        self.freed_total = 0
        self.empty_cache_calls = 0

    def available(self):
        return True

    def alloc(self, nbytes):
        self._next += 1
        handle = f"buf{self._next}"
        self.buffers[handle] = np.zeros(nbytes, dtype=np.uint8)
        return handle

    def to_numpy(self, handle):
        return self.buffers[handle]

    def copy_from(self, handle, lo, hi, host_array):
        self.buffers[handle][lo:hi] = host_array

    def free_all(self):
        n = sum(b.nbytes for b in self.buffers.values())
        self.freed_total += n
        self.buffers.clear()
        self.empty_cache()
        return n

    def used(self):
        return sum(b.nbytes for b in self.buffers.values())

    def empty_cache(self):
        self.empty_cache_calls += 1

    def free_bytes(self):
        return self.free_mib * (1 << 20)


class TorchVRAM:
    """Real CUDA buffers via torch (torch.cuda.mem_get_info for status)."""

    def __init__(self, device="cuda:0"):
        import torch
        self._torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is False")
        self.device = torch.device(device)
        self._handles = []

    def available(self):
        return True

    def alloc(self, nbytes):
        handle = self._torch.empty(int(nbytes), dtype=self._torch.uint8,
                                   device=self.device)
        self._handles.append(handle)
        return handle

    def to_numpy(self, handle):
        return handle.cpu().numpy()

    def copy_from(self, handle, lo, hi, host_array):
        handle[lo:hi].copy_(self._torch.from_numpy(
            np.ascontiguousarray(host_array)))

    def free_all(self):
        n = sum(int(b.element_size() * b.nelement()) for b in self._handles)
        self._handles.clear()
        self.empty_cache()
        return n

    def used(self):
        return sum(int(b.element_size() * b.nelement()) for b in self._handles)

    def empty_cache(self):
        self._torch.cuda.synchronize(self.device)
        self._torch.cuda.empty_cache()

    def free_bytes(self):
        free, _total = self._torch.cuda.mem_get_info(self.device)
        return int(free)


def default_backend(device="cuda:0"):
    """TorchVRAM when CUDA torch is importable, else NullVRAM (CPU-only)."""
    try:
        return TorchVRAM(device)
    except Exception:
        return NullVRAM(device)


def gpu_status(device="cuda:0"):
    """Best-effort GPU memory probe: torch → nvidia-smi → unavailable.

    Returns ``{"available": bool, "name": str|None, "total_mib": int|None,
    "free_mib": int|None}``.
    """
    try:
        import torch
        if torch.cuda.is_available():
            idx = torch.device(device).index \
                if torch.device(device).type == "cuda" else 0
            free, total = torch.cuda.mem_get_info(idx)
            props = torch.cuda.get_device_properties(idx)
            return {"available": True, "name": props.name,
                    "total_mib": int(total) >> 20, "free_mib": int(free) >> 20}
    except Exception:
        pass
    try:
        exe = shutil_which("nvidia-smi")
        if exe:
            out = subprocess.run(
                [exe, "--query-gpu=index,name,memory.total,memory.free",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=_NVIDIA_SMI_TIMEOUT)
            for line in out.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    return {"available": True, "name": parts[1],
                            "total_mib": int(float(parts[2])),
                            "free_mib": int(float(parts[3]))}
    except Exception:
        pass
    return {"available": False, "name": None, "total_mib": None,
            "free_mib": None}


def shutil_which(exe):
    try:
        import shutil
        return shutil.which(exe)
    except Exception:  # pragma: no cover
        return None


# ---------------------------------------------------------------------------
# placement plan
# ---------------------------------------------------------------------------
def plan_tiers(infos, vram_budget=0, ram_budget=0):
    """Greedy file-order placement at whole-tensor granularity.

    ``infos`` is ``[(name, nbytes), ...]`` in GGUF file order (block 0
    first). Returns ``(plan, totals)`` where ``plan`` is a list of
    ``(name, nbytes, tier)`` in the same order and ``totals`` maps tier ->
    byte sum. A tensor that does not fit the remaining VRAM budget goes to
    RAM while the RAM budget lasts, then NVMe; a tensor larger than an
    *empty* tier's budget skips that tier entirely (no tensor is ever split).
    """
    plan, totals = [], {TIER_VRAM: 0, TIER_RAM: 0, TIER_NVME: 0}
    vram_left, ram_left = int(vram_budget), int(ram_budget)
    for name, nbytes in infos:
        nbytes = int(nbytes)
        if vram_left >= nbytes:
            tier, vram_left = TIER_VRAM, vram_left - nbytes
        elif ram_left >= nbytes:
            tier, ram_left = TIER_RAM, ram_left - nbytes
        else:
            tier = TIER_NVME
        plan.append((name, nbytes, tier))
        totals[tier] += nbytes
    return plan, totals


def plan_for_file(path, vram_mib=0, ram_mib=0, gpu=0):
    """Plan tiers for a GGUF file without materializing anything.

    Returns a JSON-ready dict (placement plan + per-tier totals + file
    facts). The reader is closed before returning.
    """
    reader = GGUFReader(path)
    try:
        infos = [(t.name, t.nbytes) for t in reader.tensors]
        plan, totals = plan_tiers(infos, vram_mib * (1 << 20),
                                  ram_mib * (1 << 20))
        return {
            "file": str(Path(path)),
            "size_bytes": int(Path(path).stat().st_size),
            "tensors": len(infos),
            "gpu_index": int(gpu),
            "vram_mib": int(vram_mib), "ram_mib": int(ram_mib),
            "tier_bytes": {k: int(v) for k, v in totals.items()},
            "tier_counts": {
                t: sum(1 for _, _, x in plan if x == t)
                for t in (TIER_VRAM, TIER_RAM, TIER_NVME)},
            "plan": [{"name": n, "nbytes": int(b), "tier": t}
                     for n, b, t in plan],
        }
    finally:
        reader.close()


# ---------------------------------------------------------------------------
# tiered store
# ---------------------------------------------------------------------------
class TieredGGUF:
    """Open a GGUF with tiered placement and bounded host RAM.

    ``vram_mib`` / ``ram_mib`` are the explicit tier budgets; everything
    beyond them stays on the NVMe tier (lazy mmap, OS-paged). The VRAM tier
    needs a CUDA backend (torch); without one it is disabled with a warning
    and the plan falls back to RAM/NVMe only.
    """

    def __init__(self, path, vram_mib=0, ram_mib=0, device="cuda:0",
                 vram_backend=None, pinned=None):
        self.path = Path(path)
        self.reader = GGUFReader(self.path)
        self.warnings = []
        if vram_backend is None:
            vram_backend = default_backend(device) if vram_mib > 0 \
                else NullVRAM(device)
        self.backend = vram_backend
        if not self.backend.available():
            if vram_mib > 0:
                self.warnings.append(
                    "no CUDA backend available; VRAM tier disabled "
                    "(RAM/NVMe tiers only)")
                vram_mib = 0
            self.backend = NullVRAM(device)
        self.pinned = pinned if pinned is not None else \
            self.backend.available()
        infos = [(t.name, t.nbytes, t) for t in self.reader.tensors]
        self.plan, self.totals = plan_tiers(
            [(n, b) for n, b, _ in infos], vram_mib * (1 << 20),
            ram_mib * (1 << 20))
        self._by_name = {p[0]: (p[1], p[2], info)
                         for p, (_, _, info) in zip(self.plan, infos)}
        self.vram_buffers = {}
        self.ram_buffers = {}
        self._pin_keepalive = []
        self._materialized = False

    # -- placement ---------------------------------------------------------
    def materialize(self):
        """Populate the VRAM/RAM tiers from the mmap (chunked, bounded)."""
        self._materialized = True
        pinned_note = False
        for name, nbytes, tier in self.plan:
            if tier == TIER_VRAM:
                handle = self.backend.alloc(nbytes)
                self.vram_buffers[name] = handle
                self._copy_to_device(name, nbytes, handle)
            elif tier == TIER_RAM:
                buf, pinned_ok = self._alloc_host(nbytes)
                pinned_note |= pinned_ok
                info = self.reader.get_tensor(name)
                buf.reshape(-1)[:nbytes] = self.reader.tensor_raw(info)
                self.ram_buffers[name] = buf
        if pinned_note:
            self.warnings.append(
                "host buffers are page-locked (pinned); unpinned fallback "
                "was used where pinning failed")
        if pinned_note:
            self.warnings.append(
                "host buffers are page-locked (pinned); unpinned fallback "
                "was used where pinning failed")

    def _copy_to_device(self, name, nbytes, handle):
        info = self.reader.get_tensor(name)
        raw = self.reader.tensor_raw(info)
        for lo in range(0, nbytes, _H2D_CHUNK):
            hi = min(lo + _H2D_CHUNK, nbytes)
            self.backend.copy_from(handle, lo, hi,
                                   np.asarray(raw[lo:hi]))

    def _alloc_host(self, nbytes):
        """Pinned (page-locked) host buffer when CUDA allows, else plain.

        Returns ``(numpy_view, pinned_bool)``; the owning torch tensor is
        kept alive in ``self._pin_keepalive`` (the numpy view shares its
        page-locked memory).
        """
        if self.pinned:
            try:
                import torch
                if torch.cuda.is_available():
                    buf = torch.empty(int(nbytes), dtype=torch.uint8,
                                      pin_memory=True)
                    self._pin_keepalive.append(buf)
                    return buf.numpy(), True
            except Exception:
                pass
        return np.empty(int(nbytes), dtype=np.uint8), False

    # -- access ------------------------------------------------------------
    def raw(self, name):
        """uint8 payload of ``name`` from whichever tier holds it."""
        nbytes, tier, _info = self._by_name[name]
        if tier == TIER_VRAM:
            arr = self.backend.to_numpy(self.vram_buffers[name])
            return arr.reshape(-1)[:nbytes]
        if tier == TIER_RAM:
            return self.ram_buffers[name].reshape(-1)[:nbytes]
        info = self.reader.get_tensor(name)
        return self.reader.tensor_raw(info)              # NVMe: lazy mmap

    def info(self, name):
        """``(nbytes, tier, TensorInfo)`` for ``name``."""
        return self._by_name[name]

    def dequant_tensor(self, name):
        """float32 logical values ``(out, in)`` (ggml ne reversed) for any tier."""
        _nbytes, _tier, info = self._by_name[name]
        return dequant_raw(info.dtype, self.raw(name), info.ne)

    # -- lifecycle ---------------------------------------------------------
    def free_vram(self):
        """Drop every device buffer and empty the CUDA cache (VRAM解放)."""
        if not self.vram_buffers:
            self.backend.empty_cache()
            return 0
        self.vram_buffers.clear()
        return self.backend.free_all()

    def free_host(self):
        """Drop the pinned-RAM tier buffers (page-locked memory returned)."""
        n = sum(int(b.shape[0]) for b in self.ram_buffers.values())
        self.ram_buffers.clear()
        self._pin_keepalive.clear()
        return n

    def stats(self):
        return {
            "file": str(self.path),
            "tensors": len(self.plan),
            "tier_bytes": {k: int(v) for k, v in self.totals.items()},
            "tier_counts": {
                t: sum(1 for _, _, x in self.plan if x == t)
                for t in (TIER_VRAM, TIER_RAM, TIER_NVME)},
            "vram_used": int(self.backend.used()),
            "ram_pinned_bytes": int(sum(
                b.nbytes for b in self.ram_buffers.values())),
            "materialized": self._materialized,
            "warnings": list(self.warnings),
        }

    def close(self):
        self.free_vram()
        self.free_host()
        self.reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m safe_constellations.vram_runtime",
        description="Tiered VRAM/RAM/NVMe placement for GGUF weights "
                    "(no llama.cpp) — plan, materialize, release.")
    p.add_argument("src")
    p.add_argument("--vram-mib", type=int, default=0,
                   help="VRAM tier budget (0 = VRAM tier disabled)")
    p.add_argument("--ram-mib", type=int, default=0,
                   help="pinned RAM tier budget (0 = NVMe tier only)")
    p.add_argument("--gpu", default="cuda:0",
                   help="torch device for the VRAM tier (default cuda:0)")
    p.add_argument("--plan-only", action="store_true",
                   help="print the placement plan without materializing")
    p.add_argument("--sample", metavar="TENSOR",
                   help="dequantize this tensor after materializing "
                        "(proof it is reachable from its tier)")
    p.add_argument("--json", action="store_true",
                   help="emit the placement dict as JSON")
    a = p.parse_args(argv)

    gs = gpu_status(a.gpu if a.gpu.startswith("cuda") else "cuda:0")
    try:                                   # informational gpu index only
        gpu_index = int(a.gpu.split(":")[1])
    except (IndexError, ValueError):
        gpu_index = 0
    placement = plan_for_file(a.src, a.vram_mib, a.ram_mib, gpu_index)
    placement["gpu"] = gs
    if a.json:
        print(json.dumps(placement, indent=1))
        return 0
    print(f"gpu: {gs.get('name') or 'n/a'} "
          f"({gs.get('free_mib')}/{gs.get('total_mib')} MiB free)"
          if gs["available"] else "gpu: none detected (RAM/NVMe tiers only)")
    print(f"file: {placement['file']} "
          f"({placement['size_bytes'] / (1 << 20):.1f} MiB, "
          f"{placement['tensors']} tensors)")
    for t in (TIER_VRAM, TIER_RAM, TIER_NVME):
        print(f"tier {t:5s}: {placement['tier_counts'][t]:4d} tensors, "
              f"{placement['tier_bytes'][t] / (1 << 20):10.1f} MiB")
    if a.plan_only:
        return 0

    store = TieredGGUF(a.src, a.vram_mib, a.ram_mib, device=a.gpu)
    if gs["available"] and store.backend.available():
        free0 = gs.get("free_mib")
    else:
        free0 = None
    store.materialize()
    st = store.stats()
    print(f"materialized: vram {st['vram_used'] / (1 << 20):.1f} MiB, "
          f"ram(pinned) {st['ram_pinned_bytes'] / (1 << 20):.1f} MiB")
    if a.sample:
        W = store.dequant_tensor(a.sample)
        nbytes, tier, _ = store.info(a.sample)
        print(f"sample {a.sample} ({tier}, {nbytes} bytes): "
              f"float32 {W.shape}, mean|w| {float(np.abs(W).mean()):.6f}")
    freed = store.free_vram()
    free1 = gpu_status(a.gpu).get("free_mib") if free0 is not None else None
    delta = "" if free1 is None or free0 is None else \
        f" (free_mib {free0} -> {free1})"
    print(f"VRAM released: {freed / (1 << 20):.1f} MiB{delta}")
    for w in store.warnings:
        print(f"warning: {w}", file=sys.stderr)
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
