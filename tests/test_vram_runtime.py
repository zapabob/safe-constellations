"""Tiered VRAM/RAM/NVMe placement tests — dependency-free (FakeVRAM).

Run directly: `py -3.12 tests/test_vram_runtime.py`.
Covers: greedy file-order planning, budget accounting across all three
tiers, FakeVRAM materialization + dequant round trip from every tier, VRAM
release accounting, CPU-only fallback, plan-only / JSON CLI.
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from safe_constellations.gguf_quants import (
    F16, F32, Q8_0, dequant_raw, quantize_f16, quantize_q8_0,
)
from safe_constellations.gguf_rw import GGUFWriter
from safe_constellations.vram_runtime import (
    TIER_NVME, TIER_RAM, TIER_VRAM, FakeVRAM, NullVRAM, TieredGGUF,
    gpu_status, plan_for_file, plan_tiers,
)

rng = np.random.default_rng(7)
tmp = Path(tempfile.mkdtemp(prefix="sc_vram_"))

# four tensors sized so 1 MiB VRAM / 4 MiB RAM budgets span all three tiers:
#   t_a F32  (256, 512)  ->   524,288 B -> VRAM
#   t_b Q8_0 (256, 1024) ->   278,528 B -> VRAM (fits what remains)
#   t_c F16  (256, 4096) -> 2,097,152 B -> RAM
#   t_d F32  (256, 8192) -> 8,388,608 B -> NVMe (bigger than what remains)
vals_a = rng.normal(size=(512, 256)).astype(np.float32)      # logical (out,in)
vals_b = rng.normal(size=(1024, 256)).astype(np.float32)
vals_c = rng.normal(size=(4096, 256)).astype(np.float32)
vals_d = rng.normal(size=(8192, 256)).astype(np.float32)
tensors = [
    ("t_a.weight", (256, 512), F32,
     np.ascontiguousarray(vals_a, np.float32).tobytes()),
    ("t_b.weight", (256, 1024), Q8_0,
     quantize_q8_0(vals_b.reshape(-1, 32)).tobytes()),
    ("t_c.weight", (256, 4096), F16,
     quantize_f16(vals_c).tobytes()),
    ("t_d.weight", (256, 8192), F32,
     np.ascontiguousarray(vals_d, np.float32).tobytes()),
]
gguf_path = tmp / "tiers.gguf"
w = GGUFWriter(gguf_path)
w.write_header([("general.architecture", 8, "toy")],
               [(n, ne, t) for n, ne, t, _ in tensors])
for _, _, _, raw in tensors:
    w.write_tensor_data(np.frombuffer(raw, np.uint8))
w.close()

sizes = {n: len(raw) for n, _, _, raw in tensors}
assert sizes == {"t_a.weight": 524288, "t_b.weight": 278528,
                 "t_c.weight": 2097152, "t_d.weight": 8388608}, sizes

VRAM_MIB = 1                    # budgets are MiB in the public API
RAM_MIB = 4

# 1) greedy file-order planning
infos = list(sizes.items())                     # (name, nbytes) in file order
plan, totals = plan_tiers(infos, VRAM_MIB << 20, RAM_MIB << 20)
assert [(n, t) for n, _, t in plan] == [
    ("t_a.weight", TIER_VRAM), ("t_b.weight", TIER_VRAM),
    ("t_c.weight", TIER_RAM), ("t_d.weight", TIER_NVME)], plan
assert totals[TIER_VRAM] == 524288 + 278528
assert totals[TIER_RAM] == 2097152 and totals[TIER_NVME] == 8388608
assert sum(totals.values()) == sum(b for _, b in infos)

# 2) oversized tensor skips a full tier instead of splitting
#    (524,288 B > both 256 KiB budgets -> straight to NVMe)
plan2, _ = plan_tiers(infos, 256 * 1024, 256 * 1024)
assert [t for _, _, t in plan2] == [TIER_NVME] * 4

# 3) plan_for_file: JSON-ready, reader closed, gpu index carried
pf = plan_for_file(gguf_path, VRAM_MIB, RAM_MIB, gpu=1)
assert pf["tensors"] == 4 and pf["gpu_index"] == 1
assert pf["tier_counts"] == {"vram": 2, "ram": 1, "nvme": 1}
assert pf["tier_bytes"] == {"vram": 802816, "ram": 2097152,
                            "nvme": 8388608}
assert [p["tier"] for p in pf["plan"]] == \
    [TIER_VRAM, TIER_VRAM, TIER_RAM, TIER_NVME]
assert pf["size_bytes"] == gguf_path.stat().st_size

# 4) TieredGGUF + FakeVRAM: materialize, reach every tier, release
fake = FakeVRAM(free_mib=64)
store = TieredGGUF(gguf_path, vram_mib=VRAM_MIB, ram_mib=RAM_MIB,
                   device="fake:0", vram_backend=fake, pinned=False)
assert store.plan[0][2] == TIER_VRAM and store.plan[3][2] == TIER_NVME
store.materialize()
assert fake.used() == 802816, fake.used()
assert store.stats()["ram_pinned_bytes"] == 2097152

# dequant round trip from each tier (float32, logical (out, in))
assert np.allclose(store.dequant_tensor("t_a.weight"), vals_a, atol=0)
raw_b_ref = dequant_raw(Q8_0, np.frombuffer(
    quantize_q8_0(vals_b.reshape(-1, 32)).tobytes(), np.uint8), (256, 1024))
assert store.dequant_tensor("t_b.weight").shape == (1024, 256)
assert np.allclose(store.dequant_tensor("t_b.weight"), raw_b_ref, atol=0)
assert np.allclose(store.dequant_tensor("t_c.weight"), vals_c, atol=0.01)
# NVMe tier: lazy mmap view -> dequant matches too
assert np.allclose(store.dequant_tensor("t_d.weight"), vals_d, atol=0)

# VRAM release: fake backend accounting, then empty
freed = store.free_vram()
assert freed == 802816 and fake.used() == 0
assert fake.freed_total == 802816 and fake.empty_cache_calls >= 1
store.close()

# 5) CPU-only mode: explicit NullVRAM disables the VRAM tier with a warning
store2 = TieredGGUF(gguf_path, vram_mib=VRAM_MIB, ram_mib=RAM_MIB,
                    device="cpu", vram_backend=NullVRAM("cpu"), pinned=False)
assert any("VRAM tier disabled" in w for w in store2.warnings)
assert all(t != TIER_VRAM for _, _, t in store2.plan)
store2.materialize()
assert np.allclose(store2.dequant_tensor("t_a.weight"), vals_a, atol=0)
store2.close()

# 6) gpu_status: structure only (keys stable, no values baked in)
gs = gpu_status("cuda:0")
assert set(gs) == {"available", "name", "total_mib", "free_mib"}
assert isinstance(gs["available"], bool)

# 7) CLI: --plan-only and --json exit clean with parseable output
from safe_constellations.vram_runtime import main as vram_main

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = vram_main([str(gguf_path), "--vram-mib", str(VRAM_MIB),
                    "--ram-mib", str(RAM_MIB), "--plan-only"])
assert rc == 0
out = buf.getvalue()
assert "tier vram" in out and "tier nvme" in out and "8.0 MiB" in out

buf2 = io.StringIO()
with contextlib.redirect_stdout(buf2):
    rc = vram_main([str(gguf_path), "--vram-mib", str(VRAM_MIB),
                    "--ram-mib", str(RAM_MIB), "--json"])
assert rc == 0
j = json.loads(buf2.getvalue())
assert j["tier_counts"] == {"vram": 2, "ram": 1, "nvme": 1}
assert "gpu" in j

# 8) CLI materialize + release path (FakeVRAM injected via module default is
#    not possible from argv; the real CUDA release path is covered by the
#    tools/ real-model smoke run instead)

print("PASS: vram_runtime tiered placement assertions hold")
