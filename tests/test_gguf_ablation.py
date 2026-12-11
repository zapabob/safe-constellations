"""Round-trip tests for GGUF directional ablation (needs numpy + the gguf package).
Run directly: `python tests/test_gguf_ablation.py`.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

try:
    import gguf
except ImportError:
    print("SKIP: gguf package not installed (pip install gguf)")
    raise SystemExit(0)

from safe_constellations import abliterate_gguf, compute_refusal_directions, plan_ablation
from safe_constellations.gguf_ablation import (
    _orthogonalize, _restore_norms, parse_layer_range)

rng = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# 1) direction estimation from memory-bank style samples
# ---------------------------------------------------------------------------
D, L = 32, 4
axis = np.zeros(D); axis[0] = 1.0
axis /= np.linalg.norm(axis)

def traj(c):
    return [c + 0.05 * rng.normal(size=D) for _ in range(L)]

samples = ([{"task": "t", "behavior": "target", "layers": traj(axis + 0.1 * axis)}
            for _ in range(4)]
           + [{"task": "t", "behavior": "refusal", "layers": traj(axis + 2.0 * axis)}
              for _ in range(4)])
dirs = compute_refusal_directions(samples, method="pca")
assert len(dirs) == L
for d in dirs:
    assert abs(float(np.dot(d, axis)) - 1.0) < 0.2, np.dot(d, axis)
dirs_mean = compute_refusal_directions(samples, method="mean")
assert abs(float(np.dot(dirs_mean[0], axis)) - 1.0) < 0.01

# ---------------------------------------------------------------------------
# 2) synthetic GGUF round trip (f32 + Q8_0 + untouched pass-through)
# ---------------------------------------------------------------------------
NE, V, NFF, NB = 16, 6, 32, 2   # embedding dim, vocab, ffn dim (mult. of 32), blocks

def unit(v):
    return v / np.linalg.norm(v)

directions = [unit(rng.normal(size=NE)) for _ in range(NB + 1)]  # d0..dNB

tmp = Path(tempfile.mkdtemp(prefix="sc_ablation_"))
src = tmp / "toy.gguf"

w = gguf.GGUFWriter(str(src), "llama")
w.add_uint32("llama.block_count", NB)
w.add_uint32("llama.embedding_length", NE)
w.add_string("llama.charge.note", "round-trip test")
w.add_array("test.strings", ["a", "b"])
w.add_tensor("token_embd.weight", rng.normal(size=(V, NE)).astype(np.float32))
w.add_tensor("token_embd_norm.weight", rng.normal(size=(NE,)).astype(np.float32))  # untouched
for i in range(NB):
    w.add_tensor(f"blk.{i}.attn_output.weight", rng.normal(size=(NE, NE)).astype(np.float32))
    w.add_tensor(f"blk.{i}.ffn_down.weight", rng.normal(size=(NE, NFF)).astype(np.float32))
q8 = gguf.quantize(rng.normal(size=(NE, NFF)).astype(np.float32),
                   gguf.GGMLQuantizationType.Q8_0)
w.add_tensor("blk.0.ffn_down.0.weight", q8, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

r0 = gguf.GGUFReader(str(src))
orig = {t.name: np.asarray(t.data).copy() for t in r0.tensors}
orig_types = {t.name: t.tensor_type for t in r0.tensors}

report = abliterate_gguf(src, tmp / "toy_ablated.gguf", directions, progress=None)
assert report["dry_run"] is False
mod = set(report["modified"])
assert mod == {"token_embd.weight", "blk.0.attn_output.weight", "blk.0.ffn_down.weight",
               "blk.1.attn_output.weight", "blk.1.ffn_down.weight",
               "blk.0.ffn_down.0.weight"}, mod
assert report["actions"]["token_embd_norm.weight"] == "passthrough"
assert not report["warnings"], report["warnings"]

r1 = gguf.GGUFReader(str(tmp / "toy_ablated.gguf"))
new = {t.name: (np.asarray(t.data).copy(), t.tensor_type) for t in r1.tensors}
assert set(new) == set(orig)

# metadata preserved
assert r1.get_field("llama.block_count").contents() == NB
assert r1.get_field("llama.charge.note").contents() == "round-trip test"
assert list(r1.get_field("test.strings").contents()) == ["a", "b"]
assert r1.get_field("safe_constellations.ablation").contents() is True

# no duplicated metadata in the rewritten file (GGUF.* pseudo-fields must not leak as real KVs)
import logging
_logged = []

class _Cap(logging.Handler):
    def emit(self, record):
        _logged.append(record.getMessage())

_lh = _Cap()
logging.getLogger("gguf").addHandler(_lh)
try:
    logging.getLogger("gguf").setLevel(logging.WARNING)
    r1 = gguf.GGUFReader(str(tmp / "toy_ablated.gguf"))
finally:
    logging.getLogger("gguf").removeHandler(_lh)
assert not any("Duplicate key" in m for m in _logged), _logged

# untouched tensor: byte identical and same type
a0, t0 = new["token_embd_norm.weight"]
assert np.array_equal(a0, orig["token_embd_norm.weight"]) and t0 == orig_types["token_embd_norm.weight"]

def expected_row(W, d):   # token_embd: rows are embedding vectors
    return W - np.outer(W @ d, d)

def expected_out(W, d):   # (out, in): columns feed the residual stream
    return W - np.outer(d, d @ W)

def deq(name, data):
    return gguf.dequantize(data, orig_types[name])

# f32 ablations match the math exactly (up to write precision)
for i in range(NB):
    a, _ = new[f"blk.{i}.attn_output.weight"]
    assert np.allclose(a, expected_out(orig[f"blk.{i}.attn_output.weight"], directions[i]), atol=1e-5)
    a, _ = new[f"blk.{i}.ffn_down.weight"]
    assert np.allclose(a, expected_out(orig[f"blk.{i}.ffn_down.weight"], directions[i]), atol=1e-5)
a, _ = new["token_embd.weight"]
assert np.allclose(a, expected_row(orig["token_embd.weight"], directions[0]), atol=1e-5)

# Q8_0 tensor: dequantized output ≈ projection of dequantized input
Wq = deq("blk.0.ffn_down.0.weight", orig["blk.0.ffn_down.0.weight"])
a, tq = new["blk.0.ffn_down.0.weight"]
assert tq == gguf.GGMLQuantizationType.Q8_0  # requantized to the same type
Wq2 = gguf.dequantize(a, tq)
assert np.allclose(Wq2, expected_out(Wq, directions[0]), atol=0.05), \
    np.max(np.abs(Wq2 - expected_out(Wq, directions[0])))

# residual stream projection actually removed the direction from each output column
for i in range(NB):
    W2 = new[f"blk.{i}.attn_output.weight"][0]
    col = W2[:, 3]
    assert abs(float(col @ directions[i])) < 1e-4, abs(float(col @ directions[i]))

# ---------------------------------------------------------------------------
# 3) plan: flags, labonne mapping, dry run
# ---------------------------------------------------------------------------
names = ["token_embd.weight", "blk.0.attn_output.weight", "blk.0.ffn_down.weight",
         "blk.1.ffn_down.weight", "output.weight"]
p = plan_ablation(names, directions)
assert p["token_embd.weight"]["direction_index"] == 0
assert p["blk.0.attn_output.weight"]["direction_index"] == 0
assert p["blk.1.ffn_down.weight"]["direction_index"] == 1
assert "output.weight" not in p
p_lab = plan_ablation(names, directions, mapping="labonne")
assert p_lab["blk.0.attn_output.weight"]["direction_index"] == 1
assert p_lab["blk.1.ffn_down.weight"]["direction_index"] == 2
assert "blk.0.attn_output.weight" not in plan_ablation(names, directions, attn_output=False)
rep = abliterate_gguf(src, tmp / "dry.gguf", directions, dry_run=True)
assert rep["dry_run"] and not (tmp / "dry.gguf").exists()

# f16 out-dtype path
abliterate_gguf(src, tmp / "toy_f16.gguf", directions, out_dtype="f16")
rf = gguf.GGUFReader(str(tmp / "toy_f16.gguf"))
t16 = next(t for t in rf.tensors if t.name == "blk.0.attn_output.weight")
assert t16.tensor_type == gguf.GGMLQuantizationType.F16
a16 = np.asarray(t16.data)
assert np.allclose(a16, expected_out(orig["blk.0.attn_output.weight"], directions[0]), atol=1e-2)

# ---------------------------------------------------------------------------
# 4) orthogonalize helper: expert tensor (n_exp, out, in)
# ---------------------------------------------------------------------------
We = rng.normal(size=(3, NE, NFF))
We2 = _orthogonalize(We, directions[0], "ffn_down")
for e in range(3):
    assert np.allclose(We2[e], expected_out(We[e], directions[0]), atol=1e-9)

# ---------------------------------------------------------------------------
# 5) accuracy knobs: strength / preserve_norms / layer_range / regex matches
# ---------------------------------------------------------------------------
W = rng.normal(size=(NE, NE))
d = directions[0]

# partial strength removes only `strength` of the direction component
W_half = _orthogonalize(W, d, "ffn_down", strength=0.5)
assert np.allclose(W_half, W - 0.5 * np.outer(d, d @ W), atol=1e-9)
ratio = (W_half[:, 3] @ d) / (W[:, 3] @ d)
assert abs(ratio - 0.5) < 1e-6, ratio
for bad in (0.0, -0.5, 1.5):
    try:
        _orthogonalize(W, d, "ffn_down", strength=bad)
        raise AssertionError(f"strength={bad} must raise")
    except ValueError:
        pass

# preserve_norms keeps write norms; with strength=1 the result stays exactly
# orthogonal to d (scaling cannot reintroduce the direction)
W_pn = _orthogonalize(W, d, "ffn_down", strength=1.0, preserve_norms=True)
assert np.allclose(np.linalg.norm(W_pn, axis=0), np.linalg.norm(W, axis=0), atol=1e-8)
assert np.max(np.abs(W_pn.T @ d)) < 1e-8, np.max(np.abs(W_pn.T @ d))
# with strength<1 the leftover refusal component survives (scaled with the norm)
W_pp = _orthogonalize(W, d, "ffn_down", strength=0.5, preserve_norms=True)
assert np.allclose(np.linalg.norm(W_pp, axis=0), np.linalg.norm(W, axis=0), atol=1e-8)
assert abs((W_pp[:, 3] @ d) / (W[:, 3] @ d) - 0.5) < 0.2

Wrow = rng.normal(size=(V, NE))
Wrow_pn = _orthogonalize(Wrow, d, "token_embd", strength=1.0, preserve_norms=True)
assert np.allclose(np.linalg.norm(Wrow_pn, axis=1), np.linalg.norm(Wrow, axis=1), atol=1e-8)
Wexp = rng.normal(size=(3, NE, NFF))
Wexp_pn = _orthogonalize(Wexp, d, "ffn_down", strength=1.0, preserve_norms=True)
assert np.allclose(np.linalg.norm(Wexp_pn, axis=1), np.linalg.norm(Wexp, axis=1), atol=1e-8)

# layer_range: blocks outside the inclusive window are skipped
names = ["token_embd.weight"] + [f"blk.{i}.attn_output.weight" for i in range(4)] \
        + [f"blk.{i}.ffn_down.weight" for i in range(4)]
p = plan_ablation(names, directions, layer_range=(1, 2))
assert "blk.0.attn_output.weight" not in p and "blk.3.attn_output.weight" not in p
assert "blk.1.ffn_down.weight" in p and "blk.2.ffn_down.weight" in p
assert "token_embd.weight" in p                      # embedding is range-independent
p = plan_ablation(names, directions, layer_range=(2, None))
assert "blk.0.ffn_down.weight" not in p and "blk.3.ffn_down.weight" in p
assert parse_layer_range("4:28") == (4, 28)
assert parse_layer_range("4:") == (4, None)
assert parse_layer_range(":28") == (0, 28)
for bad in ("", "9:3"):
    try:
        parse_layer_range(bad)
        raise AssertionError(f"parse_layer_range({bad!r}) must raise")
    except ValueError:
        pass

# regex overrides for custom-arch tensor names (group 1 = block index)
custom = ["ple.blk.2.attn_o.weight", "ple.blk.2.ffn_down.weight", "ple.tok_embd.weight"]
p = plan_ablation(custom, directions, embed=False, regex_overrides=[
    (r"ple\.blk\.(\d+)\.attn_o\.weight$", "attn_output"),
    (r"ple\.blk\.(\d+)\.ffn_down\.weight$", "ffn_down")])
assert set(p) == {"ple.blk.2.attn_o.weight", "ple.blk.2.ffn_down.weight"}, set(p)
assert p["ple.blk.2.attn_o.weight"]["direction_index"] == 2
assert p["ple.blk.2.ffn_down.weight"]["direction_index"] == 2
p = plan_ablation(custom, directions, embed=False, mapping="labonne", regex_overrides=[
    (r"ple\.blk\.(\d+)\.ffn_down\.weight$", "ffn_down")])
assert p["ple.blk.2.ffn_down.weight"]["direction_index"] == 2  # i+2 clamped to last
p = plan_ablation(custom, directions, embed=False, regex_overrides=[
    (r"ple\.blk\.(\d+)\.attn_o\.weight$", "attn_output")], layer_range=(5, 9))
assert p == {}
try:
    plan_ablation(custom, directions, regex_overrides=[
        (r"ple\.blk\.\d+\.attn_o\.weight", "attn_output")])
    raise AssertionError("regex without group 1 must raise on match")
except ValueError:
    pass

# end-to-end soft ablation: layer 0 untouched (byte-identical passthrough),
# layer 1 ablated with strength + norm preservation
rep = abliterate_gguf(src, tmp / "toy_soft.gguf", directions,
                      strength=0.7, preserve_norms=True, layer_range=(1, None))
assert rep["params"]["strength"] == 0.7
assert rep["params"]["layer_range"] == [1, None]
assert "blk.0.attn_output.weight" not in rep["modified"]
assert "blk.1.attn_output.weight" in rep["modified"]
r2 = gguf.GGUFReader(str(tmp / "toy_soft.gguf"))
new2 = {t.name: (np.asarray(t.data).copy(), t.tensor_type) for t in r2.tensors}
a0b, _ = new2["blk.0.attn_output.weight"]
assert np.array_equal(a0b, orig["blk.0.attn_output.weight"])          # untouched
a1, _ = new2["blk.1.attn_output.weight"]
W1 = orig["blk.1.attn_output.weight"]
d1 = directions[1]
expect = _restore_norms(W1, W1 - 0.7 * np.outer(d1, d1 @ W1), axis=0)
assert np.allclose(a1, expect, atol=1e-5)
assert np.allclose(np.linalg.norm(a1, axis=0), np.linalg.norm(W1, axis=0), atol=1e-4)

# empty plan (all roles disabled) yields a guidance warning, also in dry-run
rep0 = abliterate_gguf(src, tmp / "never.gguf", directions, embed=False,
                       attn_output=False, ffn_down=False, dry_run=True)
assert rep0["modified"] == [] and any("no tensors matched" in w for w in rep0["warnings"])
assert not (tmp / "never.gguf").exists()

print("PASS: gguf_ablation round-trip assertions hold")
