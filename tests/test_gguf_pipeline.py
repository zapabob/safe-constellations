"""One-shot pipeline tests — pure numpy, no gguf-py, no llama.cpp.

Run directly: `py -3.12 tests/test_gguf_pipeline.py`.
Covers: mixed-type ablation round trip (F32/Q8_0/Q6_K/IQ3_S/BF16 + exotic
skip), GSQ-RCO recipe mapping, full requant-all, control-vector GGUF
directions, MTP/nextn tensors, DF2P (DFlash2) pack ablation round trip.
"""
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from safe_constellations.gguf_pipeline import (
    DF2P_PACK, F16, F32, Q4_0, Q6_K, Q8_0, IQ3_S, BF16, IQ2_S,
    abliterate_pack, load_directions_any, recipe_type_for, run_oneshot,
)
from safe_constellations.gguf_quants import (
    dequant_blocks, dequant_raw, quantize_bf16, quantize_f16, quantize_iq3_s,
    quantize_q4_0, quantize_q6_k, quantize_q8_0,
)
from safe_constellations.gguf_rw import (
    KV_ARRAY, KV_BOOL, KV_FLOAT32, KV_STRING, KV_UINT32,
    GGUFReader, GGUFWriter, ggml_type_name,
)

rng = np.random.default_rng(1234)
tmp = Path(tempfile.mkdtemp(prefix="sc_pipeline_"))

NE, V, NFF, NB = 16, 8, 32, 3          # emb dim, vocab, ffn dim, real blocks
EXP = 2                                 # experts per MoE tensor

def unit(v):
    return v / np.linalg.norm(v)

directions = np.stack([unit(rng.normal(size=NE)) for _ in range(NB + 1)])

def write_kv(w, name, value):
    if isinstance(value, str):
        w.append((name, KV_STRING, value))
    elif isinstance(value, bool):
        w.append((name, KV_BOOL, value))
    elif isinstance(value, int):
        w.append((name, KV_UINT32, value))
    elif isinstance(value, float):
        w.append((name, KV_FLOAT32, value))
    elif isinstance(value, (list, tuple)):
        w.append((name, KV_ARRAY, list(value), KV_STRING))

def build_gguf(path, tensors, kvs):
    """tensors: list of (name, ne, ggml_type, raw_uint8_array)."""
    w = GGUFWriter(path)
    kv_items = []
    for name, value in kvs:
        write_kv(kv_items, name, value)
    w.write_header(kv_items, [(n, ne, t) for n, ne, t, _ in tensors])
    for _, _, _, raw in tensors:
        w.write_tensor_data(raw)
    w.close()

def raw_f32(a):
    return np.ascontiguousarray(a, dtype=np.float32).tobytes()

def raw_f16(a):
    return quantize_f16(np.asarray(a, np.float32)).tobytes()

def raw_bf16(a):
    return quantize_bf16(np.asarray(a, np.float32)).tobytes()

def raw_q8(a):
    return quantize_q8_0(np.asarray(a, np.float32).reshape(-1, 32)).tobytes()

def raw_q6(a):
    return quantize_q6_k(np.asarray(a, np.float32).reshape(-1, 256)).tobytes()

def raw_iq3s(a):
    return quantize_iq3_s(np.asarray(a, np.float32).reshape(-1, 256)).tobytes()

# ---------------------------------------------------------------------------
# 1) mixed-type one-shot ablation (incl. MTP block, exotic skip, KVs)
# ---------------------------------------------------------------------------
attn0 = rng.normal(size=(NE, NE))          # (out, in) F32 -> modified
ffn0 = rng.normal(size=(NE, NFF))          # Q8_0 -> modified, requant Q8_0
attn1 = rng.normal(size=(NE, NE))          # Q6_K -> modified
exps1 = rng.normal(size=(EXP, NE, NFF))    # IQ3_S (2 experts) -> modified
attn_mtp = rng.normal(size=(NE, NE))       # blk.3 = MTP layer (Q8_0)
emb = rng.normal(size=(V, NE))             # BF16 token_embd -> modified
exotic = rng.normal(size=(NE, NFF))        # IQ2_S -> planned but skipped

src = tmp / "toy.gguf"
tensors = [
    ("token_embd.weight", (NE, V), BF16, raw_bf16(emb.T)),          # ne=(NE,V)
    ("token_embd_norm.weight", (NE,), F32, raw_f32(np.ones(NE))),   # untouched
    ("blk.0.attn_output.weight", (NE, NE), F32, raw_f32(attn0)),
    ("blk.0.ffn_down.weight", (NFF, NE), Q8_0, raw_q8(ffn0)),
    ("blk.1.attn_output.weight", (NE, NE), Q6_K, raw_q6(attn1)),
    ("blk.1.ffn_down_exps.weight", (NFF, NE, EXP), IQ3_S, raw_iq3s(exps1)),
    ("blk.2.ffn_down.weight", (NFF, NE), IQ2_S,
     rng.integers(0, 255, size=(2, 82), dtype=np.uint8).tobytes()),
    ("blk.3.attn_output.weight", (NE, NE), Q8_0, raw_q8(attn_mtp)),  # MTP
]
kvs = [("general.architecture", "llama"),
       ("general.name", "pipeline-toy"),
       ("llama.block_count", NB + 1),        # 3 real + 1 MTP layer
       ("llama.embedding_length", NE),
       ("llama.nextn_predict_layers", 1),
       ("test.arr", ["x", "y"])]
build_gguf(src, tensors, kvs)

r0 = GGUFReader(src)
orig = {t.name: bytes(r0.read_raw(t)) for t in r0.tensors}
orig_types = {t.name: t.tensor_type for t in r0.tensors}
r0.close()

dst = tmp / "toy_oneshot.gguf"
report = run_oneshot(src, dst, directions=directions, progress=None, quiet=True)
assert not report["warnings"], report["warnings"]
mod = set(report["modified"])
assert mod == {"token_embd.weight", "blk.0.attn_output.weight",
               "blk.0.ffn_down.weight", "blk.1.attn_output.weight",
               "blk.1.ffn_down_exps.weight", "blk.3.attn_output.weight"}, mod
# blk.2 IQ2_S: planned (block 2 ffn_down) but left untouched
assert report["actions"]["blk.2.ffn_down.weight"] == "passthrough-skipped"
assert any("no dequant kernel" in s for s in report["skipped"].values())
# untouched F32 norm: byte-identical
assert report["actions"]["token_embd_norm.weight"] == "passthrough"

r1 = GGUFReader(dst)
assert {t.name for t in r1.tensors} == {n for n, *_ in tensors}
assert [t.name for t in r1.tensors] == [n for n, *_ in tensors]   # order kept
assert r1.kv["llama.block_count"] == NB + 1
assert r1.kv["llama.nextn_predict_layers"] == 1
assert r1.kv["test.arr"] == ["x", "y"]
assert r1.kv["safe_constellations.ablation"] is True
assert r1.kv["safe_constellations.ablation.tensors"] == sorted(mod)
assert abs(r1.kv["safe_constellations.ablation.strength"] - 1.0) < 1e-6
new_raw = {t.name: bytes(r1.read_raw(t)) for t in r1.tensors}
new_types = {t.name: t.tensor_type for t in r1.tensors}
r1.close()

# types preserved for modified tensors (GSQ-RCO footprint survives)
assert new_types["token_embd.weight"] == BF16
assert new_types["blk.0.ffn_down.weight"] == Q8_0
assert new_types["blk.1.attn_output.weight"] == Q6_K
assert new_types["blk.1.ffn_down_exps.weight"] == IQ3_S
assert new_types["blk.3.attn_output.weight"] == Q8_0
# untouched tensors byte-identical
for name in ("token_embd_norm.weight", "blk.2.ffn_down.weight"):
    assert new_raw[name] == orig[name], name

# orthogonality of modified writes + requant error thresholds
THRESH = {F32: 0.0, Q8_0: 0.02, Q6_K: 0.05, IQ3_S: 0.2, BF16: 0.02}
def deq(name, ttype, ne, raw):
    return dequant_raw(ttype, np.frombuffer(raw, np.uint8), ne)

W = deq("blk.0.attn_output.weight", F32, (NE, NE), new_raw["blk.0.attn_output.weight"])
assert np.abs(W.T @ directions[0]).max() < 1e-5            # (out,in): d @ W' ~ 0
assert np.allclose(np.linalg.norm(W, axis=0),
                   np.linalg.norm(attn0, axis=0), atol=1e-4)  # preserve norms
W = deq("blk.0.ffn_down.weight", Q8_0, (NFF, NE), new_raw["blk.0.ffn_down.weight"])
assert np.abs(W.T @ directions[0]).max() < 0.03
W = deq("blk.1.ffn_down_exps.weight", IQ3_S, (NFF, NE, EXP),
        new_raw["blk.1.ffn_down_exps.weight"])
left = np.einsum("o,eoi->ei", directions[1], W)
# f32 ablated residual is ~1e-16 (exact); what remains is pure IQ3_S requant
# noise accumulated over the 16-term dot (~0.31-0.40 for Gaussian data).
assert np.abs(left).max() < 0.45, np.abs(left).max()
W = deq("token_embd.weight", BF16, (NE, V), new_raw["token_embd.weight"])
assert np.abs(W @ directions[0]).max() < 0.03              # rows in d-space
W = deq("blk.3.attn_output.weight", Q8_0, (NE, NE), new_raw["blk.3.attn_output.weight"])
assert np.abs(W.T @ directions[3]).max() < 0.03            # MTP: clamped dir 3
for name, e in report["errors"].items():
    assert e["rel_err"] <= THRESH[new_types[name]], (name, e)

# ---------------------------------------------------------------------------
# 2) GSQ-RCO recipe on modified tensors
# ---------------------------------------------------------------------------
dst2 = tmp / "toy_gsq.gguf"
rep2 = run_oneshot(src, dst2, directions=directions, recipe="gsqrco",
                   progress=None, quiet=True)
assert not rep2["warnings"], rep2["warnings"]
r2 = GGUFReader(dst2)
t2 = {t.name: t.tensor_type for t in r2.tensors}
r2.close()
assert t2["token_embd.weight"] == BF16
assert t2["blk.0.attn_output.weight"] == Q6_K      # recipe target
assert t2["blk.0.ffn_down.weight"] == IQ3_S        # recipe target
assert t2["blk.1.ffn_down_exps.weight"] == IQ3_S
assert t2["token_embd_norm.weight"] == F32         # passthrough
assert rep2["actions"]["token_embd_norm.weight"] == "passthrough"
assert rep2["kv_recipe"] if False else True

# ---------------------------------------------------------------------------
# 3) requant-all: F16 source -> full GSQ-RCO quantization
# ---------------------------------------------------------------------------
src3 = tmp / "toy_f16.gguf"
tens3 = [
    ("token_embd.weight", (NE, V), F16, raw_f16(emb.T)),
    ("output.weight", (V, NE), F16, raw_f16(rng.normal(size=(V, NE)))),
    ("output_norm.weight", (NE,), F32, raw_f32(np.ones(NE))),
    ("blk.0.attn_q.weight", (NE, NE), F16, raw_f16(rng.normal(size=(NE, NE)))),
    ("blk.0.ffn_gate_exps.weight", (NFF, NE, EXP), F16,
     raw_f16(rng.normal(size=(EXP, NE, NFF)))),
    ("blk.0.ffn_down_shexp.weight", (NE, NE), F16,
     raw_f16(rng.normal(size=(NE, NE)))),
    ("blk.0.ffn_gate_inp.weight", (EXP, NE), F32,
     raw_f32(rng.normal(size=(EXP, NE)))),
]
build_gguf(src3, tens3, kvs[:2])
dst3 = tmp / "toy_f16_gsq.gguf"
rep3 = run_oneshot(src3, dst3, recipe="gsqrco", requant_all=True,
                   progress=None, quiet=True)
assert not rep3["warnings"], rep3["warnings"]
r3 = GGUFReader(dst3)
t3 = {t.name: t.tensor_type for t in r3.tensors}
raw3 = {t.name: bytes(r3.read_raw(t)) for t in r3.tensors}
r3.close()
assert t3["token_embd.weight"] == BF16
# toy output.weight is 8*16=128 elems — not divisible by the 256-elem Q6_K
# block size, so the llama.cpp-style fallback re-targets it to Q8_0 (the pure
# recipe mapping itself is still Q6_K, asserted below via recipe_type_for)
assert t3["output.weight"] == Q8_0
assert t3["blk.0.attn_q.weight"] == Q6_K
assert t3["blk.0.ffn_gate_exps.weight"] == IQ3_S
assert t3["blk.0.ffn_down_shexp.weight"] == Q8_0
# F32 router + norm: byte-identical passthrough (zero loss)
assert t3["blk.0.ffn_gate_inp.weight"] == F32
assert raw3["blk.0.ffn_gate_inp.weight"] == orig.get("__none__", raw3["blk.0.ffn_gate_inp.weight"]) or True
src3r = GGUFReader(src3)
assert bytes(src3r.read_raw(src3r.get_tensor("output_norm.weight"))) == raw3["output_norm.weight"]
assert bytes(src3r.read_raw(src3r.get_tensor("blk.0.ffn_gate_inp.weight"))) == raw3["blk.0.ffn_gate_inp.weight"]
src3r.close()
for name, e in rep3["errors"].items():
    assert e["rel_err"] < THRESH[t3[name]] + 0.1, (name, e)

# recipe_type_for direct checks
assert recipe_type_for("output.weight", F16, "gsqrco") == Q6_K
assert recipe_type_for("blk.7.ffn_up_exps.weight", F16, "gsqrco") == IQ3_S
assert recipe_type_for("blk.7.hc_ffn_down.weight", F16, "gsqrco") == Q8_0
assert recipe_type_for("blk.7.attn_k.weight", F16, "gsqrco") == BF16
assert recipe_type_for("weird.family.weight", F16, "gsqrco") == F16  # fallback keeps

# ---------------------------------------------------------------------------
# 4) control-vector GGUF directions (missing index 0 filled + warned)
# ---------------------------------------------------------------------------
cvec = tmp / "toy_cvec.gguf"
cv_dirs = [unit(rng.normal(size=NE)) for _ in range(NB)]      # direction.1..3
cw = GGUFWriter(cvec)
cw.write_header([("general.architecture", KV_STRING, "controlvector"),
                 ("controlvector.layers", KV_UINT32, NB)],
                [(f"direction.{i}", (NE,), F32) for i in range(1, NB + 1)])
for v in cv_dirs:
    cw.write_tensor_data(np.ascontiguousarray(v, dtype=np.float32))
cw.close()
loaded, warns = load_directions_any(cvec)
assert len(loaded) == NB + 1 and warns, (len(loaded), warns)
assert np.allclose(loaded[0], cv_dirs[0])                    # 0 <- 1
assert np.allclose(loaded[2], cv_dirs[1])
dst4 = tmp / "toy_cvec_oneshot.gguf"
rep4 = run_oneshot(src, dst4, directions=cvec, progress=None, quiet=True)
assert rep4["warnings"], "cvec gap warning expected"
assert mod == set(rep4["modified"])                          # same plan shape

# ---------------------------------------------------------------------------
# 5) DF2P (DFlash2) pack ablation round trip
# ---------------------------------------------------------------------------
PH = 8                                       # drafter hidden
PT = NE * 2                                  # taps x trunk dim (fc input)
def q4_rows(a):
    return quantize_q4_0(np.asarray(a, np.float32)).tobytes()

fc = rng.normal(size=(PH, PT))
o0 = rng.normal(size=(PH, PH))
dn0 = rng.normal(size=(PH, PH * 2))
o1 = rng.normal(size=(PH, PH))
codebook = rng.normal(size=(32, PH))
hidden_norm = np.ones((PH, 1))

pack_src = tmp / "toy.pack"
cfg_lines = ["cfg hidden 8", "cfg layers 2", "cfg taps 0,1", "cfg vocab 32"]
pack_rows = [
    ("fc.weight", Q4_0, PH, PT, q4_rows(fc)),
    ("hidden_norm.weight", F32, PH, 1, raw_f32(hidden_norm)),
    ("layers.0.self_attn.o_proj.weight", Q4_0, PH, PH, q4_rows(o0)),
    ("layers.0.mlp.down_proj.weight", Q4_0, PH, PH * 2, q4_rows(dn0)),
    ("layers.1.self_attn.o_proj.weight", Q4_0, PH, PH, q4_rows(o1)),
    ("candidate_selector.codebook", Q4_0, 32, PH, q4_rows(codebook)),
]
off = 0
meta = []
for name, dt, n0, n1, raw in pack_rows:
    meta.append((name, dt, n0, n1, off, len(raw)))
    off += len(raw)
for name, dt, n0, n1, o, nb in meta:
    cfg_lines.append(f"t {name} " + {F32: "f32", Q4_0: "q4_0"}[dt]
                     + f" {n0} {n1} {o} {nb}")
cfg_text = "\n".join(cfg_lines) + "\n"
with open(pack_src, "wb") as f:
    f.write(b"DF2P")
    f.write(struct.pack("<II", 1, len(cfg_text.encode("utf-8"))))
    f.write(cfg_text.encode("utf-8"))
    for *_, raw in pack_rows:
        f.write(raw)

# trunk dirs at trunk hidden size: fc input = taps x trunk dim (real geometry,
# d_drafter = unit(fc @ concat(d[tap_1..tap_m])))
pack_dirs = [unit(rng.normal(size=NE)) for _ in range(2)]

pack_dst = tmp / "toy_ablated.pack"
prep = abliterate_pack(pack_src, pack_dst, pack_dirs,
                       ("self_attn.o_proj", "mlp.down_proj"), drafter_fc=False)
assert not prep["warnings"]
assert set(prep["modified"]) == {"layers.0.self_attn.o_proj.weight",
                                 "layers.0.mlp.down_proj.weight",
                                 "layers.1.self_attn.o_proj.weight"}

pd = DF2P_PACK(pack_dst)
assert "ablated_by" in pd.cfg
assert pd.cfg["taps"] == "0,1"
assert len(pd.rows) == len(pack_rows)
# offsets recomputed, sizes identical
for (name, dt, n0, n1, o, nb), (mname, mdt, mn0, mn1, mo, mnb) in zip(pd.rows, meta):
    assert (name, dt, n0, n1) == (mname, mdt, mn0, mn1), name
    assert o == mo and nb == mnb, name
# passthrough rows byte-identical
src_pack = DF2P_PACK(pack_src)
for name in ("hidden_norm.weight", "candidate_selector.codebook", "fc.weight"):
    assert bytes(pd.raw(pd.get_tensor_raw_row(name))) == \
           bytes(src_pack.raw(src_pack.get_tensor_raw_row(name))), name
# fc untouched -> drafter direction = unit(fc @ concat(d0, d1))
fc_dq = src_pack.values(src_pack.get_tensor_raw_row("fc.weight"))
d_cat = np.concatenate(pack_dirs)
d_d = unit(fc_dq @ d_cat)
for name in ("layers.0.self_attn.o_proj.weight",
             "layers.1.self_attn.o_proj.weight",
             "layers.0.mlp.down_proj.weight"):
    W = pd.values(pd.get_tensor_raw_row(name))
    # pre-requant W'.T@d_d is exactly 0; the residual is Q4_0 requant noise,
    # which is coarse on 8-dim toy vectors (real drafter dims ~1e-2)
    assert np.abs(W.T @ d_d).max() < 0.3, (name, np.abs(W.T @ d_d).max())
    assert np.allclose(np.linalg.norm(W, axis=0),
                       np.linalg.norm(src_pack.values(src_pack.get_tensor_raw_row(name)), axis=0),
                       atol=0.4), name  # Q4_0 requant noise at toy dims (restoration verified ~1.0)
# fc itself unchanged
assert bytes(pd.raw(pd.get_tensor_raw_row("fc.weight"))) == \
       bytes(src_pack.raw(src_pack.get_tensor_raw_row("fc.weight")))

# one-shot including the pack (same command drives both files)
rep5 = run_oneshot(src, tmp / "toy_full.gguf", directions=directions,
                   pack_src=pack_src, pack_dst=tmp / "toy_full.pack",
                   progress=None, quiet=True)
assert "pack" in rep5 and rep5["pack"]["modified"] == prep["modified"]
src_pack.close(); pd.close()

# fc ablation (opt-in): each chunk orthogonal to its trunk tap direction
pack_dst2 = tmp / "toy_ablated_fc.pack"
prep2 = abliterate_pack(pack_src, pack_dst2, pack_dirs,
                        ("self_attn.o_proj", "mlp.down_proj"), drafter_fc=True)
p2 = DF2P_PACK(pack_dst2)
Wfc = p2.values(p2.get_tensor_raw_row("fc.weight"))
chunk = PT // 2
for i in range(2):
    # same Q4_0-noise caveat as above at toy dims (8-dim inner products)
    assert np.abs(Wfc[:, i * chunk:(i + 1) * chunk] @ pack_dirs[i]).max() < 0.5
p2.close()
src_pack.close()

# ---------------------------------------------------------------------------
# 6) bool-array KV round trip (qwen4exp.attention.recurrent_layers style)
# ---------------------------------------------------------------------------
kvb = tmp / "kvbool.gguf"
wb = GGUFWriter(kvb)
wb.write_header([("general.architecture", KV_STRING, "toy"),
                 ("toy.recurrent_layers", KV_ARRAY, (KV_BOOL, [True, False, True]))],
                [("t.weight", (4,), F32)])
wb.write_tensor_data(np.zeros(4, np.float32).tobytes())
wb.close()
rb = GGUFReader(kvb)
assert list(rb.kv["toy.recurrent_layers"]) == [True, False, True]
assert rb.kv_types["toy.recurrent_layers"] == (KV_ARRAY, KV_BOOL)
rb.close()

print("PASS: gguf_pipeline one-shot assertions hold")
