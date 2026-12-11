"""Streaming encode tests — bounded-memory refactor of 0.4.1.

Run directly: `py -3.12 tests/test_gguf_streaming.py`.
Asserts byte-identity between the windowed-pool / worker-side paths and the
serial reference encoding, including the 3D per-expert slicing used by the
one-shot pipeline.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from safe_constellations.gguf_ablation import _orthogonalize
from safe_constellations.gguf_pipeline import (
    IQ3_S, Q5_K, _ENC_256, _encode_flat, _iter_encoded, _quant_jobs,
    _quant_piece, _run_pieces,
)
from safe_constellations.gguf_quants import (
    dequant_raw, quantize_iq3_s, quantize_q5_k,
)
from safe_constellations.gguf_rw import GGUFReader, GGUFWriter


rng = np.random.default_rng(2026)


class FakeInfo:
    """Minimal stand-in for a gguf_rw tensor info (name/ne/dtype + raw)."""

    def __init__(self, name, ne, dtype, raw):
        self.name = name
        self.ne = ne
        self.tensor_type = dtype
        self._raw = raw

    def tensor_raw(self, t=None):
        return self._raw


def raw_iq3s(a):
    """Chunked IQ3_S encode reference (per-block independent, low scratch)."""
    a = np.asarray(a, np.float32).reshape(-1)
    parts = []
    for lo in range(0, a.size // 256, 1024):
        hi = min(a.size // 256, lo + 1024)
        parts.append(quantize_iq3_s(
            a[lo * 256:hi * 256].reshape(-1, 256)).tobytes())
    return b"".join(parts)


def raw_q5k(a):
    return quantize_q5_k(np.asarray(a, np.float32).reshape(-1, 256)).tobytes()


# 1) pool streaming (windowed) equals serial encoding, byte for byte
n_blocks = 16 * 2048                                # 4M elems / 256 blocks
flat = rng.normal(size=n_blocks * 256).astype(np.float32)
serial = raw_iq3s(flat)
streamed = b"".join(_iter_encoded(IQ3_S, flat, None, []))
assert streamed == serial, "pool-windowed IQ3_S encode diverged from serial"

# 2) mid-stream pool failure falls back to serial with correct bytes
from safe_constellations import gguf_pipeline as gp
orig_get_pool = gp._get_pool


def broken_pool():
    raise RuntimeError("simulated pool outage")


gp._get_pool = broken_pool
fallback = b"".join(_iter_encoded(IQ3_S, flat, None, warns := []))
gp._get_pool = orig_get_pool
assert fallback == serial, "serial fallback diverged"
assert any("pool" in w for w in warns), "pool failure not surfaced as warning"

# 3) worker-side piece path equals parent-side whole-tensor encode (3D + d)
n_exp, out_d, in_d = 8, 256, 512                    # ne = (in, out, exp)
W = rng.normal(size=(n_exp, out_d, in_d)).astype(np.float32)
d = rng.normal(size=out_d)
d = d / np.linalg.norm(d)
ne = (in_d, out_d, n_exp)
raw = raw_iq3s(W.reshape(-1))
t3 = FakeInfo("blk.0.ffn_down_exps.weight", ne, IQ3_S, np.frombuffer(raw, np.uint8))

# parent-side reference: dequant whole tensor, orthogonalize per expert
Wref = dequant_raw(IQ3_S, t3.tensor_raw(), ne)
assert Wref.shape == (n_exp, out_d, in_d)
for e in range(n_exp):
    Wref[e] = _orthogonalize(Wref[e], d, "ffn_down", 0.85, True)
ref_bytes = _encode_flat(IQ3_S, Wref.reshape(-1))

# worker-side: per-expert jobs, pool + serial, must produce the same bytes
jobs = _quant_jobs(t3, t3, IQ3_S, d, "ffn_down", 0.85, True)
assert len(jobs) == n_exp and all(j[3] is not None for j in jobs)
assert jobs[0][7] is True and jobs[1][7] is False   # want_ref only on first
got_pool = b"".join(res[0] for res in _run_pieces(jobs, []))
got_serial = b"".join(_quant_piece(j)[0] for j in jobs)
assert got_pool == ref_bytes, "worker-side pool encode diverged"
assert got_serial == ref_bytes, "worker-side serial encode diverged"

# 4) 2D col-formulation tensor (attn_output role) takes one whole-tensor job
#    (global per-column g / column norms) and matches parent-side encode
W2 = rng.normal(size=(2048, 4096)).astype(np.float32)   # (out, in)
d2 = rng.normal(size=W2.shape[0]); d2 /= np.linalg.norm(d2)
raw2 = raw_q5k(W2)
t2 = FakeInfo("blk.0.ssm_out.weight", (4096, 2048), Q5_K,
              np.frombuffer(raw2, np.uint8))
W2ref = dequant_raw(Q5_K, t2.tensor_raw(), (4096, 2048))
W2ref = _orthogonalize(W2ref, d2, "attn_output", 0.85, True)
# _quant_piece rounds the f64 orthogonalized result to f32 before encoding
# (pipeline contract, see _quant_piece); the reference must do the same.
ref2 = _encode_flat(Q5_K, np.ascontiguousarray(W2ref, np.float32).reshape(-1))
jobs2 = _quant_jobs(t2, t2, Q5_K, d2, "attn_output", 0.85, True)
assert len(jobs2) == 1                              # whole-tensor fallback
got2 = b"".join(res[0] for res in _run_pieces(jobs2, []))
assert got2 == ref2, "row-grouped Q5_K encode diverged"

# 5) metric: first-piece ref isolates requant error
first = _quant_piece(jobs2[0])
err = gp._requant_rel_err_ref(Q5_K, first[0], first[1])
assert 0.0 <= err < 0.05, f"Q5_K rel_err out of range: {err}"

# 6) GGUFWriter.stream_tensor_data: chunked writes equal one-shot writes
import tempfile
tmp = Path(tempfile.mkdtemp(prefix="sc_stream_"))
ne_w = (256, 4)                                     # 4 blocks of 256
raw_w = raw_iq3s(rng.normal(size=(4, 256)))
w1 = GGUFWriter(tmp / "one.gguf")
w1.write_header([("t.weight", ne_w, IQ3_S)], [])
w1.write_tensor_data(np.frombuffer(raw_w, np.uint8))
w1.close()
w2 = GGUFWriter(tmp / "chunk.gguf")
w2.write_header([("t.weight", ne_w, IQ3_S)], [])
with w2.stream_tensor_data() as emit:
    for lo in range(0, len(raw_w), 110):            # ts-sized sub-chunks
        emit(raw_w[lo:lo + 110])
w2.close()
assert (tmp / "one.gguf").read_bytes() == (tmp / "chunk.gguf").read_bytes()

print("PASS: gguf streaming byte-identity assertions hold")
