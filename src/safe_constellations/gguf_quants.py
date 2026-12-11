"""Numpy GGML quantization kernels — dequantize, requantize, SO(8)T octonion.

Pure numpy, no gguf-py / llama.cpp in the product path (gguf-py is used only in
the test-suite as a cross-check oracle). Dequant bit layouts ported 1:1 from
gguf-py ``quants.py`` (MIT, ggml-org) and verified against it in tests;
grid codebooks come from ``_codebooks.py`` (extracted from ggml-common.h).

Covered dequant types: F32/F16/BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K,
IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S.  (IQ1_M / IQ2_S / IQ2_XXS / IQ2_XS blocks are
passthrough-only in the one-shot pipeline: sizes are known to gguf_rw so files
open, but no dequant kernel yet — scorer marks those blocks "partial".)

Encoders (requantize): Q8_0, Q4_0, BF16, F16, IQ4_NL, plus SO(8)T octonion
projection + SO8T_OCT_NVFP4 / SO8T_OCT_F16 packing compatible with the
llama.cpp-spin8 fork tools (cuda135-analysis/spin8_quantizer_core.py):
GGML type 108 = (og, ig, 8) F16 octonion coefficients, type 109 = (n_blocks, 10)
raw ``block_so8t_oct_nvfp4`` structs (2B F16 scale + 8B packed E2M1 per
16 octonion coefficients = 2 octonions).
"""
from __future__ import annotations

import numpy as np

from ._codebooks import IQ3S_GRID_BYTES, IQ3XXS_GRID_BYTES, KVALUES_IQ4NL, KSIGNS_IQ2XS

# ggml type ids (mirror gguf_rw numbering; duplicated here to keep this module
# importable without gguf_rw and vice versa)
F32, F16, Q4_0, Q4_1 = 0, 1, 2, 3
Q5_0, Q5_1, Q8_0 = 6, 7, 8
Q4_K, Q5_K, Q6_K = 12, 13, 14
IQ4_NL, IQ3_S, IQ2_S, IQ4_XS = 20, 21, 22, 23
IQ1_M, BF16 = 29, 30
IQ3_XXS = 18
SO8T_OCT_F16, SO8T_OCT_NVFP4 = 108, 109

TYPE_SIZE = {Q4_0: 18, Q8_0: 34, Q4_K: 144, Q5_K: 176, Q6_K: 210,
             IQ4_NL: 18, IQ4_XS: 136, IQ3_XXS: 98, IQ3_S: 110}
BLOCK_ELEMS = {Q4_0: 32, Q8_0: 32, Q4_K: 256, Q5_K: 256, Q6_K: 256,
               IQ4_NL: 32, IQ4_XS: 256, IQ3_XXS: 256, IQ3_S: 256}

KSIGNS128 = KSIGNS_IQ2XS.reshape(1, 1, 1, 128)
IQ3XXS_GRID = IQ3XXS_GRID_BYTES.reshape(1, 1, 256, 4)
IQ3S_GRID = IQ3S_GRID_BYTES.reshape(1, 1, 512, 4)
KVAL_IQ4NL = KVALUES_IQ4NL.astype(np.float32).reshape(1, 1, 16)
_AR8 = np.arange(8, dtype=np.uint8).reshape(1, 1, 1, 8)
_AR8B = np.arange(8, dtype=np.uint8).reshape(1, 1, 8)


def np_roundf(n: np.ndarray) -> np.ndarray:
    """Round half away from zero (ggml convention)."""
    a = np.abs(n)
    floored = np.floor(a)
    b = floored + np.floor(2 * (a - floored))
    return np.sign(n) * b


# ---------------------------------------------------------------------------
# dequantize: (n_blocks, type_size) uint8 -> (n_blocks, block_size) float32
# ---------------------------------------------------------------------------
def _dequant_f32(raw: np.ndarray) -> np.ndarray:
    return raw.view(np.float32).reshape(-1)


def _dequant_f16(raw: np.ndarray) -> np.ndarray:
    return raw.view(np.float16).astype(np.float32).reshape(-1)


def _dequant_bf16(raw: np.ndarray) -> np.ndarray:
    return (raw.view(np.int16).astype(np.int32) << 16).view(np.float32).reshape(-1)


def _dequant_q8_0(blocks: np.ndarray) -> np.ndarray:
    d, x = np.split(blocks, [2], axis=1)
    d = d.view(np.float16).astype(np.float32)
    x = x.view(np.int8).astype(np.float32)
    return x * d


def _dequant_q4_0(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    d, qs = np.hsplit(blocks, [2])
    d = d.view(np.float16).astype(np.float32)
    qs = qs.reshape((n, -1, 1, 16)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    qs = (qs & np.uint8(0x0F)).reshape((n, -1)).astype(np.int8) - np.int8(8)
    return d * qs.astype(np.float32)


def _qk_scale_min(scales: np.ndarray):
    """Q4_K/Q5_K 12-byte packed scales -> (sc, m) each (n, 8) float."""
    n = scales.shape[0]
    scales = scales.reshape((n, 3, 4))
    d, m, m_d = np.split(scales, 3, axis=-2)
    sc = np.concatenate([d & 0x3F, (m_d & 0x0F) | ((d >> 2) & 0x30)], axis=-1)
    mn = np.concatenate([m & 0x3F, (m_d >> 4) | ((m >> 2) & 0x30)], axis=-1)
    return sc.reshape((n, 8)), mn.reshape((n, 8))


def _dequant_q4_k(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    d, rest = np.hsplit(blocks, [2])
    dmin, rest = np.hsplit(rest, [2])
    scales, qs = np.hsplit(rest, [12])
    d = d.view(np.float16).astype(np.float32)
    dmin = dmin.view(np.float16).astype(np.float32)
    sc, mn = _qk_scale_min(scales)
    d = (d * sc.astype(np.float32)).reshape((n, -1, 1))
    dm = (dmin * mn.astype(np.float32)).reshape((n, -1, 1))
    qs = qs.reshape((n, -1, 1, 32)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    qs = (qs & np.uint8(0x0F)).reshape((n, -1, 32)).astype(np.float32)
    return (d * qs - dm).reshape((n, 256))


def _dequant_q5_k(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    d, rest = np.hsplit(blocks, [2])
    dmin, rest = np.hsplit(rest, [2])
    scales, rest = np.hsplit(rest, [12])
    qh, qs = np.hsplit(rest, [32])  # QK_K // 8
    d = d.view(np.float16).astype(np.float32)
    dmin = dmin.view(np.float16).astype(np.float32)
    sc, mn = _qk_scale_min(scales)
    d = (d * sc.astype(np.float32)).reshape((n, -1, 1))
    dm = (dmin * mn.astype(np.float32)).reshape((n, -1, 1))
    ql = qs.reshape((n, -1, 1, 32)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    qh = qh.reshape((n, -1, 1, 32)) >> _AR8B.reshape((1, 1, 8, 1))
    ql = (ql & np.uint8(0x0F)).reshape((n, -1, 32))
    qh = (qh & np.uint8(0x01)).reshape((n, -1, 32))
    q = (ql | (qh << np.uint8(4))).astype(np.float32)
    return (d * q - dm).reshape((n, 256))


def _dequant_q6_k(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    ql, rest = np.hsplit(blocks, [128])  # QK_K // 2
    qh, rest = np.hsplit(rest, [64])     # QK_K // 4
    scales, d = np.hsplit(rest, [16])    # QK_K // 16
    scales = scales.view(np.int8).astype(np.float32)
    d = d.view(np.float16).astype(np.float32)
    d = (d * scales).reshape((n, 16, 1))
    ql = ql.reshape((n, -1, 1, 64)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    ql = (ql & np.uint8(0x0F)).reshape((n, -1, 32))
    qh = qh.reshape((n, -1, 1, 32)) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape((1, 1, 4, 1))
    qh = (qh & np.uint8(0x03)).reshape((n, -1, 32))
    q = (ql | (qh << np.uint8(4))).astype(np.int8) - np.int8(32)
    q = q.reshape((n, 16, -1)).astype(np.float32)
    return (d * q).reshape((n, 256))


def _dequant_iq4_nl(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    d, qs = np.hsplit(blocks, [2])
    d = d.view(np.float16).astype(np.float32)
    qs = qs.reshape((n, -1, 1, 16)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    qs = (qs & np.uint8(0x0F)).reshape((n, -1, 1))
    qs = np.take_along_axis(KVAL_IQ4NL, qs.astype(np.int64), axis=-1).reshape((n, -1))
    return d * qs


def _dequant_iq4_xs(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    d, rest = np.hsplit(blocks, [2])
    scales_h, rest = np.hsplit(rest, [2])
    scales_l, qs = np.hsplit(rest, [4])  # QK_K // 64
    d = d.view(np.float16).astype(np.float32)
    scales_h = scales_h.view(np.uint16)
    scales_l = scales_l.reshape((n, -1, 1)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2))
    scales_h = scales_h.reshape((n, 1, -1)) >> np.array([2 * i for i in range(8)], dtype=np.uint16).reshape((1, -1, 1))
    scales_l = scales_l.reshape((n, -1)) & np.uint8(0x0F)
    scales_h = scales_h.reshape((n, -1)).astype(np.uint8) & np.uint8(0x03)
    scales = (scales_l | (scales_h << np.uint8(4))).astype(np.int8) - np.int8(32)
    dl = (d * scales.astype(np.float32)).reshape((n, -1, 1))
    qs = qs.reshape((n, -1, 1, 16)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    qs = qs.reshape((n, -1, 32, 1)) & np.uint8(0x0F)
    qs = np.take_along_axis(KVAL_IQ4NL.reshape(1, 1, 1, 16), qs.astype(np.int64), axis=-1).astype(np.float32).reshape((n, -1, 32))
    return (dl * qs).reshape((n, 256))


def _dequant_iq3_xxs(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    d, rest = np.hsplit(blocks, [2])
    qs, scales = np.hsplit(rest, [64])  # QK_K // 4 qs, 32 bytes scales
    d = d.view(np.float16).astype(np.float32)
    scales = scales.view(np.uint32)
    db = d * (np.float32(0.5) + (scales >> 28).astype(np.float32)) * np.float32(0.5)
    db = db.reshape((n, -1, 1, 1))
    signs = scales.reshape((n, -1, 1)) >> np.array([0, 7, 14, 21], dtype=np.uint32).reshape((1, 1, 4))
    signs = (signs & np.uint32(0x7F)).astype(np.int64).reshape((n, -1, 4, 1))
    signs = np.take_along_axis(KSIGNS128, signs, axis=-1)
    signs = (signs >> _AR8) & np.uint8(0x01)
    signs = np.where(signs == 0, np.float32(1), np.float32(-1)).reshape((n, -1, 4, 8))
    grid = np.take_along_axis(IQ3XXS_GRID, qs.astype(np.int64).reshape((n, -1, 1, 1)), axis=-2)
    grid = grid.reshape((n, -1, 4, 8))
    return (db * grid * signs).reshape((n, 256))


def _dequant_iq3_s(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    d, rest = np.hsplit(blocks, [2])
    qs, rest = np.hsplit(rest, [64])    # QK_K // 4
    qh, rest = np.hsplit(rest, [8])     # QK_K // 32
    signs, scales = np.hsplit(rest, [32])  # QK_K // 8 signs, 4 bytes scales
    d = d.view(np.float16).astype(np.float32)
    scales = scales.reshape((n, -1, 1)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2))
    scales = (scales & 0x0F).reshape((n, -1))
    db = d * (1 + 2 * scales.astype(np.float32))
    db = db.reshape((n, -1, 1, 1))
    signs = signs.reshape((n, -1, 1)) >> _AR8B.reshape((1, 1, 8))
    signs = (signs & np.uint8(0x01)).astype(np.int64)
    signs = np.where(signs == 0, np.float32(1), np.float32(-1)).reshape((n, -1, 4, 8))
    qh = qh.reshape((n, -1, 1)) >> _AR8B.reshape((1, 1, 8))
    qh = (qh & 0x01).astype(np.uint16).reshape((n, -1))
    idx = qs.astype(np.uint16) | (qh << 8)
    grid = np.take_along_axis(IQ3S_GRID, idx.astype(np.int64).reshape((n, -1, 1, 1)), axis=-2)
    grid = grid.reshape((n, -1, 4, 8))
    return (db * grid * signs).reshape((n, 256))


_DEQUANT_BLOCKS = {
    Q8_0: _dequant_q8_0, Q4_0: _dequant_q4_0, Q4_K: _dequant_q4_k,
    Q5_K: _dequant_q5_k, Q6_K: _dequant_q6_k, IQ4_NL: _dequant_iq4_nl,
    IQ4_XS: _dequant_iq4_xs, IQ3_XXS: _dequant_iq3_xxs, IQ3_S: _dequant_iq3_s,
}
_DEQUANT_PLAIN = {F32: _dequant_f32, F16: _dequant_f16, BF16: _dequant_bf16}


def dequant_blocks(ggml_type: int, blocks: np.ndarray) -> np.ndarray:
    if ggml_type in _DEQUANT_PLAIN:
        return _DEQUANT_PLAIN[ggml_type](blocks)
    if ggml_type in _DEQUANT_BLOCKS:
        return _DEQUANT_BLOCKS[ggml_type](blocks)
    raise NotImplementedError(f"no dequant kernel for ggml type {ggml_type}")


def dequant_raw(ggml_type: int, raw: np.ndarray, ne, chunk_blocks: int = 1 << 22) -> np.ndarray:
    """Dequantize raw tensor bytes to float32 with logical shape reversed(ne).

    ``raw`` is a uint8 array of gguf_nbytes(ggml_type, ne) bytes in ggml ne
    order (ne[0] fastest). Super-block types are processed in chunks to keep
    peak memory bounded.
    """
    ne = tuple(int(x) for x in ne)
    n_total = int(np.prod(ne))
    if ggml_type in (F32, F16, BF16):
        raw = np.ascontiguousarray(raw).reshape(-1)
        out = np.empty(n_total, dtype=np.float32)
        esize = {F32: 4, F16: 2, BF16: 2}[ggml_type]
        step = 1 << 26                      # 67M elems: bounded astype temporaries
        for lo in range(0, n_total, step):
            hi = min(n_total, lo + step)
            seg = raw[lo * esize:hi * esize]
            if ggml_type == F32:
                out[lo:hi] = seg.view(np.float32)
            elif ggml_type == F16:
                out[lo:hi] = seg.view(np.float16)
            else:                           # BF16
                out[lo:hi] = (seg.view(np.int16).astype(np.int32) << 16).view(np.float32)
        return out.reshape(tuple(reversed(ne)))
    bs = BLOCK_ELEMS[ggml_type]
    ts = TYPE_SIZE[ggml_type]
    flat = np.ascontiguousarray(raw).reshape(-1)
    n_blocks = n_total // bs
    out = np.empty(n_total, dtype=np.float32)
    for lo in range(0, n_blocks, chunk_blocks):
        hi = min(n_blocks, lo + chunk_blocks)
        out[lo * bs:hi * bs] = dequant_blocks(
            ggml_type, flat[lo * ts:hi * ts].reshape(hi - lo, ts)).reshape(-1)
    return out.reshape(tuple(reversed(ne)))


def sumsq_raw(ggml_type: int, raw: np.ndarray, rows: int, row_bytes: int,
              chunk_rows: int = 2048) -> float:
    """Sum of squares of the dequantized values without materializing the tensor.

    ``rows`` is the number of independent row-major slices (ne[1]*ne[2]*... for
    ggml ne order) and ``row_bytes`` the bytes per slice; ``raw`` is the flat
    uint8 tensor payload.
    """
    if ggml_type in (F32, F16, BF16):
        flat = np.ascontiguousarray(raw).reshape(-1)
        total = 0.0
        step = chunk_rows * row_bytes
        for lo in range(0, flat.size, step):
            seg = flat[lo:lo + step]
            total += float(np.sum(dequant_blocks(ggml_type, seg.reshape(-1, row_bytes)).astype(np.float64) ** 2))
        return total
    bs = BLOCK_ELEMS[ggml_type]
    ts = TYPE_SIZE[ggml_type]
    blocks_per_row = row_bytes // ts
    flat = np.ascontiguousarray(raw).reshape(-1)
    total = 0.0
    for lo in range(0, rows, chunk_rows):
        hi = min(rows, lo + chunk_rows)
        nb = (hi - lo) * blocks_per_row
        vals = dequant_blocks(ggml_type, flat[lo * row_bytes:hi * row_bytes].reshape(nb, ts))
        total += float(np.sum(vals.astype(np.float64) ** 2))
    return total


# ---------------------------------------------------------------------------
# encoders
# ---------------------------------------------------------------------------
def quantize_q8_0(w: np.ndarray) -> np.ndarray:
    blocks = w.astype(np.float32).reshape(-1, 32)
    d = np.abs(blocks).max(axis=1, keepdims=True) / np.float32(127)
    with np.errstate(divide="ignore"):
        inv = np.where(d == 0, 0, 1 / d)
    qs = np_roundf(blocks * inv).astype(np.int8).view(np.uint8)
    return np.concatenate([d.astype(np.float16).view(np.uint8), qs], axis=1)


def quantize_q4_0(w: np.ndarray) -> np.ndarray:
    blocks = w.astype(np.float32).reshape(-1, 32)
    imax = np.abs(blocks).argmax(axis=-1, keepdims=True)
    mx = np.take_along_axis(blocks, imax, axis=-1)
    d = mx / np.float32(-8)
    with np.errstate(divide="ignore"):
        inv = np.where(d == 0, 0, 1 / d)
    qs = np.trunc(blocks.astype(np.float64) * np.float64(inv) + np.float64(8.5)).astype(np.uint8).clip(0, 15)
    qs = qs.reshape((-1, 2, 16))
    qs = qs[:, 0, :] | (qs[:, 1, :] << np.uint8(4))
    return np.concatenate([d.astype(np.float16).view(np.uint8), qs], axis=1)


def quantize_bf16(w: np.ndarray) -> np.ndarray:
    n = np.ascontiguousarray(w, dtype=np.float32).view(np.uint32).reshape(-1)
    n = np.where((n & 0x7FFFFFFF) > 0x7F800000, (n & np.uint32(0xFFFF0000)) | np.uint32(64 << 16), n)
    n = (np.uint64(n) + (0x7FFF + ((n >> 16) & 1))) >> 16
    return n.astype(np.uint16).view(np.uint8).reshape(-1)


def quantize_f16(w: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(w, dtype=np.float16).view(np.uint8).reshape(-1)


def quantize_iq4_nl(w: np.ndarray) -> np.ndarray:
    blocks = w.astype(np.float32).reshape(-1, 32)
    amax = np.abs(blocks).max(axis=1, keepdims=True)
    d = np.maximum(amax / np.float32(113.0), np.float32(1e-30)).astype(np.float16).astype(np.float32)
    with np.errstate(divide="ignore"):
        inv = np.where(d == 0, 0, 1 / d)
    x = blocks * inv
    dist = np.abs(x[..., None] - KVAL_IQ4NL.reshape(1, 1, 16))
    idx = dist.argmin(axis=-1).astype(np.uint8)
    qs = idx.reshape((-1, 2, 16))
    qs = qs[:, 0, :] | (qs[:, 1, :] << np.uint8(4))
    return np.concatenate([d.astype(np.float16).view(np.uint8), qs], axis=1)


ENCODERS = {Q8_0: quantize_q8_0, Q4_0: quantize_q4_0, BF16: quantize_bf16,
            F16: quantize_f16, IQ4_NL: quantize_iq4_nl}


# ---------------------------------------------------------------------------
# SO(8)T octonion (llama.cpp-spin8 compatible)
# ---------------------------------------------------------------------------
_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_SIGN_R = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1],
    [-1, 1, -1, 1, -1, 1, 1, -1],
    [-1, 1, 1, -1, -1, -1, 1, 1],
    [-1, -1, 1, 1, -1, 1, -1, 1],
    [-1, 1, 1, 1, 1, -1, -1, -1],
    [-1, -1, 1, -1, 1, 1, 1, -1],
    [-1, -1, -1, 1, 1, -1, 1, 1],
    [-1, 1, -1, -1, 1, 1, -1, 1],
], dtype=np.float32)
_PROJ = np.zeros((64, 8), dtype=np.float32)
for _a in range(8):
    for _k in range(8):
        _PROJ[_a * 8 + _k, _a ^ _k] = _SIGN_R[_a, _k] * 0.125


def project_octonion(w_nk: np.ndarray):
    """Closed-form Frobenius-orthogonal projection W[N,K] -> octonions [N/8,K/8,8].

    Returns (w_oct, energy_ratio) where energy_ratio = projected energy / original
    energy (<= 1; the lost fraction is the projection error).
    """
    n, k = w_nk.shape
    if n % 8 or k % 8:
        raise ValueError(f"octonion projection needs both dims divisible by 8, got {w_nk.shape}")
    out_g, in_g = n // 8, k // 8
    blocks = w_nk.astype(np.float32).reshape(out_g, 8, in_g, 8).transpose(0, 2, 3, 1).reshape(-1, 64)
    w_oct = (blocks @ _PROJ).reshape(out_g, in_g, 8)
    orig = float(np.sum(blocks * blocks))
    proj = float(8.0 * np.sum(w_oct * w_oct))
    return w_oct, proj / max(orig, 1e-12)


def quantize_oct_nvfp4(w_oct: np.ndarray):
    """Pack [og, ig, 8] octonions into (n, 10) uint8 NVFP4 blocks; returns (bytes, sqnr_db)."""
    flat = w_oct.astype(np.float32).reshape(-1, 16)
    max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
    scales_f16 = np.maximum(max_abs / np.float32(6.0), np.float32(1e-6)).astype(np.float16)
    scales = scales_f16.astype(np.float32)
    norm = flat / scales
    signs = (norm < 0).astype(np.uint8)
    idx = np.argmin(np.abs(np.abs(norm)[..., None] - _E2M1[None, None, :]), axis=-1).astype(np.uint8)
    codes = (signs << 3) | idx
    packed = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
    recon = np.where(signs != 0, -1.0, 1.0).astype(np.float32) * _E2M1[idx] * scales
    sig = float(np.mean(flat * flat))
    err = float(np.mean((flat - recon) ** 2))
    sqnr = 10.0 * float(np.log10(max(sig, 1e-12) / max(err, 1e-12)))
    nb = flat.shape[0]
    out = np.empty((nb, 10), dtype=np.uint8)
    out[:, 0:2] = scales_f16.view(np.uint8).reshape(nb, 2)
    out[:, 2:10] = packed
    return out, sqnr


def dequant_oct_nvfp4(raw: np.ndarray) -> np.ndarray:
    """(n, 10) uint8 blocks -> float32 (n, 16) octonion coefficients."""
    blocks = np.ascontiguousarray(raw).reshape(-1, 10)
    scales = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    packed = blocks[:, 2:10]
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    codes = np.empty((packed.shape[0], 16), dtype=np.uint8)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    signs = np.where((codes & 0x08) != 0, -1.0, 1.0).astype(np.float32)
    vals = signs * _E2M1[codes & 0x07] * scales
    return vals


# ---------------------------------------------------------------------------
# k-quant / i-quant ENCODERS (GSQ-RCO recipe requantization, numpy-only)
#
# Every encoder takes ``w`` as (n_blocks, block_elems) float32 already cut in
# quantization-block order (row-major tensor rows) and returns the packed
# uint8 blocks (n_blocks, type_size).  An optional ``weights`` array shaped
# (n_blocks, block_elems) holds imatrix-style per-value importance weights;
# the encoders minimize weighted squared error when given, plain L2 otherwise.
# Packing layouts mirror the _dequant_* functions above exactly (verified
# against gguf-py round-trips in tests).
# ---------------------------------------------------------------------------
GRID_IQ3S = IQ3S_GRID_BYTES.reshape(512, 4).astype(np.float32)
GRID_IQ3XXS = IQ3XXS_GRID_BYTES.reshape(256, 4).astype(np.float32)
_ODD_VALS = np.arange(1, 16, 2, dtype=np.float32)               # 1..15
_EVEN_VALS = np.array([4, 12, 20, 28, 36, 44, 52, 62], dtype=np.float32)
_DIG_IQ3S = ((GRID_IQ3S - 1.0) / 2.0).astype(np.int64)          # 0..7 per pos
_DIG_IQ3XXS = np.empty((256, 4), dtype=np.int64)
for _i in range(4):
    _DIG_IQ3XXS[:, _i] = np.argmin(np.abs(GRID_IQ3XXS[:, _i][:, None] - _EVEN_VALS[None, :]), axis=1)


def _grid_row_map(digits: np.ndarray) -> np.ndarray:
    """Combo index (radix 8, 12-bit) -> grid row; -1 where the combo is absent."""
    combo = (digits[:, 0] * 512 + digits[:, 1] * 64
             + digits[:, 2] * 8 + digits[:, 3])
    m = np.full(4096, -1, dtype=np.int64)
    m[combo] = np.arange(digits.shape[0])
    return m


_ROW_MAP_IQ3S = _grid_row_map(_DIG_IQ3S)
_ROW_MAP_IQ3XXS = _grid_row_map(_DIG_IQ3XXS)


def _nearest2_digit(t: np.ndarray, vals: np.ndarray):
    """Nearest + 2nd-nearest digit (index into ``vals``) for targets ``t``.

    Returns (d0, d1, e0) where e0 is the squared error to the nearest.
    """
    diff = np.abs(t[..., None] - vals)              # (..., 8)
    d0 = diff.argmin(axis=-1)
    e0 = np.take_along_axis(diff, d0[..., None], axis=-1)[..., 0] ** 2
    diff2 = diff.copy()
    np.put_along_axis(diff2, d0[..., None], np.inf, axis=-1)
    d1 = diff2.argmin(axis=-1)
    return d0, d1, e0


def _candidate_search(t: np.ndarray, grid: np.ndarray, row_map: np.ndarray,
                      vals: np.ndarray, weights: np.ndarray | None):
    """Per-group nearest grid row via per-position top-2 digit candidates.

    ``t`` is (G, 4) target magnitudes.  Returns (row, err) arrays (G,) with
    err = weighted squared error of the chosen row.  Groups whose best
    candidate is more than ``_brute_factor`` times the theoretical bound are
    flagged by the caller for an exact 512/256-row search.
    """
    d0, d1, e0 = _nearest2_digit(t, vals)
    bound = e0.sum(axis=-1)                          # (G,) unachievable lower bound
    G = t.shape[0]
    bits = (np.arange(16, dtype=np.int64)[:, None] >> np.arange(4)) & 1  # (16, 4)
    sel = np.where(bits.T[None, :, :], d1[:, :, None], d0[:, :, None])   # (G, 4, 16)
    # sel is (G, position, candidate): mix digits ACROSS positions per candidate
    combo = (sel[:, 0, :] * 512 + sel[:, 1, :] * 64
             + sel[:, 2, :] * 8 + sel[:, 3, :])      # (G, 16)
    r = row_map[combo]
    gv = vals[sel]                                   # (G, 4, 16)
    diff = (t[:, :, None] - gv) ** 2                 # (G, 4, 16)
    if weights is not None:
        diff *= weights[:, :, None]
    err = diff.sum(axis=1)                           # (G, 16)
    errs = np.where(r >= 0, err, np.float32(np.inf))
    best = errs.argmin(axis=-1)
    gidx = np.arange(G)
    row = r[gidx, best]
    err = errs[gidx, best]
    return row, err, bound


def _brute_search(t: np.ndarray, grid: np.ndarray, weights: np.ndarray | None):
    """Exact nearest grid row for (G, 4) targets.  Returns (row, err).

    Uses the ||t - g||^2 = ||t||^2 - 2 t.g + ||g||^2 identity so the 512-row
    scan is a fixed-order einsum ((G, 4) @ (4, R)) instead of a (G, R, 4)
    broadcast — fast on the brute-forced fraction of groups AND bit-determin
    istic (einsum never dispatches to BLAS, whose split-k thread scheduling
    made results vary run-to-run and broke byte-identity between the worker
    pool and the serial path).
    """
    G = t.shape[0]
    row = np.empty(G, dtype=np.int64)
    err = np.empty(G, dtype=np.float32)
    t32 = np.ascontiguousarray(t, dtype=np.float32)
    t2 = (t32 * t32).sum(axis=1)
    g2 = (grid * grid).sum(axis=1).astype(np.float32)          # (R,)
    grid_t = np.ascontiguousarray(grid.T, dtype=np.float32)    # (4, R)
    g_w = grid_t * grid_t if weights is not None else None     # cols g_i^2 (4, R)
    step = 1 << 14
    for lo in range(0, G, step):
        hi = min(G, lo + step)
        tb = t32[lo:hi]
        if weights is None:
            e = t2[lo:hi, None] - 2.0 * np.einsum("gk,kr->gr", tb, grid_t) + g2
        else:
            wb = np.ascontiguousarray(weights[lo:hi], dtype=np.float32)
            wt2 = (wb * (tb * tb)).sum(axis=1)     # Σ_i w_i t_i^2
            e = wt2[:, None] - 2.0 * np.einsum("gk,kr->gr", tb * wb, grid_t) \
                + np.einsum("gk,kr->gr", wb, g_w)
        r = e.argmin(axis=1)
        row[lo:hi] = r
        err[lo:hi] = e[np.arange(hi - lo), r]
    return row, err


def _scale_candidates(amax: np.ndarray, lo_mult: float, hi_mult: float, n: int = 7):
    """Log-spaced candidate block scales so every group fits its multiplier."""
    base = np.maximum(amax, 1e-30) / hi_mult
    top = np.maximum(amax, 1e-30) / lo_mult
    if np.isscalar(amax):
        return np.exp(np.linspace(np.log(base), np.log(top), n))
    d0 = base.min()
    d1 = top.max()
    return np.exp(np.linspace(np.log(d0), np.log(d1), n)) if d1 > d0 else np.array([d0])


def quantize_q6_k(w: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """(n, 256) f32 -> (n, 210) uint8.  Sub-blocks of 16, int8 scales, 6-bit q.

    Layout (mirrors _dequant_q6_k): ql[128] | qh[64] | scales(int8)[16] | d(f16)[2].
    """
    n = w.shape[0]
    x = w.reshape(n, 16, 16)
    out = np.zeros((n, 210), dtype=np.uint8)
    amax = np.abs(x).max(axis=-1)                    # (n, 16)
    c = amax / 31.0                                  # continuous per-sub scale
    d = np.maximum(c.max(axis=-1, keepdims=True), 1e-30) / 31.0   # (n, 1)
    s = np.clip(np.rint(c / d), 0, 31).astype(np.int32)
    a = (d * s.astype(np.float32))[..., None]        # (n, 16, 1) locked scale
    q = np.rint(x / np.where(a == 0, 1.0, a)).astype(np.int32)
    q = np.clip(q, -32, 31).reshape(n, 256)
    v6 = (q + 32).astype(np.uint8)                   # 0..63
    ql = (v6 & 0x0F)
    qh = ((v6 >> 4) & 0x03)
    # ggml ql layout: byte L (0..63): low nibble = c[L], high = c[L+64];
    # bytes 64..127: low = c[128..191], high = c[192..255]
    out[:, 0:64] = ql[:, 0:64] | (ql[:, 64:128] << np.uint8(4))
    out[:, 64:128] = ql[:, 128:192] | (ql[:, 192:256] << np.uint8(4))
    # ggml qh layout: byte L = 32c + r (chunk c, row r): fields hold
    # c[128c+r], c[128c+32+r], c[128c+64+r], c[128c+96+r] (2 bits each)
    Lq = np.arange(64)
    base = 128 * (Lq // 32) + (Lq % 32)
    out[:, 128:192] = (qh[:, base] | (qh[:, base + 32] << np.uint8(2))
                       | (qh[:, base + 64] << np.uint8(4))
                       | (qh[:, base + 96] << np.uint8(6)))
    out[:, 192:208] = s.astype(np.int8).view(np.uint8).reshape(n, 16)
    out[:, 208:210] = d.astype(np.float16).view(np.uint8).reshape(n, 2)
    return out


def _kq_scales_pack(sc: np.ndarray, mn: np.ndarray) -> np.ndarray:
    """(n, 8)+(n, 8) 6-bit scales -> 12-byte ggml k-quant scale packing."""
    n = sc.shape[0]
    out = np.zeros((n, 12), dtype=np.uint8)
    out[:, 0:4] = (sc[:, 0:4] & 0x3F) | ((sc[:, 4:8] >> 4) << np.uint8(6))
    out[:, 4:8] = (mn[:, 0:4] & 0x3F) | ((mn[:, 4:8] >> 4) << np.uint8(6))
    out[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << np.uint8(4))
    return out


def _kq_encode(w: np.ndarray, nbit: int, weights=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared Q4_K/Q5_K core: sub-block LS fit -> (n,8) locked a, b, q, then
    6-bit scale/min packing inputs.  value = a*q - b, q in 0..2**nbit-1."""
    n = w.shape[0]
    nb = 1 << nbit
    x = w.reshape(n, 8, 32)
    amax = x.max(axis=-1)
    amin = x.min(axis=-1)
    b = np.maximum(-amin, 0.0)
    a = np.maximum((amax + b) / nb, 1e-30)
    q = np.zeros_like(x)
    for _ in range(3):
        q = np.rint((x + b[..., None]) / a[..., None])
        q = np.clip(q, 0, nb - 1)
        qf = q.astype(np.float32)
        sq = (qf * qf).sum(axis=-1)
        a = np.where(sq > 0, ((qf * (x + b[..., None])).sum(axis=-1)) / np.where(sq > 0, sq, 1.0), a)
        a = np.maximum(a, 1e-30)
        b = x.mean(axis=-1) - a * qf.mean(axis=-1)
        b = np.maximum(b, 0.0)
    d = np.maximum(a.max(axis=-1, keepdims=True), 1e-30) / 63.0
    dmin = np.maximum(b.max(axis=-1, keepdims=True), 1e-30) / 63.0
    sc = np.clip(np.rint(a / d), 0, 63).astype(np.int64)
    mn = np.clip(np.rint(b / dmin), 0, 63).astype(np.int64)
    a = d * sc.astype(np.float32)
    b = dmin * mn.astype(np.float32)
    q = np.clip(np.rint((x + b[..., None]) / np.where(a[..., None] == 0, 1.0, a[..., None])), 0, nb - 1)
    return d, dmin, sc, mn, a, b, q.astype(np.int64)


def quantize_q4_k(w: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    n = w.shape[0]
    d, dmin, sc, mn, a, b, q = _kq_encode(w, 4, weights)
    out = np.zeros((n, 144), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(n, 2)
    out[:, 2:4] = dmin.astype(np.float16).view(np.uint8).reshape(n, 2)
    out[:, 4:16] = _kq_scales_pack(sc, mn)
    qn = q.astype(np.uint8).reshape(n, 256)
    # ggml qs nibble layout: byte B (chunk c = B//32, row r = B%32):
    # low nibble = value 64c + r, high nibble = value 64c + 32 + r
    L = np.arange(128)
    lo_idx = 64 * (L // 32) + (L % 32)
    out[:, 16:144] = qn[:, lo_idx] | (qn[:, lo_idx + 32] << np.uint8(4))
    return out


def quantize_q5_k(w: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """(n, 256) f32 -> (n, 176) uint8.  5-bit codes: qh = 1 high bit per value
    (bytes 16..47), qs = low 4-bit nibbles (bytes 48..175)."""
    n = w.shape[0]
    d, dmin, sc, mn, a, b, q = _kq_encode(w, 5, weights)
    out = np.zeros((n, 176), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(n, 2)
    out[:, 2:4] = dmin.astype(np.float16).view(np.uint8).reshape(n, 2)
    out[:, 4:16] = _kq_scales_pack(sc, mn)
    ql = (q & 0x0F).astype(np.uint8).reshape(n, 256)
    qh = ((q >> 4) & 0x01).astype(np.uint8).reshape(n, 256)
    # ggml qh layout: byte r holds bit f of value 32f + r (f = 0..7)
    acc = qh[:, 0:32].copy()
    for f in range(1, 8):
        acc |= qh[:, 32 * f : 32 * f + 32] << np.uint8(f)
    out[:, 16:48] = acc
    # ggml qs nibble layout: byte B (chunk c = B//32, row r = B%32):
    # low nibble = value 64c + r, high nibble = value 64c + 32 + r
    L = np.arange(128)
    lo_idx = 64 * (L // 32) + (L % 32)
    out[:, 48:176] = ql[:, lo_idx] | (ql[:, lo_idx + 32] << np.uint8(4))
    return out


def quantize_iq4_xs(w: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """(n, 256) f32 -> (n, 136) uint8.  16-point LUT, signed 6-bit sub-scales."""
    n = w.shape[0]
    x = w.reshape(n, 8, 32)
    out = np.zeros((n, 136), dtype=np.uint8)
    lut = KVAL_IQ4NL.reshape(16)
    amax = np.abs(x).max(axis=-1)                    # (n, 8)
    factors = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4],
                       dtype=np.float32) / 113.0     # relative to amax
    best_err = np.full((n, 8), np.inf, dtype=np.float32)
    best_c = np.zeros((n, 8), dtype=np.float32)
    for f in factors:
        c = np.maximum(amax * f, 1e-30)              # (n, 8)
        t = x / c[..., None]
        idx = np.abs(t[..., None] - lut).argmin(axis=-1)
        v = lut[idx]
        err = ((x - c[..., None] * v) ** 2).sum(axis=-1)
        upd = err < best_err
        best_err = np.where(upd, err, best_err)
        best_c = np.where(upd, c, best_c)
    d = np.maximum(best_c.max(axis=-1, keepdims=True), 1e-30) / 31.0
    s = np.clip(np.rint(best_c / d), -32, 31).astype(np.int32)
    c = d * s.astype(np.float32)
    t = x / np.where(c == 0, 1.0, c)[..., None]
    idx = np.abs(t[..., None] - lut).argmin(axis=-1).astype(np.uint8).reshape(n, 256)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(n, 2)
    s6 = (s + 32).astype(np.uint8).reshape(n, 8)     # 0..63 per sub-block
    sh = (s6 >> 4).astype(np.uint8)                  # 2 bits per sub-block
    sl = (s6 & 0x0F).astype(np.uint8)                # 4 bits per sub-block
    # scales_h: uint16, 2 bits per sub-block (sub 0 in bits 0..1, ...)
    out[:, 2:4] = (sh[:, 0::4] | (sh[:, 1::4] << np.uint8(2))
                   | (sh[:, 2::4] << np.uint8(4)) | (sh[:, 3::4] << np.uint8(6)))
    # scales_l: 4 bytes, 4 bits per sub-block
    out[:, 4:8] = sl[:, 0::2] | (sl[:, 1::2] << np.uint8(4))
    out[:, 8:136] = idx[:, 0::2] | (idx[:, 1::2] << np.uint8(4))
    return out


def _iq3_scale_search(x: np.ndarray, c_g: np.ndarray, mult_lo: float,
                      mult_hi: float, grid_max: float) -> np.ndarray:
    """Pick the block scale ``d`` minimizing requant error for grid-based IQ3.

    ``x`` is (n, 256), ``c_g`` is (n, 8) per-32-group ideal continuous scales
    (amax/grid_max).  Group multipliers live in [mult_lo, mult_hi] with unit
    steps of ``2`` (IQ3_S: 1+2s) or ``1`` starting at 0.5 (IQ3_XXS: 0.5+s).
    Returns (n,) float32 block scales.
    """
    n = x.shape[0]
    cm = np.maximum(c_g.max(axis=-1), 1e-30)         # (n,)
    cands = []
    m = mult_hi
    while m >= mult_lo * 0.999:
        cands.append(cm / m)
        m -= 2.0 if mult_lo >= 1.0 else 1.0
        if m < mult_lo and not cands[-1] is cm / mult_lo:
            pass
    cands = np.stack(cands, axis=-1)                 # (n, K)
    best_err = np.full(n, np.inf, dtype=np.float32)
    best_d = cm / max(mult_hi, 1e-6)
    if mult_lo < 1.0:
        step_lo = 0.5
    else:
        step_lo = 1.0
    gm = x.reshape(n, 8, 32)
    for k in range(cands.shape[-1]):
        d = cands[:, k]
        if mult_lo >= 1.0:
            s = np.clip(np.rint((c_g / d[:, None] - 1.0) / 2.0), 0, 15)
            mult = 1.0 + 2.0 * s.astype(np.float32)
        else:
            s = np.clip(np.rint(c_g / d[:, None] - 0.5), 0, 15)
            mult = 0.5 + s.astype(np.float32)
        db = (d[:, None] * mult)[..., None]          # (n, 8, 1)
        t = np.abs(gm) / np.where(db == 0, 1.0, db)
        m_val = _ODD_VALS if mult_lo >= 1.0 else _EVEN_VALS
        # nearest-grid-magnitude boundaries are the midpoints; searchsorted
        # matches argmin (first index on ties) without an (n, 8, 32, nv) temp
        bounds = (m_val[1:] + m_val[:-1]) * np.float32(0.5)
        idx = np.searchsorted(bounds, t)             # (n, 8, 32)
        v = m_val[idx]                               # (n, 8, 32) nearest grid value
        err = ((t - v) ** 2 * db * db).sum(axis=-1).sum(axis=-1)
        upd = err < best_err
        best_err = np.where(upd, err, best_err)
        best_d = np.where(upd, d, best_d)
    return best_d.astype(np.float32)


def quantize_iq3_s(w: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """(n, 256) f32 -> (n, 110) uint8.

    Layout (mirrors _dequant_iq3_s): d(f16)[2] | qs 8-bit row idx per 4 values
    [64] | qh top bit [8] | sign bit per value [32] | 4-bit group scale [4].
    Group of 32 values g uses scale nibble g -> db = d * (1 + 2s).  Values are
    +/- (odd 1..15) grid magnitudes, one 512-entry grid row per 4 values.
    Encoding: hybrid nearest-row search (top-2 per-position digit candidates,
    exact brute-force fallback for flagged groups).
    """
    n = w.shape[0]
    x = np.abs(w).reshape(n, 8, 32)
    c_g = x.max(axis=-1) / 15.0                      # (n, 8) ideal scales
    d = _iq3_scale_search(np.abs(w), c_g, 1.0, 31.0, 15.0)   # (n,)
    s_g = np.clip(np.rint((c_g / d[:, None] - 1.0) / 2.0), 0, 15)
    db = (d[:, None] * (1.0 + 2.0 * s_g.astype(np.float32))).reshape(n, 8, 1)
    db32 = np.repeat(db, 32, axis=-1).reshape(n, 256)           # (n, 256)
    t = (np.abs(w) / np.where(db32 == 0, 1.0, db32)).reshape(-1, 4)   # (G, 4) groups of 4
    wt = None
    if weights is not None:
        # per-value importance in file order (n,256) or pre-shaped (G,4);
        # scale to value units (db**2) so the grid search weights w**2 error
        wt = (np.asarray(weights, np.float32).reshape(t.shape)
              * (db32 * db32).reshape(t.shape))
    row, err, bound = _candidate_search(t, GRID_IQ3S, _ROW_MAP_IQ3S, _ODD_VALS, wt)
    miss = (row < 0) | (err > bound * 1.02 + 1e-12)
    if miss.any():
        bm, be = _brute_search(t[miss], GRID_IQ3S, None if wt is None else wt[miss])
        row[miss] = bm
    digit = ((t - 1.0) / 2.0 + 0.5).astype(np.int64)   # nearest odd digit
    m_val = _ODD_VALS[np.clip(digit, 0, 7)]
    # recompute magnitudes from the CHOSEN rows so dequant matches exactly
    m_val = GRID_IQ3S[row]                            # (G, 4)
    signs = (np.sign(w.reshape(-1, 4)) < 0).astype(np.uint8)   # bit 1 = negative
    out = np.zeros((n, 110), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(n, 2)
    idx = row.astype(np.uint64)
    out[:, 2:66] = (idx & 0xFF).astype(np.uint8).reshape(n, 64)
    qh = ((idx >> 8) & 0x01).astype(np.uint8).reshape(n, 64)
    out[:, 66:74] = (qh[:, 0::8] | (qh[:, 1::8] << np.uint8(1))
                     | (qh[:, 2::8] << np.uint8(2)) | (qh[:, 3::8] << np.uint8(3))
                     | (qh[:, 4::8] << np.uint8(4)) | (qh[:, 5::8] << np.uint8(5))
                     | (qh[:, 6::8] << np.uint8(6)) | (qh[:, 7::8] << np.uint8(7)))
    # sign bits: value v -> byte v//8, bit v%8 (LSB-first, matches dequant
    # ``signs >> v % 8 & 1``; gguf-py oracle confirmed)
    out[:, 74:106] = np.packbits(
        signs.reshape(n, 32, 8), axis=-1, bitorder="little").reshape(n, 32)
    sg = s_g.astype(np.uint8)                        # (n, 8) 4-bit nibbles
    out[:, 106:110] = sg[:, 0::2] | (sg[:, 1::2] << np.uint8(4))
    return out


def quantize_iq3_xxs(w: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """(n, 256) f32 -> (n, 98) uint8.

    Layout (mirrors _dequant_iq3_xxs): d(f16)[2] | qs 8-bit row idx per 4
    values [64] | scales as 8 u32 words: bits 28..31 = group scale s (db =
    d * (0.5 + s)), bits 21k..21k+6 = 7-bit ksigns pattern index for window k
    (each pattern byte supplies 8 sign bits, bit 0 = +1).
    """
    n = w.shape[0]
    xa = np.abs(w).reshape(n, 8, 32)
    c_g = xa.max(axis=-1) / 62.0
    d = _iq3_scale_search(w, c_g, 0.5, 15.5, 62.0)
    s_g = np.clip(np.rint(c_g / d[:, None] - 0.5), 0, 15)
    mult = 0.5 + s_g.astype(np.float32)
    db = (d[:, None] * mult).reshape(n, 8, 1)
    db32 = np.repeat(db, 32, axis=-1).reshape(n, 256)
    t = (np.abs(w) / np.where(db32 == 0, 1.0, db32)).reshape(-1, 4)
    wt = None
    if weights is not None:
        # (n,256) or pre-shaped (G,4) importance, scaled in value units
        wt = np.asarray(weights, np.float32).reshape(t.shape)
    row, err, bound = _candidate_search(t, GRID_IQ3XXS, _ROW_MAP_IQ3XXS, _EVEN_VALS, wt)
    miss = (row < 0) | (err > bound * 1.02 + 1e-12)
    if miss.any():
        bm, be = _brute_search(t[miss], GRID_IQ3XXS, None if wt is None else wt[miss])
        row[miss] = bm
    m_val = GRID_IQ3XXS[row]                          # (G, 4) magnitudes (even)
    # sign-pattern stage: window = 8 consecutive values, pattern from KSIGNS
    xw = w.reshape(-1, 8)                             # (W, 8) values per window
    mw = GRID_IQ3XXS[row].reshape(-1, 8)              # (W, 8) magnitudes
    dbw = db32.reshape(-1, 8)                         # (W, 8) group scale
    W = xw.shape[0]
    pat = np.empty(W, dtype=np.int64)
    step = max(1, (1 << 22) // (128 * 8))
    ks_bits = ((KSIGNS_IQ2XS.reshape(128, 1) >> _AR8B.reshape(1, 8)) & 1).astype(np.float32)
    s_pat = np.where(ks_bits == 0, 1.0, -1.0)         # (128, 8) sign choices
    for lo in range(0, W, step):
        hi = min(W, lo + step)
        vals = (dbw[lo:hi, None, :] * mw[lo:hi, None, :] * s_pat[None, :, :])  # (w,128,8)
        e = ((xw[lo:hi, None, :] - vals) ** 2).sum(axis=-1)
        p = e.argmin(axis=-1)
        pat[lo:hi] = p
    pat_g = pat.reshape(n, 8, 4)                      # 4 windows per group of 32
    out = np.zeros((n, 98), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(n, 2)
    out[:, 2:66] = row.astype(np.uint8).reshape(n, 64)
    words = ((s_g.astype(np.uint64) << np.uint64(28))
             | (pat_g[:, :, 0].astype(np.uint64) << np.uint64(0))
             | (pat_g[:, :, 1].astype(np.uint64) << np.uint64(7))
             | (pat_g[:, :, 2].astype(np.uint64) << np.uint64(14))
             | (pat_g[:, :, 3].astype(np.uint64) << np.uint64(21)))
    out[:, 66:98] = words.astype("<u4").view(np.uint8).reshape(n, 32)
    return out
