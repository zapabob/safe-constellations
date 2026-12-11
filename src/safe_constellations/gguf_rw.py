"""Self-contained GGUF v2/v3 reader & writer — no gguf-py, no llama.cpp.

Parses the GGUF container directly (header, metadata KV, tensor infos,
aligned tensor data) so the ablation / quantization pipeline can read a
GGUF, transform tensors (ablate, de/re-quantize, SO8T octonion-project)
and write a new GGUF in a single streaming pass.

GGML type ids follow gguf-py / llama.cpp ggml.h numbering; the SO(8)T
octonion extension types 108/109 come from the llama.cpp-spin8 fork.
"""
from __future__ import annotations

import contextlib
import mmap
import struct
from pathlib import Path

import numpy as np

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32


# ---------------------------------------------------------------------------
# GGUF metadata value types (gguf-py / llama.cpp GGUFMeta enum)
# ---------------------------------------------------------------------------
KV_UINT8, KV_INT8, KV_UINT16, KV_INT16, KV_UINT32, KV_INT32, KV_FLOAT32, \
    KV_BOOL, KV_STRING, KV_ARRAY, KV_UINT64, KV_INT64, KV_FLOAT64 = range(13)

_KV_SCALAR_FMT = {
    KV_UINT8: "<B", KV_INT8: "<b", KV_UINT16: "<H", KV_INT16: "<h",
    KV_UINT32: "<I", KV_INT32: "<i", KV_FLOAT32: "<f", KV_BOOL: "<B",
    KV_UINT64: "<Q", KV_INT64: "<q", KV_FLOAT64: "<d",
}
_KV_NP_DTYPE = {
    KV_UINT8: np.uint8, KV_INT8: np.int8, KV_UINT16: np.uint16, KV_INT16: np.int16,
    KV_UINT32: np.uint32, KV_INT32: np.int32, KV_FLOAT32: np.float32,
    KV_UINT64: np.uint64, KV_INT64: np.int64, KV_FLOAT64: np.float64,
    KV_BOOL: np.uint8,  # bool arrays: 1 byte per element (0/1)
}
_NP_TO_KV = {
    np.dtype(np.uint8): KV_UINT8, np.dtype(np.int8): KV_INT8,
    np.dtype(np.uint16): KV_UINT16, np.dtype(np.int16): KV_INT16,
    np.dtype(np.uint32): KV_UINT32, np.dtype(np.int32): KV_INT32,
    np.dtype(np.uint64): KV_UINT64, np.dtype(np.int64): KV_INT64,
    np.dtype(np.float32): KV_FLOAT32, np.dtype(np.float64): KV_FLOAT64,
    np.dtype(bool): KV_BOOL,
}


# ---------------------------------------------------------------------------
# GGML tensor type ids + storage sizes
# ---------------------------------------------------------------------------
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q8_1 = 9
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_K = 15
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ1_S = 19
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_I8 = 24
GGML_TYPE_I16 = 25
GGML_TYPE_I32 = 26
GGML_TYPE_I64 = 27
GGML_TYPE_F64 = 28
GGML_TYPE_IQ1_M = 29
GGML_TYPE_BF16 = 30
GGML_TYPE_TQ1_0 = 38
GGML_TYPE_TQ2_0 = 39
# llama.cpp-spin8 / SO(8)T octonion extension types
GGML_TYPE_SO8T_OCT_F16 = 108
GGML_TYPE_SO8T_OCT_NVFP4 = 109

# (bytes per block, elements per block) for block-quantized types
BLOCK_SIZES = {
    GGML_TYPE_Q4_0: (18, 32),
    GGML_TYPE_Q4_1: (20, 32),
    GGML_TYPE_Q5_0: (22, 32),
    GGML_TYPE_Q5_1: (24, 32),
    GGML_TYPE_Q8_0: (34, 32),
    GGML_TYPE_Q2_K: (84, 256),
    GGML_TYPE_Q3_K: (110, 256),
    GGML_TYPE_Q4_K: (144, 256),
    GGML_TYPE_Q5_K: (176, 256),
    GGML_TYPE_Q6_K: (210, 256),
    GGML_TYPE_Q8_K: (292, 256),
    GGML_TYPE_IQ2_XXS: (66, 256),
    GGML_TYPE_IQ2_XS: (74, 256),
    GGML_TYPE_IQ3_XXS: (98, 256),
    GGML_TYPE_IQ1_S: (50, 256),
    GGML_TYPE_IQ4_NL: (18, 32),
    GGML_TYPE_IQ3_S: (110, 256),
    GGML_TYPE_IQ4_XS: (136, 256),
    GGML_TYPE_IQ2_S: (82, 256),
    GGML_TYPE_IQ1_M: (56, 256),
    GGML_TYPE_TQ1_0: (54, 256),
    GGML_TYPE_TQ2_0: (66, 256),
}

# element types: bytes per element (covers declared logical shape)
ELEM_SIZES = {
    GGML_TYPE_F32: 4, GGML_TYPE_F16: 2, GGML_TYPE_BF16: 2,
    GGML_TYPE_I8: 1, GGML_TYPE_I16: 2, GGML_TYPE_I32: 4,
    GGML_TYPE_I64: 8, GGML_TYPE_F64: 8,
    GGML_TYPE_SO8T_OCT_F16: 2, GGML_TYPE_SO8T_OCT_NVFP4: 10,
}


def ggml_type_name(t: int) -> str:
    names = {
        GGML_TYPE_F32: "F32", GGML_TYPE_F16: "F16", GGML_TYPE_Q4_0: "Q4_0",
        GGML_TYPE_Q4_1: "Q4_1", GGML_TYPE_Q5_0: "Q5_0", GGML_TYPE_Q5_1: "Q5_1",
        GGML_TYPE_Q8_0: "Q8_0", GGML_TYPE_Q8_1: "Q8_1", GGML_TYPE_Q2_K: "Q2_K",
        GGML_TYPE_Q3_K: "Q3_K", GGML_TYPE_Q4_K: "Q4_K", GGML_TYPE_Q5_K: "Q5_K",
        GGML_TYPE_Q6_K: "Q6_K", GGML_TYPE_Q8_K: "Q8_K",
        GGML_TYPE_IQ2_XXS: "IQ2_XXS", GGML_TYPE_IQ2_XS: "IQ2_XS",
        GGML_TYPE_IQ3_XXS: "IQ3_XXS", GGML_TYPE_IQ1_S: "IQ1_S",
        GGML_TYPE_IQ4_NL: "IQ4_NL", GGML_TYPE_IQ3_S: "IQ3_S",
        GGML_TYPE_IQ2_S: "IQ2_S", GGML_TYPE_IQ4_XS: "IQ4_XS",
        GGML_TYPE_I8: "I8", GGML_TYPE_I16: "I16", GGML_TYPE_I32: "I32",
        GGML_TYPE_I64: "I64", GGML_TYPE_F64: "F64", GGML_TYPE_IQ1_M: "IQ1_M",
        GGML_TYPE_BF16: "BF16",
        GGML_TYPE_SO8T_OCT_F16: "SO8T_OCT_F16",
        GGML_TYPE_SO8T_OCT_NVFP4: "SO8T_OCT_NVFP4",
    }
    return names.get(t, f"type{t}")


def is_bf16(t: int) -> bool:
    return t == GGML_TYPE_BF16


def gguf_nbytes(ggml_type: int, ne) -> int:
    """Byte size of a tensor with ggml ne-order dims ``ne`` (ne[0] fastest)."""
    n = 1
    for d in ne:
        n *= int(d)
    # llama.cpp-spin8 raw block storage convention: type 109 tensors are
    # declared as (n_blocks, 10) and occupy exactly n_blocks * 10 bytes.
    if ggml_type == GGML_TYPE_SO8T_OCT_NVFP4 and len(ne) == 2 and int(ne[1]) == 10:
        return int(ne[0]) * 10
    if ggml_type in BLOCK_SIZES:
        bb, eb = BLOCK_SIZES[ggml_type]
        if n % eb:
            raise ValueError(f"element count {n} not divisible by block size {eb} for {ggml_type_name(ggml_type)}")
        return (n // eb) * bb
    if ggml_type in ELEM_SIZES:
        return n * ELEM_SIZES[ggml_type]
    raise ValueError(f"unknown ggml type {ggml_type}")


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _encode_kv_value(vtype: int, value) -> bytes:
    if vtype == KV_STRING:
        return pack_string(str(value))
    if vtype == KV_ARRAY:
        etype, arr = value
        out = bytearray(struct.pack("<I", etype))
        if etype == KV_STRING:
            out += struct.pack("<Q", len(arr))
            for s in arr:
                out += pack_string(str(s))
            return bytes(out)
        a = np.asarray(arr)
        et = _KV_NP_DTYPE.get(etype)
        if et is None:
            raise ValueError(f"unsupported array element type {etype}")
        if etype == KV_BOOL:
            a = a.astype(bool)
        else:
            a = a.astype(et)
        out += struct.pack("<Q", a.size)
        if etype == KV_BOOL:
            out += a.astype(np.uint8).tobytes()
        else:
            out += np.ascontiguousarray(a).tobytes()
        return bytes(out)
    fmt = _KV_SCALAR_FMT.get(vtype)
    if fmt is None:
        raise ValueError(f"unsupported kv type {vtype}")
    if vtype == KV_BOOL:
        return struct.pack(fmt, 1 if value else 0)
    return struct.pack(fmt, value)


def detect_kv_type(value) -> int:
    if isinstance(value, str):
        return KV_STRING
    if isinstance(value, (bool, np.bool_)):
        return KV_BOOL
    if isinstance(value, (int, np.integer)):
        return KV_INT32 if -(2 ** 31) <= int(value) < 2 ** 31 else KV_INT64
    if isinstance(value, float):
        return KV_FLOAT32
    if isinstance(value, (np.ndarray, list, tuple)):
        a = np.asarray(value)
        if a.dtype == object:
            return KV_ARRAY, KV_STRING  # type: ignore[return-value]
        t = _NP_TO_KV.get(a.dtype)
        if t is None:
            raise ValueError(f"cannot map dtype {a.dtype} to a GGUF kv type")
        return (KV_ARRAY, t)
    raise ValueError(f"cannot map {type(value)} to a GGUF kv type")


class TensorInfo:
    __slots__ = ("name", "n_dims", "ne", "dtype", "offset", "nbytes", "index")

    def __init__(self, name, n_dims, ne, dtype, offset, nbytes, index):
        self.name = name
        self.n_dims = n_dims
        self.ne = tuple(int(x) for x in ne)   # ggml ne order: ne[0] fastest
        self.dtype = int(dtype)               # ggml type id
        self.offset = int(offset)             # relative to data_start
        self.nbytes = int(nbytes)
        self.index = index

    @property
    def tensor_type(self) -> int:             # gguf-py style alias
        return self.dtype

    def __repr__(self):  # pragma: no cover
        return (f"TensorInfo({self.name!r}, ne={self.ne}, dtype={ggml_type_name(self.dtype)}, "
                f"offset={self.offset}, nbytes={self.nbytes})")


class GGUFReader:
    """Lazy GGUF reader: mmap-backed, copies nothing until asked."""

    def __init__(self, path):
        self.path = Path(path)
        self.fh = open(self.path, "rb")
        magic = self.fh.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{self.path}: not a GGUF file")
        (version,) = struct.unpack("<I", self.fh.read(4))
        if version not in (2, 3):
            raise ValueError(f"{self.path}: unsupported GGUF version {version} (need v2/v3)")
        self.version = version
        tensor_count, kv_count = struct.unpack("<QQ", self.fh.read(16))
        self.tensor_count = tensor_count
        self.kv_count = kv_count

        self.kv: dict = {}
        self.kv_types: dict = {}
        for _ in range(kv_count):
            name = self._read_string()
            vtype = struct.unpack("<I", self.fh.read(4))[0]
            self.kv[name], self.kv_types[name] = self._read_value(vtype)

        self.alignment = int(self.kv.get("general.alignment", DEFAULT_ALIGNMENT))

        self.tensors: list = []
        for i in range(tensor_count):
            name = self._read_string()
            (n_dims,) = struct.unpack("<I", self.fh.read(4))
            ne = struct.unpack("<" + "Q" * n_dims, self.fh.read(8 * n_dims))
            dtype, offset = struct.unpack("<IQ", self.fh.read(12))
            nbytes = gguf_nbytes(dtype, ne)
            self.tensors.append(TensorInfo(name, n_dims, ne, dtype, offset, nbytes, i))

        # GGUF v2/v3 layout: tensor infos come right after the KVs, THEN the
        # alignment padding, THEN the tensor data (see docs/gguf.md).
        header_end = self.fh.tell()
        self.data_start = align_up(header_end, self.alignment)

        self._mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)

    # -- internals ----------------------------------------------------------
    def _read_string(self) -> str:
        (n,) = struct.unpack("<Q", self.fh.read(8))
        return self.fh.read(n).decode("utf-8", errors="replace")

    def _read_value(self, vtype: int):
        if vtype == KV_STRING:
            return self._read_string(), vtype
        if vtype == KV_ARRAY:
            (etype,) = struct.unpack("<I", self.fh.read(4))
            (count,) = struct.unpack("<Q", self.fh.read(8))
            if etype == KV_STRING:
                vals = [self._read_string() for _ in range(count)]
                return vals, (KV_ARRAY, KV_STRING)
            if etype == KV_BOOL:
                raw = self.fh.read(count)
                return np.frombuffer(raw, dtype=np.uint8).astype(bool), (KV_ARRAY, KV_BOOL)
            et = _KV_NP_DTYPE.get(etype)
            if et is None:
                raise ValueError(f"unsupported array element type {etype}")
            nbytes = count * np.dtype(et).itemsize
            vals = np.frombuffer(self.fh.read(nbytes), dtype=et).copy()
            return vals, (KV_ARRAY, etype)
        fmt = _KV_SCALAR_FMT.get(vtype)
        if fmt is None:
            raise ValueError(f"unsupported kv type {vtype}")
        (v,) = struct.unpack(fmt, self.fh.read(struct.calcsize(fmt)))
        return (bool(v) if vtype == KV_BOOL else v), vtype

    # -- accessors ----------------------------------------------------------
    def get_tensor(self, name: str) -> TensorInfo:
        for t in self.tensors:
            if t.name == name:
                return t
        raise KeyError(f"tensor {name!r} not found in {self.path.name}")

    def has_tensor(self, name: str) -> bool:
        return any(t.name == name for t in self.tensors)

    def tensor_raw(self, info: TensorInfo) -> np.ndarray:
        """Zero-copy uint8 view of the raw (possibly quantized) tensor data."""
        start = self.data_start + info.offset
        return np.frombuffer(self._mm, dtype=np.uint8, count=info.nbytes, offset=start)

    def read_raw(self, info: TensorInfo) -> bytes:
        start = self.data_start + info.offset
        return self._mm[start:start + info.nbytes]

    def copy_tensor_to(self, info: TensorInfo, out_fh, chunk: int = 1 << 26) -> None:
        """Stream raw tensor bytes to a file handle (64 MiB chunks)."""
        start = self.data_start + info.offset
        remaining = info.nbytes
        pos = start
        while remaining > 0:
            n = min(chunk, remaining)
            out_fh.write(self._mm[pos:pos + n])
            pos += n
            remaining -= n

    def close(self) -> None:
        try:
            self._mm.close()
        finally:
            self.fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class GGUFWriter:
    """Sequential GGUF writer: header from KV list + tensor metas, then data."""

    def __init__(self, path, version: int = 3, alignment: int = DEFAULT_ALIGNMENT):
        self.path = Path(path)
        self.version = version
        self.alignment = alignment
        self.fh = open(self.path, "wb")
        self._metas = None
        self._nbytes = None
        self._written = 0
        self._tensor_index = 0

    def write_header(self, kv_items, metas) -> None:
        """kv_items: list of (name, vtype, value[, etype]); metas: list of
        (name, ne, ggml_type). Data must be written in the same order."""
        kv_items = list(kv_items)
        seen = set()
        for it in kv_items:
            name = it[0]
            if name in seen:
                raise ValueError(f"duplicate kv {name}")
            seen.add(name)

        head = bytearray(GGUF_MAGIC)
        head += struct.pack("<IQQ", self.version, len(metas), len(kv_items))
        for it in kv_items:
            name, vtype, value = it[0], it[1], it[2]
            if vtype == KV_ARRAY and len(it) > 3:
                value = (it[3], value)
            head += pack_string(name)
            head += struct.pack("<I", vtype)
            head += _encode_kv_value(vtype, value)

        # GGUF v2/v3 layout: tensor infos right after the KVs, THEN the
        # alignment padding, THEN tensor data (see docs/gguf.md). Padding goes
        # AFTER the infos, not between KVs and infos.
        offset = 0
        infos = bytearray()
        self._nbytes = []
        for name, ne, dtype in metas:
            nbytes = gguf_nbytes(dtype, ne)
            offset = align_up(offset, self.alignment)
            infos += pack_string(name)
            infos += struct.pack("<I", len(ne))
            infos += struct.pack("<" + "Q" * len(ne), *(int(d) for d in ne))
            infos += struct.pack("<IQ", dtype, offset)
            self._nbytes.append(nbytes)
            offset += nbytes

        data_start = align_up(len(head) + len(infos), self.alignment)
        head += bytes(infos)
        head += b"\x00" * (data_start - len(head))
        self.fh.write(bytes(head))
        self._metas = metas
        self._tensor_index = 0

    def write_tensor_data(self, raw) -> None:
        """Write the next tensor's data (bytes / ndarray uint8), pre-padded."""
        assert self._metas is not None, "call write_header() first"
        assert self._tensor_index < len(self._metas), "too many tensors written"
        want = self._nbytes[self._tensor_index]
        self._tensor_index += 1
        cur = self.fh.tell()
        pad = (-cur) % self.alignment
        if pad:
            self.fh.write(b"\x00" * pad)
        if isinstance(raw, np.ndarray):
            raw = raw.tobytes()
        raw = bytes(raw)
        if len(raw) != want:
            raise ValueError(f"tensor {self._tensor_index - 1}: expected {want} bytes, got {len(raw)}")
        self.fh.write(raw)

    @contextlib.contextmanager
    def stream_tensor_data(self):
        """Write the next tensor's data in multiple chunks (padded once).

        Yields an ``emit(raw)`` callable; the total emitted bytes must equal
        the declared tensor size. Lets the one-shot pipeline stream encoded
        output chunk by chunk without materializing a whole multi-GiB tensor
        in memory.
        """
        assert self._metas is not None, "call write_header() first"
        assert self._tensor_index < len(self._metas), "too many tensors written"
        want = self._nbytes[self._tensor_index]
        cur = self.fh.tell()
        pad = (-cur) % self.alignment
        if pad:
            self.fh.write(b"\x00" * pad)
        written = 0

        def emit(raw):
            nonlocal written
            if isinstance(raw, np.ndarray):
                raw = raw.tobytes()
            raw = bytes(raw)
            written += len(raw)
            self.fh.write(raw)

        yield emit
        if written != want:
            raise ValueError(
                f"tensor {self._tensor_index}: expected {want} bytes, got {written}")
        self._tensor_index += 1

    def write_tensor_stream(self, reader, info, chunk: int = 1 << 26) -> None:
        """Stream the next tensor's raw bytes straight from a GGUFReader mmap.

        Equivalent to ``write_tensor_data(reader.read_raw(info))`` but without
        materializing the payload — used for passthrough of untouched tensors
        (multi-GiB expert tensors stay at zero extra memory).
        """
        assert self._metas is not None, "call write_header() first"
        assert self._tensor_index < len(self._metas), "too many tensors written"
        self._tensor_index += 1
        cur = self.fh.tell()
        pad = (-cur) % self.alignment
        if pad:
            self.fh.write(b"\x00" * pad)
        reader.copy_tensor_to(info, self.fh, chunk=chunk)

    def close(self) -> None:
        assert self._metas is None or self._tensor_index == len(self._metas), \
            f"wrote {self._tensor_index}/{len(self._metas)} tensors"
        self.fh.flush()
        self.fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
