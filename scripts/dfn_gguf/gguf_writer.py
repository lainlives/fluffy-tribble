"""Minimal, dependency-free GGUF v3 writer (ggml/include/gguf.h layout).

Layout written (all little endian):

    magic "GGUF" | version u32 | n_tensors i64 | n_kv i64
    kv pairs (string key, u32 type, value)
    tensor infos (name, n_dims u32, dims u64[n], type u32, offset u64)
    padding to alignment
    tensor data, each tensor padded to alignment

Tensors are supplied as C-contiguous numpy arrays in torch dimension order
(last axis fastest). The stored GGUF dimensions are the reversed shape, as in
upstream gguf-py, so the payload bytes can be written unchanged.
"""

from __future__ import annotations

import struct
from typing import Iterable

import numpy as np

from . import quant

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32

# gguf_type enum
T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32 = 0, 1, 2, 3, 4, 5
T_FLOAT32, T_BOOL, T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 6, 7, 8, 9, 10, 11, 12


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


class GGUFWriter:
    """Builds a GGUF v3 file in memory and writes it to disk."""

    def __init__(self, alignment: int = DEFAULT_ALIGNMENT):
        self.alignment = alignment
        self._kv: list[tuple[str, bytes]] = []
        self._keys: set[str] = set()
        self._tensors: list[dict] = []
        self._names: set[str] = set()

    # -- metadata --------------------------------------------------------
    def add(self, key: str, value, qtype=None) -> None:
        """Add a metadata key. Types are inferred unless `qtype` is given."""
        if key in self._keys:
            raise KeyError(f"duplicate metadata key: {key}")
        body = self._encode_value(key, value, qtype)
        self._kv.append((key, body))
        self._keys.add(key)

    def _encode_value(self, key: str, value, qtype=None) -> bytes:
        if qtype is None:
            qtype = self._infer_type(value)
        t, payload = self._encode_typed(value, qtype)
        return struct.pack("<I", t) + payload

    @staticmethod
    def _infer_type(value) -> str:
        if isinstance(value, bool):
            return "bool"
        if isinstance(value, str):
            return "str"
        if isinstance(value, int):
            return "i32" if -2**31 <= value < 2**31 else "i64"
        if isinstance(value, float):
            return "f32"
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                raise ValueError("empty arrays are ambiguous; pass qtype explicitly")
            if all(isinstance(v, bool) for v in value):
                return "arr_bool"
            if all(isinstance(v, str) for v in value):
                return "arr_str"
            if all(isinstance(v, int) for v in value):
                return "arr_i32" if all(-2**31 <= v < 2**31 for v in value) else "arr_i64"
            if all(isinstance(v, (int, float)) for v in value):
                return "arr_f32"
        raise TypeError(f"{key}: unsupported metadata value {value!r}")

    def _encode_typed(self, value, qtype: str) -> tuple[int, bytes]:
        if qtype == "bool":
            return T_BOOL, struct.pack("<B", 1 if value else 0)
        if qtype == "str":
            return T_STRING, _pack_str(value)
        if qtype == "f32":
            return T_FLOAT32, struct.pack("<f", float(value))
        if qtype == "f64":
            return T_FLOAT64, struct.pack("<d", float(value))
        if qtype == "u32":
            return T_UINT32, struct.pack("<I", int(value))
        if qtype == "i32":
            return T_INT32, struct.pack("<i", int(value))
        if qtype == "u64":
            return T_UINT64, struct.pack("<Q", int(value))
        if qtype == "i64":
            return T_INT64, struct.pack("<q", int(value))
        if qtype.startswith("arr_"):
            elem = qtype[4:]
            values = list(value)
            elem_type, packer = {
                "bool": (T_BOOL, lambda v: struct.pack("<B", 1 if v else 0)),
                "str": (T_STRING, _pack_str),
                "f32": (T_FLOAT32, lambda v: struct.pack("<f", float(v))),
                "i32": (T_INT32, lambda v: struct.pack("<i", int(v))),
                "i64": (T_INT64, lambda v: struct.pack("<q", int(v))),
            }[elem]
            body = struct.pack("<I", elem_type) + struct.pack("<Q", len(values))
            body += b"".join(packer(v) for v in values)
            return T_ARRAY, body
        raise ValueError(f"unknown qtype {qtype}")

    # -- tensors ---------------------------------------------------------
    def add_tensor(self, name: str, array: np.ndarray, qtype: str = "f32") -> None:
        """Add a tensor given a C-contiguous torch-order array (last axis = ne0)."""
        if name in self._names:
            raise KeyError(f"duplicate tensor name: {name}")
        array = np.ascontiguousarray(array)
        if qtype in ("q8_0", "q4_1") and array.shape[-1] % quant.QK != 0:
            raise ValueError(f"{name}: ne0={array.shape[-1]} not divisible by 32 for {qtype}")
        data = quant.encode(array, qtype)
        assert len(data) == quant.nbytes(qtype, array.size), (name, len(data))
        self._tensors.append({
            "name": name,
            "dims": tuple(int(d) for d in reversed(array.shape)),
            "gtype": quant.type_id(qtype),
            "qtype": qtype,
            "data": data,
        })
        self._names.add(name)

    # -- serialization ---------------------------------------------------
    def to_bytes(self) -> bytes:
        out = bytearray()
        out += GGUF_MAGIC
        out += struct.pack("<I", GGUF_VERSION)
        out += struct.pack("<q", len(self._tensors))
        out += struct.pack("<q", len(self._kv))
        for key, body in self._kv:
            out += _pack_str(key) + body
        # tensor infos, offsets relative to the start of the data section
        offsets = []
        rel = 0
        for t in self._tensors:
            rel = (rel + self.alignment - 1) // self.alignment * self.alignment
            offsets.append(rel)
            rel += len(t["data"])
        for t, off in zip(self._tensors, offsets):
            out += _pack_str(t["name"])
            out += struct.pack("<I", len(t["dims"]))
            for d in t["dims"]:
                out += struct.pack("<q", d)
            out += struct.pack("<I", t["gtype"])
            out += struct.pack("<Q", off)
        while len(out) % self.alignment:
            out += b"\x00"
        data_start = len(out)
        for t, off in zip(self._tensors, offsets):
            assert len(out) - data_start == off, (t["name"], len(out) - data_start, off)
            out += t["data"]
            while len(out) % self.alignment:
                out += b"\x00"
        return bytes(out)

    def write(self, path: str) -> int:
        blob = self.to_bytes()
        with open(path, "wb") as f:
            f.write(blob)
        return len(blob)

    def summary(self) -> str:
        by_type: dict[str, list[int]] = {}
        for t in self._tensors:
            n = int(np.prod(t["dims"])) if t["dims"] else 1
            by_type.setdefault(t["qtype"], []).append(n)
        parts = [f"{k}: {len(v)} tensors / {sum(v):,} elems" for k, v in sorted(by_type.items())]
        return f"{len(self._tensors)} tensors, {len(self._kv)} kv, " + "; ".join(parts)
