"""Minimal GGUF v3 reader used for validating files produced by gguf_writer."""

from __future__ import annotations

import struct

import numpy as np

from . import quant

GGUF_MAGIC = b"GGUF"


class GGUFReader:
    def __init__(self, path: str):
        with open(path, "rb") as f:
            self.blob = f.read()
        self.path = path
        off = 0
        assert self.blob[:4] == GGUF_MAGIC, "bad magic"
        off = 4
        self.version = struct.unpack_from("<I", self.blob, off)[0]
        off += 4
        self.n_tensors = struct.unpack_from("<q", self.blob, off)[0]
        off += 8
        self.n_kv = struct.unpack_from("<q", self.blob, off)[0]
        off += 8
        assert self.version == 3, f"unexpected gguf version {self.version}"
        self.meta: dict[str, object] = {}
        for _ in range(self.n_kv):
            key, off = self._read_str(off)
            val, off = self._read_value(off)
            self.meta[key] = val
        self.tensors: dict[str, dict] = {}
        self._infos = []
        for _ in range(self.n_tensors):
            name, off = self._read_str(off)
            n_dims = struct.unpack_from("<I", self.blob, off)[0]
            off += 4
            dims = list(struct.unpack_from(f"<{n_dims}q", self.blob, off))
            off += 8 * n_dims
            gtype = struct.unpack_from("<I", self.blob, off)[0]
            off += 4
            toff = struct.unpack_from("<Q", self.blob, off)[0]
            off += 8
            self._infos.append((name, dims, gtype, toff))
        self.alignment = int(self.meta.get("general.alignment", 32))
        while off % self.alignment:
            off += 1
        self.data_start = off
        qmap = {v[0]: k for k, v in quant.TYPE_INFO.items()}
        for name, dims, gtype, toff in self._infos:
            qtype = qmap[gtype]
            n_elem = 1
            for d in dims:
                n_elem *= d
            nbytes = quant.nbytes(qtype, n_elem)
            data = self.blob[self.data_start + toff: self.data_start + toff + nbytes]
            assert len(data) == nbytes, (name, len(data), nbytes)
            self.tensors[name] = {
                "dims": dims,
                "gtype": gtype,
                "qtype": qtype,
                "data": data,
                "n_elem": n_elem,
            }

    def _read_str(self, off: int) -> tuple[str, int]:
        n = struct.unpack_from("<Q", self.blob, off)[0]
        off += 8
        s = self.blob[off: off + n].decode("utf-8")
        return s, off + n

    def _read_value(self, off: int):
        (t,) = struct.unpack_from("<I", self.blob, off)
        off += 4
        if t == 8:
            return self._read_str(off)
        if t == 9:
            (et,) = struct.unpack_from("<I", self.blob, off)
            off += 4
            (n,) = struct.unpack_from("<Q", self.blob, off)
            off += 8
            vals = []
            for _ in range(n):
                v, off = self._read_scalar(et, off)
                vals.append(v)
            return vals, off
        return self._read_scalar(t, off)

    def _read_scalar(self, t: int, off: int):
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
               7: "<B", 10: "<Q", 11: "<q", 12: "<d"}[t]
        v = struct.unpack_from(fmt, self.blob, off)[0]
        return (bool(v) if t == 7 else v), off + struct.calcsize(fmt)

    def dequantized(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        flat = quant.decode(t["data"], t["qtype"])
        return flat.reshape(tuple(reversed(t["dims"])))

    def describe(self) -> str:
        lines = [f"{self.path}: gguf v{self.version}, {self.n_tensors} tensors, {self.n_kv} kv"]
        for k, v in self.meta.items():
            if isinstance(v, list) and len(v) > 8:
                lines.append(f"  {k} = [{len(v)} values]")
            else:
                lines.append(f"  {k} = {v}")
        return "\n".join(lines)