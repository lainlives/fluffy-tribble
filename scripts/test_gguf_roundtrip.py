#!/usr/bin/env python3
"""Round-trip test for the GGUF writer/quantizers.

Validates against (a) our own reader and (b) the upstream `gguf` python
package when installed, and reports quantization error per type.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dfn_gguf import quant
from dfn_gguf.gguf_reader import GGUFReader
from dfn_gguf.gguf_writer import GGUFWriter


def make_tensors():
    rng = np.random.default_rng(1234)
    t = {}
    t["linear.weight"] = rng.normal(0, 0.05, (256, 64)).astype(np.float32)
    t["conv.dw.weight"] = rng.normal(0, 0.1, (3, 3, 64, 64)).astype(np.float32)
    t["norm.c"] = np.abs(rng.normal(0, 1.0, (32,))).astype(np.float32)
    t["big"] = (rng.normal(0, 1, (96, 960)) * 3).astype(np.float32)
    t["row1"] = rng.normal(0, 1, (32,)).astype(np.float32)
    return t


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "dfn_gguf_test.gguf")
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tensors = make_tensors()
    types = {"linear.weight": "q8_0", "big": "q4_1"}
    w = GGUFWriter()
    w.add("general.architecture", "deepfilternet")
    w.add("general.name", "dfn self test")
    w.add("general.alignment", 32, "u32")
    w.add("deepfilternet.version", 3, "u32")
    w.add("deepfilternet.erb_widths", [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6,
                                      6, 7, 7, 8, 8, 9, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
          "arr_i32")
    w.add("deepfilternet.test_floats", [0.5, 1.5], "arr_f32")
    w.add("deepfilternet.flag", True)
    for name, arr in tensors.items():
        w.add_tensor(name, arr, types.get(name, "f32"))
    size = w.write(out)
    print(f"wrote {out} ({size} bytes)")
    print("  " + w.summary())

    r = GGUFReader(out)
    assert r.version == 3
    assert r.meta["general.architecture"] == "deepfilternet"
    assert r.meta["deepfilternet.version"] == 3
    assert r.meta["deepfilternet.flag"] is True
    assert r.meta["general.alignment"] == 32
    assert len(r.meta["deepfilternet.erb_widths"]) == 32
    print("  metadata OK")

    for name, arr in tensors.items():
        qtype = types.get(name, "f32")
        t = r.tensors[name]
        assert tuple(reversed(t["dims"])) == arr.shape, (name, t["dims"], arr.shape)
        back = r.dequantized(name)
        err = np.abs(back - arr)
        rel = err.max() / (np.abs(arr).max() + 1e-12)
        print(f"  {name:16s} {qtype:5s} shape={t['dims']} max_abs_err={err.max():.6g} rel={rel:.3g}")

    # cross validate with upstream gguf-py if available
    try:
        import gguf
    except ImportError:
        print("  gguf-py not installed, skipping upstream validation")
        return 0
    ur = gguf.GGUFReader(out)
    assert int(ur.get_field("deepfilternet.version").contents()) == 3
    fields = set(ur.fields.keys()) if hasattr(ur.fields, "keys") else {f.name for f in ur.fields}
    assert "general.architecture" in fields and "deepfilternet.erb_widths" in fields
    for name, arr in tensors.items():
        t = [x for x in ur.tensors if x.name == name][0]
        assert tuple(t.shape) == tuple(reversed(arr.shape)), (name, t.shape)
        if t.tensor_type.name in ("F32", "BF16", "F16", "Q8_0", "Q4_1"):
            deq = gguf.dequantize(t.data, t.tensor_type)
            ours = r.dequantized(name)
            assert deq.shape == ours.shape, (name, deq.shape, ours.shape)
            d = np.abs(deq.astype(np.float32) - ours).max()
            print(f"  upstream {name:16s} {t.tensor_type.name:6s} max_diff_vs_ours={d:.3g}")
            assert d <= 1e-5, (name, d)
    print("  upstream gguf-py OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
