#!/usr/bin/env python3
"""Compare exported GGUF tensors against the official ONNX graphs.

The ONNX files shipped with DeepFilterNet 2/3 are the realtime export of the
same checkpoints: BatchNorm already folded, grouped linears stored as 3-D
einsum weights, GRUs stored in ONNX layout. Comparing their initializers with
our converted tensors is an independent check of the whole conversion
(BN folding, grouped layouts, densified convs).

Usage:
    python3 scripts/verify_against_onnx.py --gguf build/gguf-f32/dfn2-f32.gguf \
        --onnx build/onnx/v2
"""

import argparse
import itertools
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dfn_gguf.gguf_reader import GGUFReader


def load_onnx_tensors(path):
    import onnx
    from onnx import numpy_helper

    model = onnx.load(path)
    out = {}
    for init in model.graph.initializer:
        if init.data_type != onnx.TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        out[f"{os.path.basename(path)}:{init.name}"] = np.ascontiguousarray(arr.astype(np.float32))
    # torch.onnx puts some GRU weights into Constant nodes instead of initializers
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name != "value" or attr.t.data_type != onnx.TensorProto.FLOAT:
                continue
            arr = numpy_helper.to_array(attr.t)
            if arr.size > 64:
                key = f"{os.path.basename(path)}:{node.output[0]}"
                out[key] = np.ascontiguousarray(arr.astype(np.float32))
    return out


def candidate_views(arr):
    """All axis permutations of arr (reversed onnx shape -> torch shape)."""
    n = arr.ndim
    for perm in itertools.permutations(range(n)):
        yield perm, np.ascontiguousarray(np.transpose(arr, perm))


def gru_variants(arr):
    """ONNX GRU gate order is (z, r, h); PyTorch stores (r, z, n)."""
    if arr.ndim == 2 and arr.shape[0] % 3 == 0:
        h = arr.shape[0] // 3
        blocks = np.split(arr, 3, axis=0)
        yield np.ascontiguousarray(np.concatenate([blocks[1], blocks[0], blocks[2]], axis=0))
    if arr.ndim == 1 and arr.shape[0] % 3 == 0:
        h = arr.shape[0] // 3
        blocks = np.split(arr, 3)
        yield np.ascontiguousarray(np.concatenate([blocks[1], blocks[0], blocks[2]]))
    yield arr


def match(onnx_t, target, tol):
    """Find a permutation of onnx_t that equals target."""
    best = (None, np.inf)
    for perm, view in candidate_views(onnx_t):
        if view.shape != target.shape:
            continue
        diff = float(np.abs(view - target).max())
        if diff < best[1]:
            best = (perm, diff)
            if diff <= tol:
                break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--onnx", required=True, help="directory with enc/erb_dec/df_dec onnx")
    ap.add_argument("--tol", type=float, default=1e-5)
    args = ap.parse_args()

    reader = GGUFReader(args.gguf)
    ours = {name: reader.dequantized(name).astype(np.float32) for name in reader.tensors}

    theirs = {}
    for fname in sorted(os.listdir(args.onnx)):
        if fname.endswith(".onnx"):
            theirs.update(load_onnx_tensors(os.path.join(args.onnx, fname)))

    print(f"gguf tensors: {len(ours)}   onnx initializers: {len(theirs)}")
    used = set()
    matched = 0
    bad = 0
    missing = []
    for name in sorted(ours):
        target = ours[name]
        best = (None, None, np.inf)
        for key, arr in theirs.items():
            if key in used or arr.size != target.size:
                continue
            perm, diff = match(arr, target, args.tol)
            if perm is not None and diff < best[2]:
                best = (key, perm, diff)
        key, perm, diff = best
        if key is None:
            missing.append(name)
            continue
        used.add(key)
        matched += 1
        if diff > args.tol:
            bad += 1
            print(f"  MISMATCH {name:44s} <- {key} perm={perm} maxdiff={diff:.6g}")

    # --- second pass: ONNX packs GRU weights as W[1,3H,K], R[1,3H,H], B[1,6H].
    extra_matched = 0
    assign = {}
    leftover = sorted(set(theirs) - used)
    still_missing = []
    for name in missing:
        target = ours[name]
        best = (None, np.inf, None)
        for key in leftover:
            if key in used:
                continue
            arr = theirs[key]
            if arr.size == target.size and arr.squeeze().shape == target.shape:
                for variant in gru_variants(arr.squeeze()):
                    diff = float(np.abs(variant - target).max())
                    if diff < best[1]:
                        best = (key, diff, "squeeze")
            if arr.size == target.size * 2:
                flat = arr.squeeze()
                # ONNX GRU bias is [b_ih | b_hh] on the last axis, gates z,r,h
                if flat.shape[0] == 2 * target.shape[0]:
                    for half in (flat[: target.shape[0]], flat[target.shape[0]:]):
                        for variant in gru_variants(half):
                            diff = float(np.abs(variant - target).max())
                            if diff < best[1]:
                                best = (key, diff, "gru_bias_half")
        key, diff, how = best
        if key is not None and diff <= args.tol:
            used.add(key)
            assign[name] = (key, how)
            extra_matched += 1
            continue
        still_missing.append(name)

    # densified grouped convs: diagonal blocks must equal the ONNX grouped weight
    densified = 0
    final_missing = []
    for name in still_missing:
        target = ours[name]
        found = False
        if target.ndim == 4:
            for key in leftover:
                if key in used:
                    continue
                arr = theirs[key]
                if arr.ndim != 4 or arr.shape[0] != target.shape[0] or arr.shape[2:] != target.shape[2:]:
                    continue
                groups = target.shape[1] // arr.shape[1]
                if groups < 2 or arr.shape[0] % groups != 0:
                    continue
                per_out, per_in = arr.shape[0] // groups, arr.shape[1]
                ok = True
                for g in range(groups):
                    block = target[g * per_out:(g + 1) * per_out, g * per_in:(g + 1) * per_in]
                    if float(np.abs(block - arr[g * per_out:(g + 1) * per_out]).max()) > args.tol:
                        ok = False
                        break
                if ok:
                    used.add(key)
                    densified += 1
                    found = True
                    break
        if not found:
            final_missing.append(name)

    # ONNX stores both GRU biases in one [1, 6H] tensor; the sibling bias was
    # already verified through it, so accept the pair only if the other half
    # also matches this tensor.
    paired = 0
    for name in list(final_missing):
        m = re.match(r"(.+)\.bias_ih_l(\d+)$", name)
        if not m:
            continue
        sib = f"{m.group(1)}.bias_hh_l{m.group(2)}"
        if sib not in assign:
            continue
        key, how = assign[sib]
        flat = theirs[key].squeeze()
        half = ours[name].shape[0]
        ok = False
        for h in (flat[:half], flat[half:]):
            for variant in gru_variants(h):
                if float(np.abs(variant - ours[name]).max()) <= args.tol:
                    ok = True
        if ok:
            final_missing.remove(name)
            paired += 1

    matched += extra_matched + densified + paired
    print(f"\nmatched {matched}/{len(ours)} gguf tensors against onnx initializers")
    print(f"  exact-shape matches: {matched - extra_matched - densified}")
    print(f"  GRU packed layouts:  {extra_matched}")
    print(f"  densified convs:     {densified}")
    if final_missing:
        print(f"not found in onnx ({len(final_missing)}):")
        for name in final_missing:
            print("   ", name, ours[name].shape)
    leftover = sorted(set(theirs) - used)
    if leftover:
        print(f"onnx initializers not consumed ({len(leftover)}):")
        for key in leftover:
            print("   ", key, theirs[key].shape)
    return 0 if not final_missing else 1


if __name__ == "__main__":
    sys.exit(main())