#!/usr/bin/env python3
"""Convert DeepFilterNet checkpoints to ggml/GGUF models.

Examples:

    python3 scripts/convert_dfn.py --model model/DeepFilterNet2 --dtype q8_0
    python3 scripts/convert_dfn.py --all --dtype bf16 q8_0 q4_1
    python3 scripts/convert_dfn.py --all --dtype q8_0 --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dfn_gguf import quant
from dfn_gguf.gguf_reader import GGUFReader
from dfn_gguf.gguf_writer import GGUFWriter
from dfn_gguf.model import DfnModel, load_model

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_MODELS = {
    1: "model/DeepFilterNet",
    2: "model/DeepFilterNet2",
    3: "model/DeepFilterNet3",
}

CONVERTER_VERSION = "dfn-gguf 0.1"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pick_type(name, arr, mode):
    """Pick the ggml storage type for one tensor.

    Small parameter vectors and feature matrices stay f32. The requested
    quantized type is only used where ggml can run a quantized matmul, i.e.
    when the reduction axis (last torch dimension) is divisible by 32.
    Everything else falls back to bf16 (or f32 for vectors).
    """
    if mode in ("f32", "f16"):
        return mode
    if name.startswith("feat."):
        return "f32"
    if arr.ndim < 2:
        return "f32"
    if mode in ("q8_0", "q4_1") and arr.shape[-1] % quant.QK == 0:
        return mode
    return "bf16"


def build_metadata(w, model, qmode):
    p = model.params
    w.add("general.architecture", "deepfilternet")
    w.add("general.name", model.name)
    w.add("general.description", model.name + " noise suppression model exported for ggml")
    w.add("general.quantization_version", 1, "u32")
    w.add("general.alignment", 32, "u32")

    w.add("deepfilternet.version", int(model.version), "u32")
    w.add("deepfilternet.converter", CONVERTER_VERSION)
    w.add("deepfilternet.quantization", qmode)
    w.add("deepfilternet.sample_rate", int(p["sample_rate"]), "u32")
    w.add("deepfilternet.fft_size", int(p["fft_size"]), "u32")
    w.add("deepfilternet.hop_size", int(p["hop_size"]), "u32")
    w.add("deepfilternet.frame_length", int(p["frame_length"]), "u32")
    w.add("deepfilternet.freq_bins", int(p["freq_bins"]), "u32")
    w.add("deepfilternet.nb_erb", int(p["nb_erb"]), "u32")
    w.add("deepfilternet.nb_df", int(p["nb_df"]), "u32")
    w.add("deepfilternet.df_order", int(p["df_order"]), "u32")
    w.add("deepfilternet.df_lookahead", int(p["df_lookahead"]), "u32")
    w.add("deepfilternet.conv_lookahead", int(p["conv_lookahead"]), "u32")
    w.add("deepfilternet.conv_channels", int(p["conv_ch"]), "u32")
    w.add("deepfilternet.emb_hidden_dim", int(p["emb_hidden_dim"]), "u32")
    w.add("deepfilternet.emb_num_layers", int(p["emb_num_layers"]), "u32")
    w.add("deepfilternet.df_hidden_dim", int(p["df_hidden_dim"]), "u32")
    w.add("deepfilternet.df_num_layers", int(p["df_num_layers"]), "u32")
    w.add("deepfilternet.gru_groups", int(p["gru_groups"]), "u32")
    w.add("deepfilternet.gru_type", str(p["gru_type"]))
    w.add("deepfilternet.linear_groups", int(p["linear_groups"]), "u32")
    w.add("deepfilternet.enc_linear_groups", int(p["enc_linear_groups"]), "u32")
    w.add("deepfilternet.df_output_layer", str(p["df_output_layer"]))
    w.add("deepfilternet.dfop_method", str(p["dfop_method"]))
    w.add("deepfilternet.df_gru_skip", str(p["df_gru_skip"]))
    w.add("deepfilternet.enc_concat", bool(p["enc_concat"]))
    w.add("deepfilternet.mask_pf", bool(p["mask_pf"]))
    w.add("deepfilternet.conv_kernel", [int(x) for x in p["conv_kernel"]], "arr_i32")
    w.add("deepfilternet.conv_kernel_inp", [int(x) for x in p["conv_kernel_inp"]], "arr_i32")
    w.add("deepfilternet.convt_kernel", [int(x) for x in p["convt_kernel"]], "arr_i32")
    w.add("deepfilternet.erb_widths", [int(x) for x in p["erb_widths"]], "arr_i32")
    w.add("deepfilternet.erb_fb_normalized", True)
    w.add("deepfilternet.source_checkpoint", os.path.relpath(model.stats["checkpoint"], REPO_ROOT))
    w.add("deepfilternet.source_sha256", sha256_file(model.stats["checkpoint"]))


def convert(model, qmode, out_path, dry_run=False):
    w = GGUFWriter()
    build_metadata(w, model, qmode)
    total = {}
    for name in sorted(model.tensors):
        arr = model.tensors[name]
        qtype = pick_type(name, arr, qmode)
        total[qtype] = total.get(qtype, 0) + int(arr.size)
        w.add_tensor(name, arr, qtype)
    info = {
        "path": out_path,
        "model": model.name,
        "version": model.version,
        "elems_by_type": total,
        "num_tensors": len(model.tensors),
        "warnings": list(model.warnings),
    }
    if dry_run:
        info["bytes"] = len(w.to_bytes())
        info["dry_run"] = True
        return info
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    info["bytes"] = w.write(out_path)
    info["summary"] = w.summary()
    return info


def validate_gguf(path, model, qmode):
    """Read the file back and check shapes, metadata and dequantized values."""
    problems = []
    r = GGUFReader(path)
    if r.meta.get("general.architecture") != "deepfilternet":
        problems.append("wrong architecture")
    if int(r.meta.get("deepfilternet.version", -1)) != model.version:
        problems.append("version mismatch")
    missing = set(model.tensors) - set(r.tensors)
    extra = set(r.tensors) - set(model.tensors)
    if missing:
        problems.append("missing tensors: " + repr(sorted(missing)[:4]))
    if extra:
        problems.append("extra tensors: " + repr(sorted(extra)[:4]))
    worst = 0.0
    worst_name = ""
    for name, arr in model.tensors.items():
        t = r.tensors.get(name)
        if t is None:
            continue
        if tuple(reversed(t["dims"])) != arr.shape:
            problems.append(name + ": shape mismatch")
            continue
        back = r.dequantized(name)
        if t["qtype"] == "f32":
            if not np.array_equal(back, arr):
                problems.append(name + ": f32 round-trip mismatch")
            continue
        err = float(np.abs(back - arr).max())
        rel = err / max(float(np.abs(arr).max()), 1e-8)
        if rel > worst:
            worst, worst_name = rel, name
        if rel > 0.3:
            problems.append(f"{name}: {t['qtype']} relative error {rel:.3f}")
    if worst_name:
        print(f"    worst quantization error: {worst:.4f} on {worst_name}")
    return problems


def describe(model):
    lines = [f"{model.name} (v{model.version}): {len(model.tensors)} tensors, "
             f"{sum(v.size for v in model.tensors.values()):,} parameters"]
    for name in sorted(model.tensors):
        arr = model.tensors[name]
        lines.append(f"  {name:46s} {str(tuple(arr.shape)):22s} {arr.dtype}")
    for warn in model.warnings:
        lines.append("  warning: " + warn)
    return chr(10).join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Convert DeepFilterNet checkpoints to GGUF")
    ap.add_argument("--model", action="append", default=[], help="model directory (repeatable)")
    ap.add_argument("--all", action="store_true", help="convert model/DeepFilterNet{,2,3}")
    ap.add_argument("--dtype", nargs="+", default=["q8_0"],
                    choices=["f32", "f16", "bf16", "q8_0", "q4_1"])
    ap.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "model", "gguf"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true", help="list canonical tensors and exit")
    args = ap.parse_args(argv)

    dirs = list(args.model)
    if args.all:
        dirs += [os.path.join(REPO_ROOT, p) for p in DEFAULT_MODELS.values()]
    if not dirs:
        ap.error("pass --model DIR or --all")

    rc = 0
    for d in dirs:
        d = d if os.path.isabs(d) else os.path.join(REPO_ROOT, d)
        print("== loading " + d)
        try:
            model = load_model(d)
        except Exception as exc:
            print("  ERROR: " + repr(exc))
            rc = 1
            continue
        print(f"  {model.name}: {len(model.tensors)} tensors, "
              f"{sum(v.size for v in model.tensors.values()):,} params")
        for warn in model.warnings:
            print("  warning: " + warn)
        if args.list:
            print(describe(model))
            continue
        tag = {"DeepFilterNet": "dfn1", "DeepFilterNet2": "dfn2", "DeepFilterNet3": "dfn3"}.get(model.name, "dfn")
        for qmode in args.dtype:
            out = os.path.join(args.out_dir, tag + "-" + qmode + ".gguf")
            info = convert(model, qmode, out, dry_run=args.dry_run)
            mb = info["bytes"] / 1e6
            print(f"  {qmode:5s} -> {os.path.relpath(out, REPO_ROOT)}  {mb:6.2f} MB  ({info.get('summary', 'dry run')})")
            if args.dry_run:
                continue
            problems = validate_gguf(out, model, qmode)
            if problems:
                rc = 1
                for p in problems[:10]:
                    print("    VALIDATION: " + p)
            else:
                print("    validation OK")
    return rc


if __name__ == "__main__":
    sys.exit(main())
