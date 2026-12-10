"""DeepFilterNet checkpoint -> canonical inference tensors.

The conversion is deliberately independent of the training code (no `libdf`
import needed). It performs the transforms the realtime C++ runtime expects:

  * v1 checkpoints store the deep-filter modules under `clc_*`; we rename them
    to `df_*` exactly like df/checkpoint.py does on load.
  * BatchNorm layers are folded into the preceding convolution (inference mode).
  * separable convolution blocks collapse to `dw` (depthwise) + `pw`
    (pointwise, fused bias) pairs; single-convolution blocks become `conv`.
  * `GroupedLinearEinsum.weight` [G, in/G, out/G] is transposed to
    [G, out/G, in/G] so every grouped matrix is "output-major" like nn.Linear and
    the fastest-moving axis (ggml ne0) is the matmul reduction axis.
  * `GroupedLinear` (v1) module lists are stacked into the same 3-D layout.
  * derived constants (ERB filterbank) are emitted and verified against the
    values stored in the checkpoint when present.
"""

from __future__ import annotations

import configparser
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

DROP_SUFFIXES = (".num_batches_tracked",)


@dataclass
class DfnModel:
    version: int
    name: str
    config: dict
    params: dict
    tensors: dict[str, np.ndarray] = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def parse_config(path: str) -> tuple[dict, dict]:
    cp = configparser.ConfigParser()
    cp.optionxform = str  # keep key case
    cp.read(path)
    raw = {s: dict(cp.items(s)) for s in cp.sections()}
    df = raw.get("df", {})

    def get(section, key, default=None, cast=str):
        v = raw.get(section, {}).get(key, default)
        if v is None:
            return None
        if cast is bool:
            return str(v).strip().lower() in ("1", "true", "yes", "on")
        if cast is int:
            return int(str(v).strip())
        if cast is float:
            return float(str(v).strip())
        if cast == "csv_int":
            return [int(x) for x in str(v).split(",") if x.strip()]
        return str(v).strip()

    p = {}
    p["sample_rate"] = get("df", "sr", 48000, int)
    p["fft_size"] = get("df", "fft_size", 960, int)
    p["hop_size"] = get("df", "hop_size", 480, int)
    p["nb_erb"] = get("df", "nb_erb", 32, int)
    p["nb_df"] = get("df", "nb_df", 96, int)
    p["norm_tau"] = get("df", "norm_tau", 1.0, float)

    m = {}
    for key in (
        "df_order",
        "df_lookahead",
        "conv_lookahead",
        "conv_ch",
        "conv_depthwise",
        "convt_depthwise",
        "emb_hidden_dim",
        "emb_num_layers",
        "df_hidden_dim",
        "df_num_layers",
        "gru_groups",
        "linear_groups",
        "enc_linear_groups",
        "df_gru_skip",
        "df_output_layer",
        "dfop_method",
        "enc_concat",
        "gru_type",
        "group_shuffle",
        "mask_pf",
        "df_n_iter",
    ):
        v = raw.get("deepfilternet", {}).get(key)
        if v is not None:
            m[key] = str(v).strip()
    for key in ("conv_kernel", "conv_kernel_inp", "convt_kernel"):
        v = raw.get("deepfilternet", {}).get(key)
        if v is not None:
            m[key] = [int(x) for x in v.split(",") if x.strip()]

    p["model"] = m.get("model", raw.get("train", {}).get("model", "deepfilternet"))
    p["model_params"] = m

    # normalised / defaulted view used by the converter
    p["df_order"] = int(m.get("df_order", get("df", "df_order", 5)))
    p["df_lookahead"] = int(m.get("df_lookahead", get("df", "df_lookahead", 0)))
    p["conv_lookahead"] = int(m.get("conv_lookahead", 0))
    p["conv_ch"] = int(m.get("conv_ch", 64))
    p["emb_hidden_dim"] = int(m.get("emb_hidden_dim", 256))
    p["emb_num_layers"] = int(m.get("emb_num_layers", 3))
    p["df_hidden_dim"] = int(m.get("df_hidden_dim", 256))
    p["df_num_layers"] = int(m.get("df_num_layers", 2))
    p["gru_groups"] = int(m.get("gru_groups", 1))
    p["linear_groups"] = int(m.get("linear_groups", 1))
    p["enc_linear_groups"] = int(m.get("enc_linear_groups", p["linear_groups"]))
    p["gru_type"] = m.get("gru_type", "grouped")
    p["df_gru_skip"] = m.get("df_gru_skip", "none")
    p["df_output_layer"] = m.get("df_output_layer", "linear")
    p["dfop_method"] = m.get("dfop_method", "real_unfold")
    p["enc_concat"] = m.get("enc_concat", "False").lower() in ("1", "true", "yes")
    p["mask_pf"] = m.get("mask_pf", "False").lower() in ("1", "true", "yes")
    p["conv_kernel"] = m.get("conv_kernel", [1, 3])
    p["conv_kernel_inp"] = m.get("conv_kernel_inp", [3, 3])
    p["convt_kernel"] = m.get("convt_kernel", m.get("conv_kernel", [1, 3]))
    p["freq_bins"] = p["fft_size"] // 2 + 1
    p["frame_length"] = p["fft_size"] - p["hop_size"]
    return raw, p


def load_state_dict(path: str) -> tuple[dict, str]:
    """Return (state_dict of float tensors, provenance string)."""
    if path.endswith(".safetensors"):
        try:
            from safetensors.torch import load_file

            sd = load_file(path)
            return sd, "safetensors"
        except ImportError:
            pass
        sd = _load_safetensors_manual(path)
        return sd, "safetensors-manual"
    import torch

    obj = torch.load(path, map_location="cpu", weights_only=False)
    if hasattr(obj, "state_dict"):
        obj = obj.state_dict()
    if not isinstance(obj, dict):
        raise TypeError(f"{path}: unexpected checkpoint type {type(obj)}")
    for key in ("state_dict", "model", "model_state_dict"):
        inner = obj.get(key)
        if isinstance(inner, dict) and inner and hasattr(next(iter(inner.values())), "shape"):
            return inner, f"torch:{key}"
    return obj, "torch:state_dict"


def _load_safetensors_manual(path: str) -> dict:
    """Fallback safetensors reader (float32/float16/bfloat16 only)."""
    import json
    import struct

    import torch

    with open(path, "rb") as f:
        blob = f.read()
    n = struct.unpack_from("<Q", blob, 0)[0]
    header = json.loads(blob[8: 8 + n].decode("utf-8"))
    base = 8 + n
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        buf = blob[base + start: base + end]
        np_dtype = {"F32": np.float32, "F16": np.float16, "BF16": None}[dtype]
        if np_dtype is None:
            u = np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16
            arr = u.view(np.float32).reshape(shape)
        else:
            arr = np.frombuffer(buf, dtype=np_dtype).reshape(shape)
        out[name] = torch.from_numpy(np.ascontiguousarray(arr.astype(np.float32)))
    return out


def _suffix_split(key: str):
    m = re.match(
        r"^(?P<base>.+)\.(?P<suf>num_batches_tracked|running_mean|running_var|weight|bias"
        r"|weight_ih_l\d+|weight_hh_l\d+|bias_ih_l\d+|bias_hh_l\d+)$",
        key,
    )
    if not m:
        return key, ""
    return m.group("base"), m.group("suf")


def _is_numeric(child: str) -> bool:
    return child.isdigit()


def canonicalize(sd: dict, params: dict, version: int) -> tuple[dict, list[str], dict]:
    """Transform a raw torch state dict into canonical float32 numpy tensors."""
    tensors: dict[str, np.ndarray] = {}
    warnings: list[str] = []
    consumed: set[str] = set()

    # 1. normalise dtypes and drop non-inference buffers
    src: dict[str, np.ndarray] = {}
    for key, value in sd.items():
        if not hasattr(value, "shape"):
            continue
        if key.endswith(DROP_SUFFIXES) or key.endswith(".h0") or key.startswith("erb_comp"):
            consumed.add(key)
            continue
        key = key.replace("clc", "df")
        arr = value.detach().cpu().float().numpy()
        src[key] = np.ascontiguousarray(arr)

    stats = {"source_tensors": len(src)}

    # 2. locate normalization layers and their producer convolutions
    bn_prefixes = {}
    for key in src:
        if key.endswith(".running_mean"):
            bn_prefixes[key[: -len(".running_mean")]] = True

    # parent -> ordered conv children {child: weight_key}
    convs_by_parent: dict[str, dict[str, np.ndarray]] = {}
    for key, arr in src.items():
        base, suf = _suffix_split(key)
        if suf != "weight" or arr.ndim != 4:
            continue
        parent, child = _split_child(base)
        convs_by_parent.setdefault(parent, {})[child] = arr

    def conv_order(children):
        numeric = sorted((c for c in children if _is_numeric(c)), key=int)
        named = [c for c in ("sconv", "sconvt", "1x1conv") if c in children]
        return numeric + named

    fused_bn: dict[str, str] = {}  # conv child full prefix -> bn prefix
    for bn_prefix in bn_prefixes:
        parent, child = _split_child(bn_prefix)
        convs = convs_by_parent.get(parent, {})
        if not convs:
            warnings.append(f"batchnorm without conv parent: {bn_prefix}")
            continue
        order = conv_order(convs)
        if _is_numeric(child):
            idx = int(child)
            cands = [c for c in order if _is_numeric(c) and int(c) < idx]
            if not cands:
                warnings.append(f"no conv before batchnorm: {bn_prefix}")
                continue
            producer = cands[-1]
        else:
            producer = order[-1]
        fused_bn[f"{parent}.{producer}"] = bn_prefix

    def fuse(weight: np.ndarray, bias: np.ndarray | None, bn_prefix: str):
        gamma = src[f"{bn_prefix}.weight"]
        beta = src[f"{bn_prefix}.bias"]
        mean = src[f"{bn_prefix}.running_mean"]
        var = src[f"{bn_prefix}.running_var"]
        eps = 1e-5  # torch.nn.BatchNorm2d default
        scale = gamma / np.sqrt(var + eps)
        shape = [1] * weight.ndim
        shape[0] = -1
        if bias is None:
            bias = np.zeros_like(mean)
        w = weight * scale.reshape(shape)
        b = (bias - mean) * scale + beta
        for suf in ("weight", "bias", "running_mean", "running_var"):
            consumed.add(f"{bn_prefix}.{suf}")
        return np.ascontiguousarray(w.astype(np.float32)), np.ascontiguousarray(b.astype(np.float32))

    def block_in_channels(parent: str) -> int:
        if parent.endswith("enc.erb_conv0"):
            return 1
        if parent.endswith("enc.df_conv0"):
            return 2
        return int(params["conv_ch"])

    def densify_grouped(w: np.ndarray, in_total: int) -> np.ndarray:
        out_ch = w.shape[0]
        g = in_total // w.shape[1]
        assert in_total % w.shape[1] == 0 and out_ch % g == 0
        per_in, per_out = w.shape[1], out_ch // g
        dense = np.zeros((out_ch, in_total) + w.shape[2:], dtype=np.float32)
        for gi in range(g):
            dense[gi * per_out: (gi + 1) * per_out, gi * per_in: (gi + 1) * per_in] = w[
                gi * per_out: (gi + 1) * per_out]
        return dense

    def conv_layout(w: np.ndarray, in_total: int) -> np.ndarray:
        """Return a dense weight, or keep depthwise (one input per group)."""
        if w.shape[1] == in_total:
            return w
        groups = in_total // w.shape[1]
        if in_total % w.shape[1] != 0 or w.shape[0] % groups != 0:
            raise ValueError(f"cannot interpret conv weight {w.shape} for in_ch={in_total}")
        if w.shape[0] // groups == 1:
            return w  # depthwise: out_ch == groups
        return densify_grouped(w, in_total)

    # 3. emit convolution blocks (depthwise + pointwise or single conv)
    emitted_conv_children = set()
    for parent, convs in convs_by_parent.items():
        order = conv_order(convs)
        if not order:
            continue
        in_total = block_in_channels(parent)
        weights = []
        biases = []
        for child in order:
            wkey = f"{parent}.{child}.weight"
            w = src[wkey]
            b = src.get(f"{parent}.{child}.bias")
            bn = fused_bn.get(f"{parent}.{child}")
            if bn is not None:
                w, b = fuse(w, b, bn)
            else:
                if b is None:
                    b = np.zeros((w.shape[0],), dtype=np.float32)
            w = conv_layout(w, in_total)
            weights.append(w)
            biases.append(b.astype(np.float32))
            in_total = int(w.shape[0])
            consumed.add(wkey)
            if b is not None:
                consumed.add(f"{parent}.{child}.bias")
            emitted_conv_children.add(f"{parent}.{child}")
        if len(weights) == 1:
            tensors[f"{parent}.conv.weight"] = weights[0]
            tensors[f"{parent}.conv.bias"] = biases[0]
        elif len(weights) == 2:
            tensors[f"{parent}.dw.weight"] = weights[0]
            tensors[f"{parent}.pw.weight"] = weights[1]
            tensors[f"{parent}.pw.bias"] = biases[1]
        else:
            raise NotImplementedError(f"{parent}: {len(weights)} convs in one block")

    # 4. grouped linear module lists (v1) -> stacked 3-D [G, out/G, in/G]
    grouped_re = re.compile(r"^(?P<prefix>.+)\.(?P<seq>\d+)\.layers\.(?P<idx>\d+)\.weight$")
    grouped: dict[str, list[tuple[int, str]]] = {}
    for key in src:
        m = grouped_re.match(key)
        if m:
            grouped.setdefault(f"{m.group('prefix')}.{m.group('seq')}", []).append((int(m.group("idx")), key))
    for prefix, items in grouped.items():
        items.sort()
        ws = [src[k] for _, k in items]
        bs = [src.get(k.replace(".weight", ".bias")) for _, k in items]
        stack = np.stack(ws, axis=0)  # [G, out/G, in/G]
        tensors[f"{prefix}.weight"] = stack
        if all(b is not None for b in bs):
            tensors[f"{prefix}.bias"] = np.stack(bs, axis=0)
        for _, k in items:
            consumed.add(k)
            consumed.add(k.replace(".weight", ".bias"))

    # 5. everything else
    for key, arr in src.items():
        if key in consumed:
            continue
        base, suf = _suffix_split(key)
        if suf == "":
            if key in ("erb_fb", "mask.erb_inv_fb"):
                tensors[key] = arr
                continue
            warnings.append(f"skipping tensor without a known suffix: {key}")
            continue
        # GroupedLinearEinsum: [G, in/G, out/G] -> [G, out/G, in/G]
        if suf == "weight" and arr.ndim == 3:
            arr = np.ascontiguousarray(arr.transpose(0, 2, 1))
        tensors[key] = arr

    unexpected = [k for k in src if k not in consumed and k not in tensors]
    for k in unexpected:
        warnings.append(f"unconsumed source tensor {k}")

    stats["emitted_tensors"] = len(tensors)
    return tensors, warnings, stats


def _split_child(prefix: str) -> tuple[str, str]:
    if "." not in prefix:
        return "", prefix
    parent, child = prefix.rsplit(".", 1)
    return parent, child


def erb_widths_from_inv_fb(inv_fb: np.ndarray) -> list[int]:
    widths = []
    for row in inv_fb:
        nz = np.nonzero(row)[0]
        widths.append(int(len(nz)))
    return widths


def erb_fb_from_widths(widths: list[int], n_freqs: int) -> np.ndarray:
    fb = np.zeros((n_freqs, len(widths)), dtype=np.float32)
    b = 0
    for i, w in enumerate(widths):
        fb[b: b + w, i] = 1.0
        b += w
    fb /= fb.sum(axis=0, keepdims=True)
    return fb


def load_model(model_dir: str) -> DfnModel:
    """Load a model directory (config.ini + checkpoint) into canonical tensors."""
    config_path = os.path.join(model_dir, "config.ini")
    raw_config, params = parse_config(config_path)
    ckpt = None
    for name in ("model.safetensors",):
        p = os.path.join(model_dir, name)
        if os.path.exists(p):
            ckpt = p
            break
    if ckpt is None:
        cands = sorted(f for f in os.listdir(model_dir) if f.endswith((".ckpt", ".ckpt.best", ".pt")))
        if not cands:
            raise FileNotFoundError(f"{model_dir}: no checkpoint found")
        ckpt = os.path.join(model_dir, cands[0])
    sd, provenance = load_state_dict(ckpt)

    version = _detect_version(params, sd)
    tensors, warnings, stats = canonicalize(sd, params, version)

    # feature constants
    if "mask.erb_inv_fb" in tensors:
        inv = tensors.pop("mask.erb_inv_fb")
        widths = erb_widths_from_inv_fb(inv)
        params["erb_widths"] = widths
        tensors["feat.erb_inv_fb"] = np.ascontiguousarray(inv.astype(np.float32))
        computed = erb_fb_from_widths(widths, params["freq_bins"])
        if "erb_fb" in tensors:
            stored = tensors.pop("erb_fb")
            if stored.shape != computed.shape or not np.allclose(stored, computed, atol=1e-6):
                warnings.append("stored erb_fb differs from recomputed filterbank; using stored")
                tensors["feat.erb_fb"] = np.ascontiguousarray(stored.astype(np.float32))
            else:
                tensors["feat.erb_fb"] = computed
        else:
            tensors["feat.erb_fb"] = computed
    else:
        warnings.append("no erb filterbank in checkpoint")

    # sanity: shapes must agree with the config
    _validate(tensors, params, warnings)

    name = {1: "DeepFilterNet", 2: "DeepFilterNet2", 3: "DeepFilterNet3"}.get(version, f"DeepFilterNet{version}")
    model = DfnModel(version=version, name=name, config=raw_config, params=params,
                     tensors=tensors, stats={**stats, "checkpoint": ckpt, "provenance": provenance},
                     warnings=warnings)
    return model


def _detect_version(params: dict, sd: dict) -> int:
    keys = set(sd.keys())
    if any(k.startswith("clc_dec.") for k in keys):
        return 1
    name = str(params.get("model", "")).lower()
    if "deepfilternet3" in name or any(k.startswith("df_dec.df_skip") for k in keys):
        return 3
    if "deepfilternet2" in name:
        return 2
    if any(k.startswith("enc.df_fc_emb") for k in keys) and any(k.startswith("df_dec.df_out") for k in keys):
        return 2
    return 1


def _validate(tensors: dict[str, np.ndarray], params: dict, warnings: list[str]) -> None:
    nb_erb = params["nb_erb"]
    nb_df = params["nb_df"]
    conv_ch = params["conv_ch"]
    checks = {
        "feat.erb_fb": (params["freq_bins"], nb_erb),
        "feat.erb_inv_fb": (nb_erb, params["freq_bins"]),
    }
    for name, shape in checks.items():
        if name in tensors and tuple(tensors[name].shape) != shape:
            warnings.append(f"{name}: shape {tensors[name].shape} != expected {shape}")
    # encoder channel check
    key = "enc.erb_conv0.conv.weight" if "enc.erb_conv0.conv.weight" in tensors else "enc.erb_conv0.dw.weight"
    if key in tensors and tensors[key].shape[0] != conv_ch:
        warnings.append(f"{key}: out channels {tensors[key].shape[0]} != conv_ch {conv_ch}")
    # deep filter output
    for k, v in tensors.items():
        if k.endswith("df_out.weight") and v.shape[-2] * v.shape[-1] not in (nb_df * params["df_order"] * 2,):
            warnings.append(f"{k}: unexpected df output shape {v.shape}")


def tensor_summary(tensors: dict[str, np.ndarray]) -> list[tuple[str, tuple, int]]:
    return [(k, tuple(v.shape), int(v.size)) for k, v in tensors.items()]
