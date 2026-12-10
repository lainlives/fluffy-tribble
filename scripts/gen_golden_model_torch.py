#!/usr/bin/env python3
"""Generate full-forward golden vectors for DeepFilterNet v1/v2/v3 from PyTorch.

The reference PyTorch implementation in reference/deepfilternet/DeepFilterNet/df is the
oracle: it is the only place where the ERB mask and the deep-filter output stage are
applied to produce the enhanced spectrum (the exported ONNX graphs stop before that,
and libdf is not buildable here).

Per version v1|v2|v3 this script writes into tests/golden/model/<version>/:

    input.npy      (64*480,)     deterministic test signal (scripts/gen_golden_frontend.py)
    feat_erb.npy   (T,32)        ERB features as fed to the model (after lookahead padding)
    feat_spec.npy  (T,96,2)      complex-spec features as fed to the model
    spec_in.npy    (T,481,2)     input spectrum  (re/im), i.e. model.forward() `spec`
    spec_out.npy   (T,481,2)     enhanced spectrum returned by model.forward()
    mask.npy       (T,32)        ERB mask m (after sigmoid, before erb_inv_fb)
    coefs.npy      (T,96,10)     deep filter coefficients, order*2+re/im
    alpha.npy      (T,)          DF blending factor (v1/v2 real_unfold; v3: empty, see meta)
    lsnr.npy       (T,)          local SNR estimate
    e0/e1/e2/e3.npy              enc conv outputs [C,T,F]
    emb.npy        (T,H)         encoder GRU embedding
    c0.npy         (64,T,96)     df_conv0 output
    meta.json

All arrays are float32, batch dim removed, C-order (matches ggml ne = reversed(npy shape)).

Usage:
    python3 scripts/gen_golden_model_torch.py             # all versions
    python3 scripts/gen_golden_model_torch.py --versions v1
"""

import argparse
import importlib.abc
import importlib.machinery
import json
import os
import sys
import types

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_ROOT = os.path.join(REPO_ROOT, "reference", "deepfilternet", "DeepFilterNet")
MODEL_ROOT = os.path.join(REPO_ROOT, "model")
GOLDEN_ROOT = os.path.join(REPO_ROOT, "tests", "golden")

ERB_WIDTHS = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
              5, 5, 7, 7, 8, 10, 12, 13, 15, 18, 20, 24, 28, 31, 37, 42, 50, 56, 67]

VERSIONS = {
    "v1": {"module": "deepfilternet", "dir": "DeepFilterNet", "ckpt": "model_30.ckpt", "format": "ckpt"},
    "v2": {"module": "deepfilternet2", "dir": "DeepFilterNet2", "ckpt": "model_96.ckpt.best", "format": "ckpt"},
    "v3": {"module": "deepfilternet3", "dir": "DeepFilterNet3", "ckpt": "model.safetensors", "format": "safetensors"},
}


class _Any:
    """Absorbs any attribute access / call (unused torchaudio/soundfile symbols)."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _Any()

    def __getattr__(self, n):
        return _Any()


class _MagicModule(types.ModuleType):
    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        v = _Any()
        setattr(self, n, v)
        return v


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves empty catch-all modules for torchaudio/soundfile/libdf (and submodules)."""

    def find_spec(self, name, path=None, target=None):
        if name.startswith(("torchaudio", "soundfile", "libdf")):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        mod = _MagicModule(spec.name)
        sys.modules[spec.name] = mod
        return mod

    def exec_module(self, module):
        pass


def install_stubs():
    stub = types.ModuleType("torch._six")
    stub.string_classes = (str, bytes)
    sys.modules["torch._six"] = stub

    sys.meta_path.insert(0, _StubFinder())

    import libdf

    class DF:
        """Stand-in for libdf.DF: only erb_widths() is used by init_model()."""

        def __init__(self, sr=48000, fft_size=960, hop_size=480, nb_bands=32, **kw):
            self.sr, self.fft_size, self.hop_size, self.nb_bands = sr, fft_size, hop_size, nb_bands
            if fft_size // 2 + 1 != sum(ERB_WIDTHS):
                raise ValueError("ERB widths do not match fft_size")

        def erb_widths(self):
            return np.array(ERB_WIDTHS, dtype=np.int32)

    libdf.DF = DF
    # df/modules.py does `from libdf import unit_norm_init` at import time. It is only used by
    # ExponentialUnitNorm, which is not part of any forward path (the features come from the
    # front end). The real function is a linear ramp 1e-3 -> 1e-4.
    libdf.unit_norm_init = lambda n: np.linspace(0.001, 0.0001, n, dtype=np.float32)


def erb_matrix(widths, inverse):
    """Same as df.modules.erb_fb, built from explicit widths.

    The reference init_model() passes the 1-D erb_widths() array where erb_fb expects a list,
    which breaks. The formula is unambiguous (df/modules.py:erb_fb): [481,32] zero/one band
    matrix, divided by band width (forward) or left untouched (inverse, normalized=True).
    """
    widths = np.asarray(widths, dtype=np.int64)
    n_freqs = int(widths.sum())
    b_pts = np.cumsum([0] + widths.tolist()).astype(int)[:-1]
    fb = torch.zeros((n_freqs, len(widths)))
    for i, (b, w) in enumerate(zip(b_pts.tolist(), widths.tolist())):
        fb[b:b + w, i] = 1
    if inverse:
        fb = fb.t()
    else:
        fb = fb / fb.sum(dim=0)
    return fb.contiguous()


def load_reference(version):
    info = VERSIONS[version]
    cfg_path = os.path.join(MODEL_ROOT, info["dir"], "config.ini")
    if REF_ROOT not in sys.path:
        sys.path.insert(0, REF_ROOT)
    from df.config import config as df_config

    if df_config.parser is not None:
        df_config.parser.clear()
        df_config.parser = None
    df_config.load(cfg_path, config_must_exist=True, allow_defaults=True, allow_reload=True)

    import df.modules

    p = df.modules.ModelParams()
    erb = erb_matrix(ERB_WIDTHS, inverse=False)
    erb_inv = erb_matrix(ERB_WIDTHS, inverse=True)
    mod = __import__("df." + info["module"], fromlist=["DfNet"])
    return mod, p, erb, erb_inv


def build_model(version):
    info = VERSIONS[version]
    mod, p, erb, erb_inv = load_reference(version)
    if version == "v1":
        model = mod.DfNet(erb_inv, run_df=True)
    else:
        model = mod.DfNet(erb, erb_inv, run_df=True)

    ckpt_path = os.path.join(MODEL_ROOT, info["dir"], info["ckpt"])
    if info["format"] == "safetensors":
        from safetensors.torch import load_file

        sd = dict(load_file(ckpt_path))
    else:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        # df/checkpoint.py:78 -- rename the pre-DFN "clc" prefix to "df".
        sd = {k.replace("clc", "df"): v for k, v in sd.items()}

    model_sd = model.state_dict()
    filtered = {}
    skipped = []
    buffer_check = {}
    # Buffers built by init_model (not learned). Kept out of load_state_dict: a [481,32] vs
    # [32,481] mismatch would be *silently broadcast* by load_state_dict(strict=False).
    BUFFERS = {
        "erb_fb": erb,
        "mask.erb_inv_fb": erb_inv,
        # v1/v3 keep a second, non-module reference to the same matrix (self.erb_inv_fb)
        "erb_inv_fb": erb_inv,
    }
    for k, ref in BUFFERS.items():
        if k in sd:
            buffer_check[k] = bool(tuple(sd[k].shape) == tuple(ref.shape))

    def identical(a, b):
        return a.shape == b.shape and torch.equal(a.float().contiguous(), b.float().contiguous())

    for k, v in sd.items():
        if k in BUFFERS:
            continue
        if k not in model_sd:
            skipped.append(k)
            continue
        if tuple(v.shape) != tuple(model_sd[k].shape):
            raise RuntimeError("shape mismatch for %s: ckpt %s vs model %s" % (k, tuple(v.shape), tuple(model_sd[k].shape)))
        filtered[k] = v


    # Robustness: submodules are built with the parameters of the model they belong to
    # (df/model.py:ModelParams is a deprecated shortcut); drop mismatching entries instead of
    # silently broadcasting them.
    mismatched = []
    # The erb_fb/mask.erb_inv_fb buffers were already copied above, so they are not "missing";
    # they are intentionally absent from `filtered`.
    while True:
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        missing = [k for k in missing if k not in BUFFERS]
        if not missing and not unexpected:
            break
        if not unexpected:
            raise RuntimeError("%s: missing=%s" % (version, missing))
        mismatched.extend(unexpected)
        for k in unexpected:
            del filtered[k]
    # .h0 buffers no longer exist in current GRUs; erb_comp is unused. Both are benign.
    hard_missing = [k for k in missing if not k.endswith(".h0") and "erb_comp" not in k]
    hard_unexpected = [k for k in unexpected if not k.endswith(".h0") and "erb_comp" not in k]
    if hard_missing or hard_unexpected:
        raise RuntimeError("%s: missing=%s unexpected=%s" % (version, hard_missing, hard_unexpected))

    model.eval()
    return dict(model=model, p=p, erb=erb, erb_inv=erb_inv, skipped=skipped,
                missing=missing, unexpected=unexpected, ckpt_path=ckpt_path, buffer_check=buffer_check)


def build_inputs(p, frames, seed):
    if os.path.join(REPO_ROOT, "scripts") not in sys.path:
        sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
    import gen_golden_frontend as fe

    alpha = fe.norm_alpha(p.sr, p.hop_size, p.norm_tau)
    w = fe.vorbis_window(p.fft_size)
    x = fe.make_signal(frames, p.hop_size, seed)
    spec = fe.analyze(x, w, p.hop_size, frames)  # [T, 481] complex128
    fb = fe.erb_filterbank(ERB_WIDTHS, p.fft_size // 2 + 1)
    erb, feat = fe.features(spec, fb, p.nb_df, alpha)
    return x, spec, erb.astype(np.float32), feat, alpha, w, fb


def find_submodule(root, name):
    for mod_name, mod_ in root.named_modules():
        if mod_name == name or mod_name.endswith("." + name):
            return mod_name, mod_
    raise KeyError(name)


def np_ctf(t):
    """[B,C,T,F] -> (C,T,F) float32 C-order (F fastest)."""
    return np.ascontiguousarray(t.detach()[0].float().numpy())


def np_tf(t):
    """[B,1,T,F] or [B,T,F] -> (T,F) float32 C-order."""
    a = t.detach()[0].float()
    while a.dim() > 2 and a.shape[0] == 1:
        a = a[0]
    return np.ascontiguousarray(a.numpy())


def np_tc(t):
    """[B,T,C] -> (T,C) float32 C-order."""
    return np.ascontiguousarray(t.detach()[0].float().numpy())


def run_version(version, frames, seed):
    p = None
    m = build_model(version)
    model, p = m["model"], m["p"]
    x, spec_np, erb_np, feat_np, norm_alpha, window, fb = build_inputs(p, frames, seed)

    T, F = spec_np.shape
    feat_erb = torch.from_numpy(erb_np).view(1, 1, T, p.nb_erb)
    fs_np = np.stack([feat_np.real, feat_np.imag], -1).astype(np.float32)
    feat_spec = torch.from_numpy(fs_np).view(1, 1, T, p.nb_df, 2)
    sp_np = np.stack([spec_np.real, spec_np.imag], -1).astype(np.float32)
    spec_in = torch.from_numpy(sp_np).view(1, 1, T, F, 2)

    rec = {}
    handles = []


    def out_hook(key):
        def f(_mod, _inp, out):
            rec[key] = (out[0] if isinstance(out, (tuple, list)) else out).detach()
        return f

    def pre_hook2(key_a, key_b):
        def f(_mod, args):
            if key_a is not None:
                rec[key_a] = args[0].detach()
            if key_b is not None:
                rec[key_b] = args[1].detach()
        return f

    for nm in ("erb_conv0", "erb_conv1", "erb_conv2", "erb_conv3"):
        _, emod = find_submodule(model.enc, nm)
        handles.append(emod.register_forward_hook(out_hook("e" + nm[-1])))
    _, c0mod = find_submodule(model.enc, "df_conv0")
    handles.append(c0mod.register_forward_hook(out_hook("c0")))
    if version != "v1":
        _, dfconvp = find_submodule(model.df_dec, "df_convp")
        handles.append(dfconvp.register_forward_hook(out_hook("df_convp_out")))
    _, embgru = find_submodule(model.enc, "emb_gru")
    handles.append(embgru.register_forward_hook(out_hook("emb")))
    _, dfgru = find_submodule(model.df_dec, "df_gru")
    handles.append(dfgru.register_forward_hook(out_hook("df_gru_out")))
    _, dfout = find_submodule(model.df_dec, "df_fc_out.0" if version == "v1" else "df_out.0")
    handles.append(dfout.register_forward_hook(out_hook("df_out_raw")))
    if version != "v1":
        _, dfconvp = find_submodule(model.df_dec, "df_convp")
        handles.append(dfconvp.register_forward_hook(out_hook("df_convp_out")))
    # what the encoder is actually fed (post lookahead padding)
    handles.append(model.enc.register_forward_pre_hook(pre_hook2("enc_feat_erb", "enc_feat_spec")))
    if version != "v1":
        # The DF op is captured through a forward wrapper (not a pre-hook): a pre-hook here
        # interferes with how torch binds the coarse function-attribute `forward` when the
        # following calls happen inside torch.no_grad(), and a filter is sensitive to every nibble.
        _, mfdf = find_submodule(model, "df_op")
        _orig_df_forward = mfdf.forward

        def _df_wrapper(spec, coefs, *rest, _f=_orig_df_forward):
            rec["df_in_spec"] = spec.detach().clone()
            rec["df_in_coefs"] = coefs.detach().clone()
            return _f(spec, coefs, *rest)

        mfdf.forward = _df_wrapper

    with torch.no_grad():
        out = model(spec_in, feat_erb, feat_spec)
        out2 = model(spec_in, feat_erb, feat_spec)
    for h in handles:
        h.remove()
    if version != "v1":
        mfdf.forward = _orig_df_forward

    # forward must be deterministic
    for a, b in zip(out, out2):
        if isinstance(a, torch.Tensor) and a.shape == b.shape:
            if not torch.equal(a, b):
                raise RuntimeError(version + ": non-deterministic forward")

    spec_out, mask, lsnr, alpha_out = out

    # Snapshot the padded-time intermediates (observable per-frame I/O keep the DT frames in
    # 0..T-1; the 2 lookahead frames are at the end). We only record the whole encoder output.
    rec2, handles2 = {}, []

    def out_hook2(key):
        def f(_mod, _inp, o):
            rec2[key] = (o[0] if isinstance(o, (tuple, list)) else o).detach()
        return f

    for nm in ("erb_conv0", "erb_conv1", "erb_conv2", "erb_conv3"):
        _, emod = find_submodule(model.enc, nm)
        handles2.append(emod.register_forward_hook(out_hook2("e" + nm[-1])))
    # ERB decoder intermediates (what the lead needs to localise their C++ mismatch).
    _, dgru = find_submodule(model.erb_dec, "emb_gru")
    handles2.append(dgru.register_forward_hook(out_hook2("dec_embd")))
    for nm in ("convt3", "convt2", "convt1"):
        _, dmod = find_submodule(model.erb_dec, nm)
        handles2.append(dmod.register_forward_hook(out_hook2("dec_h" + nm[-1])))
    _, dout = find_submodule(model.erb_dec, "conv0_out")
    handles2.append(dout.register_forward_hook(out_hook2("dec_m")))
    _, c0mod = find_submodule(model.enc, "df_conv0")
    handles2.append(c0mod.register_forward_hook(out_hook2("c0")))
    _, embgru = find_submodule(model.enc, "emb_gru")
    handles2.append(embgru.register_forward_hook(out_hook2("emb")))
    with torch.no_grad():
        model(spec_in, feat_erb, feat_spec)
    for h in handles2:
        h.remove()

    for k, name in (("e0", "e0"), ("e1", "e1"), ("e2", "e2"), ("e3", "e3"), ("emb", "emb"), ("c0", "c0")):
        if not torch.equal(rec2[k] if k != "emb" else rec2["emb"], rec[k]):
            raise RuntimeError(version + ": padded-time capture is not reproducible")

    O = p.df_order
    Fdf = p.nb_df
    dt = next(model.df_dec.parameters()).dtype
    checks = {}
    # alpha: only v1/v2 (DfOp real_unfold) blend; v3 uses the plain multi-frame filter and
    # model.forward returns the coefficient tensor instead of an alpha. We write T zeros so
    # that alpha.npy always exists with a fixed shape, and flag it in meta.json.
    if alpha_out.dim() == 3 and alpha_out.shape[1] == T:
        a_np = alpha_out[0].reshape(T).detach().float()
        checks["alpha_source"] = "model.forward() 4th return value (df_fc_a sigmoid)"
    else:
        a_np = torch.zeros(T)
        checks["alpha_source"] = "none (v3 returns df_coefs as 4th value); zeros written"
    # canonical coefficient tensor: floating [T, F, O*2] with index = order*2 + (0=re, 1=im).
    #   v1/DfDecoderLinear: c.view(B,T,O,2,F) + c0.view(B,T,O,2,F), c0 = df_convp(c0).transpose(1,2)
    #   v2/v3 DfDecoder   : c.view(B,T,F,O*2) + c0.permute(0,2,3,1)
    if version == "v1":
        with torch.no_grad():
            c0t = model.df_dec.df_convp(rec["c0"])  # [B,2O,T,F]
        fc = rec["df_out_raw"].view(1, T, O, 2, Fdf).permute(0, 1, 3, 2, 4)  # [1,T,F,O,2]
        c0f = c0t.view(1, T, O, 2, Fdf).permute(0, 1, 3, 2, 4)
        canon = (fc + c0f).contiguous()  # [1,T,F,O,2]  (matches DfDecoderLinear)
    else:
        fc = rec["df_out_raw"].view(1, T, Fdf, O, 2)  # tanh output, [B,T,F,O,2]
        c0f = rec["df_convp_out"][0].permute(1, 2, 0).contiguous().view(1, T, Fdf, O, 2)
        canon = (fc.to(dt) + c0f.to(dt)).contiguous()  # [1,T,F,O,2]
    flat = canon.reshape(1, T, Fdf, O * 2)  # last axis: order*2 + (re|im)

    # ---- end-to-end arithmetic check, independent of any internal view gymnastics ----
    # Recompute spec_out from (a) the masked spectrum (mask @ erb_inv_fb, whole 0..480 range,
    # exactly like Mask.forward) and (b) the deep filter applied per frame with an explicit
    # ring buffer (one frame at a time, as a streaming port must do). This pins down (i) the
    # temporal padding (df_order-1-lookahead past, lookahead future), (ii) the coefficient
    # layout order*2+re/im and (iii) the alpha-blend.
    mu = mask.matmul(model.mask.erb_inv_fb).unsqueeze(-1)  # [B,1,T,481,1]
    spec_m = (spec_in * mu[:, :, :T]).contiguous().view(T, F, 2).to(dt)  # [T,481,2]
    past = torch.zeros(O - 1 - p.df_lookahead, Fdf, 2, dtype=dt)
    future = torch.zeros(p.df_lookahead, Fdf, 2, dtype=dt)
    buf = torch.cat([past, spec_m[:, :Fdf], future], 0)  # [T+O-1, Fdf, 2] streaming ring
    # IMPORTANT: alpha is NOT applied to the output by v2/v3. v2 builds multiframe.DF
    # (dfop_method=df) and forward() calls df_op(spec, df_coefs) without alpha; v3 likewise.
    # The 4th forward() return value is informational (patching it to 0 or 1 leaves spec_out
    # bit-identical). Only v1 (DfOp "real_unfold") blends: spec_f*a + spec*(1-a).
    wear_alpha = version == "v1"
    a_t = a_np.to(dt)
    out64 = torch.zeros(T, F, 2, dtype=dt)
    for t in range(T):
        seg = buf[t:t + O]  # [O,Fdf,2]
        ct = canon[0, t].contiguous().view(Fdf, O, 2)
        cr = ct[:, :, 0]  # [F,O]
        ci = ct[:, :, 1]
        sr = seg[:, :, 0]  # [O,F]
        si = seg[:, :, 1]
        re = (sr * cr.transpose(0, 1) - si * ci.transpose(0, 1)).sum(0)  # [F]
        im = (si * cr.transpose(0, 1) + sr * ci.transpose(0, 1)).sum(0)
        if wear_alpha:
            s = spec_m[t, :Fdf]
            out64[t, :Fdf, 0] = re * a_t[t] + s[:, 0] * (1 - a_t[t])
            out64[t, :Fdf, 1] = im * a_t[t] + s[:, 1] * (1 - a_t[t])
        else:
            out64[t, :Fdf, 0] = re
            out64[t, :Fdf, 1] = im
        out64[t, Fdf:] = spec_m[t, Fdf:]
    got = spec_out.contiguous().view(T, F, 2).to(dt)
    print("DBG: own recompute err (df bins) %.4g ; vs df_op-INPUT err %.4g ; df_op input vs mask(spec) %.4g" % (
          float((out64[:, :Fdf] - got[:, :Fdf]).abs().max()),
          float((rec["df_in_spec"].contiguous().view(T, F, 2) - got).abs().max()),
          float((rec["df_in_spec"].contiguous().view(T, F, 2) - spec_m).abs().max())))
    end_err = float((out64 - got).abs().max())
    scale = float(got.abs().max())

    if end_err > 2e-6 + 1e-4 * scale:
        raise RuntimeError("%s: streaming DF recompute does not reproduce spec_out (max err %.3g, scale %.3g)" % (version, end_err, scale))
    checks["df_stream_maxabs_err"] = end_err
    coefs_np = np.ascontiguousarray(flat[0].numpy().astype(np.float32))
    emb = rec2["emb"]
    emb = emb[0] if emb.dim() == 3 and emb.shape[0] == 1 else emb.squeeze(0)

    arrays = {
        "input": np.ascontiguousarray(x.astype(np.float32)),
        # The reference calls nn.ConstantPad2d((0,0,-2,2)) before the encoder: the last dl
        # frames are zero and the signal is shifted by dl. feat_erb/feat_spec are written as
        # fed (zero-padded to T+dl), intermediates with T+dl time steps; spec_in/mask/coefs/
        # lsnr/spec_out are the DT frames 0..T-1 exactly as the model sees them.
        "feat_erb": np_tf(rec["enc_feat_erb"]),
        "feat_spec": (np.ascontiguousarray(rec["enc_feat_spec"][0].permute(1, 2, 0).numpy().astype(np.float32))),
        "spec_in": np_tf(spec_in),
        "spec_out": np_tf(spec_out),
        "mask": np_tf(mask),
        "coefs": coefs_np,
        "alpha": np.ascontiguousarray(a_np.numpy().astype(np.float32)),
        "lsnr": np.ascontiguousarray(lsnr.detach()[0].reshape(T).float().numpy()),
        "e0": np_ctf(rec2["e0"]),
        "e1": np_ctf(rec2["e1"]),
        "e2": np_ctf(rec2["e2"]),
        "e3": np_ctf(rec2["e3"]),
        "emb": np.ascontiguousarray(emb.float().numpy()),
        "c0": np_ctf(rec2["c0"]),
    }
    # Decoder taps. SqueezedGRU returns (out, h): take out. dec_m is conv0_out output == mask.
    for key, name in (("dec_embd", "dec_embd"), ("dec_h3", "dec_h3"), ("dec_h2", "dec_h2"),
                      ("dec_h1", "dec_h1"), ("dec_m", "dec_m")):
        t = rec2[key]
        if isinstance(t, (tuple, list)):
            t = t[0]
        if name == "dec_m":
            arrays_tmp_m = np_tf(t)
            if arrays_tmp_m.shape != arrays["mask"].shape:
                arrays[name] = arrays_tmp_m
        elif name == "dec_embd":
            arrays[name] = np.ascontiguousarray(t.detach()[0].float().numpy())
        else:
            arrays[name] = np_ctf(t)
    ctx = dict(p=p, T=T, F=F, norm_alpha=norm_alpha, model_meta=m, checks=checks,
               feat_erb_prepad=erb_np, feat_spec_prepad=fs_np)
    return arrays, ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="+", default=["v1", "v2", "v3"])
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=os.path.join(GOLDEN_ROOT, "model"))
    args = ap.parse_args()

    install_stubs()
    failures = {}
    for v in args.versions:
        try:
            arrays, ctx = run_version(v, args.frames, args.seed)
        except Exception as e:
            import traceback
            traceback.print_exc()
            failures[v] = repr(e)
            continue
        d = os.path.join(args.out, v)
        os.makedirs(d, exist_ok=True)
        for k, a in arrays.items():
            np.save(os.path.join(d, k + ".npy"), np.ascontiguousarray(a, dtype=np.float32))
        print("[%s] wrote %d arrays to %s" % (v, len(arrays), d))
        for k, a in arrays.items():
            print("    %-9s %-16s max|.|=%.5g" % (k, str(a.shape), float(np.abs(a).max())))
    if failures:
        print("failures:", failures)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())