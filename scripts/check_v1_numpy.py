#!/usr/bin/env python3
"""NumPy reference for DeepFilterNet v1, compared against dfn_enhance --dump.

Builds the v1 network from the GGUF weights (convkxf blocks with kernel (2,3),
GroupedGRU with shuffle/add_outputs, GroupedLinear with shuffle, plain linear DF
output) and compares mask / coefs / alpha / lsnr with the C++ engine.
"""

import argparse
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dfn_gguf.gguf_reader import GGUFReader
from gen_golden_frontend import analyze, erb_filterbank, features, norm_alpha, vorbis_window

FFT = 960
HOP = 480
NB_ERB = 32
NB_DF = 96
WIDTHS = [2] * 13 + [5, 5, 7, 7, 8, 10, 12, 13, 15, 18, 20, 24, 28, 31, 37, 42, 50, 56, 67]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class R:
    def __init__(self, path):
        self.r = GGUFReader(path)

    def has(self, n):
        return n in self.r.tensors

    def t(self, n):
        return np.asarray(self.r.dequantized(n), dtype=np.float32)


def dw_conv(x, w, stride_f, pt=None, pr=0):
    F, T, c = x.shape
    kh, kw = w.shape[2], w.shape[3]
    pf = kw // 2
    if pt is None:
        pt = kh - 1
    xp = np.zeros((F + 2 * pf, T + pt + pr, c), dtype=np.float32)
    xp[pf:pf + F, pt:pt + T] = x
    out_f = (F + 2 * pf - kw) // stride_f + 1
    y = np.zeros((out_f, T, c), dtype=np.float32)
    for kk in range(kw):
        for hh in range(kh):
            sl = xp[kk:kk + (out_f - 1) * stride_f + 1:stride_f, hh:hh + T, :]
            y += sl * w[:, 0, hh, kk][None, None, :]
    return y


def pw_conv(x, w, b):
    cout, cin = w.shape[0], w.shape[1]
    return np.einsum("fti,oi->fto", x, w[:, :, 0, 0]) + b[None, None, :]


def convt_v1(x, w, b):
    # ConvTranspose2d(kernel (kh,3), stride (1,2), padding (kh-1,1), outpad (0,1))
    F, T, c = x.shape
    kh = w.shape[2]
    xp = np.zeros((F, T + kh - 1, c), dtype=np.float32)
    xp[:, kh - 1:] = x
    y = np.zeros((2 * F, T, w.shape[0]), dtype=np.float32)
    for jh in range(kh):
        xj = xp[:, kh - 1 - jh:kh - 1 - jh + T, :]
        xn = np.concatenate([xj[1:], np.zeros((1, T, c), dtype=np.float32)], axis=0)
        y[0::2] += xj * w[:, 0, jh, 1][None, None, :]
        y[1::2] += xn * w[:, 0, jh, 0][None, None, :] + xj * w[:, 0, jh, 2][None, None, :]
    if b is not None:
        y += b[None, None, :]
    return y


def conv2d_pad(x, w, b, stride_f=1, groups=1, pad_l=None, pad_r=0):
    F, T, cin = x.shape
    cout, cin_g, kh, kw = w.shape
    if pad_l is None:
        pad_l = kh - 1
    if pad_l < 0:
        x = x[:, -pad_l:, :]
        T = x.shape[1]
        pad_l = 0
    pf = kw // 2
    xp = np.zeros((F + 2 * pf, T + pad_l + pad_r, cin), dtype=np.float32)
    xp[pf:pf + F, pad_l:pad_l + T] = x
    out_f = (F + 2 * pf - kw) // stride_f + 1
    out_t = xp.shape[1] - kh + 1
    y = np.zeros((out_f, out_t, cout), dtype=np.float32)
    oc_g = cout // groups
    for kk in range(kw):
        for hh in range(kh):
            sl = xp[kk:kk + (out_f - 1) * stride_f + 1:stride_f, hh:hh + out_t, :]
            for g in range(groups):
                y[:, :, g * oc_g:(g + 1) * oc_g] += np.einsum(
                    "fti,oi->fto",
                    sl[:, :, g * cin_g:(g + 1) * cin_g],
                    w[g * oc_g:(g + 1) * oc_g, :, hh, kk])
    if b is not None:
        y += b[None, None, :]
    return y

def block(rd, name, x, stride_f=1, transposed=False, relu=True, sig=False, pad_l=None, pad_r=0):
    if rd.has(name + ".dw.weight"):
        w = rd.t(name + ".dw.weight")
        if transposed:
            y = convt_v1(x, w, None)
        elif w.shape[1] == 1 and w.shape[0] == x.shape[2]:
            y = dw_conv(x, w, stride_f, pad_l, pad_r)
        else:
            y = conv2d_pad(x, w, None, stride_f, groups=x.shape[2] // w.shape[1], pad_l=pad_l, pad_r=pad_r)
        y = pw_conv(y, rd.t(name + ".pw.weight"), rd.t(name + ".pw.bias"))
    else:
        w = rd.t(name + ".conv.weight")
        y = conv2d_pad(x, w, rd.t(name + ".conv.bias"), stride_f, groups=x.shape[2] // w.shape[1], pad_l=pad_l, pad_r=pad_r)
    if relu:
        y = np.maximum(y, 0)
    if sig:
        y = sigmoid(y)
    return y


def shuffle(v, groups):
    # out[g*H + h] = in[h + H*g]  (transpose of the (H, G) view)
    T = v.shape[0]
    H = v.shape[1] // groups
    x = v.reshape(T, H, groups)
    return x.transpose(0, 2, 1).reshape(T, -1)


def grouped_linear(rd, prefix, x, groups, do_shuffle=True):
    base = prefix
    for wrap in ("", ".0"):
        if rd.has(prefix + wrap + ".weight") and rd.t(prefix + wrap + ".weight").ndim == 3:
            base = prefix + wrap
    if base != prefix or (rd.has(prefix + ".weight") and rd.t(prefix + ".weight").ndim == 3):
        w = rd.t(base + ".weight")  # [G, out_g, in_g]
        G, a, b = w.shape
        in_g, out_g = b, a
        bias = rd.t(base + ".bias") if rd.has(base + ".bias") else None
        out = np.zeros((x.shape[0], G * out_g), dtype=np.float32)
        for g in range(G):
            out[:, g * out_g:(g + 1) * out_g] = x[:, g * in_g:(g + 1) * in_g] @ w[g].T
            if bias is not None:
                out[:, g * out_g:(g + 1) * out_g] += bias[g]
    else:
        out = None
        list_base = prefix
        if not rd.has(prefix + ".layers.0.weight") and rd.has(prefix + ".0.layers.0.weight"):
            list_base = prefix + ".0"
        for g in range(groups):
            p = list_base + ".layers." + str(g)
            w = rd.t(p + ".weight")
            y = x[:, g * w.shape[1]:(g + 1) * w.shape[1]] @ w.T + rd.t(p + ".bias")
            out = y if out is None else np.concatenate([out, y], axis=1)
    if do_shuffle and groups > 1:
        out = shuffle(out, groups)
    return out


def gru_cell(x, state, wih, whh, bih, bhh):
    H = whh.shape[1]
    gi = wih @ x + bih
    gh = whh @ state + bhh
    r = sigmoid(gi[:H] + gh[:H])
    z = sigmoid(gi[H:2 * H] + gh[H:2 * H])
    n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
    return (1 - z) * n + z * state


def grouped_gru(rd, prefix, x, groups, layers):
    cur = x
    out = None
    in_g = x.shape[1] // groups
    for l in range(layers):
        acc = None
        for g in range(groups):
            p = f"{prefix}.grus.{l}.layers.{g}"
            wih = rd.t(p + ".weight_ih_l0")
            whh = rd.t(p + ".weight_hh_l0")
            bih = rd.t(p + ".bias_ih_l0")
            bhh = rd.t(p + ".bias_hh_l0")
            H = whh.shape[1]
            state = np.zeros(H, dtype=np.float32)
            seq = np.zeros((cur.shape[0], H), dtype=np.float32)
            for t in range(cur.shape[0]):
                state = gru_cell(cur[t, g * in_g:(g + 1) * in_g], state, wih, whh, bih, bhh)
                seq[t] = state
            acc = seq if acc is None else np.concatenate([acc, seq], axis=1)
        if l < layers - 1:
            acc = shuffle(acc, groups)
        out = acc if out is None else out + acc
        cur = acc
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--latency", type=int, default=1920)
    args = ap.parse_args()

    rd = R(args.gguf)
    w = wave.open(args.wav)
    n = w.getnframes()
    x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float64) / 32768.0
    padded = np.concatenate([np.zeros(args.latency), x])
    frames = int(np.ceil(len(padded) / HOP))
    padded = np.concatenate([padded, np.zeros(frames * HOP - len(padded))])
    win = vorbis_window(FFT)
    spec = analyze(padded, win, HOP, frames)
    fb = erb_filterbank(WIDTHS, FFT // 2 + 1)
    alpha_n = norm_alpha(48000, HOP, 1.0)
    feat_erb, feat_spec = features(spec, fb, NB_DF, alpha_n)

    T = frames
    # v1 feeds the features unshifted: the lookahead lives in the per-conv paddings.
    fe = np.asarray(feat_erb, dtype=np.float32)
    fs = np.real(feat_spec).astype(np.float32)
    fs_i = np.imag(feat_spec).astype(np.float32)

    e0 = block(rd, "enc.erb_conv0", fe.T[:, :, None], 1, pad_l=0, pad_r=1)
    e1 = block(rd, "enc.erb_conv1", e0, 2, pad_l=0, pad_r=1)
    e2 = block(rd, "enc.erb_conv2", e1, 2, pad_l=1, pad_r=0)
    e3 = block(rd, "enc.erb_conv3", e2, 1, pad_l=1, pad_r=0)
    c0 = block(rd, "enc.df_conv0", np.stack([fs, fs_i], axis=-1).transpose(1, 0, 2), 1, pad_l=-1, pad_r=2)
    c1 = block(rd, "enc.df_conv1", c0, 2, pad_l=1, pad_r=0)

    def flat(v):
        # v1 encoder flatten: p = c*F + f  [T, C, F] -> [T, C*F]
        F, Tt, C = v.shape
        return v.transpose(1, 2, 0).reshape(Tt, C * F)

    cemb = grouped_linear(rd, "enc.df_fc_emb", flat(c1), 8)
    emb = flat(e3) + cemb
    emb = grouped_gru(rd, "enc.emb_gru", emb, 8, 3)
    wl = rd.t("enc.lsnr_fc.0.weight")
    bl = rd.t("enc.lsnr_fc.0.bias")
    lsnr = sigmoid(emb @ wl.T + bl)[:, 0] * 50 - 15

    embd = np.maximum(grouped_linear(rd, "erb_dec.fc_emb", emb, 8), 0)
    x8 = embd.reshape(T, 64, 8).transpose(2, 0, 1)  # [F=8, T, C=64]
    h3 = block(rd, "erb_dec.conv3p", e3, 1) + x8
    h3 = block(rd, "erb_dec.convt3", h3, 1)
    h2 = block(rd, "erb_dec.conv2p", e2, 1) + h3
    h2 = block(rd, "erb_dec.convt2", h2, 2, transposed=True)
    h1 = block(rd, "erb_dec.conv1p", e1, 1) + h2
    h1 = block(rd, "erb_dec.convt1", h1, 2, transposed=True)
    m = block(rd, "erb_dec.conv0p", e0, 1) + h1
    m = block(rd, "erb_dec.conv0_out", m, 1, relu=False, sig=True)
    mask = m[:, :, 0].T  # [T, nb_erb]

    cdec = grouped_gru(rd, "df_dec.df_gru", emb, 8, 2)
    alpha = sigmoid(cdec @ rd.t("df_dec.df_fc_a.0.weight").T + rd.t("df_dec.df_fc_a.0.bias"))[:, 0]
    coefs_lin = np.tanh(cdec @ rd.t("df_dec.df_fc_out.0.weight").T + rd.t("df_dec.df_fc_out.0.bias"))
    c0p = block(rd, "df_dec.df_convp", c0, 1)
    cf = coefs_lin.reshape(T, 10, 96).transpose(2, 1, 0)  # [96, 10, T]
    coefs = cf + c0p.transpose(0, 2, 1)  # [96, 10, T]

    dump = lambda n: np.fromfile(os.path.join(args.dump, n + ".f32"), dtype=np.float32)
    cpp_mask = np.squeeze(dump("mask").reshape(T, 32))
    cpp_coefs = dump("coefs").reshape(T, 96, 10)
    cpp_alpha = dump("alpha")
    cpp_lsnr = dump("lsnr")
    print("mask  max|diff| %.3e" % np.abs(cpp_mask - mask).max())
    ref_coefs = coefs.transpose(2, 0, 1)  # [T, 96, 10]
    print("coefs max|diff| %.3e" % np.abs(cpp_coefs - ref_coefs).max())
    print("alpha max|diff| %.3e" % np.abs(cpp_alpha - alpha).max())
    print("lsnr  max|diff| %.3e" % np.abs(cpp_lsnr - lsnr).max())
    for nm, ref in (("e0", e0), ("e1", e1), ("c0", c0), ("c1", c1), ("e3", e3), ("cemb", cemb), ("emb", emb)):
        shape = [int(v) for v in open(os.path.join(args.dump, nm + ".shape")).read().split()]
        cpp = np.fromfile(os.path.join(args.dump, nm + ".f32"), dtype=np.float32).reshape(shape, order="F")
        if len(shape) == 3 and shape[2] == 1:
            cpp = cpp[:, :, 0].T  # (features, T) -> (T, features)
        print("%-5s max|diff| %.3e" % (nm, np.abs(cpp - ref).max()))
    print("mask  mean %.5f std %.5f | coefs std %.5f | alpha mean %.5f" %
          (mask.mean(), mask.std(), coefs.std(), alpha.mean()))


if __name__ == "__main__":
    main()