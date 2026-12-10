#!/usr/bin/env python3
"""NumPy reference decoder built from the GGUF weights.

Mirrors df/modules.py semantics (Conv2dNormAct, ConvTranspose2dNormAct,
SqueezedGRU, GroupedLinearEinsum) and compares against the raw tensors dumped
by tests/test_graph with DFN_DUMP_DIR.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dfn_gguf.gguf_reader import GGUFReader


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Reader:
    def __init__(self, path):
        self.r = GGUFReader(path)

    def has(self, name):
        return name in self.r.tensors

    def t(self, name):
        return np.asarray(self.r.dequantized(name), dtype=np.float32)


def conv2d(x, w, b, stride_f=1, groups=1):
    # x [F,T,Cin]; w [Cout, Cin/groups, kh, kw] -> [Fout, T, Cout]
    F, T, cin = x.shape
    cout, cin_g, kh, kw = w.shape
    pf = kw // 2
    pt = kh - 1
    xp = np.zeros((F + 2 * pf, T + pt, cin), dtype=np.float32)
    xp[pf:pf + F, pt:pt + T] = x
    out_f = (F + 2 * pf - kw) // stride_f + 1
    y = np.zeros((out_f, T, cout), dtype=np.float32)
    oc_g = cout // groups
    for kk in range(kw):
        for hh in range(kh):
            sl = xp[kk:kk + (out_f - 1) * stride_f + 1:stride_f, hh:hh + T, :]
            for g in range(groups):
                y[:, :, g * oc_g:(g + 1) * oc_g] += np.einsum(
                    "fti,oi->fto",
                    sl[:, :, g * cin_g:(g + 1) * cin_g],
                    w[g * oc_g:(g + 1) * oc_g, :, hh, kk])
    if b is not None:
        y += b[None, None, :]
    return y


def conv_transpose_dw(x, w, b):
    # kernel (1,3), stride (1,2), padding (0,1), output_padding (0,1)
    F, T, c = x.shape
    cout = w.shape[0]
    xp = np.zeros((F + 2, T, c), dtype=np.float32)
    xp[1:-1] = x
    y = np.zeros((2 * F, T, cout), dtype=np.float32)
    for f in range(F):
        y[2 * f] = xp[f + 1] * w[:, 0, 0, 1][None, :]
        y[2 * f + 1] = xp[f + 2] * w[:, 0, 0, 0][None, :] + xp[f + 1] * w[:, 0, 0, 2][None, :]
    if b is not None:
        y += b[None, None, :]
    return y


def dw_conv(x, w, stride_f):
    # depthwise: w [C,1,kh,kw], x [F,T,C]
    F, T, c = x.shape
    kh, kw = w.shape[2], w.shape[3]
    pf = kw // 2
    pt = kh - 1
    xp = np.zeros((F + 2 * pf, T + pt, c), dtype=np.float32)
    xp[pf:pf + F, pt:pt + T] = x
    out_f = (F + 2 * pf - kw) // stride_f + 1
    y = np.zeros((out_f, T, c), dtype=np.float32)
    for kk in range(kw):
        for hh in range(kh):
            sl = xp[kk:kk + (out_f - 1) * stride_f + 1:stride_f, hh:hh + T, :]
            y += sl * w[:, 0, hh, kk][None, None, :]
    return y


def block(rd, name, x, stride_f=1, relu=True, sig=False):
    if rd.has(name + ".dw.weight"):
        w = rd.t(name + ".dw.weight")
        if w.shape[1] == 1 and w.shape[0] == x.shape[2]:
            y = dw_conv(x, w, stride_f)
        else:
            y = conv2d(x, w, None, stride_f, groups=x.shape[2] // w.shape[1])
        y = conv2d(y, rd.t(name + ".pw.weight"), rd.t(name + ".pw.bias"), 1, 1)
    else:
        w = rd.t(name + ".conv.weight")
        y = conv2d(x, w, rd.t(name + ".conv.bias"), stride_f, groups=x.shape[2] // w.shape[1])
    if relu:
        y = np.maximum(y, 0)
    if sig:
        y = sigmoid(y)
    return y


def convt_block(rd, name, x):
    y = conv_transpose_dw(x, rd.t(name + ".dw.weight"), None)
    y = conv2d(y, rd.t(name + ".pw.weight"), rd.t(name + ".pw.bias"), 1, 1)
    return np.maximum(y, 0)


def grouped_linear(rd, name, x):
    w = rd.t(name + ".weight")
    G, out_g, in_g = w.shape
    bias = rd.t(name + ".bias") if rd.has(name + ".bias") else None
    out = np.zeros((x.shape[0], G * out_g), dtype=np.float32)
    for g in range(G):
        out[:, g * out_g:(g + 1) * out_g] = x[:, g * in_g:(g + 1) * in_g] @ w[g].T
        if bias is not None:
            out[:, g * out_g:(g + 1) * out_g] += bias[g]
    return out


def squeeze_gru(rd, prefix, x):
    h = np.maximum(grouped_linear(rd, prefix + ".linear_in.0", x), 0)
    layers = 2 if rd.has(prefix + ".gru.weight_ih_l1") else 1
    for l in range(layers):
        p = prefix + ".gru"
        wih = rd.t(p + ".weight_ih_l" + str(l))
        whh = rd.t(p + ".weight_hh_l" + str(l))
        bih = rd.t(p + ".bias_ih_l" + str(l))
        bhh = rd.t(p + ".bias_hh_l" + str(l))
        H = whh.shape[1]
        state = np.zeros(H, dtype=np.float32)
        seq = np.zeros((h.shape[0], H), dtype=np.float32)
        for ti in range(h.shape[0]):
            gi = wih @ h[ti] + bih
            gh = whh @ state + bhh
            r = sigmoid(gi[:H] + gh[:H])
            z = sigmoid(gi[H:2 * H] + gh[H:2 * H])
            n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
            state = (1 - z) * n + z * state
            seq[ti] = state
        h = seq
    if rd.has(prefix + ".linear_out.0.weight"):
        h = np.maximum(grouped_linear(rd, prefix + ".linear_out.0", h), 0)
    return h


def load_dump(d, name):
    p = os.path.join(d, name + ".f32")
    if not os.path.exists(p):
        return None
    shape = [int(v) for v in open(os.path.join(d, name + ".shape")).read().split()]
    return np.fromfile(p, dtype=np.float32).reshape(shape, order="F")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--dump", required=True)
    args = ap.parse_args()

    rd = Reader(args.gguf)
    g = lambda n: np.load(os.path.join(args.golden, n + ".npy"))
    e0, e1, e2, e3 = g("e0").transpose(2, 1, 0), g("e1").transpose(2, 1, 0), g("e2").transpose(2, 1, 0), g("e3").transpose(2, 1, 0)
    emb = g("emb")
    embd = squeeze_gru(rd, "erb_dec.emb_gru", emb)
    x8 = embd.reshape(embd.shape[0], 8, 64).transpose(1, 0, 2)
    conv3p = block(rd, "erb_dec.conv3p", e3)
    h3 = conv3p + x8
    h3 = block(rd, "erb_dec.convt3", h3)
    h2 = block(rd, "erb_dec.conv2p", e2) + h3
    h2 = convt_block(rd, "erb_dec.convt2", h2)
    h1 = block(rd, "erb_dec.conv1p", e1) + h2
    h1 = convt_block(rd, "erb_dec.convt1", h1)
    m = block(rd, "erb_dec.conv0p", e0) + h1
    m = block(rd, "erb_dec.conv0_out", m, relu=False, sig=True)
    mask = m[:, :, 0]  # [F, T]

    # deep filter decoder
    cdec = squeeze_gru(rd, "df_dec.df_gru", emb)
    if rd.has("df_dec.df_skip.weight"):
        cdec = cdec + grouped_linear(rd, "df_dec.df_skip", emb)
    logits = grouped_linear(rd, "df_dec.df_out.0", cdec) if rd.has("df_dec.df_out.0.weight") else None
    if logits is None:
        w = rd.t("df_dec.df_fc_out.0.weight")
        logits = cdec @ w.T + rd.t("df_dec.df_fc_out.0.bias")
    coefs_lin = np.tanh(logits)
    c0p = block(rd, "df_dec.df_convp", g("c0").transpose(2, 1, 0))
    o = 10
    if rd.has("df_dec.df_out.0.weight"):
        cf = coefs_lin.reshape(coefs_lin.shape[0], 96, o).transpose(2, 1, 0)  # [O,96,T]
        coefs = cf + c0p.transpose(2, 0, 1)
    else:
        cf = coefs_lin.reshape(coefs_lin.shape[0], o, 96).transpose(2, 1, 0)  # [96,O,T]
        coefs = cf + c0p.transpose(0, 2, 1)
    alpha = None
    if rd.has("df_dec.df_fc_a.0.weight"):
        alpha = sigmoid(cdec @ rd.t("df_dec.df_fc_a.0.weight").T + rd.t("df_dec.df_fc_a.0.bias"))[:, 0]

    def stats(a):
        return "mean %.6f std %.6f min %.6f max %.6f" % (a.mean(), a.std(), a.min(), a.max())

    print("numpy mask  ", stats(mask.T))
    d = load_dump(args.dump, "mask")
    if d is not None:
        cpp_mask = np.squeeze(d).T
        print("cpp   mask  ", stats(cpp_mask))
        print("mask max|diff| = %.3e" % np.abs(cpp_mask - mask.T).max())
        np.save(os.path.join(args.golden, "mask_ref.npy"), np.ascontiguousarray(mask.T, dtype=np.float32))
    for name, val in (("dec_embd", embd), ("h3", h3), ("h2", h2), ("h1", h1)):
        d = load_dump(args.dump, name)
        if d is None:
            continue
        d = np.squeeze(d)
        if name == "dec_embd":
            d = d.T
        print("%-9s maxdiff %.3e" % (name, np.abs(d.reshape(-1) - val.reshape(-1)).max()))
    d = load_dump(args.dump, "coefs")
    if d is not None:
        d = np.squeeze(d)  # ggml (O,96,T)
        print("coefs     maxdiff %.3e" % np.abs(d - coefs).max())
        np.save(os.path.join(args.golden, "coefs_ref.npy"), np.ascontiguousarray(coefs.transpose(2, 1, 0), dtype=np.float32))
    d = load_dump(args.dump, "alpha")
    if d is not None and alpha is not None:
        print("alpha     maxdiff %.3e" % np.abs(np.squeeze(d) - alpha).max())
        np.save(os.path.join(args.golden, "alpha_ref.npy"), np.ascontiguousarray(alpha, dtype=np.float32))

if __name__ == "__main__":
    main()