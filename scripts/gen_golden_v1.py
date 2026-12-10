#!/usr/bin/env python3
"""Generate v1 golden vectors for tests/golden/model/v1.

Runs the NumPy reference of the v1 network (scripts/check_v1_numpy.py) on the
deterministic 64-frame test signal and stores tensors in the same layout as the
v2/v3 goldens (npy shape = reversed ggml ne).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_v1_numpy import (NB_DF, NB_ERB, WIDTHS, R, block, conv2d_pad, grouped_gru,
                            grouped_linear, shuffle)
from gen_golden_frontend import analyze, erb_filterbank, features, make_signal, norm_alpha, vorbis_window

FFT = 960
HOP = 480


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="model/gguf/dfn1-f32.gguf")
    ap.add_argument("--out", default="tests/golden/model/v1")
    ap.add_argument("--frames", type=int, default=64)
    args = ap.parse_args()

    rd = R(args.gguf)
    T = args.frames
    x = make_signal(T, HOP, 1234).astype(np.float64)
    win = vorbis_window(FFT)
    spec = analyze(x, win, HOP, T)
    fb = erb_filterbank(WIDTHS, FFT // 2 + 1)
    feat_erb, feat_spec = features(spec, fb, NB_DF, norm_alpha(48000, HOP, 1.0))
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
        F, Tt, C = v.shape
        return v.transpose(1, 2, 0).reshape(Tt, C * F)

    cemb = grouped_linear(rd, "enc.df_fc_emb", flat(c1), 8)
    emb = flat(e3) + cemb
    emb = grouped_gru(rd, "enc.emb_gru", emb, 8, 3)
    lsnr = (lambda e: 1.0 / (1.0 + np.exp(-e)))(emb @ rd.t("enc.lsnr_fc.0.weight").T + rd.t("enc.lsnr_fc.0.bias"))[:, 0] * 50 - 15

    embd = np.maximum(grouped_linear(rd, "erb_dec.fc_emb", emb, 8), 0)
    x8 = embd.reshape(T, 64, 8).transpose(2, 0, 1)
    h3 = block(rd, "erb_dec.conv3p", e3, 1) + x8
    h3 = block(rd, "erb_dec.convt3", h3, 1)
    h2 = block(rd, "erb_dec.conv2p", e2, 1) + h3
    h2 = block(rd, "erb_dec.convt2", h2, 2, transposed=True)
    h1 = block(rd, "erb_dec.conv1p", e1, 1) + h2
    h1 = block(rd, "erb_dec.convt1", h1, 2, transposed=True)
    m = block(rd, "erb_dec.conv0p", e0, 1) + h1
    m = block(rd, "erb_dec.conv0_out", m, 1, relu=False, sig=True)
    mask = m[:, :, 0].T

    cdec = grouped_gru(rd, "df_dec.df_gru", emb, 8, 2)
    alpha = (lambda e: 1.0 / (1.0 + np.exp(-e)))(cdec @ rd.t("df_dec.df_fc_a.0.weight").T + rd.t("df_dec.df_fc_a.0.bias"))[:, 0]
    coefs_lin = np.tanh(cdec @ rd.t("df_dec.df_fc_out.0.weight").T + rd.t("df_dec.df_fc_out.0.bias"))
    c0p = block(rd, "df_dec.df_convp", c0, 1)
    cf = coefs_lin.reshape(T, 10, 96).transpose(2, 1, 0)
    coefs = cf + c0p.transpose(0, 2, 1)  # [96, 10, T]

    os.makedirs(args.out, exist_ok=True)
    def save(name, a):
        np.save(os.path.join(args.out, name + ".npy"), np.ascontiguousarray(a, dtype=np.float32))
    save("feat_erb", fe)
    save("feat_spec", np.stack([fs, fs_i], axis=-1))
    save("e0", e0.transpose(2, 1, 0))   # (C,T,F)
    save("e1", e1.transpose(2, 1, 0))
    save("e2", e2.transpose(2, 1, 0))
    save("e3", e3.transpose(2, 1, 0))
    save("c0", c0.transpose(2, 1, 0))
    save("c1", c1.transpose(2, 1, 0))
    save("emb", emb)
    save("lsnr", lsnr)
    save("mask", mask)
    save("coefs", coefs.transpose(2, 1, 0))  # (T, 10, 96): flat == ggml (96,10,T)
    save("alpha", alpha)
    print("wrote v1 goldens to", args.out, "T =", T)


if __name__ == "__main__":
    main()