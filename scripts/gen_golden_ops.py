#!/usr/bin/env python3
"""Golden vectors for the ggml op wrappers (M1).

Covers the three primitives the DFN graph is built from:
  * 2-D matmul with a [K, M] weight and a [K, 1] activation
  * depthwise 1x3 convolution along the frequency axis, zero padded
  * one PyTorch-compatible GRU step (linear_before_reset semantics)
"""

import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def gru_step(w_ih, w_hh, b_ih, b_hh, x, h):
    """PyTorch nn.GRU step: gates are (r, z, n) and only n is reset-gated."""
    gi = w_ih @ x + b_ih
    gh = w_hh @ h + b_hh
    hid = h.size
    ir, iz, in_ = gi[:hid], gi[hid:2 * hid], gi[2 * hid:]
    hr, hz, hn = gh[:hid], gh[hid:2 * hid], gh[2 * hid:]
    r = sigmoid(ir + hr)
    z = sigmoid(iz + hz)
    n = np.tanh(in_ + r * hn)
    return (1.0 - z) * n + z * h


def dw_conv_1x3(w, x):
    """w: [C, 3] taps, x: [F, C] -> y[f] = sum_k w[:,k]*x[f-1+k], zero padded."""
    f, c = x.shape
    padded = np.zeros((f + 2, c), dtype=x.dtype)
    padded[1:-1] = x
    y = np.zeros_like(x)
    for k in range(3):
        y += w[:, k][None, :] * padded[k:k + f, :]
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "tests", "golden", "ops"))
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    def save(name, arr):
        np.save(os.path.join(args.out, name + ".npy"), np.ascontiguousarray(arr.astype(np.float32)))

    # Arrays are saved so that the C-order memory layout matches the ggml
    # tensor layout (ggml ne0 is the fastest axis, i.e. the LAST numpy axis).

    # matmul: ggml w ne=(k, m), x ne=(k, 1)
    k, m = 6, 4
    w = rng.standard_normal((m, k)) * 0.5   # [out, in]
    x = rng.standard_normal(k)
    save("mm_w", w)
    save("mm_x", x)
    save("mm_y", w @ x)

    # depthwise conv: ggml w ne=(3, C), x/y ne=(F, C)
    f, c = 16, 3
    dw = rng.standard_normal((c, 3)) * 0.5  # [channel, tap]
    dx = rng.standard_normal((f, c))
    save("dw_w", dw)
    save("dw_x", dx.T)
    save("dw_y", dw_conv_1x3(dw, dx).T)

    # 4-D depthwise conv used by the encoder: w ne=(3,1,1,C), x ne=(F,T,C)
    f4, t4, c4 = 8, 3, 2
    w4 = rng.standard_normal((c4, 1, 1, 3)) * 0.5
    x4 = rng.standard_normal((f4, t4, c4))
    pad4 = np.zeros((f4 + 2, t4, c4))
    pad4[1:-1] = x4
    out_f = (f4 + 2 - 3) // 2 + 1
    y4 = np.zeros((out_f, t4, c4))
    for o in range(out_f):
        for k in range(3):
            y4[o] += pad4[o * 2 + k] * w4[:, 0, 0, k][None, :]
    save("dw4_w", w4)
    save("dw4_x", x4.transpose(2, 1, 0))
    save("dw4_y", y4.transpose(2, 1, 0))

    # transposed depthwise conv (kernel 3, stride 2, padding 1, output_padding 1)
    c5, f5, t5 = 3, 5, 2
    wt = rng.standard_normal((c5, 1, 1, 3)) * 0.5
    xt = rng.standard_normal((f5, t5, c5))
    xp5 = np.zeros((f5 + 2, t5, c5))
    xp5[1:-1] = xt
    yt = np.zeros((2 * f5, t5, c5))
    for f in range(f5):
        yt[2 * f] = xp5[f + 1] * wt[:, 0, 0, 1][None, :]
        yt[2 * f + 1] = xp5[f + 2] * wt[:, 0, 0, 0][None, :] + xp5[f + 1] * wt[:, 0, 0, 2][None, :]
    save("convt_w", wt)
    save("convt_x", xt.transpose(2, 1, 0))
    save("convt_y", yt.transpose(2, 1, 0))

    # pointwise convolution
    cout_pw, f_pw, t_pw, cin_pw = 4, 3, 2, 3
    wp = rng.standard_normal((cout_pw, cin_pw, 1, 1)) * 0.5
    bp = rng.standard_normal(cout_pw)
    x_pw = rng.standard_normal((f_pw, t_pw, cin_pw))
    y_pw = np.einsum("fti,oi->fto", x_pw, wp[:, :, 0, 0]) + bp[None, None, :]
    save("pw_w", wp)
    save("pw_b", bp)
    save("pw_x", x_pw.transpose(2, 1, 0))
    save("pw_y", y_pw.transpose(2, 1, 0))

    # GRU step
    hid, inp = 8, 5
    w_ih = rng.standard_normal((3 * hid, inp)) * 0.4
    w_hh = rng.standard_normal((3 * hid, hid)) * 0.4
    b_ih = rng.standard_normal(3 * hid) * 0.1
    b_hh = rng.standard_normal(3 * hid) * 0.1
    gx = rng.standard_normal(inp)
    gh = rng.standard_normal(hid) * 0.3
    save("gru_w_ih", w_ih)
    save("gru_w_hh", w_hh)
    save("gru_b_ih", b_ih)
    save("gru_b_hh", b_hh)
    save("gru_x", gx)
    save("gru_h", gh)
    save("gru_h_next", gru_step(w_ih, w_hh, b_ih, b_hh, gx, gh))

    print(f"wrote op vectors to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())