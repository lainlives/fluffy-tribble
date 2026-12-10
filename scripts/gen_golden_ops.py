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