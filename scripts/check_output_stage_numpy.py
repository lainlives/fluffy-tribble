#!/usr/bin/env python3
"""NumPy check of the mask + deep-filter output stage against dfn_enhance dumps.

Recomputes the enhanced spectra from the dumped input spectra, ERB mask and deep
filter coefficients (documented libDF semantics) and compares them with the
engineer's own spec_out dump.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dfn_gguf.gguf_reader import GGUFReader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--alpha", action="store_true")
    ap.add_argument("--df-masked", action="store_true")
    ap.add_argument("--lookahead", type=int, default=2)
    args = ap.parse_args()

    rd = GGUFReader(args.gguf)
    inv = np.asarray(rd.dequantized("feat.erb_inv_fb"), dtype=np.float64)  # [nb_erb][freq_bins]
    cfg = rd.fields if hasattr(rd, "fields") else {}
    T = args.frames
    bins = inv.shape[1]
    nb_erb = inv.shape[0]

    spec_in = np.fromfile(os.path.join(args.dump, "spec_in.f32"), dtype=np.float32).reshape(T, bins, 2)
    spec_out = np.fromfile(os.path.join(args.dump, "spec_out.f32"), dtype=np.float32).reshape(T, bins, 2)
    mask = np.fromfile(os.path.join(args.dump, "mask.f32"), dtype=np.float32).reshape(T, nb_erb)
    coefs = np.fromfile(os.path.join(args.dump, "coefs.f32"), dtype=np.float32).reshape(T, 96, 10)

    mask_full = mask @ inv                      # [T, bins]
    masked = spec_in * mask_full[:, :, None]

    order, look, nb_df = 5, args.lookahead, 96
    df_src = masked if args.df_masked else spec_in
    df = np.zeros((T, nb_df, 2), dtype=np.float64)
    for o in range(order):
        for t in range(T):
            tt = t - (order - 1 - look) + o
            if tt < 0 or tt >= T:
                continue
            wr = coefs[t, :, o * 2 + 0]
            wi = coefs[t, :, o * 2 + 1]
            s = df_src[tt, :nb_df]
            df[t, :, 0] += s[:, 0] * wr - s[:, 1] * wi
            df[t, :, 1] += s[:, 0] * wi + s[:, 1] * wr
    out = masked.copy()
    alpha_path = os.path.join(args.dump, "alpha.f32")
    if args.alpha and os.path.exists(alpha_path):
        alpha = np.fromfile(alpha_path, dtype=np.float32).reshape(T)[:, None, None]
        out[:, :nb_df, :] = alpha * df + (1.0 - alpha) * masked[:, :nb_df, :]
    else:
        out[:, :nb_df, :] = df
    d = np.abs(out - spec_out)
    print("frames %d, bins %d" % (T, bins))
    print("enhanced spectrum max|diff| = %.3e (peak %.3e)" % (d.max(), np.abs(spec_out).max()))
    print("  df bins  [0,96)  max|diff| = %.3e" % d[:, :nb_df, :].max())
    print("  erb bins [96,481) max|diff| = %.3e" % d[:, nb_df:, :].max())
    print("masked-only  max|diff| = %.3e" % np.abs(masked - spec_out).max())


if __name__ == "__main__":
    main()