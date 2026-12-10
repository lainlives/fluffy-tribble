#!/usr/bin/env python3
"""Generate golden vectors for the C++ front end (M1).

Implements the libDF analysis/synthesis + feature extraction in numpy and
writes plain .npy files into tests/golden/. The C++ tests load exactly these
files, so this script is the specification of the front end.

Conventions (see docs/PLAN.md section 6):

    window   w[i] = sin(pi/2 * sin^2(pi*(i+0.5)/fft_size))
    analysis buf = [previous hop, current hop] * w ; X = rfft(buf) / fft_size
    synthesis    y = irfft_unscaled(X) * w ; out = y[:hop] + mem ; mem = y[hop:]
    ERB      10*log10(band mean |X|^2 + 1e-10), then exponential mean removal /40
    complex  X[:nb_df] / sqrt(state), state = |X|(1-a) + state*a
    alpha    exp(-hop/(sr*tau)) rounded up to the first value < 1

Usage:
    python3 scripts/gen_golden_frontend.py [--out tests/golden] [--frames 64]
"""

import argparse
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WIDTHS = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                  5, 5, 7, 7, 8, 10, 12, 13, 15, 18, 20, 24, 28, 31, 37, 42, 50, 56, 67]


def vorbis_window(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float64)
    w = np.sin(0.5 * np.pi * np.sin(np.pi * (i + 0.5) / n) ** 2)
    return w.astype(np.float32)


def norm_alpha(sample_rate: int, hop: int, tau: float) -> float:
    """Same rounding loop as df/utils.py:get_norm_alpha."""
    a_ = float(np.exp(-(hop / sample_rate) / tau))
    precision = 3
    a = 1.0
    while a >= 1.0:
        a = round(a_, precision)
        precision += 1
    return a


def erb_filterbank(widths, freq_bins: int) -> np.ndarray:
    assert sum(widths) == freq_bins, (sum(widths), freq_bins)
    fb = np.zeros((freq_bins, len(widths)), dtype=np.float64)
    b = 0
    for i, w in enumerate(widths):
        fb[b:b + w, i] = 1.0
        b += w
    fb /= fb.sum(axis=0, keepdims=True)
    return fb.astype(np.float32)


def make_signal(frames: int, hop: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = frames * hop
    t = np.arange(n, dtype=np.float64) / 48000.0
    # chirp 80 Hz .. 7 kHz plus a little noise and a DC-free floor
    f0, f1 = 80.0, 7000.0
    chirp = 0.35 * np.sin(2 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t * t / (n / 48000.0)))
    tone = 0.2 * np.sin(2 * np.pi * 440.0 * t + 0.3)
    noise = 0.02 * rng.standard_normal(n)
    x = chirp + tone + noise
    return x.astype(np.float32)


def analyze(x: np.ndarray, w: np.ndarray, hop: int, frames: int):
    n = w.size
    ana = np.zeros(n - hop, dtype=np.float64)
    spec = np.zeros((frames, n // 2 + 1), dtype=np.complex128)
    for t in range(frames):
        cur = x[t * hop:(t + 1) * hop].astype(np.float64)
        buf = np.concatenate([ana, cur]) * w.astype(np.float64)
        spec[t] = np.fft.rfft(buf) / n
        ana = cur
    return spec


def features(spec: np.ndarray, fb: np.ndarray, nb_df: int, alpha: float):
    frames = spec.shape[0]
    power = np.abs(spec) ** 2
    e_db = 10.0 * np.log10(power @ fb.astype(np.float64) + 1e-10)
    mean_state = np.linspace(-60.0, -90.0, fb.shape[1])
    erb = np.zeros_like(e_db)
    for t in range(frames):
        mean_state = e_db[t] * (1.0 - alpha) + mean_state * alpha
        erb[t] = (e_db[t] - mean_state) / 40.0

    unit_state = np.linspace(0.001, 0.0001, nb_df)
    feat = np.zeros((frames, nb_df), dtype=np.complex128)
    for t in range(frames):
        x = spec[t, :nb_df]
        unit_state = np.abs(x) * (1.0 - alpha) + unit_state * alpha
        feat[t] = x / np.sqrt(unit_state)
    return erb, feat


def synthesize(spec: np.ndarray, w: np.ndarray, hop: int, frames: int) -> np.ndarray:
    n = w.size
    w64 = w.astype(np.float64)
    mem = np.zeros(n - hop, dtype=np.float64)
    out = np.zeros(frames * hop, dtype=np.float64)
    for t in range(frames):
        y = np.fft.irfft(spec[t] * n, n) * w64
        out[t * hop:(t + 1) * hop] = y[:hop] + mem
        mem = y[hop:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "tests", "golden"))
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--fft-size", type=int, default=960)
    ap.add_argument("--hop-size", type=int, default=480)
    ap.add_argument("--sample-rate", type=int, default=48000)
    ap.add_argument("--nb-erb", type=int, default=32)
    ap.add_argument("--nb-df", type=int, default=96)
    ap.add_argument("--norm-tau", type=float, default=1.0)
    ap.add_argument("--save-spec", action="store_true", default=True)
    args = ap.parse_args()

    freq_bins = args.fft_size // 2 + 1
    widths = DEFAULT_WIDTHS
    if len(widths) != args.nb_erb or sum(widths) != freq_bins:
        raise SystemExit("ERB widths do not match the requested sizes")

    alpha = norm_alpha(args.sample_rate, args.hop_size, args.norm_tau)
    w = vorbis_window(args.fft_size)
    fb = erb_filterbank(widths, freq_bins)
    x = make_signal(args.frames, args.hop_size, args.seed)

    spec = analyze(x, w, args.hop_size, args.frames)
    erb, feat = features(spec, fb, args.nb_df, alpha)
    synth = synthesize(spec, w, args.hop_size, args.frames)

    os.makedirs(args.out, exist_ok=True)

    def save(name, arr):
        np.save(os.path.join(args.out, name + ".npy"), np.ascontiguousarray(arr))

    save("window", w)
    save("input", x)
    save("erb_fb", fb)
    save("spec_re", spec.real.astype(np.float32))
    save("spec_im", spec.imag.astype(np.float32))
    save("erb", erb.astype(np.float32))
    save("feat_re", feat.real.astype(np.float32))
    save("feat_im", feat.imag.astype(np.float32))
    save("synth", synth.astype(np.float32))

    meta = {
        "frame_count": args.frames,
        "fft_size": args.fft_size,
        "hop_size": args.hop_size,
        "sample_rate": args.sample_rate,
        "nb_erb": args.nb_erb,
        "nb_df": args.nb_df,
        "freq_bins": freq_bins,
        "norm_tau": args.norm_tau,
        "alpha": alpha,
        "wnorm": 1.0 / args.fft_size,
        "erb_widths": widths,
        "vorbis_cola": float(np.abs((w[:args.hop_size].astype(np.float64) ** 2
                                    + w[args.hop_size:].astype(np.float64) ** 2) - 1.0).max()),
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)

    print(f"wrote {args.frames} frames to {args.out}")
    print(f"  alpha={alpha} wnorm={meta['wnorm']:.9f} cola_err={meta['vorbis_cola']:.3g}")
    print(f"  spectrum |X| max={np.abs(spec).max():.6g} erb range=[{erb.min():.4g},{erb.max():.4g}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())