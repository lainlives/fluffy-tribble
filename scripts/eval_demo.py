#!/usr/bin/env python3
"""Enhance the demo recordings and report the SNR improvement against the clean
LJ Speech originals (public domain)."""

import argparse
import os
import subprocess
import wave

import numpy as np


def read_wav(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise SystemExit("not a wav file: " + path)
    pos = 12
    fmt = None
    payload = None
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = int.from_bytes(data[pos + 4:pos + 8], "little")
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt " :
            fmt = body
        elif cid == b"data":
            payload = body
        pos += 8 + size + (size & 1)
    if fmt is None or payload is None:
        raise SystemExit("incomplete wav: " + path)
    tag = int.from_bytes(fmt[0:2], "little")
    channels = int.from_bytes(fmt[2:4], "little")
    sample_rate = int.from_bytes(fmt[4:8], "little")
    bits = int.from_bytes(fmt[14:16], "little")
    if tag == 1 and bits == 16:
        x = np.frombuffer(payload, dtype="<i2").astype(np.float64) / 32768.0
    elif tag == 3 and bits == 32:
        x = np.frombuffer(payload, dtype="<f4").astype(np.float64)
    elif tag == 1 and bits == 32:
        x = np.frombuffer(payload, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise SystemExit("unsupported wav format tag=%d bits=%d in %s" % (tag, bits, path))
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    return x, sample_rate


def resample(x, sr_in, sr_out):
    """Band-limited resampling by zero padding / truncating the spectrum."""
    if sr_in == sr_out:
        return x
    n_in = len(x)
    n_out = int(round(n_in * sr_out / sr_in))
    spec = np.fft.rfft(x)
    n_bins_in = len(spec)
    n_bins_out = n_out // 2 + 1
    out = np.zeros(n_bins_out, dtype=complex)
    k = min(n_bins_in, n_bins_out)
    out[:k] = spec[:k]
    # scale for the different lengths
    y = np.fft.irfft(out, n_out) * (n_out / n_in)
    return y


def snr_db(ref, x):
    n = min(len(ref), len(x))
    ref = ref[:n]
    x = x[:n]
    sig = float((ref * ref).sum())
    err = float(((x - ref) ** 2).sum())
    if err <= 0.0:
        return 200.0
    return 10.0 * np.log10(sig / err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/m1/src/app/dfn_enhance")
    ap.add_argument("--gguf", default="model/gguf/dfn3-q8_0.gguf")
    ap.add_argument("--audio-dir", default="tests/audio")
    ap.add_argument("--out-dir", default="build/demo")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cases = [
        ("LJ037-0171.wav", "LJ037-0171-noise-easy.wav"),
        ("LJ037-0171.wav", "LJ037-0171-noise-hard.wav"),
    ]
    print("%-28s %9s %9s %8s" % ("file", "in SNR", "out SNR", "gain"))
    for clean_name, noisy_name in cases:
        clean, sr_clean = read_wav(os.path.join(args.audio_dir, clean_name))
        noisy_path = os.path.join(args.audio_dir, noisy_name)
        noisy, sr_noisy = read_wav(noisy_path)
        clean = resample(clean, sr_clean, sr_noisy)
        out_path = os.path.join(args.out_dir, os.path.basename(noisy_name).replace("-noise", "-enhanced"))
        subprocess.run([args.bin, args.gguf, noisy_path, out_path, "--bits", "32"], check=True,
                       stdout=subprocess.DEVNULL)
        enhanced, _ = read_wav(out_path)
        a = snr_db(clean, noisy)
        b = snr_db(clean, enhanced)
        print("%-28s %8.1f  %8.1f  %+7.1f" % (os.path.basename(noisy_name), a, b, b - a))
    print("\nenhanced files in", args.out_dir)


if __name__ == "__main__":
    main()