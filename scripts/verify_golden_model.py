#!/usr/bin/env python3
"""Reload every tests/golden/model/<version>/*.npy and check it.

Checks: header dtype is little-endian float32, C order (no fortran flag), shape
matches the expected layout, all values finite, meta.json hash/shape agree and
the file list is complete. Prints a short table per version.

Usage:
    python3 scripts/verify_golden_model.py [--dir tests/golden/model]
"""

import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXPECTED = {
    'input': ('frames*hop',),
    'feat_erb': ('T', 'nb_erb'),
    'feat_spec': ('T', 'nb_df', '2'),
    'e0': ('64', 'T', '32'),
    'e1': ('64', 'T', '16'),
    'e2': ('64', 'T', '8'),
    'e3': ('64', 'T', '8'),
    'emb': ('T', 'H'),
    'lsnr': ('T',),
    'c0': ('64', 'T', 'nb_df'),
    'mask': ('T', 'nb_erb'),
    'coefs': ('T', 'nb_df', '10'),
    'alpha': ('T',),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_header(path):
    """Parse the numpy header the same way tests/npy.h does."""
    with open(path, 'rb') as f:
        blob = f.read(4096)
    assert blob[:6] == b'\x93NUMPY', path
    major = blob[6]
    if major == 1:
        hlen, off = blob[8] | (blob[9] << 8), 10
    else:
        hlen, off = int.from_bytes(blob[8:12], 'little'), 12
    return blob[off:off + hlen].decode('latin1')


def expected_shape(name, meta):
    A = {
        'frames*hop': meta['frames'] * meta['hop_size'],
        'T': meta['T'],
        'H': meta['H'],
        'nb_erb': meta['nb_erb'],
        'nb_df': meta['nb_df'],
    }
    return tuple(A.get(t, int(t) if re.fullmatch(r'\d+', t) else None) for t in EXPECTED[name])


def check_version(vdir):
    with open(os.path.join(vdir, 'meta.json')) as f:
        meta = json.load(f)
    rows = []
    ok = True
    for name, tmpl in EXPECTED.items():
        path = os.path.join(vdir, name + '.npy')
        if not os.path.isfile(path):
            print(f'  MISSING {path}')
            ok = False
            continue
        header = read_header(path)
        assert '<f4' in header, (path, header)
        assert 'True' not in header, ('fortran order', path)
        arr = np.load(path)
        want = expected_shape(name, meta)
        f_meta = meta['files'][name]
        checks = {
            'dtype': arr.dtype == np.float32,
            'c-order': arr.flags['C_CONTIGUOUS'],
            'shape': arr.shape == want,
            'finite': bool(np.isfinite(arr).all()),
            'hash': sha256_file(path) == f_meta['sha256'],
            'meta-shape': tuple(f_meta['shape']) == arr.shape,
        }
        bad = [k for k, v in checks.items() if not v]
        if bad:
            ok = False
        rows.append((name, arr.shape, arr.dtype, arr.min(), arr.max(), 'OK' if not bad else 'FAIL ' + ','.join(bad),
                     tmpl))
    extra = {f[:-4] for f in os.listdir(vdir) if f.endswith('.npy')} - set(EXPECTED)
    if extra:
        ok = False
        print(f'  UNEXPECTED arrays: {sorted(extra)}')
    print(f'[{meta["version"]}] model={meta["model"]} T={meta["T"]} H={meta["H"]} '
          f'alpha_out={meta["alpha_output_name"]} graphs_sha_ok='
          f'{[l for l in meta["graph_sha256"] if os.path.isfile(os.path.join(REPO_ROOT, meta["onnx_files"][l]["file"]))]}')
    print(f'  {"array":10s} {"npy shape":16s} {"ggml ne":20s} {"dtype":8s} {"min":>12s} {"max":>12s}  status')
    for name, shape, dtype, lo, hi, status, tmpl in rows:
        ne = '[' + ','.join(str(s) for s in reversed(shape)) + ']'
        print(f'  {name:10s} {str(shape):16s} {ne:20s} {str(dtype):8s} {lo:12.5g} {hi:12.5g}  {status}')
    print()
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=os.path.join(REPO_ROOT, 'tests', 'golden', 'model'))
    ap.add_argument('--versions', nargs='+', default=['v2', 'v3'])
    args = ap.parse_args()
    os.chdir(REPO_ROOT)
    ok = True
    for version in args.versions:
        ok &= check_version(os.path.join(args.dir, version))
    print('all golden model vectors OK' if ok else 'FAILURES')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
