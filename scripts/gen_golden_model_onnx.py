#!/usr/bin/env python3
"""Generate golden vectors for the DFN2/DFN3 *network graphs* (M2).

Runs the official ONNX exports (enc/erb_dec/df_dec) shipped in
reference/deepfilternet/models/DeepFilterNet{2,3}_onnx.tar.gz on features
produced by the numpy front end (scripts/gen_golden_frontend.py, i.e. the
same conventions the C++ front end implements and is validated against).

Tarball layout: tmp/export/{enc,erb_dec,df_dec}.onnx + config.ini; the
extracted trees are expected at build/onnx/v2 and build/onnx/v3.

Output layout: tests/golden/model/<version>/*.npy, float32, C order, with the
batch dimension removed and, for feat_spec only, axes reordered to (T, 96, 2)
[real, imag]:

    input     (frames*hop,)  the test signal itself
    feat_erb  (T, 32)        erb features, [1,1,T,32] minus batch
    feat_spec (T, 96, 2)     [1,2,T,96] -> (T, 96, 2), channel 0 = real
    e0        (64, T, 32)    e1 (64, T, 16)   e2/e3 (64, T, 8)
    emb       (T, H)         H = 256 (v2) / 512 (v3)
    lsnr      (T,)
    c0        (64, T, 96)
    mask      (T, 32)        erb_dec 'm'
    coefs     (T, 96, 10)
    alpha     (T,)           df_dec second output ('217' v2 / '235' v3)

meta.json records version, T, H, hashes, per-array shapes and the exact ONNX
input/output names used.

Usage:
    python3 scripts/gen_golden_model_onnx.py [--frames 64] [--seed 1234]
        [--versions v2 v3] [--onnx-dir build/onnx] [--out tests/golden/model]
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, 'scripts'))

from gen_golden_frontend import (  # noqa: E402
    DEFAULT_WIDTHS,
    analyze,
    erb_filterbank,
    features,
    make_signal,
    norm_alpha,
    vorbis_window,
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def make_session(path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(path, sess_options=opts, providers=['CPUExecutionProvider'])


def run(sess, feeds):
    return {o.name: sess.run([o.name], feeds)[0] for o in sess.get_outputs()}


def frontend(frames, hop, seed, nb_erb, nb_df):
    """Exactly the sequence in gen_golden_frontend.main()."""
    fft_size = 2 * 480  # 960, as in the front-end generator's defaults
    sr = 48000
    freq_bins = fft_size // 2 + 1
    assert len(DEFAULT_WIDTHS) == nb_erb and sum(DEFAULT_WIDTHS) == freq_bins
    alpha = norm_alpha(sr, hop, 1.0)
    w = vorbis_window(fft_size)
    fb = erb_filterbank(DEFAULT_WIDTHS, freq_bins)
    x = make_signal(frames, hop, seed)
    spec = analyze(x, w, hop, frames)
    erb, feat = features(spec, fb, nb_df, alpha)
    return x, spec, erb.astype(np.float32), feat, alpha


def gen_version(version, onnx_dir, out_dir, frames, hop, seed, nb_erb, nb_df):
    enc = make_session(os.path.join(onnx_dir, 'enc.onnx'))
    erb_dec = make_session(os.path.join(onnx_dir, 'erb_dec.onnx'))
    df_dec = make_session(os.path.join(onnx_dir, 'df_dec.onnx'))

    x, spec, erb, feat, alpha = frontend(frames, hop, seed, nb_erb, nb_df)
    T = frames

    feat_erb_in = erb[None, None, :, :].astype(np.float32)                    # [1,1,T,32]
    # [T,96,2] -> [1,2,T,96]; the batch axis is added before the channel stack
    feat_spec_in = np.stack([feat.real, feat.imag], axis=-1)[None].transpose(0, 3, 1, 2)
    feat_spec_in = np.ascontiguousarray(feat_spec_in.astype(np.float32))

    enc_names = {i.name for i in enc.get_inputs()}
    assert enc_names == {'feat_erb', 'feat_spec'}, enc_names
    enc_out = run(enc, {'feat_erb': feat_erb_in, 'feat_spec': feat_spec_in})
    for name in ('e0', 'e1', 'e2', 'e3', 'emb', 'c0', 'lsnr'):
        assert name in enc_out, (version, 'missing enc output', name, list(enc_out))

    emb = enc_out['emb']                                                      # [1,T,H]
    H = emb.shape[-1]

    erb_names = [i.name for i in erb_dec.get_inputs()]
    assert erb_names == ['emb', 'e3', 'e2', 'e1', 'e0'], erb_names
    erb_out = run(erb_dec, {n: enc_out[n] for n in erb_names})
    assert 'm' in erb_out, list(erb_out)

    df_names = [i.name for i in df_dec.get_inputs()]
    assert df_names == ['emb', 'c0'], df_names
    df_out = run(df_dec, {'emb': enc_out['emb'], 'c0': enc_out['c0']})
    df_out_names = [o.name for o in df_dec.get_outputs()]
    assert df_out_names[0] == 'coefs', df_out_names
    assert len(df_out_names) == 2, df_out_names
    alpha_name = df_out_names[1]

    def squeeze(a):
        assert a.shape[0] == 1, a.shape
        return np.ascontiguousarray(a[0].astype(np.float32))

    arrays = {
        'input': np.ascontiguousarray(x.astype(np.float32)),
        'feat_erb': np.ascontiguousarray(feat_erb_in[0, 0].astype(np.float32)),
        'feat_spec': np.ascontiguousarray(np.transpose(feat_spec_in[0], (1, 2, 0)).astype(np.float32)),
        'e0': squeeze(enc_out['e0']),
        'e1': squeeze(enc_out['e1']),
        'e2': squeeze(enc_out['e2']),
        'e3': squeeze(enc_out['e3']),
        'emb': squeeze(enc_out['emb']),
        'lsnr': squeeze(enc_out['lsnr'])[:, 0],
        'c0': squeeze(enc_out['c0']),
        'mask': squeeze(erb_out['m'])[0],
        'coefs': squeeze(df_out['coefs']),
        'alpha': squeeze(df_out[alpha_name])[:, 0],
    }
    arrays['lsnr'] = np.ascontiguousarray(arrays['lsnr'])
    arrays['alpha'] = np.ascontiguousarray(arrays['alpha'])

    expected = {
        'input': (frames * hop,),
        'feat_erb': (T, nb_erb),
        'feat_spec': (T, nb_df, 2),
        'e0': (64, T, 32),
        'e1': (64, T, 16),
        'e2': (64, T, 8),
        'e3': (64, T, 8),
        'emb': (T, H),
        'lsnr': (T,),
        'c0': (64, T, nb_df),
        'mask': (T, nb_erb),
        'coefs': (T, nb_df, 10),
        'alpha': (T,),
    }
    for name, shape in expected.items():
        assert arrays[name].shape == shape, (version, name, arrays[name].shape, shape)
        assert arrays[name].dtype == np.float32, (version, name, arrays[name].dtype)
        assert np.isfinite(arrays[name]).all(), (version, name, 'non-finite')

    os.makedirs(out_dir, exist_ok=True)
    files = {}
    for name in expected:
        path = os.path.join(out_dir, name + '.npy')
        np.save(path, np.ascontiguousarray(arrays[name]))
        files[name] = {
            'shape': list(arrays[name].shape),
            'dtype': 'float32',
            'sha256': sha256_file(path),
            'nbytes': int(arrays[name].nbytes),
            'min': float(arrays[name].min()),
            'max': float(arrays[name].max()),
        }

    graph_sha = {l: sha256_file(os.path.join(onnx_dir, l + '.onnx'))
                 for l in ('enc', 'erb_dec', 'df_dec')}

    meta = {
        'version': version,
        'model': 'deepfilternet' + version[1:],
        'frames': T,
        'T': T,
        'H': int(H),
        'hop_size': hop,
        'fft_size': 960,
        'sample_rate': 48000,
        'nb_erb': nb_erb,
        'nb_df': nb_df,
        'df_order': 10 // 2,
        'norm_alpha': alpha,
        'signal_seed': seed,
        'layers': ['enc', 'erb_dec', 'df_dec'],
        'onnx_files': {
            l: {
                'file': os.path.relpath(os.path.join(onnx_dir, l + '.onnx'), REPO_ROOT),
                'sha256': sha256_file(os.path.join(onnx_dir, l + '.onnx')),
                'inputs': [{'name': i.name,
                            'shape': [d if isinstance(d, (int, str)) else None for d in i.shape]}
                           for i in sess_inputs(l, onnx_dir)],
                'outputs': [{'name': o.name,
                             'shape': [d if isinstance(d, (int, str)) else None for d in o.shape]}
                            for o in sess_outputs(l, onnx_dir)],
            }
            for l in ('enc', 'erb_dec', 'df_dec')
        },
        'onnx_inputs': {
            'enc': list(enc_names),
            'erb_dec': erb_names,
            'df_dec': df_names,
        },
        'onnx_outputs': {
            'enc': [o.name for o in enc.get_outputs()],
            'erb_dec': [o.name for o in erb_dec.get_outputs()],
            'df_dec': df_out_names,
        },
        'alpha_output_name': alpha_name,
        'feat_spec_layout': '[1,2,T,96] (real, imag) -> (T, 96, 2)',
        'batch_removed': True,
        'note': 'arrays are C order; ggml ne = reversed(npy shape)',
        'files': files,
        'graph_sha256': graph_sha,
    }
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2, sort_keys=True)

    return arrays, meta


_SESS = {}


def _sess(layer, onnx_dir):
    key = (layer, onnx_dir)
    if key not in _SESS:
        _SESS[key] = make_session(os.path.join(onnx_dir, layer + '.onnx'))
    return _SESS[key]


def sess_inputs(layer, onnx_dir):
    return _sess(layer, onnx_dir).get_inputs()


def sess_outputs(layer, onnx_dir):
    return _sess(layer, onnx_dir).get_outputs()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx-dir', default=os.path.join(REPO_ROOT, 'build', 'onnx'))
    ap.add_argument('--out', default=os.path.join(REPO_ROOT, 'tests', 'golden', 'model'))
    ap.add_argument('--versions', nargs='+', default=['v2', 'v3'])
    ap.add_argument('--frames', type=int, default=64)
    ap.add_argument('--hop-size', type=int, default=480)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--nb-erb', type=int, default=32)
    ap.add_argument('--nb-df', type=int, default=96)
    args = ap.parse_args()

    for version in args.versions:
        onnx_dir = os.path.join(args.onnx_dir, version)
        for layer in ('enc', 'erb_dec', 'df_dec'):
            path = os.path.join(onnx_dir, layer + '.onnx')
            if not os.path.isfile(path):
                raise SystemExit(
                    f'missing {path}; extract the tarball first, e.g.\n'
                    f'  tar xzf reference/deepfilternet/models/DeepFilterNet{version[1:]}_onnx.tar.gz '
                    f'-C build/onnx/{version} --strip-components=2 tmp/export')
        arrays, meta = gen_version(version, onnx_dir, os.path.join(args.out, version),
                                   args.frames, args.hop_size, args.seed,
                                   args.nb_erb, args.nb_df)
        print(f'[{version}] H={meta["H"]} T={meta["T"]} alpha_output={meta["alpha_output_name"]}')
        print(f'  {"array":10s} {"shape":16s} {"min":>12s} {"max":>12s}')
        for name in sorted(arrays):
            a = arrays[name]
            print(f'  {name:10s} {str(a.shape):16s} {a.min():12.5g} {a.max():12.5g}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
