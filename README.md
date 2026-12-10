# audio-filter

DeepFilterNet 1/2/3 in C++ on top of [ggml](https://github.com/ggml-org/ggml),
packaged as a real-time VST3 noise suppression plugin with an ImGui + OpenGL
editor that draws inside the host-provided window.

**Status: model tooling, engine (v1/v2/v3), offline CLI and the VST3 plug-in are done; the editor is in progress.**
See [docs/PLAN.md](docs/PLAN.md) for the implementation plan and
[docs/GGUF_FORMAT.md](docs/GGUF_FORMAT.md) for the model file contract.

## What works today

* `scripts/convert_dfn.py` converts the official PyTorch checkpoints into GGUF
  models (`f32`, `f16`, `bf16`, `q8_0`, `q4_1`).
* The converter folds BatchNorm into convolutions, canonicalises grouped linear
  layouts and densifies grouped convolutions, so the runtime only needs dense
  convolution, depthwise convolution and matmul.
* `scripts/test_gguf_roundtrip.py` validates the GGUF writer against the
  upstream `gguf` Python package.
* `scripts/verify_against_onnx.py` proves the conversion: the v2 and v3 weights
  match the official `enc/erb_dec/df_dec.onnx` initializers bit-exactly (BN
  folding, grouped layouts, GRU gate order).
* `tools/gguf_check` loads a produced file with the **vendored ggml**, verifies
  all tensors and metadata, dequantizes (bit-identical to the Python side) and
  runs a quantized matmul.
* M1 C++ front end: Vorbis STFT/ISTFT, ERB and unit-norm features, all matching
  the numpy reference to <2e-7 relative (`docs/M1.md`), plus ggml wrappers for
  matmul, depthwise 1x3 convolution and a PyTorch-compatible GRU step.
* M2/M3: the full network in one ggml graph for v1, v2 and v3 - v3 matches the
  official ONNX exports to <= 1.6e-6, v1/v2 match independent NumPy ports; the
  mask + deep filter output stage is validated to 1e-10 against NumPy
  (`docs/M2.md`, `docs/M3.md`).
* M4: a real-time streaming engine (one hop in, one hop out, allocation-free)
  whose output matches the offline pipeline to 4e-5 (`docs/M4.md`).
* M5: the VST3 plug-in - SDK validator 47/47, `pluginval --strictness-level 5`
  SUCCESS, 1920 samples of reported latency at 48 kHz (`docs/M5.md`).

## Model artifacts

Generated into `model/gguf/` (gitignored):

| file | size | notes |
| --- | --- | --- |
| `dfn1-f32.gguf` | 7.25 MB | DeepFilterNet v1, reference |
| `dfn1-f16.gguf` | 3.64 MB | 61 dB SNR vs f32 |
| `dfn1-bf16.gguf` | 3.73 MB | |
| `dfn1-q8_0.gguf` | 2.13 MB | 8-bit matmuls |
| `dfn1-q4_1.gguf` | 1.39 MB | 4-bit matmuls |
| `dfn2-f32.gguf` | 9.36 MB | DeepFilterNet2, reference |
| `dfn2-f16.gguf` | 4.68 MB | embedded in the plug-in |
| `dfn2-bf16.gguf` | 4.76 MB | |
| `dfn2-q8_0.gguf` | 2.64 MB | |
| `dfn2-q4_1.gguf` | 1.66 MB | |
| `dfn3-f32.gguf` | 8.67 MB | DeepFilterNet3, reference |
| `dfn3-f16.gguf` | 4.34 MB | |
| `dfn3-bf16.gguf` | 4.42 MB | |
| `dfn3-q8_0.gguf` | 2.49 MB | |
| `dfn3-q4_1.gguf` | 1.59 MB | |

## Demo

`tests/audio/` holds two public-domain LJ Speech recordings (`LJ025-0076`,
`LJ037-0171`) and two versions of `LJ037-0171` with injected noise. The CLI
enhances them and the script reports the SNR against the clean original:

```bash
python3 scripts/eval_demo.py --gguf model/gguf/dfn3-q8_0.gguf
```

| file | in SNR | out SNR | gain |
| --- | --- | --- | --- |
| `LJ037-0171-noise-easy.wav` | -4.2 dB | 11.1 dB | +15.4 dB |
| `LJ037-0171-noise-hard.wav` | -13.8 dB | -4.7 dB | +9.1 dB |

Enhanced files are written to `build/demo/`. The clean originals are 22.05 kHz
16-bit while the noisy versions are 48 kHz (mono float32, stereo float32), so the
script resamples the clean signal and mixes down before measuring.

## Converting the models

Requirements: Python 3.10+, `numpy`, and `torch` (only for reading checkpoints).

```bash
# put the checkpoints in model/DeepFilterNet{,2,3}/ (config.ini + weights)
python3 scripts/convert_dfn.py --all --dtype bf16 q8_0 q4_1

# inspect what a conversion would contain
python3 scripts/convert_dfn.py --model model/DeepFilterNet3 --list
```

## Building and testing the engine (M1)

```bash
python3 scripts/fetch_models.py            # GGUF models from Hugging Face
cmake -S . -B build/m1 -DCMAKE_BUILD_TYPE=Release
cmake --build build/m1 -j
ctest --test-dir build/m1 --output-on-failure
```

The golden vectors under `tests/golden/` are committed; regenerate them with
`scripts/gen_golden_frontend.py` and `scripts/gen_golden_ops.py` only when the
conventions change. The build prefers mold, then lld, then the default linker,
and vendors `ggml` and `pocketfft`.

## Building the plug-in

```bash
cmake -S . -B build/p -DCMAKE_BUILD_TYPE=Release -DDFN_BUILD_ENGINE=ON -DDFN_BUILD_VST3=ON
cmake --build build/p --target dfn_effect
# result: build/p/VST3/Release/dfn_effect.vst3
```

The DeepFilterNet2 f16 model is embedded at build time (`scripts/gen_model_blob.py`);
without `model/gguf/dfn2-f16.gguf` the build embeds a stub and the plug-in passes
audio through. Mono is the default bus layout, stereo is accepted and mixed down to the
mono engine. The editor (Linux: X11 + ImGui/OpenGL, `docs/M6.md`) shows the model,
latency and LSNR meters; elsewhere the plug-in runs without a GUI.

`ctest` includes `vst3_pluginval` (when `pluginval` is on `PATH`) and `editor` (on
Linux with a display).

`.github/workflows/ci.yml` builds and tests on Linux (Ninja, Xvfb) and Windows (MSVC),
fetches all 15 published GGUF models with `scripts/fetch_models.py` before configuring
so the plug-in embeds the real f16 model, and uploads the `.vst3` bundle plus the
`dfn_enhance` CLI as `actions/upload-artifact` artifacts for each platform.

## Verifying a GGUF with ggml

```bash
cmake -S tools/gguf_check -B build/gguf_check -DCMAKE_BUILD_TYPE=Release
cmake --build build/gguf_check -j
LD_LIBRARY_PATH=build/gguf_check/src:build/gguf_check/src/ggml-cpu:build/gguf_check/src/ggml \
  ./build/gguf_check/gguf_check model/gguf/dfn3-q4_1.gguf
```

The checker prints the metadata, the tensor type histogram, dequantization
checksums and the max error of a quantized matmul against an f32 reference.

## Layout

```
ggml/ vst3/ plugl/ imgui/ r8brain-free-src/   git submodules
third_party/pocketfft/      vendored FFT
src/dfn/                    FFT, front end, ggml op wrappers
tests/                      golden vectors and CTest targets
model/                       official checkpoints and generated gguf files (gitignored)
reference/                   official DeepFilterNet, audio.cpp, DeepFilterNet2 (gitignored)
docs/                        plan, model format, research notes
scripts/                     converter, quantizers, inspection tools
tools/                       C++ utilities (gguf_check)
```

## Licensing

The DeepFilterNet models are Apache-2.0; the reference code is MIT/Apache-2.0.
This repository ships no model weights; generated `.gguf` files live in the
gitignored `model/` directory.