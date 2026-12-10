# audio-filter

DeepFilterNet 1/2/3 in C++ on top of [ggml](https://github.com/ggml-org/ggml),
packaged as a real-time VST3 noise suppression plugin with an ImGui + OpenGL
editor that draws inside the host-provided window.

**Status: model tooling complete, engine and plugin in progress.**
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

## Model artifacts

Generated into `model/gguf/` (gitignored):

| file | size | notes |
| --- | --- | --- |
| `dfn1-bf16.gguf` | 3.73 MB | DeepFilterNet v1 |
| `dfn1-q8_0.gguf` | 2.13 MB | 8-bit matmuls |
| `dfn1-q4_1.gguf` | 1.39 MB | 4-bit matmuls |
| `dfn2-bf16.gguf` | 4.76 MB | DeepFilterNet2 |
| `dfn2-q8_0.gguf` | 2.64 MB | |
| `dfn2-q4_1.gguf` | 1.66 MB | |
| `dfn3-bf16.gguf` | 4.42 MB | DeepFilterNet3 |
| `dfn3-q8_0.gguf` | 2.49 MB | |
| `dfn3-q4_1.gguf` | 1.59 MB | |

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