# DeepFilterNet on ggml: implementation plan

Status: living document. Owner: audio-filter. Last updated 2026-12-09.

## 1. What this project is

A real-time noise suppression audio effect, packaged as a VST3 plugin, that runs
DeepFilterNet **1, 2 and 3** in C++ on top of ggml. The neural network weights
are exported from the official PyTorch checkpoints into a single GGUF file per
model, with `bf16`, `q8_0` and `q4_1` storage variants. The plugin UI is Dear
ImGui rendered with OpenGL into a window supplied by the VST3 host.

Repo layout today:

```
ggml/        submodule, tensor library + CPU backend + GGUF reader
vst3/        submodule, Steinberg VST3 SDK
plugl/       submodule, pugl (portable window/GL/event library)
imgui/       submodule, Dear ImGui
model/       the three official checkpoints (gitignored)
reference/   official DeepFilterNet repo, audio.cpp, DeepFilterNet2 (gitignored)
scripts/     Python: GGUF writer, quantizers, converter, model inspection
tools/       C++: small utilities (gguf_check today, engine later)
docs/        this plan, GGUF format contract, research notes
```

## 2. Current state (what already works)

| piece | state | notes |
| --- | --- | --- |
| GGUF v3 writer | done | `scripts/dfn_gguf/gguf_writer.py`, no third-party deps |
| ggml quantizers (`bf16`, `q8_0`, `q4_1`) | done | bit-identical to ggml reference quantizers |
| Checkpoint -> canonical tensors | done | BN folding, grouped-linear layout, grouped-conv densification |
| Model conversion | done | 3 models x 3 presets in `model/gguf/` |
| ggml interop | verified | `tools/gguf_check` loads every file with the vendored ggml, dequantizes bit-identically and runs a quantized matmul |
| ONNX parity | verified | converted v2/v3 weights match the shipped `enc/erb_dec/df_dec.onnx` initializers bit-exactly (only the ERB filterbank constants are not in the NN graphs) |
| C++ engine | not started | this plan |
| VST3 plugin | not started | this plan |

Artifacts (all load in ggml, validated on 2026-12-09):

| model | bf16 | q8_0 | q4_1 |
| --- | --- | --- | --- |
| DeepFilterNet (v1) | 3.73 MB | 2.13 MB | 1.39 MB |
| DeepFilterNet2 (v2) | 4.76 MB | 2.64 MB | 1.66 MB |
| DeepFilterNet3 (v3) | 4.42 MB | 2.49 MB | 1.59 MB |

The exact tensor contract is in [GGUF_FORMAT.md](GGUF_FORMAT.md). Regenerate with:

```bash
python3 scripts/convert_dfn.py --all --dtype bf16 q8_0 q4_1
```

## 3. Objectives and non-goals

Objectives

* Real-time, low-latency mono enhancement at 48 kHz in a VST3 effect.
* One engine, three model versions (v1/v2/v3), selected by the GGUF metadata.
* CPU only for the first release (x86-64 AVX2 baseline, ARM64 NEON later),
  with quantized weights so the plugin stays small and cache friendly.
* Reproducible cross-builds: Windows x86_64 (primary), Linux x86_64 (dev/CI),
  macOS arm64/x86_64 (stretch).
* Plugin editor: ImGui over OpenGL inside the host-provided view.

Non-goals for v1.0

* Training or fine-tuning.
* GPU backends (the graph is tiny; CPU is enough).
* Multi-channel arrays as one model pass (channels are processed independently).
* ARA, sidechain-driven models, or multi-band variants.

## 4. Key decisions

| # | decision | rationale |
| --- | --- | --- |
| D1 | Stream **one STFT frame per model execution**, graph shape fixed at build time | simplest correct streaming; 2.3 M params/frame is cheap; avoids rebuilding graphs (audio.cpp rebuilds per block length and cannot carry state) |
| D2 | Keep model **state outside the ggml graph** where it is cheap (feature rings, spectrum rings) and inside it where it is a tensor (GRU `h`) | fewer graph nodes, no dynamic shapes |
| D3 | Do **all matmuls through ggml** (`ggml_mul_mat`, grouped by slicing 2-D views); do tiny elementwise/conv work with small hand-written loops or ggml ops | ggml gives quantized AVX2/NEON kernels; DFN channel counts (10/32/64/96/256/512) are small |
| D4 | Deep filter applied to the **noisy** spectrum, mask applied to the remaining bins, **no alpha blend** for v2/v3 (v1 uses alpha) | matches the official realtime path in `libDF/src/tract.rs`, not the training-time blend used by audio.cpp |
| D5 | Total lookahead = `conv_lookahead + df_lookahead - 1` frames (3 for v2/v3, 2 for v1) on top of the 480-sample STFT delay | matches libDF; gives 1920 samples (40 ms) at 48 kHz for v2/v3 |
| D6 | Internal processing rate is **48 kHz**; hosts at other rates are resampled | the models are 48 kHz only; this keeps one code path |
| D7 | VST3 = separate `AudioEffect` processor + `EditController` with an `IPlugView` editor, single shared engine object | widest host compatibility; supports latency reporting and parameter automation |
| D8 | Editor = own child native window + plugin-owned GL context (WGL/GLX/NSOpenGL); pugl only for the standalone preview app | pugl can parent a foreign HWND, but it brings its own event/timer runtime (duplicating the host's) and is meson-only; the raw path is ~150 lines per platform and gives full control of WM_PAINT/redraw |
| D9 | One CMake superproject; mingw-w64 toolchain file for Windows; static runtime | single build entry point, no MSVC dependency for CI |

## 5. Repository layout after the port

```
CMakeLists.txt                 superproject (options: DFN_BUILD_ENGINE, DFN_BUILD_VST3, DFN_BUILD_TESTS)
cmake/toolchain-mingw64.cmake  cross-compile settings
src/
  dfn/
    model.h/.cpp               GGUF -> tensor binder, version/config validation
    ops.h/.cpp                 conv2d, depthwise, transposed-depthwise, grouped matmul, GRU in ggml
    features.h/.cpp            STFT/ISTFT, Vorbis window, ERB filterbank, feature normalization
    engine.h/.cpp              DfnEngine: reset/process/latency/meters, per-frame graph
    resample.h/.cpp            48 kHz conversion (polyphase)
    realtime.h                 lock-free ring buffers, atomics, denormal guards
  plugin/
    plugin_entry.cpp           factory, module info
    processor.h/.cpp           AudioEffect, latency, bus layout, params plumbing
    controller.h/.cpp          EditController, parameter definitions, state
    editor_view.h/.cpp         IPlugView: attach/size/frame, pugl + ImGui lifecycle
    ui/                        ImGui panels (meters, model info, controls)
  app/
    standalone.cpp             offline/streaming CLI for testing (wav in/out)
tools/gguf_check/              done
tests/
  unit/                        ops vs numpy, feature vs libDF, gguf round-trip
  golden/                     expected vectors and reference audio
scripts/                       done (converter, quantizer, inventory)
```

## 6. Signal front end (must match libDF exactly)

All of this is implemented in `reference/deepfilternet/libDF/src/lib.rs`; the numbers
below are the ones the shipped models were trained with (48 kHz, `fft_size=960`,
`hop_size=480`, `nb_erb=32`, `nb_df=96`, `norm_tau=1`).

**Analysis**

* Window: Vorbis, `w[i] = sin(pi/2 * sin^2(pi*(i + 0.5) / 480))`, `i = 0..959`.
* Frame: previous 480 samples followed by the current 480 samples; rFFT of 960
  samples; multiply the 481 complex bins by `wnorm = 1/960`.
* ERB features: `E_b = (1/width_b) * sum_{f in band b} |X_f|^2`, then
  `10*log10(E_b + 1e-10)`, then exponential mean removal
  `s_b = E_b*(1-alpha) + s_b*alpha; feat_b = (E_b - s_b)/40` with
  `alpha = exp(-hop/(sr*tau)) = exp(-0.01) -> 0.99` (the Python helper rounds up
  until the value is < 1), initial `s_b = linspace(-60, -90, 32)`.
* Complex features: `X_f, f < 96`; unit norm
  `s_f = |X_f|*(1-alpha) + s_f*alpha; feat_f = X_f / sqrt(s_f)`,
  initial `s_f = linspace(0.001, 0.0001, 96)`. Real and imaginary parts become
  the two input channels of the encoder.
* Both feature vectors are the *only* inputs to the network.

**Synthesis**

* iFFT of the enhanced 481 bins (Hermitian symmetry implied), apply the same
  Vorbis window, overlap-add with the previous frame, emit 480 samples.
* The Vorbis window with 50% overlap and `wnorm = 1/(N^2/(2*hop))` keeps the
  analysis/synthesis pair gain-normalised; do not add extra scaling.

**Mask application**

* The ERB mask is 32 gains; expand to 481 bins with `feat.erb_inv_fb`
  (constant gain inside each band, `mask @ erb_inv_fb`).
* The deep filter covers bins `0..95`; bins `96..480` use the ERB mask.
* v1 blends the deep-filter result with the input spectrum using the `alpha`
  head (`spec_f*alpha + spec*(1-alpha)`); v2/v3 overwrite the first 96 bins.
* Optional post filter (Valin): `m = |spec_e|/(|spec|+eps)`, clamped to [eps,1],
  `pf = (1+beta)/(1 + beta*(m/m_sin)^2)`, `m_sin = m*sin(pi*m/2)`; `beta=0.02`.
* Attenuation limit parameter: `mask = clamp(mask, 10^(-att_db/20))` before the
  inverse filterbank (identical to the reference `Mask.forward(atten_lim)`).

## 7. Neural graph in ggml

### 7.1 Execution model

One model execution per STFT frame. All shapes are fixed at load time, so the
ggml graph is built once per model instance and reused; only the input tensors
are refreshed. State that survives frames:

| state | shape | owner |
| --- | --- | --- |
| analysis memory (previous hop) | 480 f32 | front end |
| synthesis overlap buffer | 480 f32 | front end |
| ERB mean-norm state | 32 f32 | front end |
| unit-norm state | 96 f32 | front end |
| ERB feature ring (3 frames) | 3 x 32 | graph input |
| complex feature ring (3 frames, re/im) | 3 x 2 x 96 | graph input |
| GRU hidden states | 1x256 (enc), 2x256 (erb dec), 2x256 (df dec) | graph tensors |
| `c0` pathway ring (5 frames) | 5 x 64 x 96 | graph input |
| deep-filter spectrum ring (`df_order` frames + lookahead) | 6 x 96 complex | output stage |

Frame pipeline (v2/v3):

1. Front end produces `feat_erb[t]` and `feat_spec[t]`, pushes them into rings.
2. The model consumes the ring for the *delayed* frame `t - lookahead`, where
   `lookahead = conv_lookahead + df_lookahead - 1` (3 frames for v2/v3, 2 for v1).
3. Encoder computes `e0..e3`, `c0`, `c1`, `emb`, `lsnr`.
4. ERB decoder computes the 32-band mask.
5. DF decoder computes the 5 complex taps for the first 96 bins.
6. Output stage applies mask + deep filter to the spectrum of frame `t - lookahead`
   and feeds the reciprocal stage of the STFT.

### 7.2 Version differences the graph builder must handle

| | v1 | v2 | v3 |
| --- | --- | --- | --- |
| encoder GRU | grouped GRU, 8 groups of hidden 64, shuffle, sum of layer outputs | single 256-wide GRU over 1024 inputs | single 256-wide GRU over 512 inputs, plus a 512 output projection |
| ERB decoder GRU | grouped GRU, 8 groups x 2 layers, shuffle, summed layer outputs | 2-layer 256-wide GRU + 512 linear out | 2-layer 256-wide GRU + 512 linear out + grouped skip |
| DF decoder | 2-layer grouped GRU + `df_fc_out` linear(512->960) + conv pathway + alpha | 2-layer 256 GRU + grouped linear(256->960) + conv pathway | same as v2 + `df_skip` grouped linear |
| deep filter | `DfOp` with alpha blending | `MF.DF`, overwrite | `MF.DF`, overwrite |
| conv kernels | (2,3) time x freq | (1,3) | (1,3) |

Because v1 uses grouped GRUs, its graph has 8 independent GRUs per layer; the
weight names (`*.grus.<g>.layers.<l>.weight_ih_l0`) identify them directly.

### 7.3 ggml op mapping

| DFN op | ggml implementation |
| --- | --- |
| linear / pointwise conv | `ggml_mul_mat` with the stored `(in, out)` matrix |
| grouped linear | loop over groups, `ggml_view_2d` slice of the `(in/G, out/G, G)` tensor, `ggml_mul_mat` each |
| GRU | 2 `ggml_mul_mat` per layer (`ih`, `hh`), add biases, split into `r,z,n`, `h = (1-z)*(tanh(n) ... )` with `ggml_sigmoid`/`ggml_tanh` |
| dense conv (1-2 input channels, 3x3) | `ggml_conv_2d` |
| depthwise conv along freq | `ggml_pad` + 3 shifted `ggml_view_4d` + `ggml_mul` + `ggml_add`, or `ggml_conv_2d_dw` (CPU supports the im2col variant; the `_direct` op is not implemented on CPU) |
| transposed depthwise conv (freq x2) | split into even/odd outputs: even = `w[1]*x`, odd = `w[0]*x[f+1] + w[2]*x[f]`, interleave with `ggml_view_3d` + `ggml_permute` + `ggml_cont`; or a host-side fused kernel |
| ReLU / sigmoid / tanh | `ggml_relu`, `ggml_sigmoid`, `ggml_tanh` |
| concat (enc_concat) | `ggml_concat(..., 0)` on the feature axis |
| mask expansion / inverse ERB | `ggml_mul_mat` with `feat.erb_inv_fb` (481x32) or a broadcast `ggml_mul` + `ggml_sum_rows` |

If a block turns out awkward in ggml, the fallback is a **host-side stage**: keep
the tensors as ggml tensors, compute the stage with plain f32 C++ into `t->data`,
and start a new `ggml_backend_graph_compute` after it. The network is 2.3 M
parameters, so a few staged segments per frame cost microseconds and remove all
shape gymnastics from the critical path.

### 7.4 Memory and compute budget

* Weights: 1.4-4.8 MB (GGUF, quantized presets).
* Activations: the largest tensors are `c1` (64x48), `emb` (256), the `c0` ring
  (5x64x96 = 30 k f32) and the ERB decoder skips; total graph arena well under
  8 MB. Allocate one `ggml_context` of 16-32 MB per engine instance.
* MACs per frame (v2): roughly 2.0 GFLOP/s at 100 frames/s, i.e. ~10-20% of one
  core with AVX2 f32, less with `q8_0`. The GRU matmuls dominate.

## 8. Engine API and real-time constraints

```cpp
namespace dfn {

struct EngineConfig {
    std::string model_path;   // .gguf
    int sample_rate = 48000;  // host rate; 48k is native
    bool run_erb = true;      // ERB mask stage
    bool run_df = true;       // deep filter stage
    bool post_filter = false;
    float atten_lim_db = 0.f; // 0 = no limit
};

class Engine {
public:
    static std::unique_ptr<Engine> create(const EngineConfig&, std::string* err);
    void reset();
    // Interleaved or per-channel, any block size; allocation-free.
    void process(const float* in, float* out, int n_frames, int n_channels);
    int latency_samples() const;   // 1920 @48k for v2/v3; v1 measured in M3
    // meters for the UI (atomics, single writer = audio thread)
    float lsnr_db() const;
    float gain_db() const;
    const ModelInfo& info() const;
};

} // namespace dfn
```

Real-time rules:

* No heap allocation, no locks, no logging, no file IO inside `process()`.
* Everything preallocated in `create()`; `reset()` only memsets.
* Flush denormals (FTZ/DAZ) on x86 in the audio thread entry.
* Sample-rate conversion happens before the engine: 44.1/88.2/96 kHz hosts are
  resampled to 48 kHz with a polyphase FIR (Kaiser-windowed sinc, e.g. 32 taps,
  256 phases), latency reported to the host accordingly.
* The engine is single-threaded. Do not spawn workers per block; if a worker is
  used later, it must be a fixed thread with a lock-free queue.
* Host block sizes are arbitrary: keep a 480-sample accumulator and a 1920-sample
  output delay line, and always emit exactly as many samples as consumed.

Latency accounting (48 kHz): the reference implementation reports 40 ms =
1920 samples for v2/v3, decomposed as 480 (frame completion) + 2 x 480 (deep
filter lookahead) + 480 (inverse STFT overlap-add). The engine must derive its
own value from the lookahead bookkeeping verified in M1/M2 and report exactly
that to the host. v1 (`df_lookahead=1`) is expected to be shorter; measure it in
M3 rather than assuming. Add resampler latency when the host runs at another rate.

## 9. VST3 plugin

### 9.1 Components

* **Processor** (`Steinberg::Vst::AudioEffect`): owns the DSP engine, reports
  latency, handles `setActive`, `setProcessing`, `setupProcessing`,
  `process()` (32- and 64-bit float buses), parameter changes and state.
* **Controller** (`EditController`): parameter definitions, `createView()`,
  `setComponentState()`, `setState()/getState()`.
* **View** (`IPlugView`, derived from `CPluginView`): `attached(parent, type)`,
  `getSize`, `onSize`, `setFrame`, `removed()`; DPI handling goes through the
  separate `IPlugViewContentScaleSupport` interface obtained with `queryInterface`
  (it is not part of `IPlugView`).
* Both are exported from one DLL by `GetPluginFactory()`; the module info string
  uses the standard `SMTG` format (`Classes`, `Name`, `Version`, `Category`).

Parameter list (v1.0):

| id | name | range | notes |
| --- | --- | --- | --- |
| 0 | Attenuation Limit | 0..40 dB | clamps the mask, 0 = off |
| 1 | Deep Filter | 0/1 | run or skip the DF stage |
| 2 | Post Filter | 0/1 | Valin post filter |
| 3 | Mix | 0..100% | dry/wet on the delayed dry signal |
| 4 | Bypass | 0/1 | instant bypass, latency preserved |

Model selection is a *state* item, not a parameter: the plugin ships all three
models and lets the UI pick one (reload is not real-time safe; do it on the
message thread, then hand the new engine to the audio thread via an atomic swap
with the old engine released after a grace period).

### 9.2 Audio path

* Process mono or stereo; each channel gets its own `Engine` instance.
* Host block sizes are arbitrary: accumulate into 480-sample hops; keep the
  output delay line at `latency_samples()` so the output is time-aligned.
* `setupProcessing` gives the host rate; if != 48 kHz, insert the resampler and
  report `latency = resampler_latency + engine_latency`.
* On `setActive(false)` reset the engine (and flush the tail) so re-activation
  never leaks previous audio.

### 9.3 Editor view and ImGui

Lifecycle:

1. `createView()` returns our view object.
2. `attached(parent, kPlatformTypeHWND / kPlatformTypeNSView / kPlatformTypeX11EmbedWindowID)`
   receives the host-provided native handle.
3. Create a **child** native window inside it (do not draw into the host window
   directly; some hosts own the pixel format and repaint it). Then create the
   OpenGL context on the child, initialise ImGui (`ImGui_ImplOpenGL3_Init`) and
   the platform input bridge.
4. `getSize`/`onSize` resize the child window and the GL viewport; call
   `IPlugFrame::resizeView` when the user drags our own resize grip.
5. Windows and macOS give the view **no idle callback** (only Linux has
   `IRunLoop`), so the plugin owns a child HWND with its own `WndProc` and paints
   in `WM_PAINT`; a ~30 Hz timer calls `InvalidateRect` while meters are live,
   and parameter changes invalidate once. Never render from the audio thread.
6. `removed()` tears down ImGui, the GL context and the child window; the UI must
   never call into the engine directly.

Window/GL layer: create a **child** native window inside the host handle
(`CreateWindowEx(WS_CHILD)` with `CS_OWNDC`, `XCreateWindow` + GLX on Linux,
`NSView` + `NSOpenGLContext` on macOS) and then `SetPixelFormat`/
`wglCreateContext`. Do not use pugl inside the plugin: it is a full window/event
runtime of its own (it would duplicate the host's message pump and timer) and the
vendored copy builds with meson. Keep it for a standalone UI-preview app if
useful. The platform code is ~150 lines behind a `Window` interface, so ImGui and
the editor logic stay portable.

Input: mouse, wheel, keyboard and DPI scale are forwarded to `ImGuiIO`; keyboard
focus is only requested when the host allows it (`IPlugView::onKeyDown` returning
`kResultTrue` for keys we consume, otherwise pass through).

### 9.4 UI design (ImGui)

* Header: model name/version, quantization tag, CPU load.
* Main column: attenuation limit rotary, deep-filter toggle, post-filter toggle,
  mix, bypass; a per-band attenuation curve read from the engine.
* Meter column: input/output level, estimated LSNR (from the model), reduction.
* Optional spectrum view: 481-bin input vs output (single-precision line plot),
  ring-buffered from the audio thread.
* Footer: model selector (v1/v2/v3 + preset), sample-rate/latency display,
  "reset" and a debug section showing graph timings.

All UI state lives in the controller (message thread). The audio thread only
publishes plain atomic floats into a `Meters` struct.

## 10. Build system and cross-compilation

Superproject `CMakeLists.txt` options:

```
DFN_BUILD_ENGINE     (default ON)
DFN_BUILD_STANDALONE (default ON, needs a WAV reader only)
DFN_BUILD_VST3       (default ON when the vst3 submodule is present)
DFN_BUILD_TESTS      (default ON in dev builds)
DFN_USE_SYSTEM_GGML  (default OFF; uses the vendored submodule)
```

ggml configuration: `BUILD_SHARED_LIBS=OFF`, `GGML_STATIC=ON`,
`GGML_BUILD_EXAMPLES=OFF`, `GGML_BUILD_TESTS=OFF`, `GGML_NATIVE=OFF` for release
artifacts (ggml runtime-dispatches AVX/AVX2/FMA, so one binary covers most x86-64
hosts).

VST3 SDK: use `smtg_add_vst3plugin()` from the vendored SDK so bundle layout,
`moduleinfo.json` and the `validator` target come for free; set
`SMTG_ENABLE_VSTGUI_SUPPORT=OFF` (we do not use VSTGUI).

Windows cross-build (`cmake/toolchain-mingw64.cmake`):

```
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_C_COMPILER x86_64-w64-mingw32-gcc)
set(CMAKE_CXX_COMPILER x86_64-w64-mingw32-g++)
set(CMAKE_RC_COMPILER x86_64-w64-mingw32-windres)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
```

with `-static-libgcc -static-libstdc++` and a static CRT (`-static`), and
bundle layout `Tyto.vst3/Contents/x86_64-win/Tyto.vst3` plus
`Tyto.vst3/Contents/Models/*.gguf` loaded relative to the module path
(`GetModuleFileNameW`). This combination was already verified in a spike with
`x86_64-w64-mingw32-g++ 16.2.1`: the SDK module links with `-shared -static`, the
import table contains only KERNEL32/msvcrt/ole32/SHELL32/USER32 and the exports
are exactly `GetPluginFactory`, `InitDll`, `ExitDll`; the ImGui core plus Win32
and OpenGL3 backends cross-compile cleanly. Practical requirements found:
`-lole32` (`CoCreateGuid` in `funknown.cpp`), a `RELEASE` or `DEVELOPMENT`
define (`fdebug.h` errors otherwise), `-DUNICODE` (never `-municode`), do not
redefine `InitModule`/`DeinitModule`/`DllMain` (the SDK provides them), and turn
`SMG_RUN_VST_VALIDATOR`, `SMTG_CREATE_MODULE_INFO` and `SMTG_CREATE_PLUGIN_LINK`
off for cross builds. `-static` gives the static CRT; the SDK's
`SMTG_USE_STATIC_CRT` only affects MSVC. `moduleinfo.json` generation and the
validator need Windows (wine is enough), so run them in CI on Windows.

## 11. Validation strategy

Layers, from cheapest to most convincing:

1. **Unit vectors.** Each ggml op wrapper (conv/dw/transposed/grouped matmul/GRU)
   compared against numpy on random inputs, tolerance 1e-6.
2. **Feature parity.** STFT, ERB features, norm states compared against values
   produced by `libDF` (a small Rust or Python harness) for a fixed wav;
   tolerance 1e-5.
3. **Network parity.** The best oracle is the shipped ONNX export
   (`reference/deepfilternet/models/*_onnx.tar.gz`: `enc.onnx`, `erb_dec.onnx`,
   `df_dec.onnx`, opset 12). `onnxruntime` is available, so the C++ engine can be
   compared tensor-by-tensor per frame without rebuilding libDF. The converter is
   already validated this way: `scripts/verify_against_onnx.py` matches 69/71
   (v2) and 71/73 (v3) tensors bit-exactly against the ONNX initializers,
   including BN folding, grouped layouts and GRU gate order; the two remaining
   tensors are the ERB filterbank constants, which live outside the NN graphs.
   Tolerance for the C++ stage: 1e-4 with f32 weights, 1e-2 for `q4_1`.
4. **End-to-end audio.** Same wav through the C++ CLI and through the official
   `deepFilter` CLI / libDF; compare waveforms and compute SI-SNR/PESQ/STOI.
5. **Streaming equality.** Processing a file in one call vs in random block sizes
   must produce bit-identical output (tests the accumulators and state).
6. **Plugin validation.** `validator` (all three platforms), pluginval on Windows,
   then a real host smoke test (Reaper/Ardour/Bitwig) with automation, bypass,
   sample-rate changes and editor open/close 100 times.

Fixtures: keep the first 100 frames of every intermediate tensor as a `.npz`
checked into `tests/golden/` (small, < 1 MB).

## 12. Milestones

| id | deliverable | exit criteria |
| --- | --- | --- |
| M0 | GGUF export + format doc | **done**: 9 files, ggml loads and runs them, quantizers bit-exact |
| M1 | C++ front end + op wrappers | STFT/ERB/unit-norm match libDF to 1e-5; op unit tests green |
| M2 | v2 inference, offline CLI | mask/coefs/spectrum match PyTorch to 1e-3; CLI produces enhanced wav |
| M3 | v1 and v3 | same parity tests pass for both variants |
| M4 | streaming engine | streaming == offline; latency exactly 1920/1440 samples; no allocations in process |
| M5 | VST3 DSP (no editor) | validator passes; host loads, processes audio, reports latency |
| M6 | editor (ImGui/OpenGL) | view attaches/resizes on Windows and Linux; meters update; 100 open/close cycles clean |
| M7 | Windows cross-build + packaging | CI produces a `.vst3` bundle that passes pluginval on Windows |

## 13. Risks and open questions

| risk | impact | mitigation |
| --- | --- | --- |
| ggml lacks a usable grouped/transposed conv on CPU | graph contortions or wrong output | host-side staged kernels for the two transposed layers; dense convs use `ggml_conv_2d`, depthwise uses pad+shift+mul |
| lookahead/alignment bookkeeping differs from libDF | 1-3 frame time offset, "echoey" output | dedicated alignment test against the official implementation before tuning anything else |
| v1 grouped GRU semantics (shuffle, summed layer outputs, grouped linears) | v1 sounds wrong | port `modules.py` literally, test each grouped layer against PyTorch |
| q4_1 quality loss on GRU weights | audible artifacts | keep GRU/DF matrices at `q8_0` if needed; make the preset a build-time choice |
| mingw + VST3 SDK | Windows build blocked | spike early (M5), keep MSVC fallback; only the toolchain file changes |
| host-owned GL context / HiDPI quirks | editor blank or blurry | child window + own GL context; `setContentScaleFactor`; test in 3 hosts |
| real-time overruns on low-end CPUs | dropouts | measure worst-case per frame; optional worker thread; `q8_0` preset as default |
| model file size/licensing in the bundle | distribution friction | models are Apache-2.0/MIT; ship `q4_1` (1.4-1.7 MB each) or let the user pick |

Open questions to settle during M1/M2:

1. Exact frame alignment and the v1 total latency: reproduce libDF `tract.rs`
   indexing (conv + DF rings) before trusting either latency number
   before writing the output stage. The 40 ms figure assumes the same convention.
2. Whether the ERB decoder benefits from `ggml_conv_2d` on 32x64 tensors or a
   direct matmul over the frequency axis is faster.
3. Whether to embed the GGUF in the binary or ship it next to the plugin
   (embedding avoids path issues but costs 5-10 MB).
4. Resampler choice for non-48 kHz hosts (`r8brain-free` vs an in-house
   polyphase FIR; the latter has no licence questions).
