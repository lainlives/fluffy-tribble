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
| Model hosting | done | the 9 files are published at `huggingface.co/lainlives/deepfilternet-gguf`; `scripts/fetch_models.py` fetches them |
| C++ front end | done (M1) | FFT (pocketfft), STFT/ISTFT, ERB/unit-norm features; all golden tests pass, see [M1.md](M1.md) |
| ggml op layer | started (M1) | matmul, depthwise 1x3 and GRU-step wrappers validated against numpy |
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
| D5 | Total latency = `hop` (input buffering) + `(fft_size - hop)` (STFT overlap) + `max(conv_lookahead, df_lookahead) * hop` (model lookahead); both lookaheads are **parsed from GGUF metadata**, never hardcoded | 1920 samples = 40 ms at 48 kHz for the shipped v1/v2/v3 (all `conv_lookahead = 2`); `DeepFilterNet3_ll` with 0/0 would be 20 ms |
| D6 | Internal processing rate is **48 kHz**; the host rate is known from `setupProcessing`. At 48 kHz the resamplers are **completely bypassed**; other rates go through an in-house polyphase FIR pair whose exact latency is added to the reported plugin latency | zero cost and zero extra latency in the common case; the models are 48 kHz only |
| D7 | VST3 = separate `AudioEffect` processor + `EditController` with an `IPlugView` editor, single shared engine object | widest host compatibility; supports latency reporting and parameter automation |
| D8 | Editor = own child native window + plugin-owned GL context (WGL/GLX/NSOpenGL); pugl only for the standalone preview app | pugl can parent a foreign HWND, but it brings its own event/timer runtime (duplicating the host's) and is meson-only; the raw path is ~150 lines per platform and gives full control of WM_PAINT/redraw |
| D9 | One CMake superproject; mingw-w64 toolchain file for Windows; static runtime | single build entry point, no MSVC dependency for CI |
| D10 | STFT/ISTFT, ERB compression, unit-norm and the deep-filter tap math are **plain C++ (SIMD-friendly)**, not ggml nodes; only the ERB and complex feature tensors enter the graph | FFT-like streaming work is a poor fit for a tensor graph; this mirrors libDF (DSP in Rust, network in tract) |
| D11 | **One static `ggml_cgraph` per model**, built once in `prepareToPlay` with all contexts/buffers pre-allocated; per hop the engine copies features into pre-allocated input tensors and keeps GRU state in persistent tensors | no allocation, no graph construction and no scratch growth inside the audio callback |
| D12 | CPU backend, `n_threads = 2` (option 1..2), audio thread pinned; no OpenMP worker explosion | the matmuls are tiny; thread sync and GPU dispatch cost more than the work itself for a 10 ms frame |
| D13 | Models are **embedded in the binary** (`v2` + `v3` bf16 by default) with build options for v1 / q8_0 / q4_1 and an optional external path override | sandboxed or relocated hosts break relative paths; loose files complicate macOS codesigning; 5-10 MB of `.rodata` is negligible |
| D14 | Model artifacts are published on Hugging Face (`lainlives/deepfilternet-gguf`) and are **not tracked in git**; the build fetches them with `hf`, falling back to a disposable venv | keeps the repository small and artifacts reproducible |
| D15 | Resampling uses an **in-house Kaiser-windowed polyphase FIR**; `r8brain-free-src` stays around as a reference only | deterministic, reportable group delay and no dynamic buffering (r8brain's block convolver adds 15-40 ms of ratio-dependent latency) |
| D16 | Linker preference: **mold -> lld -> default** | faster links; no functional change |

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
third_party/pocketfft/         vendored BSD-3 real FFT (header only)
tests/
  unit/                        front end vs numpy golden, ggml op wrappers
  golden/                      generated .npy vectors (committed, small)
scripts/                       converter, quantizer, inventory, golden generator,
                               fetch_models.py
```

## 6. Signal front end (must match libDF exactly)

All of this is implemented in `reference/deepfilternet/libDF/src/lib.rs`; the numbers
below are the ones the shipped models were trained with (48 kHz, `fft_size=960`,
`hop_size=480`, `nb_erb=32`, `nb_df=96`, `norm_tau=1`).

**Analysis**

* Window: Vorbis `w[i] = sin(pi/2 * sin^2(pi*(i + 0.5) / (fft_size)))`, `i = 0..959`
  (libDF writes it as `0.5*pi*(i+0.5)/window_size_h` with `window_size_h = fft_size/2`,
  which is the same thing). It satisfies `w[i]^2 + w[i+480]^2 = 1` exactly.
  *(An earlier revision of this document had `/480` inside the factor; that is
  wrong and produces a 480-periodic window without perfect reconstruction.)*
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

One model execution per STFT frame. All shapes are fixed at load time: the
`ggml_cgraph` is built **once**, in the prepare phase, together with every
context, backend buffer and scratch tensor. Per hop the engine only copies the
new features into the pre-allocated input tensors, writes the new GRU cell state
into the persistent state tensors and calls `ggml_backend_graph_compute`. No
graph is ever rebuilt in the audio callback. State that survives frames:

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
| `rolling_spec_buf_x` (raw input spectra) | `max(L, df_order)` x 96 complex | output stage |
| `rolling_spec_buf_y` (ERB-gained spectra) | `df_order + L` x 481 complex | output stage |

Frame pipeline (v2/v3), following `libDF/src/tract.rs`:

1. The front end turns the newest hop into `feat_erb[t]` and `feat_spec[t]` and
   pushes the frame into the feature rings (3 frames of history are enough for
   the `(3,3)` input convolutions).
2. At frame `t` the network predicts parameters for frame `t - L`, where
   `L = max(conv_lookahead, df_lookahead)` (2 for the shipped models).
3. Encoder computes `e0..e3`, `c0`, `c1`, `emb`, `lsnr` (causal convolutions, no
   padding inside the graph).
4. ERB decoder produces the 32 band gains; they are applied to
   `rolling_spec_buf_y[t - L]`.
5. DF decoder produces the `df_order` complex taps; they are applied over
   `rolling_spec_buf_x`, reading the `df_order` frames ending at
   `(t - L) + df_lookahead`. When `conv_lookahead == df_lookahead` (the shipped
   models) that is simply the newest `df_order` frames of the buffer.
6. Output: bins `0..95` of `rolling_spec_buf_y[t - L]` are **overwritten** with the
   DF result, bins `96..480` keep the ERB-gained spectrum, and that frame goes to
   the inverse STFT. Bins below `nb_df` are zeroed before the DF stage so the
   filtered result replaces, rather than adds to, the noisier mask output.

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
| dense conv (1-2 input channels, 3x3) | `ggml_conv_2d` **only at load time is it 2-D**: in this ggml version `ggml_conv_2d` lowers to `im2col + mul_mat`, and the im2col tensor for a 1-frame slice is tiny (e.g. 3x64 floats), so it is acceptable. If profiling shows overhead, a shifted-mul formulation replaces it. |
| depthwise conv along freq (kernel 1x3) | `ggml_pad` + 3 shifted `ggml_view_4d` + `ggml_mul` + 2 `ggml_add`, i.e. `y[f] = w0*x[f-1] + w1*x[f] + w2*x[f+1]` per channel. `ggml_conv_2d_dw_direct` does **not exist** in ggml v1.2.0 (verified: no symbol in `ggml/`), and `ggml_conv_2d_dw` is im2col-based, so the explicit shifts are the fast path. |
| transposed depthwise conv (freq x2, stride 2) | split even/odd: even outputs = `w[1]*x[f]`, odd outputs = `w[0]*x[f+1] + w[2]*x[f]`, then interleave (`ggml_view_3d` + `ggml_permute` + `ggml_cont`); a host-side fused kernel writing into the tensor is an accepted fallback |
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
* Threads: `ggml_backend_cpu_init` with `n_threads = 2` (configurable 1..2). Above
  that the pthread/OpenMP synchronization costs more than the work for these
  matrix sizes. Pin the audio thread (`sched_setaffinity` / `SetThreadAffinityMask`)
  and keep the ggml backend on the same core group.

## 8. Engine API and real-time constraints

```cpp
namespace dfn {

struct EngineConfig {
    const void* model_data = nullptr; // embedded .gguf blob (preferred)
    size_t      model_size = 0;
    std::string model_path;           // optional override, loaded at prepare
    int sample_rate = 48000;          // host rate; 48k bypasses the resampler
    int threads = 2;                  // ggml CPU threads (1..2)
    bool run_erb = true;              // ERB mask stage
    bool run_df = true;               // deep filter stage
    bool post_filter = false;
    float atten_lim_db = 0.f;         // 0 = no limit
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

* **Everything is allocated in the prepare phase** (`Engine::create`, which the
  plugin calls from `prepareToPlay`): `ggml_init`, the GGUF reader, backend
  buffers, the `ggml_cgraph`, FFT plans, feature rings, resampler state. The
  audio callback only copies memory and runs the pre-built graph.
* No heap allocation, no locks, no logging, no file IO inside `process()`.
* `reset()` only memsets state.
* Flush denormals (FTZ/DAZ) on x86 in the audio thread entry.
* Host rate comes from `setupProcessing`. At exactly 48 kHz the resamplers are
  **bypassed**; other rates use a pre-allocated polyphase FIR pair (in-house
  Kaiser design) whose group delay is added to the reported latency.
* The engine is single-threaded; ggml runs with `n_threads = 2` (1..2 allowed).
  Pin the audio thread and do not spawn per-block workers.
* Host block sizes are arbitrary: keep a `hop`-sample input accumulator and a
  `latency`-sample output delay line, and emit exactly as many samples as consumed.
* Model bytes come from the embedded blob by default; a path override is loaded
  once in the prepare phase, never during playback.

Latency (48 kHz, samples), matching the reference convention:

```
latency = hop + (fft_size - hop) + max(conv_lookahead, df_lookahead) * hop
        = 480 + 480 + 2 * 480 = 1920   (40 ms, v1/v2/v3 as shipped)
```

`hop` is the input buffering, `fft_size - hop` the STFT overlap, and the
lookahead term comes from GGUF metadata, never from a hardcoded per-version
table. v1 ships `df_lookahead = 1` but `conv_lookahead = 2`, and the `max()`
keeps it at 40 ms. `DeepFilterNet3_ll` (0/0) would be 20 ms.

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

Model selection is a *state* item, not a parameter: the default binary embeds
**v2 and v3 in bf16** (the build options add v1 / q8_0 / q4_1), the UI picks one,
and the reload happens on the message thread: construct the new engine, then hand
it to the audio thread through an atomic swap and release the old one after a
grace period of one block.

### 9.2 Audio path

* Process mono or stereo; each channel gets its own `Engine` instance.
* `setupProcessing` runs on the message thread: create/replace the engines, load
  the model blob, allocate every ggml context/buffer and build the graph there.
  `process()` must never allocate, which is why the engine is constructed before
  `setActive(true)` and only reset afterwards.
* Host block sizes are arbitrary: accumulate into 480-sample hops; keep the
  output delay line at `latency_samples()` so the output is time-aligned.
* `setupProcessing` gives the host rate. At 48 kHz the resamplers are bypassed;
  otherwise insert the pair and report `latency = resampler_latency + engine_latency`.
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

Model artifacts are **not** in git. They live on Hugging Face
(`lainlives/deepfilternet-gguf`, one file per model/preset) and the build
script fetches them on demand: try `hf download lainlives/deepfilternet-gguf
--local-dir model/gguf`, and if `hf` is missing or the download fails, create a
throw-away venv (`python3 -m venv .venv-hf && .venv-hf/bin/pip install
huggingface_hub`) and retry there. `scripts/fetch_models.py` wraps this and is
idempotent (skips files whose SHA-256 matches the GGUF metadata).

Selected models are embedded into `.rodata` at build time (`objcopy --input
binary`, `ld -r -b binary`, or a generated C array) and located through
`model_data`/`model_size` in `EngineConfig`; `--model-path` remains as a debug
override.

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

Linker preference (faster links, no functional change): mold, then lld, then the
platform default. On CMake >= 3.29 use `CMAKE_LINKER_TYPE`, otherwise probe and
pass `-fuse-ld=`:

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
bundle layout `Tyto.vst3/Contents/x86_64-win/Tyto.vst3` with the models linked
into the binary (no `Models/` directory, no path resolution at runtime). This
combination was already verified in a spike with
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
6. **Plugin validation.** `validator` (all three platforms) plus **pluginval
   2.0.0**, which is available natively in the dev environment
   (`pluginval validate --strictness-level 6 <plugin>`) and as
   `reference/pluginval.exe` for the Windows build under wine. Then a real host
   smoke test (Reaper/Ardour/Bitwig) with automation, bypass, sample-rate changes
   and editor open/close 100 times.

Fixtures: keep the first 100 frames of every intermediate tensor as a `.npz`
checked into `tests/golden/` (small, < 1 MB).

## 12. Milestones

| id | deliverable | exit criteria |
| --- | --- | --- |
| M0 | GGUF export + format doc | **done**: 9 files, ggml loads and runs them, quantizers bit-exact |
| M1 | C++ front end + op wrappers | **done**: spectra 1.7e-7, ERB 2.3e-6, features 5.0e-7, synthesis 1.8e-7; op wrappers green (`docs/M1.md`) |
| M2 | v2 inference, offline CLI | mask/coefs/spectrum match the ONNX oracle per frame to 1e-4 (f32); CLI produces enhanced wav |
| M3 | v1 and v3 | same parity tests pass for both variants |
| M4 | streaming engine | **done**: streaming == offline (spectra 1e-8, samples 4e-5), engine latency 1440 + one buffering hop = 1920 in the plug-in, zero allocations per hop (`docs/M4.md`) |
| M5 | VST3 DSP (no editor) | **done**: SDK validator 47/47, pluginval level 5 SUCCESS, 1920 samples reported at 48 kHz (`docs/M5.md`) |
| M6 | editor (ImGui/OpenGL) | **Linux done**: view attaches/resizes, meters update, 100 open/close cycles clean (`docs/M6.md`); Windows view still open |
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
| embedded model blob grows the binary | 8-10 MB for v2+v3 bf16 | build options select which models/presets are embedded; `q4_1` halves it if needed |

Open questions to settle during M1/M2:

1. Exact frame alignment: reproduce libDF `tract.rs` indexing (two rolling spec
   buffers, `L = max(conv_lookahead, df_lookahead)`) and confirm it against the
   ONNX oracle before writing the output stage.
2. Whether the ERB decoder benefits from `ggml_conv_2d` on a 1-frame slice or from
   a hand-written 1x3 shifted-mul path (the im2col tensor is small but adds nodes).

Backlog (after M7): importance-matrix quantization. `references/llama.cpp`
(`src/llama-quant.cpp`, `tools/imatrix/*`, `tools/quantize/quantize.cpp`) is the
model for a `q4_K`-style calibrated export once a calibration set exists; the
current `q4_1` preset is uncalibrated.