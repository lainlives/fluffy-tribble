# audio.cpp `DeepFilterNet2Model` — reverse-engineering notes for a C++/ggml port

Scope: how `reference/audio.cpp` implements DeepFilterNet2 (DFN2), and what is reusable for our
own ggml port + VST3 realtime plugin. Claims cite `file:line`. Compared against the official
implementation vendored at `reference/deepfilternet/` (git `7b14b89`, tags up to `v0.4.0`, and the
DFN2-era libDF at tag `0.3.0`) and against the real weights in `model/DeepFilterNet2/`.

Paths are relative to `reference/audio.cpp/` unless stated otherwise.

---

## 0. TL;DR

* Backend is **ggml** (no onnx, no custom kernels): the net is one ggml graph per call, every
  sub-module decomposed into primitive ggml ops.
* It is a **whole-utterance batch** implementation: one graph over `T ≈ n/480 + 2` frames, no
  streaming state, and several *semantic* deviations from the official model (§9).
* Reusable almost verbatim: STFT/ISTFT math, window, ERB band table, feature normalisation,
  tensor layouts, the official `state_dict` weight names, and the DF coefficient layout.
* Do **not** reuse its DF application, lookahead handling, resampling, segmentation, or the
  per-frame unrolled GRU. The streaming semantics a realtime VST3 block needs are defined by
  libDF `v0.3.0` (`libDF/src/tract.rs`, tag `0.3.0`) — that is the DFN2 reference implementation.

---

## 1. Backend, tensors, names

### 1.1 Backend
| Item | Value | Ref |
|---|---|---|
| Engine | ggml linked directly | `src/framework/audio/utilities/deepfilternet2.cpp:14-15` |
| Graph context | fixed 128 MiB per forward graph | `:33` |
| Allocator | `ggml_gallocr` on default backend buffer type | `:828-833` |
| Graph limit | `ggml_new_graph_custom(..., 65536, false)` | `:823` |
| Backend | `core::init_backend(BackendConfig)` — CPU or CUDA | `:1198`; `model_specs/builtin_audio_utils.json:17-22` |
| Weights | F32 only, safetensors `deepfilternet2.safetensors` | `:1190`, `:1209-1211` |
| Weight store | `BackendWeightStore`, 32 MiB upload budget | `:1200-1204` |
| Host values kept | only for `mask.erb_inv_fb` | `:111-119` |

The graph is rebuilt from scratch whenever `T` changes (`:1150-1157`, `:1244-1251`) — it is
statically shaped in `T`. There is **no** `ggml_set_input` anywhere (only `ggml_set_output`,
`:819-822`), so the graph cannot carry recurrent state today.

### 1.2 Logical layout
Everything is `[N, C, T, F]` (batch, channel, frame, frequency). Logical→ggml axis mapping is
`core::logical_axis_to_ggml_axis` (`:204-207`, `:247-249`); time = axis 2, freq = axis 3.
Host-side `Tensor4 {b,c,t,f}` is row-major `[b][c][t][f]` (`:402-420`).

### 1.3 I/O shapes (`:803-804`)
```
feat_erb  : [1, 1,  T, 32]   (N, C, T, Fe)
feat_spec : [1, 2,  T, 96]   (N, C=Re/Im, T, F'=nb_df)
```
Outputs (`:810-822`): `erb_mask [1,1,T,32]`, `df_coefs [1,T,96,10]`, `enc_lsnr [1,T,1]`,
`df_alpha [1,T,1]`.

### 1.4 Weight names = official state_dict names
`validate_deepfilternet2_weights` (`:98-109`) plus `tools/gguf/deepfilternet2_weights_prepare.py:118-144`
confirm the safetensors is a 1:1 copy of the PyTorch `state_dict` (only `.num_batches_tracked`
dropped, `prepare:128-129`), with metadata `architecture = DeepFilterNet2` (`:1193`).

DFN2 tensor list, confirmed against `model/DeepFilterNet2/model_96.ckpt.best` (116 tensors incl.
buffers `erb_fb` and `mask.erb_inv_fb`):

```
erb_fb                                      [481, 32]     (buffer, unused by the port)
mask.erb_inv_fb                             [32, 481]     (buffer, used on host)
enc.erb_conv0.1.weight                      [64, 1, 3, 3]   depthwise, k=(3t,3f)
enc.erb_conv0.2.{weight,bias,mean,var}      [64]
enc.erb_conv{1,2,3}.0.weight                [64, 1, 1, 3]   depthwise freq-only
enc.erb_conv{1,2,3}.1.weight                [64, 64, 1, 1]  pointwise
enc.erb_conv{1,2,3}.2.{weight,bias,mean,var}[64]
enc.df_conv0.1.weight                       [64, 1, 3, 3]
enc.df_conv0.2/.3, enc.df_conv1.0/.1/.2     same pattern (3 then 2 for the 1x3 blocks)
enc.df_fc_emb.0.weight                      [8, 96, 64]     GroupedLinearEinsum, groups=8
enc.emb_gru.linear_in.0.weight              [8, 128, 32]    GroupedLinearEinsum, groups=8
enc.emb_gru.gru.{weight_ih_l0,weight_hh_l0,bias_ih_l0,bias_hh_l0}  [768,256] / [768]
enc.lsnr_fc.0.weight / .0.bias              [1, 256] / [1]
erb_dec.emb_gru.linear_in.0.weight          [8, 64, 32]
erb_dec.emb_gru.gru.*_l0, *_l1              2 layers, 256   (emb_num_layers-1 = 2)
erb_dec.emb_gru.linear_out.0.weight         [8, 32, 64]     groups=8
erb_dec.conv{0,1,2,3}p.0/.1(*.weight,bias,mean,var)        1x1, "<name>p" = pathway conv
erb_dec.convt{1,2,3}.0.weight               [64, 1, 1, 3]   ConvT kernel (1,3)
erb_dec.convt{1,2,3}.1.weight               [64, 64, 1, 1]
erb_dec.convt{1,2,3}.2.{weight,bias,mean,var}
erb_dec.conv0_out.0.weight                  [1, 64, 1, 3]   64 -> 1 channels
erb_dec.conv0_out.1.{weight,bias,mean,var}  [1]
df_dec.df_convp.1.weight                    [10, 32, 5, 1]  depthwise, causal k_t=5
df_dec.df_convp.2.weight                    [10, 10, 1, 1]  pointwise
df_dec.df_convp.3.{weight,bias,mean,var}    [10]
df_dec.df_gru.linear_in.0.weight            [8, 32, 32]     NOT [8,64,32] - see 2.3
df_dec.df_gru.gru.*_l0, *_l1                2 layers, 256
df_dec.df_out.0.weight                      [8, 32, 120]    groups=8, 256 -> 960
df_dec.df_fc_a.0.weight / .0.bias           [1, 256] / [1]
```

### 1.5 Derived (fused) tensors created at load time
`add_deepfilternet2_derived_weights` (`:134-185`):
* for every 3-D `GroupedLinearEinsum` weight `[G, in/G, out/G]` a transposed copy
  `name.__linear = [G, out/G, in/G]` (`:148-162`);
* for every 1-D `.weight` that has `running_mean`/`running_var` a fused
  `prefix.__bn_scale`, `prefix.__bn_bias` with **eps = 1e-5** (`:163-183`):
  `scale = w / sqrt(var + 1e-5)`, `bias = b - mean*scale`.
BN is therefore a per-channel affine (`graph_batch_norm_act`, `:379-400`), never a norm op.
Reusable as-is.

---

## 2. Exact network

Parameters from `model/DeepFilterNet2/config.ini` (cross-checked by
`deepfilternet2_weights_prepare.py:34-56`):
`sr=48000, fft_size=960, hop_size=480, nb_erb=32, nb_df=96, norm_tau=1, min_nb_erb_freqs=2,
conv_lookahead=2, conv_ch=64, emb_hidden_dim=256, emb_num_layers=3, df_hidden_dim=256,
df_num_layers=2, df_order=5, df_lookahead=2, gru_type=squeeze, linear_groups=8, enc_concat=True,
df_output_layer=groupedlinear, dfop_method=df, df_pathway_kernel_size_t=5, df_n_iter=1,
conv_kernel=1,3, conv_kernel_inp=3,3, pad_mode=input_specf, mask_pf=False`; normalisation
`alpha = 0.99`.

### 2.1 Convolution convention (`graph_conv2d_norm_act`, `:438-494`)
Mirrors `Conv2dNormAct` (`DeepFilterNet/df/modules.py:18-72`):
* time padded by `kernel_t - 1` on the **left only** (causal) — `:449`, `:456`;
* freq padded by `kernel_f/2` on both sides — `:450`;
* `groups = gcd(C_in, C_out)` when separable — `:451`; 1x1 kernels are never depthwise;
* block layout is `[0]=dw,[1]=pw,[2]=BN` when `kernel_t == 1`, or `[1]=dw,[2]=pw,[3]=BN` when
  `kernel_t > 1` — `:453-455` (matches the checkpoint names).

Encoder (`graph_run_encoder`, `:632-649`), input `[1,1,T,32]` / `[1,2,T,96]`:

| stage | line | op | out shape |
|---|---|---|---|
| e0 | `:638` | dw3x3 causal + pw + BN + ReLU | `[1,64,T,32]` |
| e1 | `:639` | dw1x3 strideF=2 + pw + BN + ReLU | `[1,64,T,16]` |
| e2 | `:640` | dw1x3 strideF=2 + pw + BN + ReLU | `[1,64,T,8]` |
| e3 | `:641` | dw1x3 strideF=1 + pw + BN + ReLU | `[1,64,T,8]` |
| c0 | `:642` | dw3x3 causal on `feat_spec` | `[1,64,T,96]` |
| c1 | `:643` | dw1x3 strideF=2 + pw + BN + ReLU | `[1,64,T,48]` |

Embedding / GRU:
* `cemb = ReLU(GroupedLinear(c1.flatten(T), [8,96,64]))` → `[1,T,512]` (`:644`, `:505-535`);
* `emb = ReLU(GroupedLinear(e3.flatten(T), [8,64,32]))` → `[1,T,512]` (`:645`);
* `emb = concat(emb_e3, cemb)` on the last dim → `[1,T,1024]` (`:645-646`, `graph_concat_last` `:501-503`);
  `enc_concat=True` means concat, not add;
* `SqueezedGRU(1024→256)`: GroupedLinear(g=8) + ReLU, then **1-layer** GRU(256→256) → `emb [1,T,256]`
  (`:646`, `graph_squeezed_gru` `:605-620`, `graph_gru_sequence` `:555-603`);
* `lsnr = sigmoid(Linear(256→1))*50 - 15` → `[1,T,1]` (`:647`; `lsnr_scale = 35-(-15)`, `lsnr_offset = -15`,
  `deepfilternet2.py:161-163`).

ERB decoder (`graph_erb_decoder`, `:724-764`):
* `emb2 = SqueezedGRU`: GroupedLinear(256→256,g=8)+ReLU, **2-layer GRU**, GroupedLinear
  `linear_out` (256→256,g=8)+ReLU, with a residual add of `emb` (`skip_input=true`) — `:728`;
* view/permute `[1,T,256] → [1,64,T,8]` (`graph_view_embedding_as_conv` `:651-661`);
* `e3 = convt3(conv3p(e3) + emb4)` → `[1,64,T,8]` (`:730-740`);
* `e2 = convt2(conv2p(e2) + e3)`, fstride 2 → `[1,64,T,16]` (`:741-746`);
* `e1 = convt1(conv1p(e1) + e2)`, fstride 2 → `[1,64,T,32]` (`:747-752`);
* `mask = sigmoid(conv0_out(conv0p(e0) + e1))` → `[1,1,T,32]` (`:753-763`); `conv0_out` is
  `[1,64,1,3]` (64→1 channels) with BN **without** ReLU then sigmoid (`:490-493`).

Transposed conv (`graph_conv_transpose2d_norm_act`, `:706-722`): kernel `(1,3)`, `pad_f=1`,
`output_pad_f=1`, stride `s`, time is a 1-tap causal conv; `out_f = in_f*s` (`:676`) — a clean 2x
upsample. The port unrolls it into one ggml conv per output bin (`:677-704`), an
`O(out_f x in_f x k)` node explosion (~50k nodes at T=100). **Replace with a single convT op.**

Deep-filter decoder (`graph_df_decoder`, `:766-778`):
* `c = SqueezedGRU(emb)`: GroupedLinear(256→256,g=8)+ReLU, **2-layer GRU**, **no** linear_out (`:770`);
* `alpha = sigmoid(Linear(256→1))` → `[1,T,1]` (`:771`, scale 1 / offset 0, `:537-553`);
* `out = tanh(GroupedLinear(256→960,g=8))` → `[1,T,960]` (`:772`);
* `pathway = DFconvp(c0)` = causal separable conv k=(5,1), 64→10 on `[1,64,T,96]` → `[1,10,T,96]` (`:773`);
* `pathway_flat = transpose(0,2,3,1) → [1,T,960]` (`:774-775`);
* `coefs = out + pathway_flat` → reshaped `[1,T,96,10]` (`:776`, `:810`); the 960-wide vector is
  interpreted as `[F=96, O=5, 2]` (Re/Im interleaved last).

**GRU operator order**: PyTorch `r, z, n` (`gx_r=[0:H]`, `gx_z=[H:2H]`, `gx_n=[2H:3H]`, `:583-588`)
and `h' = (1-z)*n + z*h` (`:592-593`) — correct for `weight_ih = [W_ir; W_iz; W_in]`. The GRU is
unrolled frame-by-frame inside the graph (`:578-596`), `T` full matmuls per layer.

### 2.2 `GroupedLinearEinsum` layout
Official: `x.view(B,T,G,I/G)` then `einsum("btgi,gih->btgh")`, weight `[G, in/G, out/G]`
(`modules.py:766-776`). The port slices the last dim into G chunks and uses the transposed
`__linear` copy (`:505-535`).

### 2.3 `df_dec.df_gru.linear_in` is `[8,32,32]` — and looks like a shape mismatch in the port
Facts:
* the checkpoint really contains `df_dec.df_gru.linear_in.0.weight` with shape **`[8,32,32]`**
  (256 -> 256, groups 8) — verified by scanning `model/DeepFilterNet2/model_96.ckpt.best`
  (torch zip; the `archive/data.pkl` also holds a nested `mask` submodule and the `mask.erb_inv_fb`
  buffer). Encoder side: `enc.emb_gru.linear_in.0.weight` = `[8,128,32]` (1024 -> 256).
* official `DfDecoder` builds `df_gru = SqueezedGRU(p.emb_hidden_dim=256, p.df_hidden_dim=256)`
  (`deepfilternet2.py:299-335`); `SqueezedGRU.linear_in = GroupedLinearEinsum(256, 256, 8)`
  (`modules.py:681-683`), and `GroupedLinearEinsum.forward` does a bare
  `x.view(b, t, groups, ws)` → **silent reinterpretation** if the incoming width differs
  (`modules.py:766-771`).
* port: `graph_squeezed_gru` (`:605-620`) calls `graph_grouped_linear(prefix + ".linear_in.0.weight")`
  with the same `input` for both decoders — `enc.emb` at `:728` (erb_dec, `in_per_group` 32) and at
  `:770` (df_dec, `in_per_group` **32** as well, because its weight is `[8,32,32]`).

`graph_grouped_linear` guards with `input.shape.last_dim() != groups*in_per_group` → throw
(`:520-522`), i.e. 8*32 = 256, while `emb` is 1024 wide after `enc_concat` concat (`:645`). So
either an unshown projection exists, or this path **throws `graph grouped linear input shape
mismatch`** for `df_dec.df_gru`. The weight shapes cannot be reconciled by layout tricks — the
official network itself feeds a 256-wide vector into the DF GRU through the unchecked `view`,
which is a known upstream fragility. **Action: re-derive this sub-graph from the official ONNX /
torchscript, do not copy audio.cpp's wiring blindly.** This is the highest-risk item in the port.

---

## 3. Front end (host code, not ggml)

`make_deepfilternet2_features` (`:960-1042`).

### 3.1 STFT parameters
```
sr 48000, N = fft_size 960, hop 480 (50% overlap), bins F = 481
window w[i] = sin(pi/2 * sin^2(pi/2 * (i+0.5)/480)), i = 0..959                  (:941-951)
analysis normalisation wnorm = 1 / (N^2 / (2*hop)) = 1/960 = 1.0416666e-3         (:966)
input zero-padded by N samples at the END, chunks = floor((n+960)/480) = floor(n/480)+2  (:968-970)
analysis ring: N - hop = 480 samples, zero-initialised, frame = [ring | new hop]   (:972-988)
a pure window with this config sums to exactly 1.0 in overlap-add                  (:1089-1134)
```
Identical to libDF `DFState::new` (`libDF/src/lib.rs:126-133`) and to torchaudio `realfft`
conventions: forward scaled by `wnorm`, inverse with scale 1.0 then window again (`:1101-1111`;
`fft.h:53-71`). Reusable verbatim. FFT is a kissfft-style r2c/c2r with the scale applied inside
the |.|-plan (`src/framework/audio/detail/speech_fft_internal.h:3467-3521`, `:3662-3732`).

### 3.2 ERB band table
`deepfilternet2_erb_widths()` (`:897-939`) is a line-for-line clone of libDF `erb_fb`
(`libDF/src/lib.rs:68-100`): `f2e(f) = 9.265*ln(1 + f/185.545)`, `e2f` inverse, 32 equal ERB steps
0 Hz→Nyquist, `round(f/freq_width)` bins, minimum 2 bins, last band +1 (Nyquist) then trimmed if the
total exceeds 481. Computed values (48 kHz, 960):

```
widths = [2,2,2,2,2,2,2,2,2,2,2,2,2, 5,5,7,7,8,10,12,13,15,18,20,24,28,31,37,42,50,56,67]  (sum 481)
bin ranges: [0,1] [2,3] ... [24,25] [26,30] [31,35] [36,42] [43,49] [50,57] [58,67] [68,79]
            [80,92] [93,107] [108,125] [126,145] [146,169] [170,197] [198,228] [229,265]
            [266,307] [308,357] [358,413] [414,480]
band starts Hz: 0..1200 every 100, then 1300,1550,1800,2150,2500,2900,3400,4000,4650,5400,
                6300,7300,8500,9900,11450,13300,15400,17900,20700
```
The table is recomputed on every call and on every DF frame (`:1009`, `:1056`) — cache it.

### 3.3 Band compression + feature normalisation
Exact libDF equations (`:1010-1040`), `alpha = 0.99` (`exp(-hop/sr/tau) = exp(-0.01) = 0.99005`
rounded, `DeepFilterNet/df/utils.py:124-127`, `:111-121`):

```
# ERB feature (32 bands)
e_b(t)  = (1/width_b) * sum_{f in band b} |X(t,f)|^2
db_b(t) = 10*log10(e_b(t) + 1e-10)
state_b = db_b(t)*(1-alpha) + state_b*alpha          # init linspace(-60, -90, 32)
feat_erb(t,b) = (db_b(t) - state_b) / 40
# complex DF feature (first nb_df = 96 bins)
mag_f(t) = |X(t,f)|
state_f  = mag_f*(1-alpha) + state_f*alpha           # init linspace(1e-3, 1e-4, 96)
feat_spec(t,0,f) = Re(X)*rsqrt(state_f)
feat_spec(t,1,f) = Im(X)*rsqrt(state_f)
```
Init states match libDF `MEAN_NORM_INIT = [-60, -90]` and `UNIT_NORM_INIT = [1e-3, 1e-4]`
(`libDF/src/lib.rs:12-13`, `:184-204`). The port re-initialises them per call (`:1010-1017`) —
for the plugin they belong in the per-stream state.

---

## 4. Deep filter application, delay and lookahead

### 4.1 Official streaming semantics (libDF `0.3.0`, the DFN2 reference)
`libDF/src/tract.rs` @ tag `0.3.0`:
* `lookahead = conv_lookahead + (df_lookahead - 1) = 3` frames (`tract.rs:195-199`, with the
  TODO "deepfilternet2 with lookahead has an unexpected offset of the DF coefs").
* rolling buffer of `df_order + conv_lookahead = 7` noisy spectra (`tract.rs:256-260`, `:293`, `:312`);
* the ERB mask is applied to ring slot `df_order-1 = 4` (`tract.rs:341`, `:378`);
* `coefs.set_shape([ch, nb_df, df_order, 2])` (`tract.rs:389`) → complex `coefs[c,f,o]`; `df()`
  accumulates `o_f[c,f] += spec[o][c,f] * coefs[c,f,o]` over all 7 buffered frames and all 96 bins
  and **zeroes bins `< nb_df` first** (`tract.rs:744`, `:755-764`) ⇒ the low bins come only from
  DF, high bins from the ERB-masked spectrum; the output corresponds to the oldest frame;
* no alpha mixing at all for DFN2 (`deepfilternet2.py` `use_alpha` exists only for the newer
  `DfOp`/`real_unfold` path, which is not DFN2);
* total latency `lookahead*hop = 1440` samples + STFT delay: `enhance_wav.rs:87` compensates
  `delay = hop + lookahead*hop = 1920` samples (40 ms).

### 4.2 What audio.cpp does (`apply_deep_filter`, `:1044-1087`)
```
1. for every t, f: spec[t,f] *= mask[t, erb_band(f)]                       (:1057-1067)
2. original = spec (ALREADY MASKED)                                          (:1068)
3. for f < 96:
     y = sum_{k=0..4} original[t + k - 4, f] * coefs[t,k,f]   (zero at edges) (:1072-1082)
     coefs memory: values[((t*5 + k)*2)*96 + f] = Re, +96 = Im                 (:1079-1080)
     spec[t,f] = alpha[t]*y + (1-alpha[t])*original[t,f]                     (:1084)
```
So: **zero lookahead** (taps t-4..t), applied to the **masked** spectrum, **blended by the model's
`df_alpha`**. Official: DF on the *noisy* spectrum, taps t-2..t+2 (lookahead 2), no alpha.
There is also no post-filter (`mask_pf=False` in DFN2, and the port has no pf code at all).

### 4.3 Official coefficient layout
`DfOutputReshapeMF`: `[B,T,F,O*2] → unflatten(-1,(-1,2)) → [B,T,F,O,2] → permute(0,3,1,2,4)` =
`[B,O,T,F,2]` (`deepfilternet2.py:276-296`). Complex multiply in `multiframe.py:126-157`. With
`df_lookahead=d` the pad is `(O-1-d)` left and `d` right (`multiframe.py:72-76`, `:481-489`), so
the lookahead is **baked into training**.

### 4.4 Latency numbers
| quantity | value |
|---|---|
| STFT/ISTFT delay | `N - hop = 480` samples = 10 ms (one frame) |
| conv lookahead | `conv_lookahead = 2` frames = 20 ms (`deepfilternet2.py:438-442`) |
| DF lookahead | `df_lookahead = 2` frames = 20 ms |
| libDF total (0.3.0) | `4*480 = 1920` samples = **40 ms** |
| audio.cpp | 480-sample ISTFT crop only (`:1127-1133`) — no model lookahead |
| realtime block | 480 samples / 10 ms, 50% overlap |

---

## 5. ISTFT / overlap-add (`synthesize_deepfilternet2`, `:1089-1134`)
Exact libDF `frame_synthesis` (`libDF/src/transforms.rs:396-427`): inverse real FFT (scale 1.0),
multiply by the same Vorbis window, overlap-add into a 480-sample ring, emit 480 samples per
frame, flush the tail (`:1124-1126`), then crop the leading `N - hop = 480` samples (`:1127-1133`).
Output length always `>= n`. Reusable verbatim.

---

## 6. Post-filter
DFN2 has `mask_pf = False` (`model/DeepFilterNet2/config.ini:51`) and audio.cpp implements no
post-filter. For an optional quality knob (Valin et al.):
`pf(m) = (1+beta)*m / (1 + beta*(m / clamp(m*sin(pi*m/2), eps))^2)`, `beta = 0.02`
(`DeepFilterNet/df/modules.py:235-246`; libDF variant with `g` clamped to `[eps, 1]`,
`libDF/src/transforms.rs:446-471`). Not required for DFN2 parity.

---

## 7. State / streaming / block-size in audio.cpp
* **No streaming state.** `run_mono_48k` (`:1256-1309`) segments long inputs into 1.0 s chunks
  (48000 samples) with a 0.75 s stride (36000), triangular cross-fade (`:1263-1265`, `:1279-1299`),
  weight-normalised (`:1300-1307`). Each segment is an independent utterance
  (`run_mono_48k_whole`, `:1146-1169`): fresh analysis/synthesis memory, fresh normalisation state,
  **GRU h0 reset to zero** (`:575-576`), and a 0-480-sample zero tail spliced at each seam.
* Inputs shorter than 2 s (96000 samples) are processed whole (`:1265-1269`).
* Block-size assumption is "one big buffer"; nothing here is realtime-usable as is.
* What a realtime port must keep per stream/channel:
  analysis ring `[480]`, synthesis ring `[480]`, `mean_norm_state[32]`, `unit_norm_state[96]`,
  5 GRU hidden vectors (1 emb + 2 erb_dec + 2 df_dec, 256 each), a 7-deep spectrum ring, and the
  output delay line.

---

## 8. Sample rate and resampling
* Model is 48 kHz, mono (`utility_api.cpp:98-107`: `{"deepfilternet2", Denoise, 48000, 48000}`).
* Mono fold = arithmetic average of interleaved channels (`src/framework/audio/conversion.cpp:10-41`).
* Resampling = **linear interpolation** (`src/framework/audio/resampling.cpp:570-591`) — no
  anti-alias LPF, applied for both up and down conversion. Used by `denoise_file`
  (`utility_api.cpp:171`) and the session path (`src/models/builtin_audio_utils/session.cpp:138-142`).
  This is a real quality loss for 16/22.05/44.1 kHz inputs.
* The plugin owns the host rate: at 48 kHz use it directly; otherwise use the
  polyphase/sinc resampler already available (`resampling.h:44-79`).
* Multi-channel: audio.cpp averages to mono. libDF runs an independent `DFState` + GRU per
  channel (`tract.rs:412-424`); we should prefer per-channel processing (two graph instances).

---

## 9. Differences vs official DFN2 — risk list

| # | Divergence | audio.cpp | Official / consequence | Severity |
|---|---|---|---|---|
| R1 | DF applied to the **masked** spectrum | `:1068` (`original = spec` after masking) | DF runs on the **noisy** spectrum; ERB gains only own bins `>= nb_df` (`multiframe.py:169-180`, `tract.rs:744`) | **high** |
| R2 | `df_alpha` blend applied | `:1070`, `:1084` | DFN2 runtime never uses alpha (only DFN3 `DfOp`, `deepfilternet2.py:460-464`) | **high** |
| R3 | DF lookahead 0 (taps t-4..t) | `:1074` `source_t = t + k - 4` | DFN2: `df_lookahead=2`, taps t-2..t+2 (`multiframe.py:72-76`) | **high** |
| R4 | No conv lookahead | features not padded (`:960-1042`) | `feat_erb`/`feat_spec` padded by ±`conv_lookahead=2` (`deepfilternet2.py:438-442`, `pad_mode=input_specf`) | **high** |
| R5 | No ERB inverse-fb interpolation | `:1057-1067` hard per-bin copy of the band gain | `mask @ (erb_inv_fb / width_b)`: 0.5 for bands 0-12, down to 0.0149 for the top band (`modules.py:206-223`) — the port over-attenuates the low bands 2x and creates a staircase at band edges | **high** |
| R6 | No LSNR gating | `lsnr` computed (`:647`) but unused | `apply_stages(lsnr)` zero-mask / skip (`tract.rs:658-672`) | medium |
| R7 | Post-filter | absent | `mask_pf=False` in DFN2 — fine | none |
| R8 | Linear resampler | `resampling.cpp:570-591` | rubato FFT resampler in official | medium (non-48k input) |
| R9 | Segmented 1 s / 0.75 s feedback | `:1279-1307` | continuous with carried state | medium (parity tests) |
| R10 | DF GRU input width | `df_gru.linear_in` is `[8,32,32]` = 256 in, `emb` is 1024 (`:520-522`, `:728`, `:770`) | see §2.3 — probably a real bug; re-derive from official | **verify first** |
| R11 | ConvT unrolled per output bin | `:677-704` | single convT op | medium (build time / memory) |
| R12 | GRU unrolled per frame | `:578-596` | persistent state | **high** for realtime |
| R13 | `alpha = 0.99` hard-coded | `:965` | derived from `norm_tau` (`utils.py:124-127`) | low |
| R14 | Norm states reset per call | `:1010-1017` | persistent | **high** for realtime |

Extra observations for a verifier pass:
* `graph_conv2d_norm_act`'s BN index arithmetic (`:455`) matches the checkpoint index layouts for
  both `kernel_t == 1` and `kernel_t > 1` — OK.
* `erb_dec.conv0_out` has `out_channels = 1` so `groups = gcd(64,1) = 1` (a plain conv), matching
  `[1,64,1,3]` — OK.
* ConvT pad arguments (`:712`: `(fstride, 1, 1)`) correspond to official `padding=(k-1, fpad)`,
  `output_padding=(0, fpad)` (`modules.py:107-119`) — OK.
* `deepfilternet2_erb_widths()` yields exactly 481 bins (verified numerically) — OK.

---

## 10. Reusable checklist

**Take as-is (host DSP)**
1. Vorbis window `:941-951`; `wnorm = 1/N` for `N = 2*hop` `:966`.
2. ERB width table `:897-939` → precompute `[481,32]` band map / `erb_inv_fb`.
3. ERB + complex feature normalisation with the two linspace initial states `:1010-1040`.
4. Analysis ring `[480 | 480]` and synthesis ring with the 480-sample crop `:977-1001`, `:1089-1134`.
5. BN fusion (eps 1e-5) `:163-183`; `GroupedLinearEinsum` transposition `:148-162`;
   official `state_dict` names as the gguf/metadata contract.

**Rebuild properly (ggml)**
6. ConvT as a single op; separable convs as depthwise + `1x1` mul_mat.
7. GRU with persistent `h` tensors (`ggml_set_input`), r|z|n order, `h' = (1-z)*n + z*h`.
8. Fixed-shape graph per block size with `ggml_set_input` on `feat_erb`, `feat_spec` and all `h`.
9. State object per channel as in §7.
10. Correct DF: noisy frame-stationary spectrum, `df_lookahead = 2`, DF low bins + ERB-masked high
    bins, then optional post-filter beta.

**Do not take**: linear resampling (`conversion.cpp`), 1 s segmentation/crossfade
(`:1263-1307`), per-bin convT, per-frame GRU, alpha-blended DF, hard-coded 0.99.