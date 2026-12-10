# DFN v1 / v2 / v3 — exact inference graph & streaming pipeline (from the reference implementation)

Scope: what the network *actually* computes and what state must be carried between 480-sample
blocks, for a C++/ggml port + VST3 realtime plugin. Every claim is cited to `file:line` under
`reference/deepfilternet/`, or marked **[DUMP]** / **[ORT]** when it was read off the shipped
`enc.onnx` / `erb_dec.onnx` / `df_dec.onnx` / `config.ini` in `reference/deepfilternet/models/*.tar.gz`
and-or checked numerically with onnxruntime 1.22 + numpy. **[NOTE]** = inferred, not proven.

Companion docs: [`model-inventory.md`](./model-inventory.md) (tensor names/shapes per checkpoint),
[`audiocpp-dfn2.md`](./audiocpp-dfn2.md) (batch-mode third-party DFN2 implementation, deviations).

---

## 0. TL;DR for the port

* **Analysis is fixed at 48 kHz, n_fft = 960, hop = 480 (75 % overlap), 481 bins.** No resampling
  inside the enhancer: 48 k is the model rate (`DeepFilterNet/df/config.py:15-19`), resampling to it
  is the *caller's* job (`df/io.py:50-56`, `DeepFilterNet/df/enhance.py:88`). libDF's only resampler
  is used for low-pass (augmentation/training) and bandwidth estimation, not for the core path
  (`libDF/src/transforms.rs:364-374`).
* The **block size is 480 samples = 10 ms**, and the API *is* one frame at a time:
  `df_process_frame` consumes `df_get_frame_length()` = `hop_size` samples (`libDF/src/capi.rs:106-111`, `:161-171`).
* **Delay = 480 (STFT) + 480 (ISTFT) + `lookahead` frames**, `lookahead = max(conv_lookahead,
  df_lookahead)` (`libDF/src/tract.rs:309-315`) = 2 frames for every shipped model
  => **1920 samples = 40 ms**; the `*_ll_onnx` variants (lookahead 0) => 960 = 20 ms. See §8.
  *TODO:* the shipped `.onnx` encoders are causal (they bake `Pad([0,0,2,0])`), but libDF still
  delays by `lookahead` frames, so the frame alignment of the Rust path needs a run to confirm.
* Features: 32 ERB-band dB energies, "band-mean" normalised then **divided by 40**
  (`libDF/src/lib.rs:244-251`); 96-bin complex spectrum, **unit-norm** per bin
  (`libDF/src/lib.rs:253-259`).
* Three ONNX graphs, not one: `enc` → (`erb_dec` ∥ `df_dec`) → (host-side mask + DF application)
  (`DeepFilterNet/df/scripts/export.py:132-285`, `libDF/src/tract.rs:47-52`).

---

## 1. Signal front end

### 1.1 Rates and resampling

| item | value | ref |
| --- | --- | --- |
| model sample rate | 48000 Hz, `SR` | `df/config.py:15`; all shipped `config.ini` `[df] sr = 48000` **[DUMP]** |
| DFN v1 / v2 / v3 rate | identical in all three | `deepfilternet{,2,3}.py` all inherit `DfParams` (`config.py:12-39`) |
| rate conversion | `torchaudio.functional.resample`, default `method="sinc_fast"` (sinc, lowpass_filter_width 16) | `df/io.py:93-116`; used at `df/io.py:50-56` and `enhance.py:88` |
| libDF resampler | `rubato::FftFixedInOut`, chunk 2048, 50 %-of-chunk circular trim of the output | `libDF/src/transforms.rs:376-436` |
| libDF resampler use | **only** `low_pass_resample` for training augmentation (`transforms.rs:364-374`); never in `DfTract` | `libDF/src/tract.rs` constructs no resampler |

Consequence for the plugin: **do the 44.1/48 k ↔ 48 k conversion yourself** in the plugin wrapper;
libDF has no streaming resampler at its block API (the `resample()` above is whole-buffer).

### 1.2 STFT

| parameter | value | ref |
| --- | --- | --- |
| `fft_size` (`window_size`) | 960 | `df/config.py:17` |
| `hop_size` (`frame_size`) | 480 | `df/config.py:19` |
| bins `freq_size` | 481 (`960/2+1`) | `libDF/src/lib.rs:116` |
| constraint | `hop_size*2 <= fft_size` | `libDF/src/lib.rs:111` |
| window | Vorbis: `w[i] = sin(pi/2 * sin^2(pi*(i+0.5)/480))` | `libDF/src/lib.rs:126-132` |
| analysis scaling | `wnorm = 1 / (960^2 / (2*480)) = 1/960` applied to the forward spectrum | `libDF/src/lib.rs:133`, `:389-393` |
| synthesis scaling | none (inverse FFT + window + overlap-add) | `libDF/src/lib.rs:396-427` |
| real FFT | `realfft` / `rustfft` (r2c / c2r) | `libDF/src/lib.rs:112-118` |
| frame count (whole buffer) | `T' = ceil(T/hop) + n_pad - n_pad = ceil(T/hop)` where `n_pad = window/hop - 1 = 1`, then `n_pad` frames are dropped | `libDF/src/transforms.rs:162-188` |

Window formula in numbers (first / last): `w[0] = w[959] ≈ 0`, centre `w[479] = w[480] = 1`.
Analysis is *causal in memory*: `analysis_mem` holds the previous `fft-hop = 480` windowed samples
(`libDF/src/lib.rs:119`, `:356-394`), so the current 480-sample block plus 480 past samples are
windowed, FFT'd, and the frame is emitted **immediately**.

### 1.3 Frame count conventions / padding / lookahead

* Streaming API: **one 480-sample block in, one 480-sample block out**
  (`libDF/src/capi.rs:161-171`; `pyDF/src/lib.rs:41-72` for the batch variant).
* Whole-file Python path pads the *audio* with `n_fft` zeros and trims `n_fft - hop` at the end
  (`df/enhance.py:230-249`): `d = n_fft - hop = 480`, i.e. **1 frame delay**; the comment says the
  STFT/ISTFT loop delay is `n_fft - hop`.
* The **model** lookahead is separate and larger: `lookahead = max(conv_lookahead, df_lookahead)`
  (`libDF/src/tract.rs:313`). Shipped values **[DUMP]** from the tarball `config.ini`:
  v2 `conv_lookahead=2, df_lookahead=2`; v3 `conv_lookahead=2, df_lookahead=2`;
  v3-ll `conv_lookahead=0, df_lookahead=0`; v2-ll `conv_lookahead=0, df_lookahead=0`.
  All shipped models therefore use **lookahead = 2 frames = 20 ms**. The defaults in
  `df/config.py:35` (`df_lookahead=0`) and `deepfilternet2.py:31-33` / `deepfilternet3.py:30-32`
  (`conv_lookahead=0`) are **not** what the shipped configs set.
* The config `pad_mode` key (`df/config.py:39`: `input` / `input_specf` / `output`) is **read by no
  code in this tree** — grep finds only the definitions. The padding that exists is the
  `ConstantPad2d` in the v2/v3 `DfNet.forward` / `Encoder` code paths (§4.6).

---

## 2. Feature pipeline (libDF does this, not the NN)

Implemented in `libDF/src/lib.rs` + `transforms.rs`, mirrored by `df/enhance.py:190-203`.

### 2.1 ERB filterbank (`erb_fb`)

Exact algorithm (`libDF/src/lib.rs:68-100`), with the ERB scale at `lib.rs:42-47`:

```
freq2erb(f) = 9.265 * ln(1 + f / (24.7 * 9.265))          # lib.rs:42-44
erb2freq(n) = 24.7 * 9.265 * (exp(n/9.265) - 1)          # lib.rs:45-47

nyq = sr/2;  freq_width = sr/fft_size;  step = (freq2erb(nyq) - freq2erb(0)) / nb_bands
prev = 0; freq_over = 0
for i in 1..=nb_bands:
    f  = erb2freq(freq2erb(0) + i*step)
    fb = round(f / freq_width)
    n  = fb - prev - freq_over
    if n < min_nb_freqs:  freq_over = min_nb_freqs - n;  n = min_nb_freqs   # enforce >= 2 bins
    else:                 freq_over = 0
    erb[i-1] = n;  prev = fb
erb[nb_bands-1] += 1                                     # lib.rs:93 (freq_size = fft/2+1)
if sum(erb) > fft_size/2+1: erb[nb_bands-1] -= excess    # lib.rs:94-97
```

Note the `min_nb_freqs` default: `DFState::default()` uses 2 (`lib.rs:230`), pyDF defaults to **1**
(`pyDF/src/lib.rs:36`), and `enhance.py:166` passes `min_nb_freqs = 2` from config. **The shipped
models use `min_nb_erb_freqs = 2`** (`config.ini [df] min_nb_erb_freqs = 2` **[DUMP]**).

Computed table for 48 kHz / 960 / 32 bands / min 2 (verified numerically, sum = 481):

```
widths = [2,2,2,2,2,2,2,2,2,2,2,2,2,5,5,7,7,8,10,12,13,15,18,20,24,28,31,37,42,50,56,67]
starts = [0,2,4,6,8,10,12,14,16,18,20,22,24,26,31,36,43,50,58,68,80,93,108,126,146,170,198,229,266,308,358,414]
edges_Hz= [0,100,200,300,400,500,600,700,800,900,1000,1100,1200,1300,1550,1800,2150,2500,2900,3400,4000,4650,5400,6300,7300,8500,9900,11450,13300,15400,17900,20700]
(last band ends at bin 481 = 24 050 Hz)
```
The first 13 bands are *enforced* 2-bin bands (100 Hz wide), which is why the low bands look linear.

### 2.2 ERB energy, dB, band-mean compression

`DFState::feat_erb` (`libDF/src/lib.rs:206-212`):

```
B = 32;  out[b] = (1/w_b) * sum_{k in band b} |X_k|^2      # compute_band_corr, lib.rs:280-295
out[b] = 10*log10(out[b] + 1e-10)                          # lib.rs:208-210
band_mean_norm_erb(out, state, alpha)                      # lib.rs:244-251:
    state[b] = out[b]*(1-alpha) + state[b]*alpha
    out[b]   = (out[b] - state[b]) / 40
```

State: **32 floats per channel**, initialised to `linspace(-60, -90, 32)`
(`MEAN_NORM_INIT`, `lib.rs:12`; `init_mean_norm_state`, `lib.rs:184-194`). The `/40` is inside
`band_mean_norm_erb` — easy to miss, it is *not* in the Python mirror.

### 2.3 Complex spectrum feature (96 bins), unit norm

`DFState::feat_cplx` (`libDF/src/lib.rs:214-217`) → `band_unit_norm` (`lib.rs:253-259`):

```
for k in 0..96:                       # only the first nb_df = 96 bins
    state[k] = |X_k| * (1-alpha) + state[k] * alpha
    X'_k     = X_k / sqrt(state[k])   # complex division, magnitude AND phase preserved
```
State: **96 floats per channel**, initialised `linspace(0.001, 0.0001, 96)`
(`UNIT_NORM_INIT`, `lib.rs:13`; `lib.rs:195-204`). A transposed (planar re/im) variant exists at
`lib.rs:264-278` (`band_unit_norm_t`).

`alpha` (`libDF/src/tract.rs:989-999`): `alpha = exp(-hop/sr/tau)` with `tau = norm_tau = 1 s`
(`df/config.py:25`), rounded up to the first precision where it is `< 1.0`:
`exp(-0.01) = 0.990049…` → **`alpha ≈ 0.9901`** (printed as `0.99` by `df/utils.py:111-121`;
libDF's `calc_norm_alpha` yields `0.9901` — a 4th-decimal config `norm_alpha` overrides it,
`tract.rs:282-287`). A 1 s time constant.

### 2.4 Tensors handed to the nets

| tensor | shape | content | ref |
| --- | --- | --- | --- |
| `feat_erb` | `[1, 1, T, 32]` | ERB dB, mean-normalised, /40 | `tract.rs:224`, `:779` |
| `feat_spec` | `[1, 2, T, 96]` | unit-norm complex, re/im on the channel axis (obtained by `permute_axes(&[0,3,1,2])`) | `tract.rs:462` |
| `spec` (host side) | `[C, 1, 1, 481, 2]` | **unnormalised** noisy spectrum, used for masking / DF / post-filter | `tract.rs:298`, `:223` |

All three versions consume the *same* features (v1 included — see §7).

---

## 3. ONNX export: the realtime graph

`df/scripts/export.py:132-285` exports **four** artefacts into `DeepFilterNet{,2,3}_onnx.tar.gz`:

| file | input names → shapes | output names → shapes |
| --- | --- | --- |
| `enc.onnx` | `feat_erb [1,1,S,32]`, `feat_spec [1,2,S,96]` | `e0,e1,e2,e3,c0 [1,64,S,·]`, `emb [1,S,H]`, `lsnr [1,S,1]` |
| `erb_dec.onnx` | `emb [1,S,H]`, `e3 [1,64,S,8]`, `e2 [1,64,S,8]`, `e1 [1,64,S,16]`, `e0 [1,64,S,32]` | `m [1,1,S,32]` |
| `df_dec.onnx` | `emb [1,S,H]`, `c0 [1,64,S,96]` | `coefs [1,S,96,10]` (+ unnamed `[1,S,1]` alpha, v2 only) |
| `deepfilternet2.onnx` (optional, `--export-full`) | `spec, feat_erb, feat_spec` | `enh, m, lsnr, coefs` |

`S` is a dynamic axis (`export.py:152-160`, `:182-192`, `:235-242`, `:266-270`). `H = 256` (v2) /
`512` (v3) / emb is emitted **pre-normalisation** by v3 (`Relu` of `linear_out`, see §5.3).
Everything is **bias-free** apart from `lsnr_fc.bias` and `*_fc_a.bias`; ONNX opset **12**, IR 7,
producer `pytorch` **[DUMP]**.

libDF loads exactly `enc.onnx`, `erb_dec.onnx`, `df_dec.onnx`, `config.ini` out of the tarball
(`tract.rs:44-70`) and runs them one **single frame** at a time through tract's *pulse* operator:
`PulsedModel::new(&m, s, &1.to_dim())` (`tract.rs:797`, `:864`, `:965`) — i.e. the exported
dynamic axis is executed as a stream of length-1 pulses with the groups' hidden state kept inside
the `SimpleState` (`tract.rs:260-262`). **The GRU state lives inside the ONNX graph; you never
see h0 as an input.**

Graph size (op counts) **[DUMP]**: v2 `enc` 133 nodes (1 GRU), `erb_dec` 104 (2 GRU), `df_dec` 98
(2 GRU); v3 `enc` 155 (1 GRU), `erb_dec` 107 (2 GRU), `df_dec` 113 (2 GRU). All grouped linear
layers appear as `Einsum("btgi,gih->btgh")`; GRU nodes carry `hidden_size` and
`linear_before_reset = 1`.

---

## 4. Network graph, exact

Notation: T = time frames, C = `conv_ch` = 64. Shapes are `[B, C, T, F]` (channels-first), as in
all three `Encoder.forward`s (`deepfilternet2.py:165-184`, `deepfilternet3.py:166-185`).

### 4.1 Conv block conventions

**v2 / v3** (`Conv2dNormAct`, `modules.py:18-72`; the ONNX attrs below confirm it **[DUMP]**):

* time pad: `ConstantPad2d((0,0,k_t-1-lookahead, lookahead))` → **what actually ships is
  `Pad(pads=[0,0,k_t-1,0])`, i.e. lookahead 0** (`deepfilternet3.py:357-361` pads the *input*, the
  conv block itself uses `lookahead = 0`, `modules.py:36`). Verified in the v3 `enc.onnx`:
  `/erb_conv0/0` Pad constant `[0,0,2,0]` **[DUMP]**.
* freq: `pad = (0, fpad_)`, `fpad_ = k_f//2 + dilation - 1` (`modules.py:41-45`); for k_f = 3 → 1.
* stride: `(1, fstride)`; dilation `(1,1)`; **time stride is always 1** (`modules.py:60`).
* `separable`: `groups = gcd(C_in, C_out)` (`modules.py:49`), **only if `max(k) > 1`**
  (`modules.py:52-53`). A depthwise `k_t×k_f` conv is always followed by a `1×1` pointwise
  (`modules.py:66-67`, bias-free).
* BN is a no-op at inference: shipped graphs contain no `BatchNorm`/`Mul`-`Add` affine — the
  exporter's BN folding produced **0 extra nodes** **[DUMP]**; v3's `lsnr_fc` linear is a plain
  `MatMul`+`Add` against a `[512,1]` weight **[DUMP]**.

**v1** (`convkxf`, `modules.py:129-193`): kernel `(k, f)`, `groups = min(in_ch,out_ch)` when
`depthwise` (`modules.py:154-161`), `1×1conv` when `groups>1` (`modules.py:188-189`), BN + ReLU.

### 4.2 Encoder (`enc.onnx`)

```
ERB branch (input feat_erb [1,1,T,32])
  erb_conv0: Conv k=(3,3) g=1        pad_T=[0,0,2,0] pad_F=1 stride=(1,1)  -> e0  [1,64,T,32]  ReLU
  erb_conv1: DWConv k=(1,3) g=64     pad_T=[0,0,2,0] pad_F=1 stride=(1,2)  + Conv 1x1 + ReLU -> e1 [1,64,T,8]
  erb_conv2: DWConv k=(1,3) g=64     pad_T=[0,0,2,0] pad_F=1 stride=(1,2)  + Conv 1x1 + ReLU -> e2 [1,64,T,8]
  erb_conv3: DWConv k=(1,3) g=64     pad_T=[0,0,2,0] pad_F=1 stride=(1,1)  + Conv 1x1 + ReLU -> e3 [1,64,T,8]

DF branch (input feat_spec [1,2,T,96])
  df_conv0:  Conv k=(3,3) g=2        pad_T=[0,0,2,0] pad_F=1 stride=(1,1)  + Conv 1x1 + ReLU -> c0 [1,64,T,96]
  df_conv1:  DWConv k=(1,3) g=64     pad_T=[0,0,2,0] pad_F=1 stride=(1,2)  + Conv 1x1 + ReLU -> c1 [1,64,T,48]

Embedding
  v3: cemb = GLU(c1 -> BT,384)        (GroupedLinearEinsum 32 groups, Relu)   [1,T,512]
      emb0 = e3.BTFC  [1,T,512]  (C*nb_erb/4 = 64*8)
      emb0 = emb0 + cemb                                  (enc_concat=False -> Add)
  v2: cemb = GLU(c1 -> BT,768)        (GroupedLinearEinsum 8 groups, Relu)    [1,T,512]
      emb0 = concat(e3.BTFC 512, cemb 512, dim=-1) = [1,T,1024]   (enc_concat=True -> Concat)
  emb_in -> linear_in (GLU: G=32/M=16 v3, G=8/M=32 v2) -> Relu -> GRU(1 layer, H=256)
  v3: emb = GLU(gru_out)   (GroupedLinearEinsum 16 groups: 512 -> 512) -> Relu   [1,T,512]
  v2: emb = gru_out                                                             [1,T,256]
  lsnr = sigmoid(emb @ W + b) * 50 - 15     (W=[512,1] v3 / [256,1] v2)        [1,T,1]
```

`df_fc_emb` / `emb_gru` **use ReLU, not the caller's default** — `SqueezedGRU_S`/`SqueezedGRU`
pass `linear_act_layer=partial(nn.ReLU)` in v3 (`deepfilternet3.py:160`, `:220`) but the **v2**
`Encoder`/`ErbDecoder`/`DfDecoder` pass no `linear_act_layer` for `GroupedLinear` (`deepfilternet2.py:126-133`,
`:206-212`, `:317-326`), so those are `nn.Identity`. **[DUMP]** both shipped graphs nevertheless
carry `Relu` after every `btgi` einsum, including v2's `enc.df_fc_emb` (`/df_fc_emb/df_fc_emb.1/Relu`)
and `df_dec.df_out` (`/df_out/df_out.1/Tanh` after einsum). Regenerate/ablate before trusting the
v2 source path; the ONNX is the authority for the shipped weights.

### 4.3 ERB decoder (`erb_dec.onnx`)

```
emb [1,T,H] -> linear_in (GLU) -> Relu -> GRU(emb_num_layers-1 = 2 layers, H=256) -> + skip(identity)
            -> GLU linear_out (512 -> 512) -> Relu
reshape [1,T,8,64] -> Transpose -> [1,64,T,8]        (F/4 = 8 groups of 64)

conv3p: Conv 1x1 64->64 ReLU (pathway, encoder->decoder)
a3 = conv3p(e3) + emb                                 [1,64,T,8]
y3 = convt3 = DWConv k=(1,3) g=64 stride 1 pad_T=[0,0,2,0] pad_F=1 + Conv 1x1 + ReLU   [1,64,T,8]

conv2p: Conv 1x1 ReLU;  a2 = conv2p(e2) + y3
y2 = convt2 = **ConvTranspose** DWConv k=(1,3) g=64 stride 2, pads=[0,1,0,1], output_padding=[0,1]
              + Conv 1x1 + ReLU                                                   [1,64,T,16]

conv1p: Conv 1x1 ReLU;  a1 = conv1p(e1) + y2
y1 = convt1 (same transposed block as convt2)                                     [1,64,T,32]

conv0p: Conv 1x1 ReLU;  a0 = conv0p(e0) + y1
m  = Sigmoid(Conv k=(1,3) 64->1, pad_F=1)                                         [1,1,T,32]
```

Note **e2 and e3 both have 8 freq cells** (stride 2 on a 32-band input: 32→16→8, then stride 1).
`convt3` is a *plain* conv (`encoder`-style) while `convt1`/`convt2` are `ConvTranspose` — mirrors
`deepfilternet3.py:234-243`.

### 4.4 Deep-filter decoder (`df_dec.onnx`)

```
emb [1,T,H] -> linear_in (GLU) -> Relu -> GRU(df_num_layers = 2, H=256)
   skip: c = gru_out + GroupedLinearEinsum(emb)        (df_gru_skip = groupedlinear, v3)
         c = gru_out                                   (v2: df_gru_skip = none)

c0 [1,64,T,96]
  Pad(pads=[0,0,4,0])           # causal k_t = 5  -> [0,0,k-1,0]
  DWConv k=(5,1) g=2 64->32 ch,  then Conv 1x1 32->10, then ReLU     -> [1,T,96,10] after permute
      PWC weight is [10,32,5,1] = 10 channels out, 32 in (the 2 depthwise groups keep 1 bin)
coefs = Reshape(df_out(c)) [1,T,96,10] + path             # Tanh on the NN branch only
alpha = Sigmoid(Linear(c))   -> v2 emits it as second graph output, v3 computes but drops it
```

`df_order = 5`, so 10 channels = 5 complex taps. `df_out` maps `H -> 96*10 = 960`
(`deepfilternet3.py:318-320`), grouped into 16/8 groups via `GroupedLinearEinsum`.
The **v2 `df_dec` emits two outputs** (`coefs` and the sigmoid alpha, ONNX scratch name `217`),
the **v3 one only `coefs`** (`235` is the alpha and is unused) **[DUMP]** — the v2 code still
uses alpha in `DfOp` (`deepfilternet2.py:452-503`), the v3 code does not (`deepfilternet3.py:375`,
`:442`).

### 4.4b Mask / DF application in the shipped graphs vs libDF

[ORT] `erb_dec.onnx` ends in a `Sigmoid` (`m`), and `df_dec.onnx` ends in `Tanh` + `Add` (`coefs`)
=> **the mask product, the DF convolution, the post filter and the ISTFT are all outside the
ONNX graphs**; they live in libDF Rust (`tract.rs:548-640`) or in `Mask`/`DfOp` Python for
whole-file runs. Tensor layout differs between the two:

| | ONNX / torch | libDF `tract.rs` |
| --- | --- | --- |
| mask | `[B,1,T,32]` | `[C, 32]` (`:492`) |
| coefs | `[B,T,96,10]` (time-major) | `[C, 96, df_order, 2]` (`:499`), used `[C,F,O]` |
| spectrum | `[B,1,T,481,2]` | `[C, 481]` complex (`:599-614`) |

### 4.5 GRU details (per ONNX `GRU` node)

| item | value |
| --- | --- |
| direction | **unidirectional** (`bidirectional` defaults False, `modules.py:520`, `:596`) |
| gates | z, r, h; `linear_before_reset = 1` **[DUMP]** |
| hidden | 256 (v2 and v3, both decoders) |
| `emb_gru` (enc) | 1 layer; input 1024 (v2) / 512 (v3) |
| `erb_dec.emb_gru` | `emb_num_layers - 1 = 2` layers (`deepfilternet3.py:216`) |
| `df_dec.df_gru` | 2 layers (`df_num_layers = 2`) |
| batch layout | torch path is `[B,T,I]` (`batch_first=True`); the graph is `Transpose([1,0,2])` → `[T,1,I]` |
| state | `[num_layers, 1, 256]`; returned as output 2 of the GRU node, **internal in the graph** |
| v2 enc | `GroupedGRU` (8 groups of 32) with `shuffle`/`add_outputs` — see §7 caveat |
| v3 enc | single `nn.GRU(512,256)` behind `SqueezedGRU_S` |

### 4.6 The `conv_lookahead` padding in code (v2/v3 `DfNet.forward`)

`deepfilternet2.py:438-441` and `deepfilternet3.py:357-365` prepend `ConstantPad2d((0,0,-L,L))`
on `feat_erb` and `feat_spec` with `L = conv_lookahead`. With the shipped `L = 2` that is
`pad_T = [2, 2]` yet the graph emits `T` outputs — the encoder's causal shift (each conv pads
`k_t-1` on the left) is exactly `(3-1)+(3-1) = 4` frames for the two `k_t=3` input convs, so
`T_in + 2 + 2 - 4 = T_in`. **The net effect is plus-2-frames history in front and 2 frames of
real lookahead.** When `L = 0` (v3-ll) it degenerates to full causal operation.
[DUMP] the shipped generated `enc.onnx` contains the *bare* `Pad([0,0,2,0])` constants (no
lookahead term), i.e. **the exported graph has 0 algorithmic look-ahead** — see §8 for why
libDF still needs 2 frames.

---

## 5. Mask / deep-filter application math

### 5.1 ERB mask decoding (`Mask.forward`, `modules.py:248-269`)

```
spec [B,1,T,481,2],  m [B,1,T,32]
erb_inv_fb  = FB^T where FB[k,b] = 1 if bin k in band b, then *normalised* by 1/width_b  (modules.py:216-222)
G  = m @ erb_inv_fb            # [B,1,T,481] : flat (replicated) gain per bin
spec' = spec * G[..., None]
```
libDF does the same thing bin-by-bin (`apply_interp_band_gain`, `lib.rs:314-326`) — despite the
name **there is no interpolation**: every bin of a band gets that band's gain.

### 5.2 Attenuation limit (optional, host side)

`atten_lim` dB → amplitude floor `lim = 10^(-|dB|/20)`; `mask = clamp(mask, min=lim)`
(`modules.py:254-265`). The streaming path instead **mixes** noisy back in *after* DF
(`tract.rs:626-629`): `enh = enh*(1-lim) + noisy*lim`. The Python `enhance()` does the same mixing
(`enhance.py:238-240`). With `lim >= 100 dB` libDF sets `atten_lim = None` (`tract.rs:288-297`).

### 5.3 Deep filter (`DfOp` / libDF `df()`)

Complex convolution over time, **per bin k < 96**, order `O = df_order = 5`:

```
for k in 0..nb_df(96):
    Y[t,k] = sum_{j=0..O-1} X[t - (O-1) + j + df_lookahead, k] * C[t, j, k]
Y[t,k] = Y[t,k]                                   # bins >= 96 keep the ERB-masked spectrum
```

Real-arithmetic form used by the exporter (`forward_real_unfold`, `modules.py:388-406`), with
`spec_pad(x, O, lookahead, dim=-3)` = pad `O-1-lookahead` zeros in the **past** and `lookahead`
in the **future** (`modules.py:481-489`):

```
re[t,k] = sum_j (Xr[t-O+1+j+la] * Cr[t,j,k] - Xi[...] * Ci[t,j,k])
im[t,k] = sum_j (Xi[t-O+1+j+la] * Cr[t,j,k] + Xr[...] * Ci[t,j,k])
```

Equivalently, with `S_t = [X_t, X_{t-1}, …, X_{t-O+1}]` (oldest last), libDF's C implementation
adds `S[j] * C[:, O-1-j]` (`tract.rs:724-767`), i.e. **`C[t,0]` multiplies the current frame**. [ORT]
the DF branch is causal through the `Pad(pads=[0,0,4,0])` in `df_dec.onnx` **[DUMP]**, so no
`df_lookahead` is baked into the coefficient path.

**Unit-norm constraint.** There is *no* explicit `|c|=1` normalisation on the coefficients. The
constraint lives in the features: the 96 complex bins fed to the net are unit-normalised
(§2.3), and the `Tanh` on `df_out` bounds the residual, then `+ path` re-applies the correct
scale. `DfOp` applies no norm to `C` (`modules.py:388-406`); `forward_real_no_pad_one_step`
(`modules.py:422-444`) and `forward_real_hidden_state_loop` (`modules.py:446-467`) are the
**streaming-ready variants** — the latter keeps a `[1,1,O,F,2]` ring buffer and emits
`spec_buf[:, :, O-lookahead-1]`, which is exactly what a per-block port must do.

**Alpha blend (v2 only).** `DfOp.assign_df` (`modules.py:470-478`):
`out[:96] = alpha*df_out + (1-alpha)*masked_spec`, `alpha = sigmoid(Linear(c))`
(`deepfilternet2.py:360`, `:501`). v3 removes it (`deepfilternet3.py:375`, `:442`);
[DUMP] the sigmoid is still computed in v3's `df_dec.onnx` but has no successor.

### 5.4 Post filter

Three implementations, all the same formula (Valin et al., `modules.py:235-246`):

```
g     = min(1, |enh| / (|noisy| + 1e-12)) ;  g = max(g, eps=1e-12)
g_sin = g * sin(pi*g/2)
pf    = (1+beta) * g / (1 + beta*(g/g_sin)^2)      # = (1+beta)/(1+beta*(2/(pi*g))*...)
enh  *= pf / g     (libDF divides by g because it works on ratio gains)
```
beta = `PF_BETA` = **0.02** (`deepfilternet3.py:74`), the post filter is **off by default**
(`mask_pf = False` in every shipped `config.ini` **[DUMP]**; `RuntimeParams` sets
`post_filter = beta > 0`, `tract.rs:137`). CLI `--pf` turns it on (`enhance.py:152-159`).
libDF applies it only when the ERB stage ran (`tract.rs:617-623`) and **v1/v2 have a second,
mask-domain version** (`Mask.pf`, `modules.py:235-246`, applied to `m` before `erb_inv_fb`).

### 5.5 Final gain / limiting / clipping

**There is none.** No AGC, no look-ahead limiter, no soft clip anywhere in `DfTract::process`
(`tract.rs:509-642`) or in `enhance()` (`enhance.py:206-250`). The only guards are:

* silent-input skip: RMS² `< 1e-7` for `> 5` consecutive frames → output zeros, `lsnr = -15`
  (`tract.rs:513-525`);
* a `log::warn` when `max|x| > 0.9999` (`tract.rs:526-528`) — no corrective action.

A VST3 plugin must add its own safety limiting if it feeds a fixed-point host.

---

## 6. Streaming state that must be carried between blocks

libDF `DfTract` (`tract.rs:197-230`) is the authoritative list. Per channel where relevant:

| # | state | size | init | ref |
| --- | --- | --- | --- | --- |
| 1 | `DFState.analysis_mem` (STFT overlap) | 480 f32 | 0 | `lib.rs:119,156-159,356-394` |
| 2 | `DFState.synthesis_mem` (ISTFT overlap-add) | 480 f32 | 0 | `lib.rs:120,396-427` |
| 3 | `mean_norm_state` (ERB) | 32 f32 | `linspace(-60,-90,32)` | `lib.rs:184-194` |
| 4 | `unit_norm_state` (complex) | 96 f32 | `linspace(1e-3,1e-4,96)` | `lib.rs:195-204` |
| 5 | `enc.emb_gru` hidden | `[1,1,256]` | 0 | in-graph (`tract.rs:260`) |
| 6 | `erb_dec.emb_gru` hidden | `[2,1,256]` | 0 | in-graph |
| 7 | `df_dec.df_gru` hidden | `[2,1,256]` | 0 | in-graph |
| 8 | `rolling_spec_buf_x` | `max(lookahead, df_order)` frames `[C,1,1,481,2]` | zeros | `tract.rs:322-323,408-411` |
| 9 | `rolling_spec_buf_y` | `df_order + conv_lookahead` frames | zeros | `tract.rs:322,404-407` |
| 10 | (v2 only) `DfOp.spec_buf` if `real_hidden_state_loop` is used | `[1,1,O,481,2]` | 0 | `modules.py:343-350` |

Plus per-block counters that are *not* signal state but change output: `skip_counter`
(`tract.rs:229`, `:513-525`, `:579-583`).

### 6.1 Per-block order of operations (`DfTract::process`, `tract.rs:509-642`)

```
 1  RMS gate ..................................... tract.rs:513-525
 2  pop front of both rolling buffers ............. :531-532
 3  STFT: X = analysis(noisy[0:480]) .............. :533-540   (updates analysis_mem)
 4  push X into buf_x and buf_y .................... :541-542
 5  if atten_lim == 1: copy input, return 35 dB .... :543-546
 6  process_raw():
      feat_erb(X) / feat_cplx(X[:96]) ............. :452-457
      enc.run(feat_erb, feat_spec) ................ :460-463
      lsnr, c0, emb = outputs
      (apply_gains, zero_mask, apply_df) = apply_stages(lsnr)   :658-672
      erb_dec.run(emb, e3, e2, e1, e0) -> m ....... :478-490
      df_dec.run(emb, c0) -> coefs [C,96,5,2] ..... :497-503
 7  spec = buf_y[df_order-1]  (delay 4 frames) .... :551-555
 8  spec *= ERB gains (m) ......................... :556-579
 9  spec_buf = spec; df(buf_x, coefs, …) .......... :586-597  (writes bins 0..95 only)
10  spec_noisy = buf_x[max(la,O)-la-1]
11  post filter (if enabled) ...................... :617-623
12  attenuation-limit mix ......................... :626-629
13  ISTFT(spec) -> out[0:480] ..................... :631-640   (updates synthesis_mem)
```

**Stage gating** (`tract.rs:658-672`) with `RuntimeParams` defaults `min_db_thresh=-10`,
`max_db_erb_thresh=30`, `max_db_df_thresh=20` (`tract.rs:176-187`; the C API overrides to
`-15 / 35 / 35`, `capi.rs:28-32`):

| lsnr | ERB stage | DF stage |
| --- | --- | --- |
| `< min_db_thresh` | zero mask (all gains 0) | no |
| `> max_db_erb_thresh` | no (pass-through) | no |
| `> max_db_df_thresh` | yes | no |
| else | yes | yes |

### 6.2 Mask reduction (multichannel)

`ReduceMask::MAX | MEAN | NONE` (`tract.rs:94-116`) is grafted onto `erb_dec.onnx` at load time
as a `Reduce` over the channel axis (`tract.rs:868-902`). The C API uses `MAX` (`capi.rs:34`),
`RuntimeParams::default_with_ch` uses `MEAN` (`tract.rs:185`). DF coefficients are **never**
reduced — they are per channel.

---

## 7. Version-by-version differences

| | v1 `DeepFilterNet` | v2 `DeepFilterNet2` | v3 `DeepFilterNet3` |
| --- | --- | --- | --- |
| model class | `deepfilternet.py:224` `DfNet` | `deepfilternet2.py:419` | `deepfilternet3.py:334` |
| 32-band ERB features | **yes** | yes | yes |
| deep filter bins | 96 | 96 | 96 |
| encoder conv stack | `convkxf`, `k=(2,3)`, channel width doubles 16→32→64 (`deepfilternet.py:76-89`) | `Conv2dNormAct`, **constant 64 ch** (`deepfilternet2.py:104-121`) | same as v2 (`deepfilternet3.py:106-123`) |
| emb composition | `e3 + cemb` (`deepfilternet.py:127`) | `concat(e3, cemb)` (`enc_concat=True`) (`deepfilternet2.py:134-138`) | `e3 + cemb` (`deepfilternet3.py:132-136`) |
| emb dim in / out | 1024 / 512 (`emb_hidden_dim=512`) | 1024 / 256 | 512 / 512 |
| GRU impl | `GroupedGRU` 8 groups, shuffle | `SqueezedGRU` + GroupedLinearEinsum 8 groups | `SqueezedGRU_S` + GroupedLinearEinsum 16 groups |
| ERB decoder | **none** — only a sigmoid mask head (`deepfilternet.py:134-178`, `Mask(erb_inv_fb)`) | full decoder with `ConvTranspose` ×2 (`deepfilternet2.py:187-258`) | full decoder, `convt_depthwise=False`, `convt_kernel=(1,3)` (`deepfilternet3.py:222-243`) |
| DF application | `DfOp(method='real_unfold')` + **alpha blend, one application** (`deepfilternet.py:49-51, 246-254, 274-279`); **no `df_n_iter` loop** (only v2 has one) | `MF.DF` (`dfop_method = df`), alpha blend, `df_n_iter = 1` (`deepfilternet2.py:452-464, 498-503`; shipped `config.ini df_n_iter = 1`) | `MF.DF`, **no alpha**, `df_n_iter = 1` (`deepfilternet3.py:375, 387, 442-443`) |
| lookahead | `df_lookahead=1`, `conv_lookahead=2` (v1 `config.ini`) | `df_lookahead=2`, `conv_lookahead=2` | `df_lookahead=2`, `conv_lookahead=2` |
| post filter | mask-domain `Mask.pf` | mask-domain `Mask.pf` | spectrum-domain after DF (`deepfilternet3.py:448-454`), `beta=0.02` |
| LSNR estimate | `[B,T,1]` from emb | same | same |

**v1 answers:** v1 *does* use the 32-band ERB feature and the 96-bin complex feature - its encoder
signature and comments are identical to v2/v3 (`deepfilternet.py:111-131`, comments `erb: [B, 1, T, Fe]`,
`spec: [B, 2, T, Fc]`). The structural differences are (a) **no ERB decoder**, (b) `convkxf` convs
with a *growing* channel width `C·wf^n`, (c) **GroupedGRU/GroupedLinear with `group_shuffle=True`**,
(d) an explicit `alpha` blend with `DfOp`, and (e) `conv_lookahead=2` / `df_lookahead=1`. v1 has
**no `df_n_iter` loop** — `df_n_iter` is only declared in `deepfilternet2.py:65` and
`deepfilternet3.py:68`/`deepfilternetmf.py:59`, so applying DF twice is a v2-only capability. Because v1
uses `DfOp(method='real_unfold')` (`deepfilternet.py:49-51, 246-254`), its ONNX coefficients follow
`DfOutputReshapeOld` (`deepfilternet2.py:261-273`) — `[B,T,O,F,2]` rather than `[B,O,T,F,2]`.

**Caveat about v1/v2 `GroupedGRU` + `GroupedLinear` shuffles:** `GroupedGRU` interleaves groups
between layers (`modules.py:651-654`) and `GroupedLinear` uses `shuffle=True` by default
(`modules.py:789`, `:808-812`). Both are pure index permutations that tract/ONNX cannot express,
so they must be folded into the weight layout at export time. The shipped **v2 ONNX is internally
consistent** — it was validated end-to-end by the exporter (`export.py:113-122`, `rtol=1e-6`),
and its `Einsum` weights are already stored in the layout the runtime consumes; **do not apply any
extra un-shuffle when loading these `.onnx` files.** [NOTE] I could not reproduce the v2 encoder
numerically from a hand-written conv/GRU reimplementation in this session (see §10), so treat the
v1/v2 *grouped* block wiring as "trust the ONNX, re-derive before reimplementing from source".

---

## 8. Latency budget (what the plugin must compensate)

| contributor | samples | frames | ref |
| --- | --- | --- | --- |
| block (hop) | 480 | 1 | `capi.rs:106-111` |
| STFT/ISTFT algorithmic delay | 480 | 1 | `enhance.py:243-249` (`d = n_fft - hop`) |
| model lookahead `max(conv_la, df_la)` | 960 | 2 | `tract.rs:313` |
| **total (shipped models)** | **1920 = 40 ms** | 4 | |
| low-latency variants (`*_ll_onnx`, la = 0) | 960 = 20 ms | 2 | `config.ini` **[DUMP]** |

⚠️ The `lookahead`-frame part holds only if the executed graph actually consumes future frames.
For the **shipped** `.onnx` files the encoder pads are causal (`Pad([0,0,2,0])`), so the models
run with **0** extra lookahead; the extra 2-frame delay comes from libDF's rolling buffers,
which are sized from config. **A port that replaces the ONNX with its own graphs must reproduce
the same frame alignment explicitly** — see §6.1 step 7/10 and the buffer index
`max(lookahead, df_order) - lookahead - 1` (`tract.rs:599-606`).

CPU cost per 10 ms block (for budgeting, not measured): ~65 k MACs/block for the encoder convs
(64 ch × 32 ERB × 3×3 ×2 + 64×8×1×3×2 + 64×64×8 pointwise ×3), 3 GRUs totalling 5 layers × 256
hidden ≈ 1.3 M MAC/frame, `df_out` 256→960 ≈ 245 k MAC/frame.

---

## 9. API / block-size contract

| entry point | contract | ref |
| --- | --- | --- |
| C ABI | `df_create(path, atten_lim, log_level)`, `df_get_frame_length()` = 480, `df_process_frame(st, in, out)` returns lsnr | `capi.rs:82-171` |
| C ABI spectral | `df_process_frame_raw(st, spec[481×2], &gains[32], &coefs[5×96×2])` | `capi.rs:187-212` |
| C ABI mixing | `df_set_atten_lim`, `df_set_post_filter_beta` (0 disables) | `capi.rs:136-149` |
| Python batch | `DF(sr, fft_size, hop_size, nb_bands, min_nb_erb_freqs).analysis(x[C,T]) -> [C,T//hop,481] complex` | `pyDF/src/lib.rs:22-72`, `libdf.pyi:5-46` |
| Python model | `model(spec[1,1,T,481,2], feat_erb[1,1,T,32], feat_spec[1,1,T,96,2]) -> (spec, m, lsnr, coefs)` | `deepfilternet3.py:389-456` |
| Python helpers | `libdf.erb(x, widths, db=True)`, `erb_inv`, `erb_norm(erb, alpha, state)`, `unit_norm(spec, alpha, state)`, `unit_norm_init(F)` | `libdf.pyi:56-70` |

The Python `DF.analysis` returns `T//hop` frames (integer division, `pyDF/src/lib.rs:50`) whereas
the Rust `stft()` uses `ceil` (`transforms.rs:163`); with a 480-sample multiple they agree.

---

## 10. TODO / what I could not verify (blockers)

> **TODO(status):** this note is **complete for the structure/graph/spec** (verified against the
> shipped ONNX dumps). Two items are unfinished: (T1) a numeric oracle run of libDF (blocked: no
> `realfft`/`ndarray 0.15`/`tract` crates offline), and (T2) a numeric re-derivation of the v2
> encoder (the verification scripts I used lived in a scratch dir and were deleted). Both are
> listed below so they are not lost; neither blocks starting the port because the ONNX graphs are
> the authority for the weights that will actually ship.

1. **No reference binary was built or run.** `cargo build --offline` for `libDF` fails before
   compilation: it resolves `git rev = 26046fb` for `hdf5` (`libDF/Cargo.toml`, dataset feature)
   even when unused, and the registry cache lacks `realfft`, `ndarray 0.15`, `rubato`,
   `tract-*`. The `DeepFilterNet3_onnx.tar.gz` in `models/` does include libDF's default
   `CONV_LOOKAHEAD`-era graph, so all numeric claims above about libDF come from source reading,
   not execution. **Recommendation: build `libDF` v0.5.7 (`capi` feature) as the oracle for the
   port's golden tests before writing kernels.**
2. **Numerical re-derivation of the v2 encoder failed** in this session: a hand-written numpy
   conv/GRU reimplementation did not match `onnxruntime` for `enc.onnx` (diff ~1e-1..1e1) after
   the empirically-confirmed conv weight layout was applied (the cached `df_conv0` depthwise
   kernel had to be read as `[O/g, C_in, kt, kf]`), so the remaining mismatch is in the v2
   grouped/emb path, not the conv layout. The **structure** in §4 comes from the graph dumps and
   is solid; the *per-tensor wiring of the v2 grouped block* is the part to re-check.
3. **`pad_mode` / `input_specf`** appears only in configs; no code in this tree reads it
   (`grep -rn pad_mode` → `config.py:39` definition only). Possibly legacy.
4. **v1 has no ONNX artefact in `models/`** (only `DeepFilterNet.zip`, a checkpoint zip). v1
   statements are from source + `config.ini` only.
5. Post-filter constants `beta` range and the exact `eps` differ slightly between the three
   implementations (1e-12 in `Mask`/`deepfilternet3.py:450`, `f32::EPSILON`-scale clamping in
   `lib.rs:446-471`); for bit-identical parity, match `tract.rs:446-471`.

---

## 11. ggml port checklist (derived) — TODO items flagged inline

1. STFT/ISTFT exactly as `lib.rs:356-427` (Vorbis window, 1/960 forward scaling, 480-sample memory).
2. Feature side: ERB table hard-coded from §2.1; two normaliser states (32 + 96 floats/st).
3. Build one graph per model *series* with `[1, C, T, F]` = `[F, T, C, 1]` in ggml order; keep the
   same weight layout as the ONNX initialisers (`Einsum btgi,gih->btgh` → plain `mul_mat` on the
   innermost axis, one op per group, concatenated — the group axis is contiguous in `i`).
4. Fuse BatchNorm into conv/linear weights offline (v2/v3 graphs are already BN-free).
5. GRU: `linear_before_reset=1`, gate order **z, r, h**, weights `W[1,3H,I]` and `R[1,3H,H]`,
   bias `B[1,6H]` as `Wb+Rb` per gate — reproduce ONNX semantics exactly.
6. Carrying state across `ggml_graph` calls: the 3 GRU states + 2 noise-normalisers + 2 rolling
   spectra buffers + STFT memories must be *tensors* passed in/out, not graph constants
   (the batch-mode port in `audiocpp-dfn2.md` §1.1 cannot do this today).
7. Reproduce the stage gating (§6.1) *and* the RMS skip; they change the output by design.