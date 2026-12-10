# DeepFilterNet 1 / 2 / 3 — exact checkpoint tensor inventory

Every shape, dtype and count below is read directly from the three shipped checkpoint files, not
inferred from source. Where the reference Python implementations under `reference/` corroborate a
fact, it is cited as `file:line`.

Machine-readable companion: [`model-inventory.json`](./model-inventory.json).

---

## 0. Summary

| | v1 (DeepFilterNet) | v2 (DeepFilterNet2) | v3 (DeepFilterNet3) |
| --- | --- | --- | --- |
| checkpoint file | `model/DeepFilterNet/model_30.ckpt` | `model/DeepFilterNet2/model_96.ckpt.best` | `model/DeepFilterNet3/model.safetensors` |
| container | torch pickle (`OrderedDict`) | torch pickle (`OrderedDict`) | safetensors |
| **wrapper key** | **none** (bare `OrderedDict`) | **none** (bare `OrderedDict`) | **none** (no `__metadata__`) |
| tensors | **302** | **133** | **133** |
| float32 tensors | 288 | 118 | 118 |
| int64 tensors | 14 | 15 | 15 |
| total parameters (numel) | **1,876,889** | **2,338,785** | **2,167,969** |
| parameters excluding int64 | 1,876,875 | 2,338,770 | 2,167,954 |
| total tensor bytes | **7,507,612** (7.16 MiB) | **9,355,200** (8.92 MiB) | **8,671,936** (8.27 MiB) |
| file size on disk | 7,587,739 | 9,397,209 | 8,684,112 |
| reference model class | `df.deepfilternet.DfNet` | `df.deepfilternet2.DfNet` | `df.deepfilternet3.DfNet` |
| sha256 (first 16) | `1a5a52f959f9ffc6` | `bb5eccb429e675bb` | `08edae645691c1af` |

File sizes exceed the tensor byte total because the pickles carry a zip container plus per-tensor
metadata (v1: +80,127 bytes; v2: +42,009), and the safetensors file carries a 12,168-byte JSON header
(v3: +12,176 = 8 + 12,168).

**There is no wrapper key in any of the three files.** Both `.ckpt` files deserialise to a bare
`collections.OrderedDict` mapping name -> tensor; there is no `state_dict` / `model` / `ema`
level to unwrap. The `.safetensors` header has no `__metadata__` entry.

### Verified against the reference implementations

Each checkpoint was compared name-for-name and shape-for-shape against the reference model
instantiated from its **own** `config.ini` (`reference/deepfilternet/DeepFilterNet/df/deepfilternet{,2,3}.py`):

| version | keys | name diff | shape diff | verdict |
| --- | --- | --- | --- | --- |
| v1 | 297 vs 297 (after `clc`->`df` rename, dropping 5 `.h0`) | none | none | **exact** |
| v2 | 131 vs 133 | `erb_comp.c`, `erb_comp.mn` extra | none | **exact** for all 131 model params |
| v3 | 133 vs 133 | none | none | **exact** |

Parameter counts agree as well: v1 `1,794,969` on both sides (after the rename and excluding the
5 `.h0` extrapolation tensors and the oversized `mask.erb_inv_fb` buffer), v2 `2,338,721` model
vs `2,338,785` checkpoint (delta 64 = the two `erb_comp` rows), v3 `2,167,969` == `2,167,969`.

---

## 1. Cross-version answers

### 1.1 Which tensor names differ between v1 / v2 / v3?

Three distinct naming schemes. **Only 3 tensor names are shared verbatim by all three
versions** (`mask.erb_inv_fb`, `enc.lsnr_fc.0.weight`, `enc.lsnr_fc.0.bias`), so a single loader
cannot key off names alone across versions — and even those 3 differ in meaning for `erb_inv_fb`
(see §2.1 note on the oversized buffer).

**(a) v1 calls the complex path `clc`; v2 and v3 call it `df`.** This is a pure token substitution,
verified exact (name-for-name and shape-for-shape against `df.deepfilternet.DfNet`):

```
enc.clc_conv0.*            ->  enc.df_conv0.*
enc.clc_conv1.*            ->  enc.df_conv1.*
enc.clc_fc_emb.layers.N.*  ->  enc.df_fc_emb.layers.N.*
clc_dec.clc_convp.*        ->  df_dec.convp.*        (inner "clc_" is dropped, prefix is "df_dec.")
clc_dec.clc_gru.grus.N.*   ->  df_dec.gru.grus.N.*
clc_dec.clc_fc_out.0.*     ->  df_dec.fc_out.0.*
clc_dec.clc_fc_a.0.*       ->  df_dec.fc_a.0.*
```

106 of v1's 302 keys are renamed by this rule; the other 196 are already in the modern spelling.

**(b) v1 uses `convkxf` submodule names; v2 and v3 use positional `Conv2dNormAct` indices.**
v1 builds every conv stack with `convkxf` (`reference/deepfilternet/DeepFilterNet/df/modules.py:129`),
which hard-codes the names `sconv` / `sconvt`, `1x1conv`, `norm`
(`modules.py:171-192`). v2 and v3 use `Conv2dNormAct` (`modules.py:18`) and `ConvTranspose2dNormAct`
(`modules.py:75`), which are `nn.Sequential`s with numeric names. Mapping:

| piece | v1 (`convkxf`) | v2 / v3 (`Conv2dNormAct`) |
| --- | --- | --- |
| depthwise conv weight | `…sconv.weight` / `…sconvt.weight` | `….0.weight` |
| pointwise 1x1 conv weight | `…1x1conv.weight` | `….1.weight` (only when separable fired) |
| BatchNorm2d | `…norm.{weight,bias,running_mean,running_var,num_batches_tracked}` | `….K.{...}` where K = 1 or 2 |
| transposed conv weight | `…sconvt.weight` | `….0.weight` |

> ⚠️ **The numeric index K is shape-dependent, not constant.** `Conv2dNormAct` inserts the pointwise
> conv only when `separable` survives the group test (`modules.py:49-53`: `groups = gcd(in_ch,out_ch)`,
> forced off when `max(kernel_size)==1`). So:
>
> - `enc.erb_conv0` (1 -> 64 channels, `groups==1`) has **no** pointwise conv: conv at `.1`, BN at `.2`
>   — even though the pad occupies index 0.
> - `enc.df_conv0` (2 -> 64, `gcd==2`, kernel 3x3) has a pointwise conv: conv `.1`, pointwise `.2`, BN `.3`.
> - `erb_dec.conv3p` (64 -> 64, but kernel 1x1 so `separable=False`): conv `.0`, BN `.1`.
>
> **v2 and v3 use exactly the same index rule**, and all their indices agree key-for-key.
> Resolve submodules by shape, never by index arithmetic.

**(c) v3 adds two tensors that v1/v2 lack, and v2 adds two that v1/v3 lack:**

| key | v1 | v2 | v3 | cause |
| --- | --- | --- | --- | --- |
| `df_dec.df_skip.weight` | — | — | `(16, 32, 16)` | `df_gru_skip = groupedlinear` (v3 config:67; `deepfilternet3.py:313-314`) |
| `enc.emb_gru.linear_out.0.weight` | — | — | `(16, 16, 32)` | `SqueezedGRU_S(..., output_size=emb_out_dim)` (`deepfilternet3.py:152-161`) |
| `erb_comp.c` | — | `(32,)` | — | see §3.4 |
| `erb_comp.mn` | — | `(32,)` | — | see §3.4 |

v2 vs v3: **131 of 133 names are identical.** The only name differences are the four above. The only
*shape* differences among the shared 131 keys are:

| key | v2 | v3 | why |
| --- | --- | --- | --- |
| `enc.df_fc_emb.0.weight` | `(8, 384, 64)` | `(32, 96, 16)` | `GroupedLinear` 8 groups x Linear(384,64) vs `GroupedLinearEinsum` 32 groups |
| `enc.emb_gru.linear_in.0.weight` | `(8, 128, 32)` | `(16, 32, 16)` | `SqueezedGRU` vs `SqueezedGRU_S` |
| `erb_dec.emb_gru.linear_in.0.weight` | `(8, 32, 32)` | `(16, 32, 16)` | idem |
| `erb_dec.emb_gru.linear_out.0.weight` | `(8, 32, 64)` | `(16, 16, 32)` | idem |
| `df_dec.df_gru.linear_in.0.weight` | `(8, 32, 32)` | `(8, 64, 32)` | v3 `emb_in_dim = conv_ch*nb_erb/4 = 512`, groups 8 |
| `df_dec.df_out.0.weight` | `(8, 32, 120)` | `(16, 16, 60)` | groups 8 -> 16 |
| `enc.lsnr_fc.0.weight` | `(1, 256)` | `(1, 512)` | v3 LSNR consumes the 512-dim (pre-projection) embedding |

### 1.2 Does v3 use weight-norm pairs or plain weights?

**Plain weights — no weight-norm anywhere, in any of the three checkpoints.** Enumerating all
302 / 133 / 133 names finds no `weight_g`, `weight_v`, `weight_orig` or `parametrizations` key.
Every conv/linear stores exactly one `weight` (plus an optional `bias` when BN is absent — v2/v3
convs are all `bias=False` and rely on BatchNorm).

The grouped-linear layers store a single packed 3-D weight:

- **v2/v3 `GroupedLinearEinsum`** — `(groups, in_size/groups, out_size/groups)`
  (`reference/deepfilternet/DeepFilterNet/df/modules.py:755-760`), consumed by
  `torch.einsum("btgi,gih->btgh", x, weight)` (`modules.py:774`).
- **v1/v2 `GroupedLinear`** — one `nn.Linear` per group, stored as `layers.0` … `layers.7`
  with separate `weight`/`bias` (`modules.py:783-801`). This is why v1 has
  `enc.clc_fc_emb.layers.{0..7}.{weight,bias}` (16 tensors) where v3 has the single
  `enc.df_fc_emb.0.weight`.

Note v2 still uses `GroupedLinear` for `enc.df_fc_emb` (because `gru_type = squeeze`,
`deepfilternet2.py:126-130`) but `GroupedLinearEinsum` for its GRU internals — so v2 mixes both
layouts in one file.

### 1.3 Which tensors are complex / real-imaginary pairs?

**No stored tensor is complex-typed.** All 288/118/118 float tensors are `float32`; the only other
dtype is `int64`, exclusively `num_batches_tracked`. There is no `complex64`/imaginary tensor in
any file.

Complex data is handled entirely outside the checkpoint. The port must reimplement three
real/imaginary conventions:

1. **The STFT/ISTFT.** `fft_size = 960`, `hop_size = 480` -> 481 complex bins
   (`freq_bins = fft_size/2 + 1`). Complex spectra are carried as **interleaved real/imaginary
   channels**, not as complex tensors.
2. **The encoder's complex input.** `enc.df_conv0` (`enc.clc_conv0` in v1) consumes
   `[B, 2, T, F]` — the leading `2` is real/imag, and it is what makes the kernel's in-channel axis
   equal 2. Compare the stored kernels: v1 `enc.clc_conv0.sconv.weight` `(64, 1, 2, 3)`
   (`convkxf(2, ..., complex_in=True)`, `modules.py:160-161`) versus v2/v3
   `enc.df_conv0.1.weight` `(64, 1, 3, 3)` (`Conv2dNormAct(in_ch=2, ...)`, where `gcd(2,64)=2`
   survives as the group count, `modules.py:49`).
3. **The deep-filter coefficients.** The decoder emits `df_order * 2` channels, laid out as
   `(order, real|imag)` and reshaped by `DfOutputReshapeMF` (`deepfilternet3.py:257-275`).
   With `df_order = 5` that is 10 channels — which is exactly the BatchNorm width seen in
   `df_dec.df_convp.3.*` `(10,)` in v2 and v3, and the 10 output channels of
   `clc_dec.clc_convp.sconv.weight` `(10, 64, 1, 1)` in v1 (which becomes `df_dec.convp.sconv.weight`
   under the §1.1(a) rename).

So the real/imaginary pairs the port deals with are **channel-axis conventions**, not stored
complex tensors: (a) the 2-channel complex spectrogram into `df_conv0`, and (b) the
`df_order*2 = 10`-channel coefficient output.

---

## 2. v1 — DeepFilterNet (`model/DeepFilterNet/model_30.ckpt`)

- **Wrapper key:** none — bare `collections.OrderedDict` of 302 tensors.
- **Tensors:** 302 (288 float32 + 14 int64)
- **Parameters:** 1,876,889 (1,876,875 excluding int64)
- **Bytes:** 7,507,612
- **Naming scheme:** `convkxf` names (`sconv` / `1x1conv` / `norm`), complex path prefixed `clc`.

### 2.1 Classification summary

| group | tensors | params | bytes |
| --- | --- | --- | --- |
| A. Filterbank / ERB constants | 1 | 15,392 | 61,568 |
| B. Encoder embedding GRU (`enc.emb_gru`) | 99 | 648,192 | 2,592,768 |
| C. Local-SNR head (`enc.lsnr_fc`) | 2 | 513 | 2,052 |
| D. Encoder feature extractor (`enc.*`) | 57 | 221,446 | 885,808 |
| E. ERB mask decoder (`erb_dec.*`) | 67 | 65,544 | 262,204 |
| F. Complex (CL) path (`clc_dec.*` + `enc.clc_*`) | 76 | 925,802 | 3,703,212 |
| **total** | **302** | **1,876,889** | **7,507,612** |

Notes on the grouping:

- **Post-filter: none.** `mask_pf = False` (config:54). The Valin-style post-filter
  (`Mask.pf`, `modules.py:235-246`) is parameter-free — arithmetic on the mask with a fixed
  `beta = 0.02`. There is no post-filter tensor in any version.
- **Normalization running stats:** the 14 int64 `num_batches_tracked` scalars plus the matching
  `running_mean` / `running_var` float pairs. Inference needs only `running_mean`, `running_var`,
  `weight`, `bias`; `num_batches_tracked` is unused at inference and can be dropped.
- **Training-only / optimizer state: none present.** There is no optimizer, scheduler, epoch or
  gradient tensor in the file — it is a pure inference state_dict.
- **Non-tensor entries: none.** Every one of the 302 values is a `torch.Tensor`.
- **`.h0` tensors (5 of them):** `enc.emb_gru.grus.{0,1,2}.h0` and `clc_dec.clc_gru.grus.{0,1}.h0`,
  each `(8, 32, 64)`. These are `GroupedGRU`'s per-group initial hidden states. The current
  reference model does not have them, and they are deliberately skipped when loading —
  `checkpoint.py:100` (`if key.endswith(".h0") or "erb_comp" in key: continue`). They are
  *initial* states only, and **all five are exactly zero** (verified: `(sd[k] == 0).all()` is true
  for every one). Streaming inference starts from zeros anyway. **Do not load them.**
- **Oversized buffer in the reference, not the checkpoint:** the reference `init_model()` builds
  `mask.erb_inv_fb` at `(481, 481)` because it passes the 1-D ERB widths where a 2-D matrix is
  expected. The checkpoint's `(32, 481)` is the correct shape. **Trust the file.**

### 2.2 Final config.ini (verbatim, 72 lines)

```ini
[train]
seed = 43
device = 
model = deepfilternet
jit = true
mask_only = false
df_only = false
lr = 0.001
weight_decay = 0.0
optimizer = adamw
batch_size = 32
batch_size_eval = 16
num_workers = 4
max_sample_len_s = 3.0
p_atten_lim = 0.0
p_reverb = 0.05
overfit = false
start_eval = true
max_epochs = 30
log_freq = 100
detect_anomaly = false
min_nb_erb_freqs = 2

[df]
sr = 48000
fft_size = 960
hop_size = 480
nb_erb = 32
nb_df = 96
norm_tau = 1
lsnr_max = 35
lsnr_min = -15
min_nb_erb_freqs = 2

[deepfilternet]
df_order = 5
df_lookahead = 1
conv_lookahead = 2
model_lookahead = 2
conv_k_enc = 2
conv_k_dec = 2
conv_ch = 64
conv_depthwise = True
emb_hidden_dim = 512
emb_num_layers = 3
df_hidden_dim = 512
df_num_layers = 2
gru_groups = 8
linear_groups = 8
group_shuffle = True
conv_dec_mode = transposed
convt_depthwise = True
dfop_method = real_unfold
mask_pf = False
conv_width_factor = 1

[maskloss]
factor = 0
mask = iam
gamma = 0.6
gamma_pred = 0.6
f_under = 1

[dfalphaloss]
factor = 1000

[spectralloss]
factor_magnitude = 20000
factor_complex = 20000
gamma = 0.6
```

### 2.3 Full tensor table

<!-- BEGIN v1 -->
#### A. Filterbank / ERB constants (buffers) — 1 tensors, 15,392 params

| key | shape | dtype |
| --- | --- | --- |
| `mask.erb_inv_fb` | (32, 481) | float32 |

#### B. Encoder embedding GRU stack (`enc.emb_gru`) — 99 tensors, 648,192 params

| key | shape | dtype |
| --- | --- | --- |
| `enc.emb_gru.grus.0.h0` | (8, 32, 64) | float32 |
| `enc.emb_gru.grus.0.layers.0.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.0.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.0.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.0.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.1.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.1.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.1.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.1.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.2.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.2.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.2.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.2.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.3.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.3.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.3.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.3.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.4.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.4.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.4.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.4.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.5.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.5.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.5.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.5.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.6.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.6.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.6.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.6.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.7.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.7.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.0.layers.7.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.0.layers.7.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.h0` | (8, 32, 64) | float32 |
| `enc.emb_gru.grus.1.layers.0.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.0.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.0.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.0.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.1.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.1.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.1.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.1.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.2.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.2.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.2.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.2.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.3.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.3.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.3.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.3.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.4.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.4.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.4.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.4.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.5.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.5.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.5.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.5.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.6.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.6.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.6.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.6.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.7.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.7.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.1.layers.7.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.1.layers.7.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.h0` | (8, 32, 64) | float32 |
| `enc.emb_gru.grus.2.layers.0.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.0.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.0.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.0.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.1.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.1.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.1.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.1.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.2.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.2.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.2.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.2.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.3.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.3.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.3.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.3.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.4.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.4.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.4.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.4.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.5.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.5.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.5.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.5.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.6.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.6.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.6.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.6.bias_hh_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.7.weight_ih_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.7.weight_hh_l0` | (192, 64) | float32 |
| `enc.emb_gru.grus.2.layers.7.bias_ih_l0` | (192) | float32 |
| `enc.emb_gru.grus.2.layers.7.bias_hh_l0` | (192) | float32 |

#### C. Local-SNR (LSNR) head (`enc.lsnr_fc`) — 2 tensors, 513 params

| key | shape | dtype |
| --- | --- | --- |
| `enc.lsnr_fc.0.weight` | (1, 512) | float32 |
| `enc.lsnr_fc.0.bias` | (1) | float32 |

#### D. Encoder feature extractor (`enc.*`) — 27 tensors, 14,852 params

| key | shape | dtype |
| --- | --- | --- |
| `enc.erb_conv0.sconv.weight` | (64, 1, 2, 3) | float32 |
| `enc.erb_conv0.norm.weight` | (64) | float32 |
| `enc.erb_conv0.norm.bias` | (64) | float32 |
| `enc.erb_conv0.norm.running_mean` | (64) | float32 |
| `enc.erb_conv0.norm.running_var` | (64) | float32 |
| `enc.erb_conv0.norm.num_batches_tracked` | () | int64 |
| `enc.erb_conv1.sconv.weight` | (64, 1, 2, 3) | float32 |
| `enc.erb_conv1.1x1conv.weight` | (64, 64, 1, 1) | float32 |
| `enc.erb_conv1.norm.weight` | (64) | float32 |
| `enc.erb_conv1.norm.bias` | (64) | float32 |
| `enc.erb_conv1.norm.running_mean` | (64) | float32 |
| `enc.erb_conv1.norm.running_var` | (64) | float32 |
| `enc.erb_conv1.norm.num_batches_tracked` | () | int64 |
| `enc.erb_conv2.sconv.weight` | (64, 1, 2, 3) | float32 |
| `enc.erb_conv2.1x1conv.weight` | (64, 64, 1, 1) | float32 |
| `enc.erb_conv2.norm.weight` | (64) | float32 |
| `enc.erb_conv2.norm.bias` | (64) | float32 |
| `enc.erb_conv2.norm.running_mean` | (64) | float32 |
| `enc.erb_conv2.norm.running_var` | (64) | float32 |
| `enc.erb_conv2.norm.num_batches_tracked` | () | int64 |
| `enc.erb_conv3.sconv.weight` | (64, 1, 2, 3) | float32 |
| `enc.erb_conv3.1x1conv.weight` | (64, 64, 1, 1) | float32 |
| `enc.erb_conv3.norm.weight` | (64) | float32 |
| `enc.erb_conv3.norm.bias` | (64) | float32 |
| `enc.erb_conv3.norm.running_mean` | (64) | float32 |
| `enc.erb_conv3.norm.running_var` | (64) | float32 |
| `enc.erb_conv3.norm.num_batches_tracked` | () | int64 |

#### E. ERB mask decoder (`erb_dec.*`) — 67 tensors, 65,544 params

| key | shape | dtype |
| --- | --- | --- |
| `erb_dec.fc_emb.0.layers.0.weight` | (64, 64) | float32 |
| `erb_dec.fc_emb.0.layers.0.bias` | (64) | float32 |
| `erb_dec.fc_emb.0.layers.1.weight` | (64, 64) | float32 |
| `erb_dec.fc_emb.0.layers.1.bias` | (64) | float32 |
| `erb_dec.fc_emb.0.layers.2.weight` | (64, 64) | float32 |
| `erb_dec.fc_emb.0.layers.2.bias` | (64) | float32 |
| `erb_dec.fc_emb.0.layers.3.weight` | (64, 64) | float32 |
| `erb_dec.fc_emb.0.layers.3.bias` | (64) | float32 |
| `erb_dec.fc_emb.0.layers.4.weight` | (64, 64) | float32 |
| `erb_dec.fc_emb.0.layers.4.bias` | (64) | float32 |
| `erb_dec.fc_emb.0.layers.5.weight` | (64, 64) | float32 |
| `erb_dec.fc_emb.0.layers.5.bias` | (64) | float32 |
| `erb_dec.fc_emb.0.layers.6.weight` | (64, 64) | float32 |
| `erb_dec.fc_emb.0.layers.6.bias` | (64) | float32 |
| `erb_dec.fc_emb.0.layers.7.weight` | (64, 64) | float32 |
| `erb_dec.fc_emb.0.layers.7.bias` | (64) | float32 |
| `erb_dec.conv3p.sconv.weight` | (64, 1, 1, 1) | float32 |
| `erb_dec.conv3p.1x1conv.weight` | (64, 64, 1, 1) | float32 |
| `erb_dec.conv3p.norm.weight` | (64) | float32 |
| `erb_dec.conv3p.norm.bias` | (64) | float32 |
| `erb_dec.conv3p.norm.running_mean` | (64) | float32 |
| `erb_dec.conv3p.norm.running_var` | (64) | float32 |
| `erb_dec.conv3p.norm.num_batches_tracked` | () | int64 |
| `erb_dec.convt3.sconv.weight` | (64, 1, 2, 3) | float32 |
| `erb_dec.convt3.1x1conv.weight` | (64, 64, 1, 1) | float32 |
| `erb_dec.convt3.norm.weight` | (64) | float32 |
| `erb_dec.convt3.norm.bias` | (64) | float32 |
| `erb_dec.convt3.norm.running_mean` | (64) | float32 |
| `erb_dec.convt3.norm.running_var` | (64) | float32 |
| `erb_dec.convt3.norm.num_batches_tracked` | () | int64 |
| `erb_dec.conv2p.sconv.weight` | (64, 1, 1, 1) | float32 |
| `erb_dec.conv2p.1x1conv.weight` | (64, 64, 1, 1) | float32 |
| `erb_dec.conv2p.norm.weight` | (64) | float32 |
| `erb_dec.conv2p.norm.bias` | (64) | float32 |
| `erb_dec.conv2p.norm.running_mean` | (64) | float32 |
| `erb_dec.conv2p.norm.running_var` | (64) | float32 |
| `erb_dec.conv2p.norm.num_batches_tracked` | () | int64 |
| `erb_dec.convt2.sconvt.weight` | (64, 1, 2, 3) | float32 |
| `erb_dec.convt2.1x1conv.weight` | (64, 64, 1, 1) | float32 |
| `erb_dec.convt2.norm.weight` | (64) | float32 |
| `erb_dec.convt2.norm.bias` | (64) | float32 |
| `erb_dec.convt2.norm.running_mean` | (64) | float32 |
| `erb_dec.convt2.norm.running_var` | (64) | float32 |
| `erb_dec.convt2.norm.num_batches_tracked` | () | int64 |
| `erb_dec.conv1p.sconv.weight` | (64, 1, 1, 1) | float32 |
| `erb_dec.conv1p.1x1conv.weight` | (64, 64, 1, 1) | float32 |
| `erb_dec.conv1p.norm.weight` | (64) | float32 |
| `erb_dec.conv1p.norm.bias` | (64) | float32 |
| `erb_dec.conv1p.norm.running_mean` | (64) | float32 |
| `erb_dec.conv1p.norm.running_var` | (64) | float32 |
| `erb_dec.conv1p.norm.num_batches_tracked` | () | int64 |
| `erb_dec.convt1.sconvt.weight` | (64, 1, 2, 3) | float32 |
| `erb_dec.convt1.1x1conv.weight` | (64, 64, 1, 1) | float32 |
| `erb_dec.convt1.norm.weight` | (64) | float32 |
| `erb_dec.convt1.norm.bias` | (64) | float32 |
| `erb_dec.convt1.norm.running_mean` | (64) | float32 |
| `erb_dec.convt1.norm.running_var` | (64) | float32 |
| `erb_dec.convt1.norm.num_batches_tracked` | () | int64 |
| `erb_dec.conv0p.sconv.weight` | (64, 1, 1, 1) | float32 |
| `erb_dec.conv0p.1x1conv.weight` | (64, 64, 1, 1) | float32 |
| `erb_dec.conv0p.norm.weight` | (64) | float32 |
| `erb_dec.conv0p.norm.bias` | (64) | float32 |
| `erb_dec.conv0p.norm.running_mean` | (64) | float32 |
| `erb_dec.conv0p.norm.running_var` | (64) | float32 |
| `erb_dec.conv0p.norm.num_batches_tracked` | () | int64 |
| `erb_dec.conv0_out.sconv.weight` | (1, 64, 2, 3) | float32 |
| `erb_dec.conv0_out.sconv.bias` | (1) | float32 |

#### F. Complex (CL) path — decoder `clc_dec.*` and `enc.clc_*`  [v1 only] — 106 tensors, 1,132,396 params

| key | shape | dtype |
| --- | --- | --- |
| `enc.clc_conv0.sconv.weight` | (64, 1, 2, 3) | float32 |
| `enc.clc_conv0.1x1conv.weight` | (64, 64, 1, 1) | float32 |
| `enc.clc_conv0.norm.weight` | (64) | float32 |
| `enc.clc_conv0.norm.bias` | (64) | float32 |
| `enc.clc_conv0.norm.running_mean` | (64) | float32 |
| `enc.clc_conv0.norm.running_var` | (64) | float32 |
| `enc.clc_conv0.norm.num_batches_tracked` | () | int64 |
| `enc.clc_conv1.sconv.weight` | (64, 1, 2, 3) | float32 |
| `enc.clc_conv1.1x1conv.weight` | (64, 64, 1, 1) | float32 |
| `enc.clc_conv1.norm.weight` | (64) | float32 |
| `enc.clc_conv1.norm.bias` | (64) | float32 |
| `enc.clc_conv1.norm.running_mean` | (64) | float32 |
| `enc.clc_conv1.norm.running_var` | (64) | float32 |
| `enc.clc_conv1.norm.num_batches_tracked` | () | int64 |
| `enc.clc_fc_emb.layers.0.weight` | (64, 384) | float32 |
| `enc.clc_fc_emb.layers.0.bias` | (64) | float32 |
| `enc.clc_fc_emb.layers.1.weight` | (64, 384) | float32 |
| `enc.clc_fc_emb.layers.1.bias` | (64) | float32 |
| `enc.clc_fc_emb.layers.2.weight` | (64, 384) | float32 |
| `enc.clc_fc_emb.layers.2.bias` | (64) | float32 |
| `enc.clc_fc_emb.layers.3.weight` | (64, 384) | float32 |
| `enc.clc_fc_emb.layers.3.bias` | (64) | float32 |
| `enc.clc_fc_emb.layers.4.weight` | (64, 384) | float32 |
| `enc.clc_fc_emb.layers.4.bias` | (64) | float32 |
| `enc.clc_fc_emb.layers.5.weight` | (64, 384) | float32 |
| `enc.clc_fc_emb.layers.5.bias` | (64) | float32 |
| `enc.clc_fc_emb.layers.6.weight` | (64, 384) | float32 |
| `enc.clc_fc_emb.layers.6.bias` | (64) | float32 |
| `enc.clc_fc_emb.layers.7.weight` | (64, 384) | float32 |
| `enc.clc_fc_emb.layers.7.bias` | (64) | float32 |
| `clc_dec.clc_convp.sconv.weight` | (10, 64, 1, 1) | float32 |
| `clc_dec.clc_convp.norm.weight` | (10) | float32 |
| `clc_dec.clc_convp.norm.bias` | (10) | float32 |
| `clc_dec.clc_convp.norm.running_mean` | (10) | float32 |
| `clc_dec.clc_convp.norm.running_var` | (10) | float32 |
| `clc_dec.clc_convp.norm.num_batches_tracked` | () | int64 |
| `clc_dec.clc_gru.grus.0.h0` | (8, 32, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.0.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.0.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.0.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.0.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.1.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.1.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.1.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.1.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.2.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.2.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.2.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.2.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.3.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.3.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.3.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.3.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.4.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.4.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.4.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.4.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.5.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.5.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.5.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.5.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.6.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.6.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.6.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.6.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.7.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.7.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.0.layers.7.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.0.layers.7.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.h0` | (8, 32, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.0.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.0.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.0.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.0.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.1.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.1.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.1.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.1.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.2.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.2.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.2.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.2.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.3.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.3.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.3.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.3.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.4.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.4.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.4.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.4.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.5.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.5.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.5.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.5.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.6.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.6.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.6.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.6.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.7.weight_ih_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.7.weight_hh_l0` | (192, 64) | float32 |
| `clc_dec.clc_gru.grus.1.layers.7.bias_ih_l0` | (192) | float32 |
| `clc_dec.clc_gru.grus.1.layers.7.bias_hh_l0` | (192) | float32 |
| `clc_dec.clc_fc_out.0.weight` | (960, 512) | float32 |
| `clc_dec.clc_fc_out.0.bias` | (960) | float32 |
| `clc_dec.clc_fc_a.0.weight` | (1, 512) | float32 |
| `clc_dec.clc_fc_a.0.bias` | (1) | float32 |

<!-- END v1 -->

### 2.4 What the C++ port must load (v1)

The minimal inference-time parameter set. Everything here is required; nothing else is.

| purpose | tensors |
| --- | --- |
| ERB mask expansion | `mask.erb_inv_fb` `(32, 481)` |
| ERB encoder front-end | `enc.erb_conv0..3.{sconv.weight, [1x1conv.weight], norm.*}` |
| Complex encoder (`clc`) | `enc.clc_conv{0,1}.{sconv.weight, 1x1conv.weight, norm.*}` |
| Complex-to-embedding | `enc.clc_fc_emb.layers.0..7.{weight,bias}` — 8 x (`(64,384)`, `(64,)`) |
| ERB-to-embedding | *none* — v1 computes `emb = e3 + cemb` with no projection |
| Embedding GRU | `enc.emb_gru.grus.{0,1,2}.layers.{0..7}.{weight_ih_l0, weight_hh_l0, bias_ih_l0, bias_hh_l0}` |
| LSNR head | `enc.lsnr_fc.0.weight` `(1,512)`, `enc.lsnr_fc.0.bias` `(1,)` |
| ERB mask decoder | `erb_dec.fc_emb.0.layers.0..7.{weight,bias}`; `erb_dec.conv{3,2,1,0}p.{sconv.weight, 1x1conv.weight, norm.*}`; `erb_dec.convt{3,2,1}.{sconvt.weight, 1x1conv.weight, norm.*}`; `erb_dec.conv0_out.sconv.{weight,bias}` |
| Deep-filter decoder | `clc_dec.clc_convp.{sconv.weight, norm.*}`; `clc_dec.clc_gru.grus.{0,1}.layers.0..7.*`; `clc_dec.clc_fc_out.0.{weight,bias}`; `clc_dec.clc_fc_a.0.{weight,bias}` |
| **not loaded** | the 5 `.h0` initial-hidden tensors; all 14 `num_batches_tracked` scalars |

Counts: **302 total - 5 `.h0` = 297 inference-relevant tensors**, of which **283 carry float32
data** (297 - 14 `num_batches_tracked`). Dropping `num_batches_tracked` at conversion time leaves
283 float tensors to upload.

> v1 ships **no** forward ERB filterbank (`erb_fb`) — only the inverse `mask.erb_inv_fb`. The
> forward ERB transform for feature extraction is generated at runtime from `DF.erb_widths()`
> (`deepfilternet.py:59`), so the C++ port must reproduce the band widths. Recover them from the
> shipped matrix instead of re-deriving the Bark allocation: for v1's *unnormalized* inverse,
> each **row** of `mask.erb_inv_fb` `(32, 481)` contains 1.0 exactly across its band (the only
> distinct values are 0.0 and 1.0), so `widths[i] = count_nonzero(mask.erb_inv_fb[i])`. Verified:
> this yields `[2,2,2,2,2,2,2,2,2,2,2,2,2,5,5,7,7,8,10,12,13,15,18,20,24,28,31,37,42,50,56,67]`,
> summing to 481 — **byte-identical to the widths recovered from v2's and v3's dense `erb_fb`.**

---

## 3. v2 — DeepFilterNet2 (`model/DeepFilterNet2/model_96.ckpt.best`)

- **Wrapper key:** none — bare `collections.OrderedDict` of 133 tensors.
- **Tensors:** 133 (118 float32 + 15 int64)
- **Parameters:** 2,338,785 (2,338,770 excluding int64)
- **Bytes:** 9,355,200
- **Naming scheme:** positional `Conv2dNormAct` indices; complex path named `df`.

### 3.1 Classification summary

| group | tensors | params | bytes |
| --- | --- | --- | --- |
| A. Filterbank / ERB constants | 4 | 30,848 | 123,392 |
| B. Encoder embedding GRU (`enc.emb_gru`) | 5 | 427,520 | 1,710,080 |
| C. Local-SNR head (`enc.lsnr_fc`) | 2 | 257 | 1,028 |
| D. Encoder feature extractor (`enc.*`) | 42 | 220,550 | 882,224 |
| E. ERB mask decoder (`erb_dec.*`) | 61 | 829,196 | 3,316,816 |
| G. Deep-filter decoder (`df_dec.*`) | 19 | 830,414 | 3,321,660 |
| **total** | **133** | **2,338,785** | **9,355,200** |

- **Post-filter: none.** `mask_pf = False` (config:51); no tensor.
- **Training-only / optimizer state: none.** Pure inference state_dict.
- **Non-tensor entries: none.** All 133 values are tensors.
- **No `.h0` tensors** in v2 — this checkpoint predates the `.h0` mechanism present in v1.
- **15 `num_batches_tracked` int64 scalars**, one per BatchNorm2d. Unused at inference.

### 3.2 Final config.ini (verbatim, 109 lines)

```ini
[train]
seed = 43
device = 
model = deepfilternet2
jit = false
mask_only = false
df_only = false
batch_size = 96
batch_size_eval = 128
num_workers = 16
max_sample_len_s = 3.0
p_atten_lim = 0.0
p_reverb = 0.1
overfit = false
max_epochs = 100
log_freq = 100
log_timings = False
validation_criteria = loss
validation_criteria_rule = min
early_stopping_patience = 15
global_ds_sampling_f = 1
num_prefetch_batches = 8
dataloader_snrs = -5,0,5,10,20,40
detect_anomaly = false
batch_size_scheduling = 0/8,1/16,2/24,5/32,10/64,20/128,40/9999
start_eval = true
validation_set_caching = false

[df]
sr = 48000
fft_size = 960
hop_size = 480
nb_erb = 32
nb_df = 96
norm_tau = 1
lsnr_max = 35
lsnr_min = -15
min_nb_erb_freqs = 2
pad_mode = input_specf

[deepfilternet]
conv_lookahead = 2
conv_ch = 64
conv_depthwise = True
emb_hidden_dim = 256
emb_num_layers = 3
gru_groups = 8
linear_groups = 8
conv_dec_mode = transposed
convt_depthwise = True
mask_pf = False
df_order = 5
df_lookahead = 2
df_hidden_dim = 256
df_num_layers = 2
dfop_method = df
group_shuffle = False
conv_kernel = 1,3
df_gru_skip = none
df_output_layer = groupedlinear
gru_type = squeeze
df_pathway_kernel_size_t = 5
df_n_iter = 1
enc_concat = True
conv_kernel_inp = 3,3

[localsnrloss]
factor = 1e-3

[maskloss]
factor = 0
mask = iam
gamma = 0.6
gamma_pred = 0.6
f_under = 1

[spectralloss]
factor_magnitude = 1000
factor_complex = 1000
gamma = 0.3

[dfalphaloss]
factor = 0.0

[multiresspecloss]
factor = 500
factor_complex = 500
gamma = 0.3
fft_sizes = 256,512,1024

[optim]
lr = 0.001
momentum = 0
weight_decay = 1e-12
weight_decay_end = 0.05
optimizer = adamw
lr_min = 1e-06
lr_warmup = 0.0001
warmup_epochs = 3
lr_cycle_mul = 1.0
lr_cycle_decay = 0.5
lr_cycle_limit = 1
lr_update_per_epoch = False
lr_cycle_epochs = -1

[sdrloss]
factor = 0.0
segmental_ws = 0
```

### 3.3 Full tensor table

<!-- BEGIN v2 -->
#### A. Filterbank / ERB constants (buffers) — 4 tensors, 30,848 params

| key | shape | dtype |
| --- | --- | --- |
| `erb_fb` | (481, 32) | float32 |
| `erb_comp.c` | (32) | float32 |
| `erb_comp.mn` | (32) | float32 |
| `mask.erb_inv_fb` | (32, 481) | float32 |

#### B. Encoder embedding GRU stack (`enc.emb_gru`) — 5 tensors, 427,520 params

| key | shape | dtype |
| --- | --- | --- |
| `enc.emb_gru.linear_in.0.weight` | (8, 128, 32) | float32 |
| `enc.emb_gru.gru.weight_ih_l0` | (768, 256) | float32 |
| `enc.emb_gru.gru.weight_hh_l0` | (768, 256) | float32 |
| `enc.emb_gru.gru.bias_ih_l0` | (768) | float32 |
| `enc.emb_gru.gru.bias_hh_l0` | (768) | float32 |

#### C. Local-SNR (LSNR) head (`enc.lsnr_fc`) — 2 tensors, 257 params

| key | shape | dtype |
| --- | --- | --- |
| `enc.lsnr_fc.0.weight` | (1, 256) | float32 |
| `enc.lsnr_fc.0.bias` | (1) | float32 |

#### D. Encoder feature extractor (`enc.*`) — 42 tensors, 220,550 params

| key | shape | dtype |
| --- | --- | --- |
| `enc.erb_conv0.1.weight` | (64, 1, 3, 3) | float32 |
| `enc.erb_conv0.2.weight` | (64) | float32 |
| `enc.erb_conv0.2.bias` | (64) | float32 |
| `enc.erb_conv0.2.running_mean` | (64) | float32 |
| `enc.erb_conv0.2.running_var` | (64) | float32 |
| `enc.erb_conv0.2.num_batches_tracked` | () | int64 |
| `enc.erb_conv1.0.weight` | (64, 1, 1, 3) | float32 |
| `enc.erb_conv1.1.weight` | (64, 64, 1, 1) | float32 |
| `enc.erb_conv1.2.weight` | (64) | float32 |
| `enc.erb_conv1.2.bias` | (64) | float32 |
| `enc.erb_conv1.2.running_mean` | (64) | float32 |
| `enc.erb_conv1.2.running_var` | (64) | float32 |
| `enc.erb_conv1.2.num_batches_tracked` | () | int64 |
| `enc.erb_conv2.0.weight` | (64, 1, 1, 3) | float32 |
| `enc.erb_conv2.1.weight` | (64, 64, 1, 1) | float32 |
| `enc.erb_conv2.2.weight` | (64) | float32 |
| `enc.erb_conv2.2.bias` | (64) | float32 |
| `enc.erb_conv2.2.running_mean` | (64) | float32 |
| `enc.erb_conv2.2.running_var` | (64) | float32 |
| `enc.erb_conv2.2.num_batches_tracked` | () | int64 |
| `enc.erb_conv3.0.weight` | (64, 1, 1, 3) | float32 |
| `enc.erb_conv3.1.weight` | (64, 64, 1, 1) | float32 |
| `enc.erb_conv3.2.weight` | (64) | float32 |
| `enc.erb_conv3.2.bias` | (64) | float32 |
| `enc.erb_conv3.2.running_mean` | (64) | float32 |
| `enc.erb_conv3.2.running_var` | (64) | float32 |
| `enc.erb_conv3.2.num_batches_tracked` | () | int64 |
| `enc.df_conv0.1.weight` | (64, 1, 3, 3) | float32 |
| `enc.df_conv0.2.weight` | (64, 64, 1, 1) | float32 |
| `enc.df_conv0.3.weight` | (64) | float32 |
| `enc.df_conv0.3.bias` | (64) | float32 |
| `enc.df_conv0.3.running_mean` | (64) | float32 |
| `enc.df_conv0.3.running_var` | (64) | float32 |
| `enc.df_conv0.3.num_batches_tracked` | () | int64 |
| `enc.df_conv1.0.weight` | (64, 1, 1, 3) | float32 |
| `enc.df_conv1.1.weight` | (64, 64, 1, 1) | float32 |
| `enc.df_conv1.2.weight` | (64) | float32 |
| `enc.df_conv1.2.bias` | (64) | float32 |
| `enc.df_conv1.2.running_mean` | (64) | float32 |
| `enc.df_conv1.2.running_var` | (64) | float32 |
| `enc.df_conv1.2.num_batches_tracked` | () | int64 |
| `enc.df_fc_emb.0.weight` | (8, 384, 64) | float32 |

#### E. ERB mask decoder (`erb_dec.*`) — 61 tensors, 829,196 params

| key | shape | dtype |
| --- | --- | --- |
| `erb_dec.emb_gru.linear_in.0.weight` | (8, 32, 32) | float32 |
| `erb_dec.emb_gru.gru.weight_ih_l0` | (768, 256) | float32 |
| `erb_dec.emb_gru.gru.weight_hh_l0` | (768, 256) | float32 |
| `erb_dec.emb_gru.gru.bias_ih_l0` | (768) | float32 |
| `erb_dec.emb_gru.gru.bias_hh_l0` | (768) | float32 |
| `erb_dec.emb_gru.gru.weight_ih_l1` | (768, 256) | float32 |
| `erb_dec.emb_gru.gru.weight_hh_l1` | (768, 256) | float32 |
| `erb_dec.emb_gru.gru.bias_ih_l1` | (768) | float32 |
| `erb_dec.emb_gru.gru.bias_hh_l1` | (768) | float32 |
| `erb_dec.emb_gru.linear_out.0.weight` | (8, 32, 64) | float32 |
| `erb_dec.conv3p.0.weight` | (64, 1, 1, 1) | float32 |
| `erb_dec.conv3p.1.weight` | (64) | float32 |
| `erb_dec.conv3p.1.bias` | (64) | float32 |
| `erb_dec.conv3p.1.running_mean` | (64) | float32 |
| `erb_dec.conv3p.1.running_var` | (64) | float32 |
| `erb_dec.conv3p.1.num_batches_tracked` | () | int64 |
| `erb_dec.convt3.0.weight` | (64, 1, 1, 3) | float32 |
| `erb_dec.convt3.1.weight` | (64, 64, 1, 1) | float32 |
| `erb_dec.convt3.2.weight` | (64) | float32 |
| `erb_dec.convt3.2.bias` | (64) | float32 |
| `erb_dec.convt3.2.running_mean` | (64) | float32 |
| `erb_dec.convt3.2.running_var` | (64) | float32 |
| `erb_dec.convt3.2.num_batches_tracked` | () | int64 |
| `erb_dec.conv2p.0.weight` | (64, 1, 1, 1) | float32 |
| `erb_dec.conv2p.1.weight` | (64) | float32 |
| `erb_dec.conv2p.1.bias` | (64) | float32 |
| `erb_dec.conv2p.1.running_mean` | (64) | float32 |
| `erb_dec.conv2p.1.running_var` | (64) | float32 |
| `erb_dec.conv2p.1.num_batches_tracked` | () | int64 |
| `erb_dec.convt2.0.weight` | (64, 1, 1, 3) | float32 |
| `erb_dec.convt2.1.weight` | (64, 64, 1, 1) | float32 |
| `erb_dec.convt2.2.weight` | (64) | float32 |
| `erb_dec.convt2.2.bias` | (64) | float32 |
| `erb_dec.convt2.2.running_mean` | (64) | float32 |
| `erb_dec.convt2.2.running_var` | (64) | float32 |
| `erb_dec.convt2.2.num_batches_tracked` | () | int64 |
| `erb_dec.conv1p.0.weight` | (64, 1, 1, 1) | float32 |
| `erb_dec.conv1p.1.weight` | (64) | float32 |
| `erb_dec.conv1p.1.bias` | (64) | float32 |
| `erb_dec.conv1p.1.running_mean` | (64) | float32 |
| `erb_dec.conv1p.1.running_var` | (64) | float32 |
| `erb_dec.conv1p.1.num_batches_tracked` | () | int64 |
| `erb_dec.convt1.0.weight` | (64, 1, 1, 3) | float32 |
| `erb_dec.convt1.1.weight` | (64, 64, 1, 1) | float32 |
| `erb_dec.convt1.2.weight` | (64) | float32 |
| `erb_dec.convt1.2.bias` | (64) | float32 |
| `erb_dec.convt1.2.running_mean` | (64) | float32 |
| `erb_dec.convt1.2.running_var` | (64) | float32 |
| `erb_dec.convt1.2.num_batches_tracked` | () | int64 |
| `erb_dec.conv0p.0.weight` | (64, 1, 1, 1) | float32 |
| `erb_dec.conv0p.1.weight` | (64) | float32 |
| `erb_dec.conv0p.1.bias` | (64) | float32 |
| `erb_dec.conv0p.1.running_mean` | (64) | float32 |
| `erb_dec.conv0p.1.running_var` | (64) | float32 |
| `erb_dec.conv0p.1.num_batches_tracked` | () | int64 |
| `erb_dec.conv0_out.0.weight` | (1, 64, 1, 3) | float32 |
| `erb_dec.conv0_out.1.weight` | (1) | float32 |
| `erb_dec.conv0_out.1.bias` | (1) | float32 |
| `erb_dec.conv0_out.1.running_mean` | (1) | float32 |
| `erb_dec.conv0_out.1.running_var` | (1) | float32 |
| `erb_dec.conv0_out.1.num_batches_tracked` | () | int64 |

#### G. Deep-filter decoder (`df_dec.*`) — 19 tensors, 830,414 params

| key | shape | dtype |
| --- | --- | --- |
| `df_dec.df_convp.1.weight` | (10, 32, 5, 1) | float32 |
| `df_dec.df_convp.2.weight` | (10, 10, 1, 1) | float32 |
| `df_dec.df_convp.3.weight` | (10) | float32 |
| `df_dec.df_convp.3.bias` | (10) | float32 |
| `df_dec.df_convp.3.running_mean` | (10) | float32 |
| `df_dec.df_convp.3.running_var` | (10) | float32 |
| `df_dec.df_convp.3.num_batches_tracked` | () | int64 |
| `df_dec.df_gru.linear_in.0.weight` | (8, 32, 32) | float32 |
| `df_dec.df_gru.gru.weight_ih_l0` | (768, 256) | float32 |
| `df_dec.df_gru.gru.weight_hh_l0` | (768, 256) | float32 |
| `df_dec.df_gru.gru.bias_ih_l0` | (768) | float32 |
| `df_dec.df_gru.gru.bias_hh_l0` | (768) | float32 |
| `df_dec.df_gru.gru.weight_ih_l1` | (768, 256) | float32 |
| `df_dec.df_gru.gru.weight_hh_l1` | (768, 256) | float32 |
| `df_dec.df_gru.gru.bias_ih_l1` | (768) | float32 |
| `df_dec.df_gru.gru.bias_hh_l1` | (768) | float32 |
| `df_dec.df_out.0.weight` | (8, 32, 120) | float32 |
| `df_dec.df_fc_a.0.weight` | (1, 256) | float32 |
| `df_dec.df_fc_a.0.bias` | (1) | float32 |

<!-- END v2 -->

### 3.4 The two v2-only tensors: `erb_comp.c` / `erb_comp.mn`

v2 is the only checkpoint carrying `erb_comp.c` and `erb_comp.mn`, each `(32,)` float32. **Both are
constants, not learned weights:** `.c` is 0.3 in all 32 entries and `.mn` is −0.2 in all 32 entries
(verified bitwise). They are the Opus-style dB-domain ERB compression coefficients
`10^(gamma/10)`-style pairs used by `band_compr` / `erb_compr_with_output`
(`reference/DeepFilterNet2/libDF/src/lib.rs:210`, `reference/deepfilternet/libDF/src/transforms.rs:221`).

They are **not** part of the shipped `df.deepfilternet2.DfNet` module signature — loading the
checkpoint into that model produces exactly these two unexpected keys, which is why
`reference/deepfilternet/DeepFilterNet/df/checkpoint.py:100` whitelists them:
`if key.endswith(".h0") or "erb_comp" in key: continue`. Neither name was consumed anywhere in
the v2 inference path we could locate in `reference/`.

**Recommendation for the port: ignore both.** Because they are uniform constants, hard-coding
`c = 0.3`, `mn = -0.2` (if the ERB dB compression is needed at all) reproduces them exactly; do not
carry 64 learnable-looking parameters into GGUF.

### 3.5 What the C++ port must load (v2)

| purpose | tensors |
| --- | --- |
| Forward ERB analysis transform | `erb_fb` `(481, 32)` |
| ERB mask expansion | `mask.erb_inv_fb` `(32, 481)` |
| ERB encoder front-end | `enc.erb_conv0..3.*` |
| Complex encoder (`df`) | `enc.df_conv{0,1}.*` |
| Complex-to-embedding | `enc.df_fc_emb.0.weight` `(8, 384, 64)` |
| Encoder embedding GRU | `enc.emb_gru.linear_in.0.weight` `(8,128,32)`; `enc.emb_gru.gru.{weight_ih_l0, weight_hh_l0, bias_ih_l0, bias_hh_l0}` |
| LSNR head | `enc.lsnr_fc.0.{weight,bias}` — `(1,256)`, `(1,)` |
| ERB decoder GRU | `erb_dec.emb_gru.linear_in.0.weight` `(8,32,32)`; `erb_dec.emb_gru.gru.{weight_ih_l0,l1, weight_hh_l0,l1, bias_ih_l0,l1, bias_hh_l0,l1}`; `erb_dec.emb_gru.linear_out.0.weight` `(8,32,64)` |
| ERB mask decoder convs | `erb_dec.{conv3p,conv2p,conv1p,conv0p}.*`; `erb_dec.convt{3,2,1}.*`; `erb_dec.conv0_out.*` |
| Deep-filter pathway conv | `df_dec.df_convp.{1,2,3}.*` — `(10,32,5,1)`, `(10,10,1,1)`, BN(10) |
| Deep-filter GRU | `df_dec.df_gru.linear_in.0.weight` `(8,32,32)`; `df_dec.df_gru.gru.*` (2 layers, `l0`/`l1`) |
| Deep-filter output | `df_dec.df_out.0.weight` `(8,32,120)` |
| Deep-filter alpha | `df_dec.df_fc_a.0.{weight,bias}` — `(1,256)`, `(1,)` |
| **not loaded** | `erb_comp.c`, `erb_comp.mn` (constants); all 15 `num_batches_tracked` |

Counts: **133 tensors - 2 (`erb_comp`) = 131 inference tensors**, of which **116 carry float32
data** (131 - 15 `num_batches_tracked`).

---

## 4. v3 — DeepFilterNet3 (`model/DeepFilterNet3/model.safetensors`)

- **Wrapper key:** none — safetensors, 8-byte LE header length + JSON header, **no `__metadata__`**.
- **Tensors:** 133 (118 `F32` + 15 `I64`); header length 12,168 bytes.
- **Parameters:** 2,167,969 (2,167,954 excluding int64)
- **Bytes:** 8,671,936
- **Naming scheme:** positional `Conv2dNormAct` indices, `GroupedLinearEinsum` packed 3-D weights;
  complex path named `df`. **131 of 133 names are identical to v2.**

### 4.1 Classification summary

| group | tensors | params | bytes |
| --- | --- | --- | --- |
| A. Filterbank / ERB constants | 2 | 30,784 | 123,136 |
| B. Encoder embedding GRU (`enc.emb_gru`) | 6 | 411,136 | 1,644,544 |
| C. Local-SNR head (`enc.lsnr_fc`) | 2 | 513 | 2,052 |
| D. Encoder feature extractor (`enc.*`) | 42 | 73,094 | 292,400 |
| E. ERB mask decoder (`erb_dec.*`) | 61 | 821,004 | 3,284,048 |
| G. Deep-filter decoder (`df_dec.*`) | 20 | 831,438 | 3,325,756 |
| **total** | **133** | **2,167,969** | **8,671,936** |

- **Post-filter: none.** `mask_pf = False` (config:61); no tensor.
- **Training-only / optimizer state: none.** Pure inference state dict.
- **Non-tensor entries: none.**
- **15 `I64` `num_batches_tracked` scalars**; unused at inference.
- v3 has **no** `erb_comp` (unlike v2) and **no** `.h0` (unlike v1).

### 4.2 Final config.ini (verbatim, 124 lines)

```ini
[train]
seed = 43
device = 
model = deepfilternet3
jit = false
mask_only = false
df_only = false
batch_size = 64
batch_size_eval = 64
num_workers = 16
max_sample_len_s = 3.0
p_atten_lim = 0.0
overfit = false
max_epochs = 120
log_freq = 100
log_timings = True
validation_criteria = loss
validation_criteria_rule = min
early_stopping_patience = 25
global_ds_sampling_f = 1
num_prefetch_batches = 8
dataloader_snrs = -100,-5,0,5,10,20,40
detect_anomaly = false
batch_size_scheduling = 0/16,2/24,5/32,10/64,20/128,40/9999
start_eval = false
validation_set_caching = false
cp_blacklist = 

[distortion]
p_reverb = 0.1
p_bandwidth_ext = 0.0
p_clipping = 0.0
p_air_absorption = 0.0
p_zeroing = 0.0
p_interfer_sp = 0.0

[df]
sr = 48000
fft_size = 960
hop_size = 480
nb_erb = 32
nb_df = 96
norm_tau = 1
lsnr_max = 35
lsnr_min = -15
min_nb_erb_freqs = 2
pad_mode = output
df_order = 5
df_lookahead = 2

[deepfilternet]
conv_lookahead = 2
conv_ch = 64
conv_depthwise = True
emb_hidden_dim = 256
emb_num_layers = 3
enc_linear_groups = 32
linear_groups = 16
conv_dec_mode = transposed
convt_depthwise = False
mask_pf = False
df_hidden_dim = 256
df_num_layers = 2
dfop_method = df
group_shuffle = False
conv_kernel = 1,3
df_gru_skip = groupedlinear
df_pathway_kernel_size_t = 5
enc_concat = False
conv_kernel_inp = 3,3
emb_gru_skip = none
df_n_iter = 1
convt_kernel = 1,3
lsnr_dropout = False

[localsnrloss]
factor = 1e-3

[maskloss]
factor = 0
mask = spec
gamma = 0.3
gamma_pred = 0.3
f_under = 1

[spectralloss]
factor_magnitude = 0
factor_complex = 0
gamma = 0.3
factor_under = 1

[dfalphaloss]
factor = 0.0

[multiresspecloss]
factor = 500
factor_complex = 500
gamma = 0.3
fft_sizes = 256,512,1024,2048

[optim]
lr = 0.001
momentum = 0
weight_decay = 1e-12
weight_decay_end = 0.01
optimizer = adamw
lr_min = 1e-06
lr_warmup = 0.0001
warmup_epochs = 3
lr_cycle_mul = 1.0
lr_cycle_decay = 0.5
lr_cycle_limit = 1
lr_update_per_epoch = False
lr_cycle_epochs = -1

[sdrloss]
factor = 0.0
segmental_ws = 0

[asrloss]
factor = 0
factor_lm = 0
loss_lm = CrossEntropy
model = base.en
```

### 4.3 Full tensor table

<!-- BEGIN v3 -->
#### A. Filterbank / ERB constants (buffers) — 2 tensors, 30,784 params

| key | shape | dtype |
| --- | --- | --- |
| `erb_fb` | (481, 32) | F32 |
| `mask.erb_inv_fb` | (32, 481) | F32 |

#### B. Encoder embedding GRU stack (`enc.emb_gru`) — 6 tensors, 411,136 params

| key | shape | dtype |
| --- | --- | --- |
| `enc.emb_gru.gru.bias_hh_l0` | (768) | F32 |
| `enc.emb_gru.gru.bias_ih_l0` | (768) | F32 |
| `enc.emb_gru.gru.weight_hh_l0` | (768, 256) | F32 |
| `enc.emb_gru.gru.weight_ih_l0` | (768, 256) | F32 |
| `enc.emb_gru.linear_in.0.weight` | (16, 32, 16) | F32 |
| `enc.emb_gru.linear_out.0.weight` | (16, 16, 32) | F32 |

#### C. Local-SNR (LSNR) head (`enc.lsnr_fc`) — 2 tensors, 513 params

| key | shape | dtype |
| --- | --- | --- |
| `enc.lsnr_fc.0.bias` | (1) | F32 |
| `enc.lsnr_fc.0.weight` | (1, 512) | F32 |

#### D. Encoder feature extractor (`enc.*`) — 42 tensors, 73,094 params

| key | shape | dtype |
| --- | --- | --- |
| `enc.df_conv0.3.num_batches_tracked` | () | I64 |
| `enc.df_conv1.2.num_batches_tracked` | () | I64 |
| `enc.erb_conv0.2.num_batches_tracked` | () | I64 |
| `enc.erb_conv1.2.num_batches_tracked` | () | I64 |
| `enc.erb_conv2.2.num_batches_tracked` | () | I64 |
| `enc.erb_conv3.2.num_batches_tracked` | () | I64 |
| `enc.df_conv0.1.weight` | (64, 1, 3, 3) | F32 |
| `enc.df_conv0.2.weight` | (64, 64, 1, 1) | F32 |
| `enc.df_conv0.3.bias` | (64) | F32 |
| `enc.df_conv0.3.running_mean` | (64) | F32 |
| `enc.df_conv0.3.running_var` | (64) | F32 |
| `enc.df_conv0.3.weight` | (64) | F32 |
| `enc.df_conv1.0.weight` | (64, 1, 1, 3) | F32 |
| `enc.df_conv1.1.weight` | (64, 64, 1, 1) | F32 |
| `enc.df_conv1.2.bias` | (64) | F32 |
| `enc.df_conv1.2.running_mean` | (64) | F32 |
| `enc.df_conv1.2.running_var` | (64) | F32 |
| `enc.df_conv1.2.weight` | (64) | F32 |
| `enc.df_fc_emb.0.weight` | (32, 96, 16) | F32 |
| `enc.erb_conv0.1.weight` | (64, 1, 3, 3) | F32 |
| `enc.erb_conv0.2.bias` | (64) | F32 |
| `enc.erb_conv0.2.running_mean` | (64) | F32 |
| `enc.erb_conv0.2.running_var` | (64) | F32 |
| `enc.erb_conv0.2.weight` | (64) | F32 |
| `enc.erb_conv1.0.weight` | (64, 1, 1, 3) | F32 |
| `enc.erb_conv1.1.weight` | (64, 64, 1, 1) | F32 |
| `enc.erb_conv1.2.bias` | (64) | F32 |
| `enc.erb_conv1.2.running_mean` | (64) | F32 |
| `enc.erb_conv1.2.running_var` | (64) | F32 |
| `enc.erb_conv1.2.weight` | (64) | F32 |
| `enc.erb_conv2.0.weight` | (64, 1, 1, 3) | F32 |
| `enc.erb_conv2.1.weight` | (64, 64, 1, 1) | F32 |
| `enc.erb_conv2.2.bias` | (64) | F32 |
| `enc.erb_conv2.2.running_mean` | (64) | F32 |
| `enc.erb_conv2.2.running_var` | (64) | F32 |
| `enc.erb_conv2.2.weight` | (64) | F32 |
| `enc.erb_conv3.0.weight` | (64, 1, 1, 3) | F32 |
| `enc.erb_conv3.1.weight` | (64, 64, 1, 1) | F32 |
| `enc.erb_conv3.2.bias` | (64) | F32 |
| `enc.erb_conv3.2.running_mean` | (64) | F32 |
| `enc.erb_conv3.2.running_var` | (64) | F32 |
| `enc.erb_conv3.2.weight` | (64) | F32 |

#### E. ERB mask decoder (`erb_dec.*`) — 61 tensors, 821,004 params

| key | shape | dtype |
| --- | --- | --- |
| `erb_dec.conv0_out.1.num_batches_tracked` | () | I64 |
| `erb_dec.conv0p.1.num_batches_tracked` | () | I64 |
| `erb_dec.conv1p.1.num_batches_tracked` | () | I64 |
| `erb_dec.conv2p.1.num_batches_tracked` | () | I64 |
| `erb_dec.conv3p.1.num_batches_tracked` | () | I64 |
| `erb_dec.convt1.2.num_batches_tracked` | () | I64 |
| `erb_dec.convt2.2.num_batches_tracked` | () | I64 |
| `erb_dec.convt3.2.num_batches_tracked` | () | I64 |
| `erb_dec.conv0_out.0.weight` | (1, 64, 1, 3) | F32 |
| `erb_dec.conv0_out.1.bias` | (1) | F32 |
| `erb_dec.conv0_out.1.running_mean` | (1) | F32 |
| `erb_dec.conv0_out.1.running_var` | (1) | F32 |
| `erb_dec.conv0_out.1.weight` | (1) | F32 |
| `erb_dec.conv0p.0.weight` | (64, 1, 1, 1) | F32 |
| `erb_dec.conv0p.1.bias` | (64) | F32 |
| `erb_dec.conv0p.1.running_mean` | (64) | F32 |
| `erb_dec.conv0p.1.running_var` | (64) | F32 |
| `erb_dec.conv0p.1.weight` | (64) | F32 |
| `erb_dec.conv1p.0.weight` | (64, 1, 1, 1) | F32 |
| `erb_dec.conv1p.1.bias` | (64) | F32 |
| `erb_dec.conv1p.1.running_mean` | (64) | F32 |
| `erb_dec.conv1p.1.running_var` | (64) | F32 |
| `erb_dec.conv1p.1.weight` | (64) | F32 |
| `erb_dec.conv2p.0.weight` | (64, 1, 1, 1) | F32 |
| `erb_dec.conv2p.1.bias` | (64) | F32 |
| `erb_dec.conv2p.1.running_mean` | (64) | F32 |
| `erb_dec.conv2p.1.running_var` | (64) | F32 |
| `erb_dec.conv2p.1.weight` | (64) | F32 |
| `erb_dec.conv3p.0.weight` | (64, 1, 1, 1) | F32 |
| `erb_dec.conv3p.1.bias` | (64) | F32 |
| `erb_dec.conv3p.1.running_mean` | (64) | F32 |
| `erb_dec.conv3p.1.running_var` | (64) | F32 |
| `erb_dec.conv3p.1.weight` | (64) | F32 |
| `erb_dec.convt1.0.weight` | (64, 1, 1, 3) | F32 |
| `erb_dec.convt1.1.weight` | (64, 64, 1, 1) | F32 |
| `erb_dec.convt1.2.bias` | (64) | F32 |
| `erb_dec.convt1.2.running_mean` | (64) | F32 |
| `erb_dec.convt1.2.running_var` | (64) | F32 |
| `erb_dec.convt1.2.weight` | (64) | F32 |
| `erb_dec.convt2.0.weight` | (64, 1, 1, 3) | F32 |
| `erb_dec.convt2.1.weight` | (64, 64, 1, 1) | F32 |
| `erb_dec.convt2.2.bias` | (64) | F32 |
| `erb_dec.convt2.2.running_mean` | (64) | F32 |
| `erb_dec.convt2.2.running_var` | (64) | F32 |
| `erb_dec.convt2.2.weight` | (64) | F32 |
| `erb_dec.convt3.0.weight` | (64, 1, 1, 3) | F32 |
| `erb_dec.convt3.1.weight` | (64, 64, 1, 1) | F32 |
| `erb_dec.convt3.2.bias` | (64) | F32 |
| `erb_dec.convt3.2.running_mean` | (64) | F32 |
| `erb_dec.convt3.2.running_var` | (64) | F32 |
| `erb_dec.convt3.2.weight` | (64) | F32 |
| `erb_dec.emb_gru.gru.bias_hh_l0` | (768) | F32 |
| `erb_dec.emb_gru.gru.bias_hh_l1` | (768) | F32 |
| `erb_dec.emb_gru.gru.bias_ih_l0` | (768) | F32 |
| `erb_dec.emb_gru.gru.bias_ih_l1` | (768) | F32 |
| `erb_dec.emb_gru.gru.weight_hh_l0` | (768, 256) | F32 |
| `erb_dec.emb_gru.gru.weight_hh_l1` | (768, 256) | F32 |
| `erb_dec.emb_gru.gru.weight_ih_l0` | (768, 256) | F32 |
| `erb_dec.emb_gru.gru.weight_ih_l1` | (768, 256) | F32 |
| `erb_dec.emb_gru.linear_in.0.weight` | (16, 32, 16) | F32 |
| `erb_dec.emb_gru.linear_out.0.weight` | (16, 16, 32) | F32 |

#### G. Deep-filter decoder (`df_dec.*`) — 20 tensors, 831,438 params

| key | shape | dtype |
| --- | --- | --- |
| `df_dec.df_convp.3.num_batches_tracked` | () | I64 |
| `df_dec.df_convp.1.weight` | (10, 32, 5, 1) | F32 |
| `df_dec.df_convp.2.weight` | (10, 10, 1, 1) | F32 |
| `df_dec.df_convp.3.bias` | (10) | F32 |
| `df_dec.df_convp.3.running_mean` | (10) | F32 |
| `df_dec.df_convp.3.running_var` | (10) | F32 |
| `df_dec.df_convp.3.weight` | (10) | F32 |
| `df_dec.df_fc_a.0.bias` | (1) | F32 |
| `df_dec.df_fc_a.0.weight` | (1, 256) | F32 |
| `df_dec.df_gru.gru.bias_hh_l0` | (768) | F32 |
| `df_dec.df_gru.gru.bias_hh_l1` | (768) | F32 |
| `df_dec.df_gru.gru.bias_ih_l0` | (768) | F32 |
| `df_dec.df_gru.gru.bias_ih_l1` | (768) | F32 |
| `df_dec.df_gru.gru.weight_hh_l0` | (768, 256) | F32 |
| `df_dec.df_gru.gru.weight_hh_l1` | (768, 256) | F32 |
| `df_dec.df_gru.gru.weight_ih_l0` | (768, 256) | F32 |
| `df_dec.df_gru.gru.weight_ih_l1` | (768, 256) | F32 |
| `df_dec.df_gru.linear_in.0.weight` | (8, 64, 32) | F32 |
| `df_dec.df_out.0.weight` | (16, 16, 60) | F32 |
| `df_dec.df_skip.weight` | (16, 32, 16) | F32 |

<!-- END v3 -->

### 4.4 Weights: plain, not weight-norm

All 133 entries are plain weights/buffers. There is no `weight_g`/`weight_v` pair, no
`parametrizations` wrapper and no separate norm-weight tensor anywhere. Grouped linear layers
store a single packed 3-D tensor `(groups, in/groups, out/groups)` consumed by
`torch.einsum("btgi,gih->btgh", x, weight)` (`reference/deepfilternet/DeepFilterNet/df/modules.py:774`).
For example `enc.df_fc_emb.0.weight` `(32, 96, 16)`: 32 groups x 3072/32 x 512/32.

### 4.5 What the C++ port must load (v3)

| purpose | tensors |
| --- | --- |
| Forward ERB analysis transform | `erb_fb` `(481, 32)` |
| ERB mask expansion | `mask.erb_inv_fb` `(32, 481)` |
| ERB encoder front-end | `enc.erb_conv0..3.*` |
| Complex encoder (`df`) | `enc.df_conv{0,1}.*` |
| Complex-to-embedding | `enc.df_fc_emb.0.weight` `(32, 96, 16)` |
| Encoder GRU (squeezed) | `enc.emb_gru.linear_in.0.weight` `(16,32,16)`; `enc.emb_gru.gru.{weight_ih_l0, weight_hh_l0, bias_ih_l0, bias_hh_l0}`; `enc.emb_gru.linear_out.0.weight` `(16,16,32)` |
| LSNR head | `enc.lsnr_fc.0.weight` `(1,512)`, `enc.lsnr_fc.0.bias` `(1,)` |
| ERB decoder GRU | `erb_dec.emb_gru.linear_in.0.weight` `(16,32,16)`; `erb_dec.emb_gru.gru.*` (`l0`,`l1`); `erb_dec.emb_gru.linear_out.0.weight` `(16,16,32)` |
| ERB mask decoder convs | `erb_dec.{conv3p,conv2p,conv1p,conv0p}.*`; `erb_dec.convt{3,2,1}.*`; `erb_dec.conv0_out.*` |
| Deep-filter pathway conv | `df_dec.df_convp.{1,2,3}.*` |
| Deep-filter GRU | `df_dec.df_gru.linear_in.0.weight` `(8,64,32)`; `df_dec.df_gru.gru.*` (`l0`,`l1`) |
| **Deep-filter skip** | `df_dec.df_skip.weight` `(16,32,16)` — **v3 only**, required |
| Deep-filter output | `df_dec.df_out.0.weight` `(16,16,60)` |
| Deep-filter alpha | `df_dec.df_fc_a.0.{weight,bias}` `(1,256)`, `(1,)` — **loaded but never used at inference** (see trap 2) |
| **not loaded** | 15 `num_batches_tracked` |

Counts: **133 - 15 (`num_batches_tracked`) = 118 float32 tensors**, or **116** once the dead
`df_fc_a` pair is also dropped (2,167,697 params / 8,670,788 bytes of actual inference weights). Everything else in the file is inference-relevant.

> ⚠️ **v3 structural traps for the port**
>
> 1. `df_dec.df_skip.weight` exists **only** in v3. Omitting it silently changes the deep-filter
>    output (`c = c + df_skip(emb)`, `deepfilternet3.py:326-327`).
> 2. v3's `DfDecoder.forward` **does not compute the sigmoid alpha at all** — it returns only
>    coefficients (`deepfilternet3.py:323-331`; `df_fc_a` is constructed at line 321 but never
>    called). v1/v2 return `(coefs, alpha)`. So `df_dec.df_fc_a.0.{weight,bias}` is **present in
>    the checkpoint but dead weight**: you may skip it in the GGUF without changing output.
> 3. `enc.lsnr_fc` consumes the **512-dim** pre-projection embedding in v3, but the 256-dim
>    post-GRU embedding in v2 — this drives the `(1,512)` vs `(1,256)` shape difference.
> 4. v3 sets `enc_concat = False` and `emb_gru_skip = none` (config:69,71), so `emb` is an `add`,
>    not a `concat` — different from v2 where `enc_concat = True` (config:64).

---

## 5. Reproducing this dump

### 5.1 One-liners used

v1 — plain pickle `OrderedDict`, no wrapper:

```bash
python3 -c "import torch; sd=torch.load('model/DeepFilterNet/model_30.ckpt',map_location='cpu',weights_only=False); print(type(sd).__name__, len(sd)); [print(k, tuple(v.shape), v.dtype) for k,v in sd.items()]"
```

v2 — same, different file:

```bash
python3 -c "import torch; sd=torch.load('model/DeepFilterNet2/model_96.ckpt.best',map_location='cpu',weights_only=False); print(type(sd).__name__, len(sd)); [print(k, tuple(v.shape), v.dtype) for k,v in sd.items()]"
```

v3 — safetensors JSON header parsed **by hand** (no `safetensors` package needed):

```bash
python3 -c "import json,struct; f=open('model/DeepFilterNet3/model.safetensors','rb'); n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); print('header_len',n,'metadata',h.get('__metadata__')); [print(k, v['shape'], v['dtype'], v['data_offsets']) for k,v in h.items() if k!='__metadata__']"
```

Totals:

```bash
python3 -c "import torch,math; sd=torch.load('model/DeepFilterNet2/model_96.ckpt.best',map_location='cpu',weights_only=False); print(len(sd), sum(math.prod(v.shape) for v in sd.values()), sum(math.prod(v.shape)*v.element_size() for v in sd.values()))"
```

Cross-version name diff (v2 vs v3):

```bash
python3 -c "import torch,struct,json; from safetensors.torch import load_file; a=set(torch.load('model/DeepFilterNet2/model_96.ckpt.best',map_location='cpu',weights_only=False)); b=set(load_file('model/DeepFilterNet3/model.safetensors')); print('v2-only',sorted(a-b)); print('v3-only',sorted(b-a)); print('shared',len(a&b))"
```

### 5.2 Full generator

The tables and the JSON were generated by one script; it also emits the reference-model
cross-check. It must be run with the reference packages on `PYTHONPATH` for the cross-check step
only — the dump itself needs nothing but `torch` (plus `safetensors` for v3, or the header parser
above).

### 5.3 Verifying against the reference models

The vendored references cannot be imported unmodified in this environment. Blockers and the exact
workarounds used are listed in §6.

---

## 6. Blockers and workarounds

| # | blocker | impact | workaround used |
| --- | --- | --- | --- |
| 1 | `reference/DeepFilterNet2/DeepFilterNet/df/utils.py:14` does `from torch._six import string_classes`; **`torch._six` was removed in torch 2.0+** (installed: 2.13.0+rocm10.1.0) | both `df` packages fail to import | inject `sys.modules['torch._six'] = types.SimpleNamespace(string_classes=(str,))` before import |
| 2 | `libdf` (native Rust extension) is not built | `df.modules` / `df.io` / `df.enhance` fail to import | stub `sys.modules['libdf']` with a `DF` class exposing `erb_widths()`, and a `__getattr__` returning no-op callables |
| 3 | `torchaudio` 2.x has no `torchaudio.backend.common.AudioMetaData` (`df/io.py:16`), nor `torchaudio.compliance` as a package | `df/__init__` -> `df.enhance` -> `df.io` import chain fails | stub `torchaudio`, `torchaudio.backend`, `torchaudio.backend.common`, `torchaudio.compliance`, `torchaudio.compliance.kaldi` |
| 4 | `df/io.py` also imports `soundfile`; `df/enhance.py` imports `dfdata` | import chain fails | stub `soundfile`, `dfdata`, `pystoi`, `pesq`, `torchmetrics` |
| 5 | The reference `init_model()` passes the 1-D ERB **widths** where a 2-D matrix is expected, so `erb_fb` / `mask.erb_inv_fb` come out as `(n_bands, n_bands)` | apparent shape mismatch that is **not** a checkpoint problem | substitute the checkpoint's real dense `(481,32)` / `(32,481)` buffers before comparing; all other shapes then match exactly |
| 6 | No ERB width allocator available to verify band boundaries | can't re-derive the ERB Bark allocation independently | avoid it: read widths straight out of the shipped matrices — all three checkpoints agree on `[2,2,2,2,2,2,2,2,2,2,2,2,2,5,5,7,7,8,10,12,13,15,18,20,24,28,31,37,42,50,56,67]` (sum 481) |
| 7 | `safetensors` package availability was unknown up front | could not assume `load_file` | parsed the JSON header manually first (see §5.1); the package turned out to be present as v0.7.0 and was used for the tensor bodies |

**No dependency had to be installed.** `torch` (2.13.0+rocm10.1.0), `numpy` (2.4.6) and
`safetensors` (0.7.0) were already present; everything else was stubbed in-process.

---

## 7. Consolidated facts for the GGUF converter

| fact | v1 | v2 | v3 |
| --- | --- | --- | --- |
| wrapper key to strip | — | — | — |
| complex-path prefix | `clc` | `df` | `df` |
| conv submodule naming | `sconv`/`sconvt`/`1x1conv`/`norm` | `0`/`1`/`2`/`3` | `0`/`1`/`2`/`3` |
| weight-norm pairs | none | none | none |
| complex tensors | none | none | none |
| `erb_fb` (forward) present | **no** | yes `(481,32)` | yes `(481,32)` |
| `mask.erb_inv_fb` | `(32,481)` | `(32,481)` | `(32,481)` |
| `.h0` to drop | 5 (all zeros) | 0 | 0 |
| `erb_comp` to drop | 0 | 2 (constants) | 0 |
| `num_batches_tracked` to drop | 14 | 15 | 15 |
| `df_fc_a` to drop (dead in v3) | 0 | 0 | 2 |
| **tensors to keep** | **283** | **116** | **116** |
| **keep params** | **1,794,955** | **2,338,706** | **2,167,697** |
| **keep bytes (float only)** | **7,179,820** | **9,354,824** | **8,670,788** |
| `df_order` | 5 | 5 | 5 |
| coefficient channels (`df_order*2`) | 10 | 10 | 10 |
| `df_skip` required | no | no | **yes** |
| `df_fc_a` used at inference | yes | yes | **no** (dead) |
