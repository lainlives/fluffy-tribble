# DeepFilterNet GGUF format contract

This document is the contract between `scripts/convert_dfn.py` (producer) and the
C++ engine (consumer). If a tensor is renamed or re-laid-out, both sides change
together and `scripts/convert_dfn.py --list` is the source of truth.

## Container

* GGUF **v3**, little endian, `general.alignment = 32`, `general.architecture = "deepfilternet"`.
* All tensors are stored in **torch dimension order** (last axis is ggml `ne[0]`);
  the writer reverses the shape when emitting dimensions, exactly like upstream
  `gguf-py`. Payload bytes are unchanged from the (already transformed) numpy array.
* Quantized tensors (`q8_0`, `q4_1`) have `ne0 % 32 == 0`. Blocks run along `ne0`.
* Everything that is not a matrix weight is `f32` (biases, filterbanks, norms).
  Convolution kernels that cannot be quantized are stored as `bf16` in the
  quantized presets.

## Metadata

| key | type | meaning |
| --- | --- | --- |
| `general.architecture` | string | `deepfilternet` |
| `general.name` | string | `DeepFilterNet`, `DeepFilterNet2`, `DeepFilterNet3` |
| `general.quantization_version` | u32 | 1 |
| `general.alignment` | u32 | 32 |
| `deepfilternet.version` | u32 | 1, 2 or 3 |
| `deepfilternet.quantization` | string | preset name (`f32`, `bf16`, `q8_0`, `q4_1`, `f16`) |
| `deepfilternet.sample_rate` | u32 | always 48000 for the shipped models |
| `deepfilternet.fft_size` | u32 | 960 |
| `deepfilternet.hop_size` | u32 | 480 |
| `deepfilternet.frame_length` | u32 | `fft_size - hop_size` = 480 |
| `deepfilternet.freq_bins` | u32 | `fft_size/2 + 1` = 481 |
| `deepfilternet.nb_erb` | u32 | 32 |
| `deepfilternet.nb_df` | u32 | 96 (bins handled by the deep filter) |
| `deepfilternet.df_order` | u32 | 5 (complex taps per bin) |
| `deepfilternet.df_lookahead` | u32 | 1 (v1) / 2 (v2, v3) frames |
| `deepfilternet.conv_lookahead` | u32 | 2 frames |
| `deepfilternet.conv_channels` | u32 | 64 |
| `deepfilternet.emb_hidden_dim` | u32 | 512 (v1) / 256 (v2, v3) |
| `deepfilternet.emb_num_layers` | u32 | 3 |
| `deepfilternet.df_hidden_dim` | u32 | 512 (v1) / 256 (v2, v3) |
| `deepfilternet.df_num_layers` | u32 | 2 |
| `deepfilternet.gru_groups` | u32 | 8 (v1) |
| `deepfilternet.gru_type` | string | `grouped` (v1) / `squeeze` (v2, v3) |
| `deepfilternet.linear_groups` | u32 | 8 (v1, v2) / 16 (v3) |
| `deepfilternet.enc_linear_groups` | u32 | 8 (v2) / 32 (v3) |
| `deepfilternet.df_output_layer` | string | `linear` (v1) / `groupedlinear` (v2, v3) |
| `deepfilternet.dfop_method` | string | `real_unfold` (v1) / `df` (v2, v3) |
| `deepfilternet.df_gru_skip` | string | `none` / `groupedlinear` (v3) |
| `deepfilternet.enc_concat` | bool | concatenate ERB + spec embeddings (v2) |
| `deepfilternet.mask_pf` | bool | post filter enabled in training config |
| `deepfilternet.conv_kernel`, `.conv_kernel_inp`, `.convt_kernel` | arr i32 | kernel sizes as `[time, freq]` |
| `deepfilternet.erb_widths` | arr i32 | ERB bandwidths in FFT bins (sums to 481) |
| `deepfilternet.erb_fb_normalized` | bool | true; `feat.erb_fb` columns sum to 1 |
| `deepfilternet.source_checkpoint`, `.source_sha256` | string | provenance |

## Tensor naming

Names follow the PyTorch module tree, with four transformations applied:

1. **v1 `clc` -> `df` rename** (the same rename `df/checkpoint.py` does on load).
2. **BatchNorm folding.** Every `BatchNorm2d` is folded into the convolution it
   follows (`y = conv(x)*scale + (beta - mean*scale)`, `scale = gamma/sqrt(var+eps)`,
   `eps = 1e-5`). No `*.norm.*` / `*.<idx>.running_*` tensors exist in the GGUF;
   every convolution block carries an explicit bias.
3. **Conv block collapse.**
   * One convolution -> `<block>.conv.weight` + `<block>.conv.bias`
   * Depthwise + pointwise (separable) -> `<block>.dw.weight` (no bias) and
     `<block>.pw.weight` + `<block>.pw.bias`
   * Grouped convolutions that are not depthwise (`df_conv0` with 2 groups,
     `df_dec.df_convp` with 2 groups) are **densified** to a plain convolution
     with zero blocks outside the group diagonal, so the runtime only needs
     dense and depthwise convolutions.
4. **Grouped linear canonicalisation.**
   * `GroupedLinearEinsum.weight` `[G, in/G, out/G]` becomes `[G, out/G, in/G]`
     (transposed), so `ne0` is the matmul reduction axis for every group.
   * `GroupedLinear` (v1 module lists `...layers.<g>.weight`) is stacked into
     `[G, out/G, in/G]` under the parent name, with `[G, out/G]` bias if present.
   * `nn.Linear` stays `[out, in]`; `ne0 = in`.

Everything else keeps its PyTorch name (`*.gru.weight_ih_l0`, `*.linear_in.0.weight`,
`*.df_out.0.weight`, `enc.lsnr_fc.0.weight`, ...).

### Feature constants

| name | shape | notes |
| --- | --- | --- |
| `feat.erb_fb` | `[481, 32]` | analysis filterbank, columns sum to 1 (`1/width` per bin) |
| `feat.erb_inv_fb` | `[32, 481]` | 0/1 mask expansion used by the ERB mask |

`erb_widths` is recovered from `mask.erb_inv_fb` in the checkpoint and the
analysis filterbank is recomputed from it, then checked against the stored
`erb_fb` when present. For the shipped models the widths are
`[2,2,2,2,2,2,2,2,2,2,2,2,2,5,5,7,7,8,10,12,13,15,18,20,24,28,31,37,42,50,56,67]`
(sum 481).

## Physical layouts the runtime must implement

GGML dimensions are written with `ne0` first; the shapes below are the GGUF
dimensions (i.e. reversed torch shapes).

| tensor | GGUF dims | op |
| --- | --- | --- |
| `<block>.conv.weight` | `(kw, kh, ic, oc)` | dense conv2d over (time, freq) |
| `<block>.dw.weight` | `(kw, kh, 1, oc)` | depthwise conv2d (`groups == oc`) |
| `<block>.pw.weight` | `(1, 1, ic, oc)` | pointwise conv == matmul over channels |
| transposed `<block>.dw.weight` | `(kw, kh, oc/G, ic)` | depthwise conv-transpose (PyTorch `ConvTranspose2d` layout) |
| `<linear>.weight` | `(in, out)` | `ggml_mul_mat(w, x)` |
| grouped `<linear>.weight` | `(in/G, out/G, G)` | one `ggml_mul_mat` per group slice |
| `*.gru.weight_ih_l{k}` | `(in, 3*hidden)` | GRU gate matmul |
| `*.gru.weight_hh_l{k}` | `(hidden, 3*hidden)` | GRU recurrent matmul |
| `*.gru.bias_ih_l{k}`, `bias_hh_l{k}` | `(3*hidden,)` | added together |

Gate order is PyTorch GRU: `r, z, n` (reset, update, new).

Depthwise 1x1 kernels (`erb_dec.conv?p.conv.weight`, shape `[64,1,1,1]`) are a
per-channel gain and can be executed as a broadcast multiply.

## Notes on version differences

| | v1 | v2 | v3 |
| --- | --- | --- | --- |
| encoder GRU | `GroupedGRU` (8 groups, shuffle, `add_outputs`) | `SqueezedGRU` (1 layer) | `SqueezedGRU_S` (1 layer + 512 out projection) |
| ERB decoder GRU | `GroupedGRU` (8 groups) | `SqueezedGRU` (2 layers) | `SqueezedGRU_S` (2 layers + grouped skip) |
| DF decoder | `Linear` 512->960 + conv pathway, alpha blend | `GroupedLinearEinsum` 8 groups | `GroupedLinearEinsum` 16 groups + `df_skip` |
| deep filter | `DfOp(real_unfold)` with `alpha` mixing | `MF.DF`, bins overwritten | `MF.DF`, bins overwritten |
| conv kernel | (2, 3) | (1, 3) | (1, 3) |
| input conv kernel | (2, 3) | (3, 3) | (3, 3) |

The v1 checkpoint also contains `.h0` buffers and `erb_comp.*` statistics; both
are ignored by upstream loading and are not exported.