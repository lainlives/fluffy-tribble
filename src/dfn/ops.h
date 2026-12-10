#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ggml.h"

namespace dfn {

// Free-function convolution helpers (used by both OpsContext and the model graph).
// pad_l/pad_r: time padding; kPadDefault means the causal default (kh-1, 0).
// Negative values are real crops (v1's df_conv0 pads one frame away).
constexpr int kPadDefault = -1000;
ggml_tensor* conv2d_dense(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x, int fstride,
                          int pad_l = kPadDefault, int pad_r = 0);
ggml_tensor* conv2d_dw(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x, int fstride,
                       int pad_l = kPadDefault, int pad_r = 0);
ggml_tensor* conv2d_transpose_dw(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x);
ggml_tensor* conv2d_pointwise(ggml_context* ctx, ggml_tensor* w, ggml_tensor* bias, ggml_tensor* x);

// Owning ggml context + CPU backend. The graph is rebuilt per call in this
// M1 helper; the realtime engine (M2) builds a single static graph instead.
class OpsContext {
public:
    OpsContext(size_t arena_bytes, int n_threads);
    ~OpsContext();
    OpsContext(const OpsContext&) = delete;
    OpsContext& operator=(const OpsContext&) = delete;

    ggml_context* ctx() const { return ctx_; }

    // Allocates an F32 tensor in the context and copies `data` into it.
    ggml_tensor* tensor(const std::vector<int64_t>& ne, const float* data, const char* name = "");
    ggml_tensor* zeros(const std::vector<int64_t>& ne);
    ggml_tensor* ones(const std::vector<int64_t>& ne);

    // Runs the graph that produces `out` and copies the result into `dst`
    // (dst must hold ggml_nelements(out) floats).
    bool compute(ggml_tensor* out, float* dst);

    // --- ops -----------------------------------------------------------
    ggml_tensor* mul_mat(ggml_tensor* w, ggml_tensor* x);              // [K,M] x [K,N]
    ggml_tensor* add(ggml_tensor* a, ggml_tensor* b);
    ggml_tensor* sub(ggml_tensor* a, ggml_tensor* b);
    ggml_tensor* mul(ggml_tensor* a, ggml_tensor* b);
    ggml_tensor* relu(ggml_tensor* a);
    ggml_tensor* sigmoid(ggml_tensor* a);
    ggml_tensor* tanh(ggml_tensor* a);

    // 4-D convolutions, ggml layout: kernel [kw, kh, ic, oc], input [W, H, C, N].
    ggml_tensor* conv_2d(ggml_tensor* w, ggml_tensor* x, int s0, int s1, int p0, int p1);
    ggml_tensor* conv_2d_dw(ggml_tensor* w, ggml_tensor* x, int s0, int s1, int p0, int p1);

    // 4-D conv helpers in the layouts used by the model graph:
    //   dense   w [kw,kh,ic,oc], x [F,T,ic,1]
    //   dw      w [kw,kh,1,C],    x [F,T,C,1]
    //   convt   w [3,1,1,C],      x [F,T,C,1] -> [2F,T,C,1]
    //   pw      w [1,1,cin,cout], x [F,T,cin,1]
    ggml_tensor* conv2d_dense(ggml_tensor* w, ggml_tensor* x, int fstride, int pad_l = kPadDefault,
                              int pad_r = 0);
    ggml_tensor* conv2d_dw(ggml_tensor* w, ggml_tensor* x, int fstride, int pad_l = kPadDefault, int pad_r = 0);
    ggml_tensor* conv2d_transpose_dw(ggml_tensor* w, ggml_tensor* x);
    ggml_tensor* conv2d_pointwise(ggml_tensor* w, ggml_tensor* bias, ggml_tensor* x);

    // Depthwise 1x3 convolution along ne0, zero padded at both ends.
    // w: [3, C] taps, x: [F, C] -> y: [F, C].
    ggml_tensor* dw_conv_1x3(ggml_tensor* w, ggml_tensor* x);

    // One PyTorch nn.GRU step (gate order r, z, n; linear_before_reset).
    // w_ih [3H, I], w_hh [3H, H], b_ih [3H], b_hh [3H], x [I, 1], h [H, 1].
    ggml_tensor* gru_step(ggml_tensor* w_ih, ggml_tensor* w_hh, ggml_tensor* b_ih,
                          ggml_tensor* b_hh, ggml_tensor* x, ggml_tensor* h);

private:
    ggml_context* ctx_ = nullptr;
    int n_threads_ = 1;
};

} // namespace dfn