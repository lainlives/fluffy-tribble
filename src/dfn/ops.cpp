#include "ops.h"

#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <stdexcept>

#include "ggml-cpu.h"

namespace dfn {

OpsContext::OpsContext(size_t arena_bytes, int n_threads) : n_threads_(n_threads) {
    ggml_init_params params{};
    params.mem_size = arena_bytes;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    ctx_ = ggml_init(params);
    if (ctx_ == nullptr) throw std::runtime_error("ggml_init failed");
}

OpsContext::~OpsContext() {
    if (ctx_ != nullptr) ggml_free(ctx_);
}

ggml_tensor* OpsContext::tensor(const std::vector<int64_t>& ne, const float* data, const char* name) {
    ggml_tensor* t = ggml_new_tensor(ctx_, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
    if (name != nullptr && name[0] != '\0') ggml_set_name(t, name);
    if (data != nullptr) std::memcpy(t->data, data, ggml_nbytes(t));
    return t;
}

ggml_tensor* OpsContext::zeros(const std::vector<int64_t>& ne) {
    return ggml_new_tensor(ctx_, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
}

ggml_tensor* OpsContext::ones(const std::vector<int64_t>& ne) {
    ggml_tensor* t = zeros(ne);
    const int64_t n = ggml_nelements(t);
    float* p = static_cast<float*>(t->data);
    for (int64_t i = 0; i < n; ++i) p[i] = 1.0f;
    return t;
}

bool OpsContext::compute(ggml_tensor* out, float* dst) {
    ggml_cgraph* gf = ggml_new_graph(ctx_);
    ggml_build_forward_expand(gf, out);
    const enum ggml_status status = ggml_graph_compute_with_ctx(ctx_, gf, n_threads_);
    if (status != GGML_STATUS_SUCCESS) return false;
    std::memcpy(dst, out->data, ggml_nbytes(out));
    return true;
}

ggml_tensor* OpsContext::mul_mat(ggml_tensor* w, ggml_tensor* x) { return ggml_mul_mat(ctx_, w, x); }
ggml_tensor* OpsContext::add(ggml_tensor* a, ggml_tensor* b) { return ggml_add(ctx_, a, b); }
ggml_tensor* OpsContext::sub(ggml_tensor* a, ggml_tensor* b) { return ggml_sub(ctx_, a, b); }
ggml_tensor* OpsContext::mul(ggml_tensor* a, ggml_tensor* b) { return ggml_mul(ctx_, a, b); }
ggml_tensor* OpsContext::relu(ggml_tensor* a) { return ggml_relu(ctx_, a); }
ggml_tensor* OpsContext::sigmoid(ggml_tensor* a) { return ggml_sigmoid(ctx_, a); }
ggml_tensor* OpsContext::tanh(ggml_tensor* a) { return ggml_tanh(ctx_, a); }

ggml_tensor* OpsContext::conv_2d(ggml_tensor* w, ggml_tensor* x, int s0, int s1, int p0, int p1) {
    return ggml_conv_2d(ctx_, w, x, s0, s1, p0, p1, 1, 1);
}

ggml_tensor* OpsContext::conv_2d_dw(ggml_tensor* w, ggml_tensor* x, int s0, int s1, int p0, int p1) {
    return ggml_conv_2d_dw(ctx_, w, x, s0, s1, p0, p1, 1, 1);
}


// Depthwise convs multiply activations by weight slices elementwise, which requires
// the same type; half-precision and quantised kernels are converted first (they are
// small). Matrix-heavy paths keep their native type and use mul_mat directly.
static ggml_tensor* weights_f32(ggml_context* ctx, ggml_tensor* w) {
    if (w->type == GGML_TYPE_F32) return w;
    return ggml_cont(ctx, ggml_cast(ctx, w, GGML_TYPE_F32));
}

static ggml_tensor* time_pad(ggml_context* ctx, ggml_tensor* x, int left, int right) {
    if (left < 0) {
        x = ggml_view_4d(ctx, x, x->ne[0], x->ne[1] + left, x->ne[2], x->ne[3], x->nb[1], x->nb[2],
                         x->nb[3], static_cast<size_t>(-left) * x->nb[1]);
        left = 0;
    }
    if (left == 0 && right == 0) return x;
    ggml_tensor* out = ggml_pad_ext(ctx, x, 0, 0, left, right, 0, 0, 0, 0);
    if (std::getenv("DFN_TRACE")) {
        std::fprintf(stderr, "  time_pad %lld -> %lld (l=%d r=%d)\n", (long long) x->ne[1],
                     (long long) out->ne[1], left, right);
    }
    return out;
}

ggml_tensor* conv2d_dense(ggml_context* ctx_, ggml_tensor* w, ggml_tensor* x, int fstride, int pad_l, int pad_r) {
    const int64_t kw = w->ne[0];
    const int64_t kh = w->ne[1];
    const int padt_l = pad_l != kPadDefault ? pad_l : static_cast<int>(kh - 1);
    const int padt_r = pad_l != kPadDefault ? pad_r : 0;
    ggml_tensor* xp = time_pad(ctx_, x, padt_l, padt_r);
    ggml_tensor* im = ggml_im2col(ctx_, w, xp, fstride, 1, static_cast<int>(kw / 2), 0, 1, 1, true,
                                  GGML_TYPE_F32);
    ggml_tensor* im2 = ggml_reshape_2d(ctx_, im, im->ne[0], im->ne[1] * im->ne[2] * im->ne[3]);
    ggml_tensor* w2 = ggml_reshape_2d(ctx_, w, w->ne[0] * w->ne[1] * w->ne[2], w->ne[3]);
    ggml_tensor* r = ggml_mul_mat(ctx_, w2, im2); // [OC, S]
    r = ggml_reshape_4d(ctx_, r, w->ne[3], im->ne[1], im->ne[2], im->ne[3]); // (OC,OW,OH,N)
    return ggml_cont(ctx_, ggml_permute(ctx_, r, 2, 0, 1, 3)); // (OW,OH,OC,N)
}

ggml_tensor* conv2d_dw(ggml_context* ctx_, ggml_tensor* w, ggml_tensor* x, int fstride, int pad_l, int pad_r) {
    w = weights_f32(ctx_, w);
    const int64_t kw = w->ne[0];
    const int64_t kh = w->ne[1];
    const int64_t channels = w->ne[3];
    if (x->ne[2] != channels) throw std::runtime_error("depthwise channel mismatch");
    const int pad_f = static_cast<int>(kw / 2);
    const int pad_t = pad_l != kPadDefault ? pad_l : static_cast<int>(kh - 1);
    const int pad_t_r = pad_l != kPadDefault ? pad_r : 0;
    ggml_tensor* xp = time_pad(ctx_, x, pad_t, pad_t_r);
    xp = ggml_pad_ext(ctx_, xp, pad_f, pad_f, 0, 0, 0, 0, 0, 0);
    const int64_t out_f = (x->ne[0] + 2 * pad_f - kw) / fstride + 1;
    const int64_t T = x->ne[1];
    ggml_tensor* acc = nullptr;
    for (int64_t t = 0; t < kh; ++t) {
        for (int64_t f = 0; f < kw; ++f) {
            ggml_tensor* v = ggml_view_4d(ctx_, xp, 1, out_f, T, channels,
                                          static_cast<size_t>(fstride) * sizeof(float), xp->nb[1],
                                          xp->nb[2],
                                          static_cast<size_t>(f) * sizeof(float) +
                                              static_cast<size_t>(t) * xp->nb[1]);
            ggml_tensor* wk = ggml_view_4d(ctx_, w, 1, 1, 1, channels, w->nb[0], w->nb[1],
                                           w->nb[3],
                                           static_cast<size_t>(f) * w->nb[0] +
                                               static_cast<size_t>(t) * w->nb[1]);
            ggml_tensor* term = ggml_mul(ctx_, v, wk);
            acc = acc == nullptr ? term : ggml_add(ctx_, acc, term);
        }
    }
    return ggml_reshape_4d(ctx_, acc, out_f, T, channels, 1);
}

ggml_tensor* conv2d_transpose_dw(ggml_context* ctx_, ggml_tensor* w, ggml_tensor* x) {
    w = weights_f32(ctx_, w);
    // ConvTranspose2d(kernel (kh,3), stride (1,2), padding (kh-1,1), output_padding (0,1))
    // preceded by a causal time pad of kh-1, which reduces to:
    //   y[t, 2f]   = sum_j x[t-j, f]   * w[j, 1]
    //   y[t, 2f+1] = sum_j x[t-j, f+1] * w[j, 0] + x[t-j, f] * w[j, 2]
    const int64_t f = x->ne[0];
    const int64_t T = x->ne[1];
    const int64_t c = x->ne[2];
    const int64_t kh = w->ne[1];
    if (w->ne[0] != 3 || w->ne[3] != c) {
        throw std::runtime_error("unsupported transposed depthwise kernel");
    }
    ggml_tensor* xp = ggml_pad_ext(ctx_, x, 1, 1, static_cast<int>(kh - 1), 0, 0, 0, 0, 0);
    auto shifted = [&](bool next_freq, int64_t jh) {
        const size_t off = static_cast<size_t>(kh - 1 - jh) * xp->nb[1] + (next_freq ? 2u : 1u) * sizeof(float);
        return ggml_view_4d(ctx_, xp, f, T, c, 1, xp->nb[1], xp->nb[2], xp->nb[3], off);
    };
    auto tap = [&](int64_t kw, int64_t jh) {
        return ggml_view_4d(ctx_, w, 1, 1, c, 1, w->nb[0], w->nb[3], w->nb[0],
                            static_cast<size_t>(kw) * w->nb[0] + static_cast<size_t>(jh) * w->nb[1]);
    };
    ggml_tensor* even = nullptr;
    ggml_tensor* odd = nullptr;
    for (int64_t jh = 0; jh < kh; ++jh) {
        ggml_tensor* cj = shifted(false, jh);
        ggml_tensor* nj = shifted(true, jh);
        ggml_tensor* e = ggml_mul(ctx_, cj, tap(1, jh));
        ggml_tensor* o = ggml_add(ctx_, ggml_mul(ctx_, nj, tap(0, jh)), ggml_mul(ctx_, cj, tap(2, jh)));
        even = even == nullptr ? e : ggml_add(ctx_, even, e);
        odd = odd == nullptr ? o : ggml_add(ctx_, odd, o);
    }
    ggml_tensor* pair = ggml_concat(ctx_, ggml_reshape_4d(ctx_, even, f, T, c, 1),
                                    ggml_reshape_4d(ctx_, odd, f, T, c, 1), 3);
    ggml_tensor* perm = ggml_cont(ctx_, ggml_permute(ctx_, pair, 1, 2, 3, 0)); // (2F,T,C,1)
    return ggml_reshape_4d(ctx_, perm, 2 * f, T, c, 1);
}
ggml_tensor* conv2d_pointwise(ggml_context* ctx_, ggml_tensor* w, ggml_tensor* bias, ggml_tensor* x) {
    bias = weights_f32(ctx_, bias);
    const int64_t cin = x->ne[2];
    const int64_t cout = w->ne[3];
    const int64_t f = x->ne[0];
    const int64_t T = x->ne[1];
    ggml_tensor* cols = ggml_cont(ctx_, ggml_permute(ctx_, x, 1, 2, 0, 3)); // (C,F,T,1)
    cols = ggml_reshape_2d(ctx_, cols, cin, f * T);
    ggml_tensor* w2 = ggml_reshape_2d(ctx_, w, cin, cout);
    ggml_tensor* y = ggml_mul_mat(ctx_, w2, cols); // [cout, F*T]
    y = ggml_add(ctx_, y, ggml_reshape_2d(ctx_, bias, cout, 1));
    y = ggml_reshape_4d(ctx_, y, cout, f, T, 1);
    return ggml_cont(ctx_, ggml_permute(ctx_, y, 2, 0, 1, 3)); // (F,T,cout,1)
}
ggml_tensor* OpsContext::conv2d_dense(ggml_tensor* w, ggml_tensor* x, int fstride, int pad_l, int pad_r) {
    return dfn::conv2d_dense(ctx_, w, x, fstride, pad_l, pad_r);
}
ggml_tensor* OpsContext::conv2d_dw(ggml_tensor* w, ggml_tensor* x, int fstride, int pad_l, int pad_r) {
    return dfn::conv2d_dw(ctx_, w, x, fstride, pad_l, pad_r);
}
ggml_tensor* OpsContext::conv2d_transpose_dw(ggml_tensor* w, ggml_tensor* x) {
    return dfn::conv2d_transpose_dw(ctx_, w, x);
}
ggml_tensor* OpsContext::conv2d_pointwise(ggml_tensor* w, ggml_tensor* bias, ggml_tensor* x) {
    return dfn::conv2d_pointwise(ctx_, w, bias, x);
}

ggml_tensor* OpsContext::dw_conv_1x3(ggml_tensor* w, ggml_tensor* x) {
    if (x->ne[1] != w->ne[1] || w->ne[0] != 3) throw std::runtime_error("dw_conv_1x3 shape mismatch");
    const int64_t f = x->ne[0];
    const int64_t c = x->ne[1];
    // ggml_pad() only pads on the right; the conv needs one bin on both sides.
    ggml_tensor* padded = ggml_pad_ext(ctx_, x, 1, 1, 0, 0, 0, 0, 0, 0);
    ggml_tensor* acc = nullptr;
    for (int k = 0; k < 3; ++k) {
        ggml_tensor* xs = ggml_view_2d(ctx_, padded, f, c, padded->nb[1],
                                       static_cast<size_t>(k) * ggml_element_size(padded));
        ggml_tensor* wk = ggml_view_2d(ctx_, w, 1, c, w->nb[1],
                                       static_cast<size_t>(k) * ggml_element_size(w));
        ggml_tensor* term = ggml_mul(ctx_, xs, wk);
        acc = (acc == nullptr) ? term : ggml_add(ctx_, acc, term);
    }
    return acc;
}

ggml_tensor* OpsContext::gru_step(ggml_tensor* w_ih, ggml_tensor* w_hh, ggml_tensor* b_ih,
                                  ggml_tensor* b_hh, ggml_tensor* x, ggml_tensor* h) {
    const int64_t hid = h->ne[0];
    const size_t esz = sizeof(float);
    ggml_tensor* g_ih = ggml_add(ctx_, ggml_mul_mat(ctx_, w_ih, x), b_ih);
    ggml_tensor* g_hh = ggml_add(ctx_, ggml_mul_mat(ctx_, w_hh, h), b_hh);
    auto block = [&](ggml_tensor* t, int idx) {
        return ggml_view_1d(ctx_, t, hid, static_cast<size_t>(idx) * static_cast<size_t>(hid) * esz);
    };
    ggml_tensor* r = ggml_sigmoid(ctx_, ggml_add(ctx_, block(g_ih, 0), block(g_hh, 0)));
    ggml_tensor* z = ggml_sigmoid(ctx_, ggml_add(ctx_, block(g_ih, 1), block(g_hh, 1)));
    ggml_tensor* n = ggml_tanh(ctx_, ggml_add(ctx_, block(g_ih, 2), ggml_mul(ctx_, r, block(g_hh, 2))));
    ggml_tensor* inv_z = ggml_sub(ctx_, ones({hid, 1}), z);
    return ggml_add(ctx_, ggml_mul(ctx_, inv_z, n), ggml_mul(ctx_, z, h));
}

} // namespace dfn