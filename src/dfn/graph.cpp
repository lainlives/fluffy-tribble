#include "graph.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "ggml-cpu.h"
#include "ops.h"

namespace dfn {
namespace {

// Conventions:
//   * activations are feature-major: [features, frames] and [freq, frames, channels, 1]
//   * ggml_mul_mat(w [K,out], x [K,n]) returns [out, n]

ggml_tensor* add_bias_rows(ggml_context* ctx, ggml_tensor* x, ggml_tensor* bias) {
    return ggml_add(ctx, x, ggml_reshape_2d(ctx, bias, bias->ne[0], 1));
}

ggml_tensor* add_bias_conv(ggml_context* ctx, ggml_tensor* x, ggml_tensor* bias) {
    return ggml_add(ctx, x, ggml_reshape_4d(ctx, bias, 1, 1, bias->ne[0], 1));
}

} // namespace

ModelGraph::ModelGraph(const Model& model, int frames, size_t arena_bytes)
    : model_(&model), cfg_(&model.config()), frames_(frames) {
    if (frames <= 0) throw std::invalid_argument("frames must be positive");
    const size_t need = arena_bytes != 0
                        ? arena_bytes
                        : (size_t) 64 * 1024 * 1024 + (size_t) frames * 1280 * 1024;
    ggml_init_params params{};
    params.mem_size = need;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    ctx_ = ggml_init(params);
    if (ctx_ == nullptr) throw std::runtime_error("ggml_init failed for the model graph");
    build();
}

ModelGraph::~ModelGraph() {
    if (ctx_ != nullptr) ggml_free(ctx_);
}

ggml_tensor* ModelGraph::debug(const std::string& name) const {
    auto it = debug_.find(name);
    return it == debug_.end() ? nullptr : it->second;
}

void ModelGraph::reset_state() {
    for (ggml_tensor* t : h_in_) std::memset(t->data, 0, ggml_nbytes(t));
    for (ggml_tensor* t : h_out_) std::memset(t->data, 0, ggml_nbytes(t));
}

// ---------------------------------------------------------------- helpers

ggml_tensor* ModelGraph::conv_dense(ggml_tensor* w, ggml_tensor* x, int fstride) {
    return conv2d_dense(ctx_, w, x, fstride);
}

ggml_tensor* ModelGraph::conv_dw(ggml_tensor* w, ggml_tensor* x, int fstride) {
    return conv2d_dw(ctx_, w, x, fstride);
}

ggml_tensor* ModelGraph::conv_transpose_dw(ggml_tensor* w, ggml_tensor* x) {
    return conv2d_transpose_dw(ctx_, w, x);
}

ggml_tensor* ModelGraph::pointwise(ggml_tensor* w, ggml_tensor* bias, ggml_tensor* x) {
    return conv2d_pointwise(ctx_, w, bias, x);
}

ggml_tensor* ModelGraph::conv_block(const std::string& name, ggml_tensor* x, int fstride,
                                    int64_t in_ch, bool relu, bool sigmoid, bool transposed) {
    ggml_tensor* y = nullptr;
    ggml_tensor* dw = model_->tensor((name + ".dw.weight").c_str());
    if (dw != nullptr) {
        if (transposed) {
            y = conv_transpose_dw(dw, x);
        } else {
            y = (dw->ne[2] == 1) ? conv_dw(dw, x, fstride) : conv_dense(dw, x, fstride);
        }
        ggml_tensor* pw = model_->require((name + ".pw.weight").c_str());
        y = pointwise(pw, model_->require((name + ".pw.bias").c_str()), y);
    } else {
        ggml_tensor* w = model_->require((name + ".conv.weight").c_str());
        const bool depthwise = (w->ne[2] == 1) && (w->ne[3] == in_ch) && in_ch > 1;
        y = depthwise ? conv_dw(w, x, fstride) : conv_dense(w, x, fstride);
        ggml_tensor* bias = model_->require((name + ".conv.bias").c_str());
        if (std::getenv("DFN_TRACE")) {
            std::fprintf(stderr, "  %s y=(%lld,%lld,%lld,%lld) bias=(%lld)\n", name.c_str(),
                         (long long) y->ne[0], (long long) y->ne[1], (long long) y->ne[2],
                         (long long) y->ne[3], (long long) bias->ne[0]);
        }
        y = add_bias_conv(ctx_, y, bias);
    }
    if (relu) y = ggml_relu(ctx_, y);
    if (sigmoid) y = ggml_sigmoid(ctx_, y);
    return y;
}

ggml_tensor* ModelGraph::grouped_linear_t(ggml_tensor* w, ggml_tensor* bias, ggml_tensor* x) {
    const int64_t groups = w->ne[2];
    const int64_t in_g = w->ne[0];
    const int64_t out_g = w->ne[1];
    ggml_tensor* acc = nullptr;
    for (int64_t g = 0; g < groups; ++g) {
        ggml_tensor* wg = ggml_view_2d(ctx_, w, in_g, out_g, w->nb[1], static_cast<size_t>(g) * w->nb[2]);
        ggml_tensor* xg = ggml_view_2d(ctx_, x, in_g, x->ne[1], x->nb[1],
                                       static_cast<size_t>(g) * static_cast<size_t>(in_g) * sizeof(float));
        ggml_tensor* yg = ggml_mul_mat(ctx_, wg, xg); // [out_g, T]
        if (bias != nullptr) {
            ggml_tensor* bg = ggml_view_1d(ctx_, bias, out_g, static_cast<size_t>(g) * out_g * sizeof(float));
            yg = add_bias_rows(ctx_, yg, bg);
        }
        acc = acc == nullptr ? yg : ggml_concat(ctx_, acc, yg, 0);
    }
    return acc;
}

ggml_tensor* ModelGraph::grouped_linear(const std::string& name, ggml_tensor* x) {
    return grouped_linear_t(model_->require((name + ".weight").c_str()),
                            model_->tensor((name + ".bias").c_str()), x);
}

ggml_tensor* ModelGraph::linear(const std::string& name, ggml_tensor* x) {
    return add_bias_rows(ctx_, ggml_mul_mat(ctx_, model_->require((name + ".weight").c_str()), x),
                         model_->require((name + ".bias").c_str()));
}

ggml_tensor* ModelGraph::flatten_channels(ggml_tensor* x) {
    ggml_tensor* p = ggml_cont(ctx_, ggml_permute(ctx_, x, 1, 2, 0, 3)); // (C,F,T,1)
    return ggml_reshape_2d(ctx_, p, x->ne[2] * x->ne[0], x->ne[1]);
}

ggml_tensor* ModelGraph::unflatten_channels(ggml_tensor* x, int64_t c, int64_t f) {
    ggml_tensor* p = ggml_reshape_4d(ctx_, x, c, f, x->ne[1], 1);
    return ggml_cont(ctx_, ggml_permute(ctx_, p, 2, 0, 1, 3));
}

ggml_tensor* ModelGraph::squeeze_gru(const std::string& prefix, ggml_tensor* x, int state_index,
                                     int64_t out_features) {
    ggml_tensor* h = ggml_relu(ctx_, grouped_linear(prefix + ".linear_in.0", x)); // [H,T]
    int layers = model_->has((prefix + ".gru.weight_ih_l1").c_str()) ? 2 : 1;
    for (int l = 0; l < layers; ++l) {
        const std::string p = prefix + ".gru";
        const std::string ls = std::to_string(l);
        const int64_t hidden = model_->require((p + ".weight_hh_l0").c_str())->ne[0];
        if (state_index >= static_cast<int>(h_in_.size())) throw std::runtime_error("state index");
        ggml_tensor* gi = add_bias_rows(
            ctx_, ggml_mul_mat(ctx_, model_->require((p + ".weight_ih_l" + ls).c_str()), h),
            model_->require((p + ".bias_ih_l" + ls).c_str())); // [3H,T]
        ggml_tensor* w_hh = model_->require((p + ".weight_hh_l" + ls).c_str());
        ggml_tensor* b_hh = model_->require((p + ".bias_hh_l" + ls).c_str());
        ggml_tensor* state = h_in_[static_cast<size_t>(state_index + l)];
        ggml_tensor* ones = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, hidden, 1);
        for (int64_t i = 0; i < hidden; ++i) static_cast<float*>(ones->data)[i] = 1.0f;
        std::vector<ggml_tensor*> steps;
        steps.reserve((size_t) frames_);
        for (int64_t t = 0; t < frames_; ++t) {
            ggml_tensor* gh = add_bias_rows(ctx_, ggml_mul_mat(ctx_, w_hh, state), b_hh); // [3H,1]
            ggml_tensor* git = ggml_view_2d(ctx_, gi, 3 * hidden, 1, gi->nb[1],
                                            static_cast<size_t>(t) * gi->nb[1]);
            auto blk = [&](ggml_tensor* a, int i) {
                return ggml_view_1d(ctx_, a, hidden,
                                    static_cast<size_t>(i) * static_cast<size_t>(hidden) * sizeof(float));
            };
            ggml_tensor* r = ggml_sigmoid(ctx_, ggml_add(ctx_, blk(git, 0), blk(gh, 0)));
            ggml_tensor* z = ggml_sigmoid(ctx_, ggml_add(ctx_, blk(git, 1), blk(gh, 1)));
            ggml_tensor* n = ggml_tanh(ctx_, ggml_add(ctx_, blk(git, 2), ggml_mul(ctx_, r, blk(gh, 2))));
            state = ggml_add(ctx_, ggml_mul(ctx_, ggml_sub(ctx_, ones, z), n), ggml_mul(ctx_, z, state));
            steps.push_back(state);
        }
        h_out_[static_cast<size_t>(state_index + l)] = state;
        // Balanced pairwise concat keeps the copy volume at O(T log T).
        while (steps.size() > 1) {
            std::vector<ggml_tensor*> next;
            next.reserve((steps.size() + 1) / 2);
            for (size_t i = 0; i + 1 < steps.size(); i += 2) next.push_back(ggml_concat(ctx_, steps[i], steps[i + 1], 1));
            if (steps.size() % 2 == 1) next.push_back(steps.back());
            steps.swap(next);
        }
        h = steps.front(); // [H,T]
    }
    if (out_features > 0) h = ggml_relu(ctx_, grouped_linear(prefix + ".linear_out.0", h));
    return h;
}

// ---------------------------------------------------------------- building

int ModelGraph::alloc_states(int64_t hidden, int layers) {
    const int base = static_cast<int>(h_in_.size());
    for (int i = 0; i < layers; ++i) {
        ggml_tensor* hi = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, hidden, 1);
        ggml_tensor* ho = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, hidden, 1);
        std::memset(hi->data, 0, ggml_nbytes(hi));
        std::memset(ho->data, 0, ggml_nbytes(ho));
        h_in_.push_back(hi);
        h_out_.push_back(ho);
    }
    return base;
}

void ModelGraph::build() {
    const ModelConfig& c = *cfg_;
    in_erb_ = ggml_new_tensor_4d(ctx_, GGML_TYPE_F32, c.nb_erb, frames_, 1, 1);
    in_spec_ = ggml_new_tensor_4d(ctx_, GGML_TYPE_F32, c.nb_df, frames_, 2, 1);
    ggml_set_name(in_erb_, "input.erb");
    ggml_set_name(in_spec_, "input.spec");
    if (c.version == 1) throw std::runtime_error("v1 graph not implemented yet");
    build_v23();

    graph_ = ggml_new_graph_custom(ctx_, 65536, false);
    ggml_build_forward_expand(graph_, out_mask_);
    if (out_coefs_ != nullptr) ggml_build_forward_expand(graph_, out_coefs_);
    if (out_lsnr_ != nullptr) ggml_build_forward_expand(graph_, out_lsnr_);
    if (out_alpha_ != nullptr) ggml_build_forward_expand(graph_, out_alpha_);
    for (ggml_tensor* t : h_out_) ggml_build_forward_expand(graph_, t);
    for (const auto& kv : debug_) {
        if (kv.second != nullptr) ggml_build_forward_expand(graph_, kv.second);
    }
    if (std::getenv("DFN_TRACE")) {
        std::fprintf(stderr, "graph: %d nodes, arena used %.1f MiB\n", ggml_graph_n_nodes(graph_),
                     (double) ggml_used_mem(ctx_) / (1024.0 * 1024.0));
    }
}

void ModelGraph::build_v23() {
    const ModelConfig& c = *cfg_;
    const int64_t T = frames_;
    const int64_t chin = c.conv_ch;

    ggml_tensor* e0 = conv_block("enc.erb_conv0", in_erb_, 1, 1, true, false);
    ggml_tensor* e1 = conv_block("enc.erb_conv1", e0, 2, chin, true, false);
    ggml_tensor* e2 = conv_block("enc.erb_conv2", e1, 2, chin, true, false);
    ggml_tensor* e3 = conv_block("enc.erb_conv3", e2, 1, chin, true, false);
    ggml_tensor* c0 = conv_block("enc.df_conv0", in_spec_, 1, 2, true, false);
    ggml_tensor* c1 = conv_block("enc.df_conv1", c0, 2, chin, true, false);

    ggml_tensor* cemb = ggml_relu(ctx_, grouped_linear("enc.df_fc_emb.0", flatten_channels(c1)));
    ggml_tensor* emb = flatten_channels(e3);
    emb = c.enc_concat ? ggml_concat(ctx_, emb, cemb, 0) : ggml_add(ctx_, emb, cemb);

    const int enc_states = alloc_states(c.emb_hidden, 1);
    emb = squeeze_gru("enc.emb_gru", emb, enc_states, c.version == 3 ? 512 : 0); // [H,T]

    ggml_tensor* lsnr = ggml_sigmoid(ctx_, linear("enc.lsnr_fc.0", emb));
    {
        ggml_tensor* off = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, 1, 1);
        static_cast<float*>(off->data)[0] = -15.0f;
        lsnr = ggml_add(ctx_, ggml_scale(ctx_, lsnr, 50.0f), off);
    }
    out_lsnr_ = lsnr;

    const int erb_states = alloc_states(c.emb_hidden, c.emb_layers - 1);
    ggml_tensor* embd = squeeze_gru("erb_dec.emb_gru", emb, erb_states, 512); // [512,T]
    ggml_tensor* x8 = unflatten_channels(embd, chin, 8);

    ggml_tensor* conv3p = conv_block("erb_dec.conv3p", e3, 1, chin, true, false);
    debug_set("conv3p", conv3p);
    debug_set("x8", x8);
    ggml_tensor* h3 = ggml_add(ctx_, conv3p, x8);
    h3 = conv_block("erb_dec.convt3", h3, 1, chin, true, false);
    ggml_tensor* h2 = ggml_add(ctx_, conv_block("erb_dec.conv2p", e2, 1, chin, true, false), h3);
    h2 = conv_block("erb_dec.convt2", h2, 2, chin, true, false, /*transposed=*/true);
    ggml_tensor* h1 = ggml_add(ctx_, conv_block("erb_dec.conv1p", e1, 1, chin, true, false), h2);
    h1 = conv_block("erb_dec.convt1", h1, 2, chin, true, false, /*transposed=*/true);
    ggml_tensor* m = ggml_add(ctx_, conv_block("erb_dec.conv0p", e0, 1, chin, true, false), h1);
    m = conv_block("erb_dec.conv0_out", m, 1, chin, false, true);
    out_mask_ = ggml_reshape_2d(ctx_, m, c.nb_erb, T);

    const int df_states = alloc_states(c.df_hidden, c.df_layers);
    ggml_tensor* cdec = squeeze_gru("df_dec.df_gru", emb, df_states, 0); // [256,T]
    if (model_->has("df_dec.df_skip.weight")) {
        cdec = ggml_add(ctx_, cdec,
                        grouped_linear_t(model_->require("df_dec.df_skip.weight"), nullptr, emb));
    }
    // v2/v3 use a grouped einsum output, v1 a plain linear; decide by tensors.
    const bool grouped_out = model_->has("df_dec.df_out.0.weight");
    ggml_tensor* coefs;
    if (grouped_out) {
        coefs = ggml_tanh(ctx_, grouped_linear("df_dec.df_out.0", cdec));
    } else {
        coefs = ggml_tanh(ctx_, linear("df_dec.df_fc_out.0", cdec));
    }
    ggml_tensor* c0p = conv_block("df_dec.df_convp", c0, 1, chin, true, false); // [96,T,10,1]
    if (grouped_out) {
        ggml_tensor* c0t = ggml_cont(ctx_, ggml_permute(ctx_, c0p, 1, 2, 0, 3)); // (10,96,T,1)
        ggml_tensor* cf = ggml_reshape_4d(ctx_, coefs, 10, c.nb_df, T, 1);
        out_coefs_ = ggml_reshape_3d(ctx_, ggml_add(ctx_, cf, c0t), 10, c.nb_df, T);
    } else {
        ggml_tensor* cf = ggml_reshape_4d(ctx_, coefs, c.nb_df, 10, T, 1);
        out_coefs_ = ggml_reshape_3d(ctx_, ggml_add(ctx_, cf, c0p), c.nb_df, 10, T);
    }

    if (c.version != 3) {
        out_alpha_ = ggml_sigmoid(ctx_, linear("df_dec.df_fc_a.0", cdec));
    }

    debug_set("e0", e0);
    debug_set("dec_embd", embd);
    debug_set("h3", h3);
    debug_set("h2", h2);
    debug_set("h1", h1);
    debug_set("e1", e1);
    debug_set("e2", e2);
    debug_set("e3", e3);
    debug_set("c0", c0);
    debug_set("c1", c1);
    debug_set("emb", emb);
    debug_set("cemb", cemb);
    debug_set("lsnr", lsnr);
    debug_set("mask", out_mask_);
    debug_set("coefs", out_coefs_);
}

bool ModelGraph::run() {
    const enum ggml_status st = ggml_graph_compute_with_ctx(ctx_, graph_, threads_);
    if (st != GGML_STATUS_SUCCESS) return false;
    for (size_t i = 0; i < h_in_.size(); ++i) {
        std::memcpy(h_in_[i]->data, h_out_[i]->data, ggml_nbytes(h_in_[i]));
    }
    return true;
}

} // namespace dfn