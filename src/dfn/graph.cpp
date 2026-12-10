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

static ggml_tensor* weight_f32(ggml_context* ctx, ggml_tensor* t) {
    if (t == nullptr || t->type == GGML_TYPE_F32) return t;
    return ggml_cont(ctx, ggml_cast(ctx, t, GGML_TYPE_F32));
}

ggml_tensor* add_bias_rows(ggml_context* ctx, ggml_tensor* x, ggml_tensor* bias) {
    bias = weight_f32(ctx, bias);
    return ggml_add(ctx, x, ggml_reshape_2d(ctx, bias, bias->ne[0], 1));
}

ggml_tensor* add_bias_conv(ggml_context* ctx, ggml_tensor* x, ggml_tensor* bias) {
    bias = weight_f32(ctx, bias);
    return ggml_add(ctx, x, ggml_reshape_4d(ctx, bias, 1, 1, bias->ne[0], 1));
}

} // namespace

ModelGraph::ModelGraph(const Model& model, int frames, size_t arena_bytes, bool streaming)
    : model_(&model), cfg_(&model.config()), frames_(frames), streaming_(streaming) {
    if (frames <= 0) throw std::invalid_argument("frames must be positive");
    if (streaming_ && frames != 1) throw std::invalid_argument("streaming graphs run one frame at a time");
    win_ = streaming_ ? 3 : frames_;
    const size_t need = arena_bytes != 0
                        ? arena_bytes
                        : (size_t) 64 * 1024 * 1024 + (size_t) frames * 2 * 1024 * 1024;
    ggml_init_params params{};
    params.mem_size = need;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    ctx_ = ggml_init(params);
    if (ctx_ == nullptr) throw std::runtime_error("ggml_init failed for the model graph");
    build();
}

ModelGraph::~ModelGraph() {
    if (backend_ != nullptr) ggml_backend_free(backend_);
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

ggml_tensor* ModelGraph::conv_dense(ggml_tensor* w, ggml_tensor* x, int fstride, int pad_l, int pad_r) {
    return conv2d_dense(ctx_, w, x, fstride, pad_l, pad_r);
}

ggml_tensor* ModelGraph::conv_dw(ggml_tensor* w, ggml_tensor* x, int fstride, int pad_l, int pad_r) {
    return conv2d_dw(ctx_, w, x, fstride, pad_l, pad_r);
}

ggml_tensor* ModelGraph::conv_transpose_dw(ggml_tensor* w, ggml_tensor* x) {
    return conv2d_transpose_dw(ctx_, w, x);
}

ggml_tensor* ModelGraph::pointwise(ggml_tensor* w, ggml_tensor* bias, ggml_tensor* x) {
    return conv2d_pointwise(ctx_, w, bias, x);
}

ggml_tensor* ModelGraph::conv_block(const std::string& name, ggml_tensor* x, int fstride,
                                    int64_t in_ch, bool relu, bool sigmoid, bool transposed, int pad_l,
                                    int pad_r) {
    ggml_tensor* y = nullptr;
    ggml_tensor* dw = model_->tensor((name + ".dw.weight").c_str());
    if (dw != nullptr) {
        if (transposed) {
            y = conv_transpose_dw(dw, x);
        } else {
            y = (dw->ne[2] == 1) ? conv_dw(dw, x, fstride, pad_l, pad_r) : conv_dense(dw, x, fstride, pad_l, pad_r);
        }
        ggml_tensor* pw = model_->require((name + ".pw.weight").c_str());
        y = pointwise(pw, model_->require((name + ".pw.bias").c_str()), y);
    } else {
        ggml_tensor* w = model_->require((name + ".conv.weight").c_str());
        const bool depthwise = (w->ne[2] == 1) && (w->ne[3] == in_ch) && in_ch > 1;
        y = depthwise ? conv_dw(w, x, fstride, pad_l, pad_r) : conv_dense(w, x, fstride, pad_l, pad_r);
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
    if (std::getenv("DFN_TRACE")) {
        std::fprintf(stderr, "  block %-20s (%lld,%lld,%lld,%lld)\n", name.c_str(), (long long) y->ne[0],
                     (long long) y->ne[1], (long long) y->ne[2], (long long) y->ne[3]);
    }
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

ggml_tensor* ModelGraph::flatten_channels_v1(ggml_tensor* x) {
    // v1 encoder flatten: e3.permute(2,0,1,3).reshape(t,b,-1) -> p = c*F + f
    ggml_tensor* p = ggml_cont(ctx_, ggml_permute(ctx_, x, 0, 2, 1, 3)); // (F,C,T,1)
    return ggml_reshape_2d(ctx_, p, x->ne[0] * x->ne[2], x->ne[1]);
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


ggml_tensor* ModelGraph::shuffle_groups(ggml_tensor* x, int64_t groups, int64_t per_group) {
    // GroupedGRU/GroupedLinear shuffle: reinterpret the flat vector as (per_group,
    // groups) and transpose, i.e. flat index p = g*per_group + i becomes p' = i*groups + g.
    // out[g*H + c] = in[c*G + g]: view as (G, H), transpose to (H, G), flatten.
    ggml_tensor* p = ggml_reshape_4d(ctx_, x, groups, per_group, x->ne[1], 1); // (G, H, T) : p = g + G*c
    p = ggml_permute(ctx_, p, 1, 0, 2, 3);                                     // (H, G, T) : p = c + H*g
    return ggml_reshape_2d(ctx_, ggml_cont(ctx_, p), groups * per_group, x->ne[1]);
}

ggml_tensor* ModelGraph::grouped_linear_v1(const std::string& prefix, ggml_tensor* x, int64_t groups,
                                          bool shuffle) {
    // The converter canonicalises some GroupedLinear modules into a single 3-D
    // tensor and leaves others as a per-group ModuleList; support both.
    // The converter canonicalises some GroupedLinear modules into a single 3-D
    // tensor (optionally wrapped in a Sequential) and leaves others as a per-group
    // ModuleList; resolve whichever form is present.
    static const char* kWrapped[] = {"", ".0"};
    for (const char* wrap : kWrapped) {
        const std::string base = prefix + wrap;
        ggml_tensor* w = model_->tensor((base + ".weight").c_str());
        if (w != nullptr && w->ne[2] > 1) {
            ggml_tensor* acc = grouped_linear_t(w, model_->tensor((base + ".bias").c_str()), x);
            if (shuffle && groups > 1) acc = shuffle_groups(acc, groups, acc->ne[0] / groups);
            return acc;
        }
    }
    std::string list_prefix = prefix;
    if (!model_->has((prefix + ".layers.0.weight").c_str()) &&
        model_->has((prefix + ".0.layers.0.weight").c_str())) {
        list_prefix = prefix + ".0";
    }
    ggml_tensor* acc = nullptr;
    for (int64_t g = 0; g < groups; ++g) {
        const std::string p = list_prefix + ".layers." + std::to_string(g);
        ggml_tensor* w = model_->require((p + ".weight").c_str());
        ggml_tensor* b = model_->require((p + ".bias").c_str());
        const int64_t in_g = w->ne[0];
        const int64_t out_g = w->ne[1];
        ggml_tensor* xg = ggml_view_2d(ctx_, x, in_g, x->ne[1], x->nb[1],
                                       static_cast<size_t>(g) * static_cast<size_t>(in_g) * sizeof(float));
        ggml_tensor* yg = add_bias_rows(ctx_, ggml_mul_mat(ctx_, w, xg), b);
        acc = acc == nullptr ? yg : ggml_concat(ctx_, acc, yg, 0);
    }
    if (shuffle && groups > 1) acc = shuffle_groups(acc, groups, acc->ne[0] / groups);
    return acc;
}

ggml_tensor* ModelGraph::gru_layer_v1(const std::string& p, ggml_tensor* x, int state_index) {
    const int64_t hidden = model_->require((p + ".weight_hh_l0").c_str())->ne[0];
    ggml_tensor* w_ih = model_->require((p + ".weight_ih_l0").c_str());
    ggml_tensor* b_ih = model_->require((p + ".bias_ih_l0").c_str());
    ggml_tensor* w_hh = model_->require((p + ".weight_hh_l0").c_str());
    ggml_tensor* b_hh = model_->require((p + ".bias_hh_l0").c_str());
    if (state_index >= static_cast<int>(h_in_.size())) throw std::runtime_error("state index");
    ggml_tensor* gi = add_bias_rows(ctx_, ggml_mul_mat(ctx_, w_ih, x), b_ih); // [3H,T]
    ggml_tensor* state = h_in_[static_cast<size_t>(state_index)];
    ggml_tensor* ones = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, hidden, 1);
    for (int64_t i = 0; i < hidden; ++i) static_cast<float*>(ones->data)[i] = 1.0f;
    std::vector<ggml_tensor*> steps;
    steps.reserve((size_t) frames_);
    for (int64_t t = 0; t < frames_; ++t) {
        ggml_tensor* gh = add_bias_rows(ctx_, ggml_mul_mat(ctx_, w_hh, state), b_hh); // [3H,1]
        ggml_tensor* git = ggml_view_2d(ctx_, gi, 3 * hidden, 1, gi->nb[1], static_cast<size_t>(t) * gi->nb[1]);
        auto blk = [&](ggml_tensor* a, int i) {
            return ggml_view_1d(ctx_, a, hidden, static_cast<size_t>(i) * static_cast<size_t>(hidden) * sizeof(float));
        };
        ggml_tensor* r = ggml_sigmoid(ctx_, ggml_add(ctx_, blk(git, 0), blk(gh, 0)));
        ggml_tensor* z = ggml_sigmoid(ctx_, ggml_add(ctx_, blk(git, 1), blk(gh, 1)));
        ggml_tensor* n = ggml_tanh(ctx_, ggml_add(ctx_, blk(git, 2), ggml_mul(ctx_, r, blk(gh, 2))));
        state = ggml_add(ctx_, ggml_mul(ctx_, ggml_sub(ctx_, ones, z), n), ggml_mul(ctx_, z, state));
        steps.push_back(state);
    }
    h_out_[static_cast<size_t>(state_index)] = state;
    while (steps.size() > 1) {
        std::vector<ggml_tensor*> next;
        next.reserve((steps.size() + 1) / 2);
        for (size_t i = 0; i + 1 < steps.size(); i += 2) next.push_back(ggml_concat(ctx_, steps[i], steps[i + 1], 1));
        if (steps.size() % 2 == 1) next.push_back(steps.back());
        steps.swap(next);
    }
    return steps.front();
}

ggml_tensor* ModelGraph::grouped_gru_v1(const std::string& prefix, ggml_tensor* x, int64_t groups,
                                       int layers, bool add_outputs, int state_base) {
    ggml_tensor* out = nullptr;
    ggml_tensor* cur = x;
    const int64_t in_g = x->ne[0] / groups;
    for (int l = 0; l < layers; ++l) {
        ggml_tensor* acc = nullptr;
        for (int64_t g = 0; g < groups; ++g) {
            // nn.ModuleList of layers at the top, groups inside each layer.
            const std::string p = prefix + ".grus." + std::to_string(l) + ".layers." + std::to_string(g);
            ggml_tensor* xg = ggml_view_2d(ctx_, cur, in_g, cur->ne[1], cur->nb[1],
                                           static_cast<size_t>(g) * static_cast<size_t>(in_g) * sizeof(float));
            ggml_tensor* yg = gru_layer_v1(p, xg, state_base + l * static_cast<int>(groups) + static_cast<int>(g));
            acc = acc == nullptr ? yg : ggml_concat(ctx_, acc, yg, 0);
        }
        if (l < layers - 1) acc = shuffle_groups(acc, groups, acc->ne[0] / groups);
        out = out == nullptr ? acc : ggml_add(ctx_, out, acc);
        cur = acc;
    }
    (void) add_outputs;
    return out;
}

ggml_tensor* ModelGraph::unflatten_channels_v1(ggml_tensor* x, int64_t groups, int64_t channels) {
    // v1: emb.view(b, t, -1, f8).transpose(1, 2) -> flat index p = c*f8 + f
    ggml_tensor* p = ggml_reshape_4d(ctx_, x, groups, channels, x->ne[1], 1); // (F, C, T, 1)
    p = ggml_permute(ctx_, p, 0, 2, 1, 3);                                   // (F, T, C, 1)
    return ggml_cont(ctx_, p);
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
    in_erb_ = ggml_new_tensor_4d(ctx_, GGML_TYPE_F32, c.nb_erb, win_, 1, 1);
    in_spec_ = ggml_new_tensor_4d(ctx_, GGML_TYPE_F32, c.nb_df, win_, 2, 1);
    ggml_set_name(in_erb_, "input.erb");
    ggml_set_name(in_spec_, "input.spec");
    if (streaming_ && c.version == 1) {
        throw std::runtime_error("v1 streaming is not supported (every v1 conv has a two-tap time kernel)");
    }
    if (c.version == 1) {
        build_v1();
    } else {
        build_v23();
    }

    // Node count scales with frames * GRU layers * ~13 nodes per step.
    graph_ = ggml_new_graph_custom(ctx_, static_cast<size_t>(32768 + frames_ * 1024), false);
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

    // In streaming mode the conv0 inputs already carry the two history frames, so
    // the temporal padding is zero there and the graph emits exactly one frame.
    const int pad0 = streaming_ ? 0 : kPadDefault;
    ggml_tensor* e0 = conv_block("enc.erb_conv0", in_erb_, 1, 1, true, false, false, pad0, 0);
    ggml_tensor* e1 = conv_block("enc.erb_conv1", e0, 2, chin, true, false);
    ggml_tensor* e2 = conv_block("enc.erb_conv2", e1, 2, chin, true, false);
    ggml_tensor* e3 = conv_block("enc.erb_conv3", e2, 1, chin, true, false);
    ggml_tensor* c0 = conv_block("enc.df_conv0", in_spec_, 1, 2, true, false, false, pad0, 0);
    ggml_tensor* c1 = conv_block("enc.df_conv1", c0, 2, chin, true, false);
    ggml_tensor* cemb = ggml_relu(ctx_, grouped_linear("enc.df_fc_emb.0", flatten_channels(c1)));
    (void) c1;
    ggml_tensor* emb = flatten_channels(e3);
    if (std::getenv("DFN_TRACE")) {
        std::fprintf(stderr, "  emb (%lld,%lld) cemb (%lld,%lld)\n", (long long) emb->ne[0],
                     (long long) emb->ne[1], (long long) cemb->ne[0], (long long) cemb->ne[1]);
    }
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
    // In streaming mode df_convp (a causal five-tap filter over c0) is applied by the
    // caller, which keeps the c0 history; a one-frame graph cannot see it.
    ggml_tensor* c0p = streaming_ ? nullptr
                                   : conv_block("df_dec.df_convp", c0, 1, chin, true, false); // [96,T,10,1]
    if (c0p != nullptr) debug_set("c0p", c0p);
    if (grouped_out) {
        ggml_tensor* cf = ggml_reshape_4d(ctx_, coefs, 10, c.nb_df, T, 1);
        if (c0p != nullptr) {
            ggml_tensor* c0t = ggml_cont(ctx_, ggml_permute(ctx_, c0p, 1, 2, 0, 3)); // (10,96,T,1)
            cf = ggml_add(ctx_, cf, c0t);
        }
        out_coefs_ = ggml_reshape_3d(ctx_, cf, 10, c.nb_df, T);
    } else {
        ggml_tensor* cf = ggml_reshape_4d(ctx_, coefs, c.nb_df, 10, T, 1);
        if (c0p != nullptr) cf = ggml_add(ctx_, cf, c0p);
        out_coefs_ = ggml_reshape_3d(ctx_, cf, c.nb_df, 10, T);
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


void ModelGraph::build_v1() {
    const ModelConfig& c = *cfg_;
    const int64_t T = frames_;
    const int64_t chin = c.conv_ch;
    const int64_t groups = c.gru_groups;
    const int64_t lin_groups = c.linear_groups;

    // v1 pads every conv with (k-1-lookahead, lookahead); df_conv0 crops one frame.
    ggml_tensor* e0 = conv_block("enc.erb_conv0", in_erb_, 1, 1, true, false, false, 0, 1);
    ggml_tensor* e1 = conv_block("enc.erb_conv1", e0, 2, chin, true, false, false, 0, 1);
    ggml_tensor* e2 = conv_block("enc.erb_conv2", e1, 2, chin, true, false, false, 1, 0);
    ggml_tensor* e3 = conv_block("enc.erb_conv3", e2, 1, chin, true, false, false, 1, 0);
    ggml_tensor* c0 = conv_block("enc.df_conv0", in_spec_, 1, 2, true, false, false, -1, 2);
    ggml_tensor* c1 = conv_block("enc.df_conv1", c0, 2, chin, true, false, false, 1, 0);

    // No activation here: v1 uses a bare GroupedLinear for df_fc_emb.
    ggml_tensor* c1flat = flatten_channels_v1(c1);
    debug_set("c1flat", c1flat);
    ggml_tensor* cemb = grouped_linear_v1("enc.df_fc_emb", c1flat, lin_groups, true);
    ggml_tensor* emb = ggml_add(ctx_, flatten_channels_v1(e3), cemb);

    const int enc_states = alloc_states(c.emb_hidden / groups, static_cast<int>(groups) * c.emb_layers);
    emb = grouped_gru_v1("enc.emb_gru", emb, groups, c.emb_layers, true, enc_states);

    ggml_tensor* lsnr = ggml_sigmoid(ctx_, linear("enc.lsnr_fc.0", emb));
    {
        ggml_tensor* off = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, 1, 1);
        static_cast<float*>(off->data)[0] = -15.0f;
        lsnr = ggml_add(ctx_, ggml_scale(ctx_, lsnr, 50.0f), off);
    }
    out_lsnr_ = lsnr;

    const int erb_states = alloc_states(c.emb_hidden / groups, static_cast<int>(groups) * (c.emb_layers - 1));
    ggml_tensor* embd = ggml_relu(ctx_, grouped_linear_v1("erb_dec.fc_emb", emb, lin_groups, true));
    ggml_tensor* x8 = unflatten_channels_v1(embd, 8, chin);

    ggml_tensor* conv3p = conv_block("erb_dec.conv3p", e3, 1, chin, true, false);
    ggml_tensor* h3 = ggml_add(ctx_, conv3p, x8);
    h3 = conv_block("erb_dec.convt3", h3, 1, chin, true, false);
    ggml_tensor* h2 = ggml_add(ctx_, conv_block("erb_dec.conv2p", e2, 1, chin, true, false), h3);
    h2 = conv_block("erb_dec.convt2", h2, 2, chin, true, false, /*transposed=*/true);
    ggml_tensor* h1 = ggml_add(ctx_, conv_block("erb_dec.conv1p", e1, 1, chin, true, false), h2);
    h1 = conv_block("erb_dec.convt1", h1, 2, chin, true, false, /*transposed=*/true);
    ggml_tensor* m = ggml_add(ctx_, conv_block("erb_dec.conv0p", e0, 1, chin, true, false), h1);
    m = conv_block("erb_dec.conv0_out", m, 1, chin, false, true);
    out_mask_ = ggml_reshape_2d(ctx_, m, c.nb_erb, T);

    const int df_states = alloc_states(c.df_hidden / groups, static_cast<int>(groups) * c.df_layers);
    ggml_tensor* cdec = grouped_gru_v1("df_dec.df_gru", emb, groups, c.df_layers, true, df_states);
    out_alpha_ = ggml_sigmoid(ctx_, linear("df_dec.df_fc_a.0", cdec));
    ggml_tensor* coefs = ggml_tanh(ctx_, linear("df_dec.df_fc_out.0", cdec)); // [960,T]
    ggml_tensor* c0p = conv_block("df_dec.df_convp", c0, 1, chin, true, false); // [96,T,10,1]
    ggml_tensor* cf = ggml_reshape_4d(ctx_, coefs, c.nb_df, 10, T, 1);
    ggml_tensor* c0t = ggml_cont(ctx_, ggml_permute(ctx_, c0p, 0, 2, 1, 3)); // (96,10,T,1)
    out_coefs_ = ggml_reshape_3d(ctx_, ggml_add(ctx_, cf, c0t), c.nb_df, 10, T);

    debug_set("e0", e0);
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
void ModelGraph::warm_up() {
    run();
}

bool ModelGraph::run() {
    if (backend_ == nullptr) {
        backend_ = ggml_backend_cpu_init();
        if (backend_ == nullptr) return false;
        ggml_backend_cpu_set_n_threads(backend_, threads_);
    }
    const enum ggml_status st = ggml_backend_graph_compute(backend_, graph_);
    if (st != GGML_STATUS_SUCCESS) return false;
    for (size_t i = 0; i < h_in_.size(); ++i) {
        std::memcpy(h_in_[i]->data, h_out_[i]->data, ggml_nbytes(h_in_[i]));
    }
    return true;
}

} // namespace dfn