#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "model.h"
#include "ops.h"

namespace dfn {

// Runs the DFN network for a fixed number of frames per execution.
//
// The graph is built once (all shapes fixed by `frames`) and executed with
// ggml_graph_compute_with_ctx on a per-instance arena. GRU hidden state lives in
// persistent tensors: copy into `state_in` before run(), copy out of `state_out`
// after run().
class ModelGraph {
public:
    // `streaming` builds a one-frame graph whose conv0 windows are three frames
    // wide (the caller supplies the two history frames through the input tensors).
    ModelGraph(const Model& model, int frames, size_t arena_bytes = 0, bool streaming = false);
    ~ModelGraph();
    ModelGraph(const ModelGraph&) = delete;
    ModelGraph& operator=(const ModelGraph&) = delete;

    int frames() const { return frames_; }
    bool streaming() const { return streaming_; }
    int window_frames() const { return win_; }
    ggml_context* ctx() const { return ctx_; }

    ggml_tensor* input_erb() const { return in_erb_; }
    ggml_tensor* input_spec() const { return in_spec_; }

    ggml_tensor* out_mask() const { return out_mask_; }   // [nb_erb, T]
    ggml_tensor* out_coefs() const { return out_coefs_; } // layout depends on version
    ggml_tensor* out_lsnr() const { return out_lsnr_; }   // [1, T]
    ggml_tensor* out_alpha() const { return out_alpha_; } // [1, T] or nullptr

    // intermediate tensors, for oracle tests
    ggml_tensor* debug(const std::string& name) const;

    int state_count() const { return static_cast<int>(h_in_.size()); }
    ggml_tensor* state_in(int i) const { return h_in_[static_cast<size_t>(i)]; }
    ggml_tensor* state_out(int i) const { return h_out_[static_cast<size_t>(i)]; }
    void reset_state();

    bool run();
    // one-time warm-up (backend work buffer / thread pool) so that run() is allocation free
    void warm_up();

private:
    void build();
    void build_v23();
    void build_v1();
    ggml_tensor* shuffle_groups(ggml_tensor* x, int64_t groups, int64_t per_group);
    ggml_tensor* grouped_linear_v1(const std::string& prefix, ggml_tensor* x, int64_t groups, bool shuffle);
    ggml_tensor* gru_layer_v1(const std::string& p, ggml_tensor* x, int state_index);
    ggml_tensor* grouped_gru_v1(const std::string& prefix, ggml_tensor* x, int64_t groups, int layers,
                                bool add_outputs, int state_base);
    ggml_tensor* unflatten_channels_v1(ggml_tensor* x, int64_t groups, int64_t channels);
    int alloc_states(int64_t hidden, int layers);

    // helpers operating in the graph context
    ggml_tensor* conv_block(const std::string& name, ggml_tensor* x, int fstride, int64_t in_ch,
                            bool relu, bool sigmoid, bool transposed = false, int pad_l = kPadDefault,
                            int pad_r = 0);
    ggml_tensor* conv_dense(ggml_tensor* w, ggml_tensor* x, int fstride, int pad_l = kPadDefault, int pad_r = 0);
    ggml_tensor* conv_dw(ggml_tensor* w, ggml_tensor* x, int fstride, int pad_l = kPadDefault, int pad_r = 0);
    ggml_tensor* conv_transpose_dw(ggml_tensor* w, ggml_tensor* x);
    ggml_tensor* pointwise(ggml_tensor* w, ggml_tensor* bias, ggml_tensor* x);
    ggml_tensor* grouped_linear(const std::string& name, ggml_tensor* x);
    ggml_tensor* grouped_linear_t(ggml_tensor* w, ggml_tensor* bias, ggml_tensor* x);
    ggml_tensor* flatten_channels(ggml_tensor* x);   // [F,T,C,1] -> [F*C, T] (p = f*C + c)
    ggml_tensor* flatten_channels_v1(ggml_tensor* x); // [F,T,C,1] -> [F*C, T] (p = c*F + f)
    ggml_tensor* unflatten_channels(ggml_tensor* x, int64_t c, int64_t f); // [C*F,T] -> [F,T,C,1]
    ggml_tensor* gru(const std::string& prefix, ggml_tensor* x, int state_index);
    ggml_tensor* squeeze_gru(const std::string& prefix, ggml_tensor* x, int state_index,
                             int64_t out_features);
    ggml_tensor* linear(const std::string& name, ggml_tensor* x);
    void debug_set(const std::string& name, ggml_tensor* t) { debug_[name] = t; }

    const Model* model_ = nullptr;
    const ModelConfig* cfg_ = nullptr;
    int frames_ = 0;   // frames produced per run
    int win_ = 1;      // frames consumed by the conv0 window (streaming: 3)
    bool streaming_ = false;
    ggml_backend_t backend_ = nullptr;
    ggml_context* ctx_ = nullptr;
    ggml_cgraph* graph_ = nullptr;
    int threads_ = 2;

    ggml_tensor* in_erb_ = nullptr;
    ggml_tensor* in_spec_ = nullptr;
    ggml_tensor* out_mask_ = nullptr;
    ggml_tensor* out_coefs_ = nullptr;
    ggml_tensor* out_lsnr_ = nullptr;
    ggml_tensor* out_alpha_ = nullptr;

    std::vector<ggml_tensor*> h_in_;
    std::vector<ggml_tensor*> h_out_;
    std::vector<ggml_tensor*> h_seq_;  // final layer output sequences per GRU
    std::map<std::string, ggml_tensor*> debug_;
};

} // namespace dfn