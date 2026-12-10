#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ggml.h"
#include "model.h"

namespace dfn {

// Runs the DFN network for a fixed number of frames per execution.
//
// The graph is built once (all shapes fixed by `frames`) and executed with
// ggml_graph_compute_with_ctx on a per-instance arena. GRU hidden state lives in
// persistent tensors: copy into `state_in` before run(), copy out of `state_out`
// after run().
class ModelGraph {
public:
    ModelGraph(const Model& model, int frames, size_t arena_bytes = 0);
    ~ModelGraph();
    ModelGraph(const ModelGraph&) = delete;
    ModelGraph& operator=(const ModelGraph&) = delete;

    int frames() const { return frames_; }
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

private:
    void build();
    void build_v23();
    int alloc_states(int64_t hidden, int layers);

    // helpers operating in the graph context
    ggml_tensor* conv_block(const std::string& name, ggml_tensor* x, int fstride, int64_t in_ch,
                            bool relu, bool sigmoid, bool transposed = false);
    ggml_tensor* conv_dense(ggml_tensor* w, ggml_tensor* x, int fstride);
    ggml_tensor* conv_dw(ggml_tensor* w, ggml_tensor* x, int fstride);
    ggml_tensor* conv_transpose_dw(ggml_tensor* w, ggml_tensor* x);
    ggml_tensor* pointwise(ggml_tensor* w, ggml_tensor* bias, ggml_tensor* x);
    ggml_tensor* grouped_linear(const std::string& name, ggml_tensor* x);
    ggml_tensor* grouped_linear_t(ggml_tensor* w, ggml_tensor* bias, ggml_tensor* x);
    ggml_tensor* flatten_channels(ggml_tensor* x);   // [F,T,C,1] -> [F*C, T]
    ggml_tensor* unflatten_channels(ggml_tensor* x, int64_t c, int64_t f); // [C*F,T] -> [F,T,C,1]
    ggml_tensor* gru(const std::string& prefix, ggml_tensor* x, int state_index);
    ggml_tensor* squeeze_gru(const std::string& prefix, ggml_tensor* x, int state_index,
                             int64_t out_features);
    ggml_tensor* linear(const std::string& name, ggml_tensor* x);
    void debug_set(const std::string& name, ggml_tensor* t) { debug_[name] = t; }

    const Model* model_ = nullptr;
    const ModelConfig* cfg_ = nullptr;
    int frames_ = 0;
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