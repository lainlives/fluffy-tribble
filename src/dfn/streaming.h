#pragma once

#include <complex>
#include <memory>
#include <vector>

#include "frontend.h"
#include "graph.h"
#include "model.h"

namespace dfn {

// Real-time DeepFilterNet engine: one hop in, one hop out.
//
// The graph runs one frame at a time; the two history frames the input convs need
// are fed through the input tensors, and all buffers are allocated in the
// constructor so process_hop() performs no heap allocation.
class StreamingEngine {
public:
    explicit StreamingEngine(const Model& model);
    ~StreamingEngine();

    void reset();

    int hop_size() const { return cfg_.hop_size; }
    int sample_rate() const { return cfg_.sample_rate; }
    int lookahead_frames() const { return lookahead_; }
    // Samples between an input sample and the matching output sample.
    int latency_samples() const { return delay_hops_ * cfg_.hop_size; }

    // Consumes one hop of input and writes one hop of output (delayed).
    void process_hop(const float* in, float* out);

    // Diagnostics for the most recently produced output frame.
    float last_lsnr_db() const { return lsnr_db_; }
    float last_mask_mean() const { return mask_mean_; }
    const std::vector<float>& last_mask() const { return mask_; }
    const std::vector<float>& last_c0p() const { return c0p_; }
    const std::vector<float>& last_frame_spec() const { return last_spec_; }  // enhanced spectrum (re,im)
    // current-frame c0 (freq_bins * channels) as stored in the history ring
    const float* last_c0() const { return c0_ring_.empty() ? nullptr : c0_ring_.data() + (size_t) ((frame_ - 1) & (kRing - 1)) * (size_t) (cfg_.nb_df * dfp_ic_); }
    const std::vector<float>& last_coefs() const { return coefs_; }
    ggml_tensor* debug_tensor(const std::string& n) const { return graph_->debug(n); }
    ModelGraph* graph() const { return graph_.get(); }

private:
    void push_features(int t);
    void run_model(int t);          // produces mask/coefs for frame t - lookahead
    void apply_dfp(int j, int t);   // causal df_convp filter over the c0 history
    void enhance_frame(int j);      // mask + deep filter for frame j
    void emit_hop(float* out);

    const Model* model_ = nullptr;
    ModelConfig cfg_;
    Frontend* frontend_ = nullptr;
    std::unique_ptr<ModelGraph> graph_;

    std::vector<float> erb_fb_flat_;
    std::vector<float> inv_fb_;      // [nb_erb][freq_bins]

    static constexpr int kRing = 32;  // power of two
    std::vector<std::complex<float>> spec_ring_;  // kRing * freq_bins
    std::vector<float> erb_ring_;                  // kRing * nb_erb
    std::vector<std::complex<float>> fs_ring_;     // kRing * nb_df
    std::vector<std::complex<float>> pending_;     // kRing * freq_bins (enhanced, waiting to be synthesized)

    int frame_ = 0;      // next input frame index
    int pending_head_ = 0;
    int pending_count_ = 0;
    int lookahead_ = 0;
    int delay_hops_ = 0;

    // df_dec.df_convp: causal (kt x 1) filter over c0 plus a pointwise mix. It needs
    // a c0 history, which a one-frame graph cannot provide, so the engine applies it.
    bool dfp_valid_ = false;
    int dfp_kt_ = 1;
    int dfp_ic_ = 0;
    int dfp_oc_ = 0;
    std::vector<float> dfp_dw_;   // [kt][ic][oc]
    std::vector<float> dfp_pw_;   // [oc][oc]
    std::vector<float> dfp_bias_; // [oc]
    std::vector<float> c0_ring_;  // kRing * nb_df * ic
    std::vector<float> dfp_tmp_;
    std::vector<float> dfp_out_;
    std::vector<float> c0p_;  // nb_df * oc (diagnostics)

    std::vector<float> mask_;    // nb_erb (latest model output)
    std::vector<float> coefs_;   // nb_df * order * 2
    std::vector<float> mask_full_;
    std::vector<float> hop_buf_;
    std::vector<float> last_spec_;  // freq_bins * 2 (diagnostics)
    std::vector<std::complex<float>> frame_spec_;
    float lsnr_db_ = -15.0f;
    float mask_mean_ = 0.0f;
};

} // namespace dfn