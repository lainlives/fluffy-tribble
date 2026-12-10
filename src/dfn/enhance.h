#pragma once

#include <complex>
#include <memory>
#include <vector>

#include "frontend.h"
#include "graph.h"
#include "model.h"

namespace dfn {

// Offline DeepFilterNet pipeline: STFT features -> network -> mask + deep filter ->
// ISTFT. Frames are processed in chunks of `chunk_frames`; GRU state carries across
// chunks so the result is identical to a single long run.
class Enhancer {
public:
    // chunk_frames <= 0 processes the whole file in one graph (exact, default).
    explicit Enhancer(const Model& model, int chunk_frames = 0);
    ~Enhancer();

    // Enhanced mono samples, delayed by latency_samples() relative to the input.
    std::vector<float> process(const std::vector<float>& input);

    int latency_samples() const { return latency_; }
    int chunk_frames() const { return chunk_; }

    // Diagnostics from the last process() call (per frame).
    const std::vector<float>& mask() const { return mask_; }               // T * nb_erb
    const std::vector<float>& coefs() const { return coefs_; }             // T * nb_df * 10
    const std::vector<float>& lsnr() const { return lsnr_; }               // T
    const std::vector<float>& spec_frames() const { return spec_out_; }    // T * freq_bins * 2 (re, im)
    int frames() const { return frames_; }

private:
    void run_model();
    void apply_output_stage();

    const Model* model_ = nullptr;
    ModelConfig cfg_;
    Frontend* frontend_ = nullptr;
    std::unique_ptr<ModelGraph> graph_;
    int chunk_ = 64;
    int latency_ = 0;  // zeros prepended so the first frames see silence
    int trim_ = 0;     // samples dropped from the front to time-align the output

    int frames_ = 0;
    std::vector<std::complex<float>> spec_in_;   // T * freq_bins
    std::vector<float> feat_erb_;                // T * nb_erb
    std::vector<std::complex<float>> feat_spec_; // T * nb_df

    std::vector<float> mask_;                    // T * nb_erb
    std::vector<float> coefs_;                   // T * nb_df * 10 (order-major re/im)
    std::vector<float> lsnr_;                    // T
    std::vector<float> spec_out_;                // T * freq_bins * 2
};

} // namespace dfn