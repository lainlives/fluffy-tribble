#pragma once

#include <complex>
#include <vector>

#include "fft.h"

namespace dfn {

struct FrontendConfig {
    int sample_rate = 48000;
    int fft_size = 960;
    int hop_size = 480;
    int nb_erb = 32;
    int nb_df = 96;
    float norm_tau = 1.0f;

    int freq_bins() const { return fft_size / 2 + 1; }
};

// ERB analysis filterbank, `[freq_bins][nb_erb]` row-major, columns sum to one.
std::vector<float> make_erb_fb(const std::vector<int>& widths, int freq_bins);

// Vorbis window w[i] = sin(pi/2 * sin^2(pi*(i+0.5)/fft_size)).
std::vector<float> make_vorbis_window(int fft_size);

// exp(-hop/(sr*tau)) rounded up to the first value below one (df/utils.py).
float compute_norm_alpha(int sample_rate, int hop_size, float tau);

// Streaming analysis/synthesis with the exact libDF conventions:
//
//   analysis   x_t     = [previous hop, current hop] * window
//              X_t     = rfft(x_t) / fft_size
//   synthesis  y_t     = irfft_unscaled(X_t) * window
//              out_t   = y_t[0..hop) + overlap
//              overlap = y_t[hop..fft_size)
//
// The pair delays the signal by exactly one hop and is unity gain.
class Frontend {
public:
    // `erb_fb` is freq_bins * nb_erb floats in row-major order and is copied.
    Frontend(const FrontendConfig& cfg, const float* erb_fb);

    void reset();

    const FrontendConfig& config() const { return cfg_; }
    int hop_size() const { return cfg_.hop_size; }
    int freq_bins() const { return cfg_.freq_bins(); }
    int nb_erb() const { return cfg_.nb_erb; }
    int nb_df() const { return cfg_.nb_df; }

    const std::vector<float>& window() const { return window_; }
    float wnorm() const { return wnorm_; }
    float alpha() const { return alpha_; }

    // Consumes one hop (hop_size samples) and produces:
    //   spec      freq_bins complex bins, already scaled by wnorm
    //   feat_erb  nb_erb dB features, mean-normalised
    //   feat_spec nb_df complex features, unit-normalised
    void analyze(const float* hop_in, std::complex<float>* spec, float* feat_erb,
                 std::complex<float>* feat_spec);

    // Consumes one complex frame (freq_bins bins) and writes one hop.
    void synthesize(const std::complex<float>* spec, float* hop_out);

private:
    FrontendConfig cfg_;
    RealFft fft_;
    std::vector<float> window_;
    std::vector<float> erb_fb_;
    std::vector<float> ana_mem_;
    std::vector<float> syn_mem_;
    std::vector<float> mean_norm_;
    std::vector<float> unit_norm_;
    // scratch (allocated once)
    std::vector<float> frame_;
    std::vector<float> power_;
    std::vector<float> band_e_;
    float wnorm_;
    float alpha_;
};

} // namespace dfn