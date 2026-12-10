#include "frontend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace dfn {
namespace {

constexpr double kPi = 3.14159265358979323846;

std::vector<float> linspace(double lo, double hi, int n) {
    std::vector<float> out(static_cast<size_t>(n));
    if (n == 1) {
        out[0] = static_cast<float>(lo);
        return out;
    }
    for (int i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(n - 1);
        out[static_cast<size_t>(i)] = static_cast<float>(lo + (hi - lo) * t);
    }
    return out;
}

} // namespace

std::vector<float> make_vorbis_window(int fft_size) {
    std::vector<float> w(static_cast<size_t>(fft_size));
    for (int i = 0; i < fft_size; ++i) {
        const double inner = std::sin(kPi * (static_cast<double>(i) + 0.5) / fft_size);
        w[static_cast<size_t>(i)] = static_cast<float>(std::sin(0.5 * kPi * inner * inner));
    }
    return w;
}

std::vector<float> make_erb_fb(const std::vector<int>& widths, int freq_bins) {
    int total = 0;
    for (int w : widths) total += w;
    if (total != freq_bins) {
        throw std::invalid_argument("ERB widths do not sum to the number of FFT bins");
    }
    std::vector<float> fb(static_cast<size_t>(freq_bins) * widths.size(), 0.0f);
    int bin = 0;
    for (size_t b = 0; b < widths.size(); ++b) {
        const float norm = 1.0f / static_cast<float>(widths[b]);
        for (int j = 0; j < widths[b]; ++j) {
            fb[static_cast<size_t>(bin + j) * widths.size() + b] = norm;
        }
        bin += widths[b];
    }
    return fb;
}

float compute_norm_alpha(int sample_rate, int hop_size, float tau) {
    const double a_raw = std::exp(-(static_cast<double>(hop_size) / sample_rate) / tau);
    int precision = 3;
    double a = 1.0;
    while (a >= 1.0) {
        const double scale = std::pow(10.0, precision);
        a = std::round(a_raw * scale) / scale;
        ++precision;
        if (precision > 17) break;
    }
    return static_cast<float>(a);
}

Frontend::Frontend(const FrontendConfig& cfg, const float* erb_fb)
    : cfg_(cfg),
      fft_(cfg.fft_size),
      window_(make_vorbis_window(cfg.fft_size)),
      erb_fb_(erb_fb, erb_fb + static_cast<size_t>(cfg.freq_bins()) * cfg.nb_erb),
      ana_mem_(static_cast<size_t>(cfg.fft_size - cfg.hop_size), 0.0f),
      syn_mem_(static_cast<size_t>(cfg.fft_size - cfg.hop_size), 0.0f),
      mean_norm_(static_cast<size_t>(cfg.nb_erb), 0.0f),
      unit_norm_(static_cast<size_t>(cfg.nb_df), 0.0f),
      frame_(static_cast<size_t>(cfg.fft_size), 0.0f),
      power_(static_cast<size_t>(cfg.freq_bins()), 0.0f),
      band_e_(static_cast<size_t>(cfg.nb_erb), 0.0f),
      wnorm_(1.0f / static_cast<float>(cfg.fft_size)),
      alpha_(compute_norm_alpha(cfg.sample_rate, cfg.hop_size, cfg.norm_tau)) {
    if (cfg.hop_size <= 0 || cfg.fft_size <= 0 || cfg.fft_size % 2 != 0) {
        throw std::invalid_argument("invalid FFT geometry");
    }
    if (cfg.nb_df <= 0 || cfg.nb_df > cfg.freq_bins()) {
        throw std::invalid_argument("nb_df out of range");
    }
    reset();
}

void Frontend::reset() {
    std::fill(ana_mem_.begin(), ana_mem_.end(), 0.0f);
    std::fill(syn_mem_.begin(), syn_mem_.end(), 0.0f);
    mean_norm_ = linspace(-60.0, -90.0, cfg_.nb_erb);
    unit_norm_ = linspace(0.001, 0.0001, cfg_.nb_df);
}

void Frontend::analyze(const float* hop_in, std::complex<float>* spec, float* feat_erb,
                       std::complex<float>* feat_spec) {
    const int n = cfg_.fft_size;
    const int hop = cfg_.hop_size;
    const int pad = n - hop;

    for (int i = 0; i < pad; ++i) {
        frame_[static_cast<size_t>(i)] = ana_mem_[static_cast<size_t>(i)] * window_[static_cast<size_t>(i)];
    }
    for (int i = 0; i < hop; ++i) {
        frame_[static_cast<size_t>(pad + i)] =
            hop_in[i] * window_[static_cast<size_t>(pad + i)];
    }
    std::memcpy(ana_mem_.data(), hop_in, sizeof(float) * static_cast<size_t>(hop));

    fft_.forward(frame_.data(), spec);
    const int bins = cfg_.freq_bins();
    for (int k = 0; k < bins; ++k) spec[k] *= wnorm_;

    for (int k = 0; k < bins; ++k) {
        const float re = spec[k].real();
        const float im = spec[k].imag();
        power_[static_cast<size_t>(k)] = re * re + im * im;
    }

    const float one_minus_alpha = 1.0f - alpha_;
    for (int b = 0; b < cfg_.nb_erb; ++b) {
        float e = 0.0f;
        for (int k = 0; k < bins; ++k) {
            e += erb_fb_[static_cast<size_t>(k) * cfg_.nb_erb + b] * power_[static_cast<size_t>(k)];
        }
        band_e_[static_cast<size_t>(b)] = e;
    }
    for (int b = 0; b < cfg_.nb_erb; ++b) {
        const float db = 10.0f * std::log10(band_e_[static_cast<size_t>(b)] + 1e-10f);
        const float state = db * one_minus_alpha + mean_norm_[static_cast<size_t>(b)] * alpha_;
        mean_norm_[static_cast<size_t>(b)] = state;
        feat_erb[b] = (db - state) / 40.0f;
    }

    for (int k = 0; k < cfg_.nb_df; ++k) {
        const float mag = std::sqrt(power_[static_cast<size_t>(k)]);
        const float state = mag * one_minus_alpha + unit_norm_[static_cast<size_t>(k)] * alpha_;
        unit_norm_[static_cast<size_t>(k)] = state;
        feat_spec[k] = spec[k] / std::sqrt(state);
    }
}

void Frontend::synthesize(const std::complex<float>* spec, float* hop_out) {
    const int n = cfg_.fft_size;
    const int hop = cfg_.hop_size;

    fft_.inverse(spec, frame_.data());
    for (int i = 0; i < n; ++i) frame_[static_cast<size_t>(i)] *= window_[static_cast<size_t>(i)];

    for (int i = 0; i < hop; ++i) {
        hop_out[i] = frame_[static_cast<size_t>(i)] + syn_mem_[static_cast<size_t>(i)];
        syn_mem_[static_cast<size_t>(i)] = frame_[static_cast<size_t>(n - hop + i)];
    }
}

} // namespace dfn