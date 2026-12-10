#include "enhance.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace dfn {

Enhancer::Enhancer(const Model& model, int chunk_frames, bool pad)
    : model_(&model), cfg_(model.config()), chunk_(chunk_frames), pad_(pad) {
    frontend_ = new Frontend(FrontendConfig{ cfg_.sample_rate, cfg_.fft_size, cfg_.hop_size, cfg_.nb_erb,
                                             cfg_.nb_df, 1.0f },
                             model.erb_fb().data());
    if (chunk_ > 0) graph_.reset(new ModelGraph(model, chunk_));
    // The offline pipeline can look ahead for free, so its intrinsic delay is only
    // the analysis/synthesis pair (one hop, measured with an impulse). Padding by
    // the streaming latency keeps the first frames realistic; the trim then
    // removes the padding plus that one hop to time-align the output.
    latency_ = pad_ ? cfg_.latency_samples() : 0;
    trim_ = pad_ ? latency_ + cfg_.hop_size : 0;
}

Enhancer::~Enhancer() {
    delete frontend_;
}

void Enhancer::run_model() {
    // v2/v3 shift the feature stream by conv_lookahead; v1 distributes the lookahead
    // over per-conv paddings, so its features are fed unshifted.
    const int lookahead = cfg_.version == 1 ? 0 : cfg_.conv_lookahead;
    const int T = frames_;
    if (!graph_) {
        chunk_ = T;
        graph_.reset(new ModelGraph(*model_, chunk_));
    }
    const int nb_erb = cfg_.nb_erb;
    const int nb_df = cfg_.nb_df;
    mask_.assign((size_t) T * nb_erb, 0.0f);
    coefs_.assign((size_t) T * nb_df * 10, 0.0f);
    lsnr_.assign((size_t) T, 0.0f);
    alpha_.assign((size_t) T, 1.0f);
    graph_->reset_state();

    const int64_t in_erb_elems = (int64_t) nb_erb * chunk_;
    const int64_t in_spec_elems = (int64_t) nb_df * chunk_ * 2;
    std::vector<float> erb_buf((size_t) in_erb_elems, 0.0f);
    std::vector<float> spec_buf((size_t) in_spec_elems, 0.0f);

    for (int base = 0; base < T; base += chunk_) {
        const int n = std::min(chunk_, T - base);
        std::fill(erb_buf.begin(), erb_buf.end(), 0.0f);
        std::fill(spec_buf.begin(), spec_buf.end(), 0.0f);
        for (int i = 0; i < n; ++i) {
            const int src = base + i + lookahead;
            if (src >= T) continue;
            for (int e = 0; e < nb_erb; ++e) erb_buf[(size_t) e + (size_t) nb_erb * i] = feat_erb_[(size_t) src * nb_erb + e];
            for (int f = 0; f < nb_df; ++f) {
                const std::complex<float> v = feat_spec_[(size_t) src * nb_df + f];
                spec_buf[(size_t) f + (size_t) nb_df * i] = v.real();
                spec_buf[(size_t) f + (size_t) nb_df * i + (size_t) nb_df * chunk_] = v.imag();
            }
        }
        std::memcpy(graph_->input_erb()->data, erb_buf.data(), erb_buf.size() * sizeof(float));
        std::memcpy(graph_->input_spec()->data, spec_buf.data(), spec_buf.size() * sizeof(float));
        if (!graph_->run()) return;

        const float* m = static_cast<const float*>(graph_->out_mask()->data);
        for (int i = 0; i < n; ++i) {
            for (int e = 0; e < nb_erb; ++e) mask_[(size_t) (base + i) * nb_erb + e] = m[(size_t) e + (size_t) nb_erb * i];
        }
        const float* ls = static_cast<const float*>(graph_->out_lsnr()->data);
        for (int i = 0; i < n; ++i) lsnr_[base + i] = ls[i];

        const float* cf = static_cast<const float*>(graph_->out_coefs()->data);
        // v2/v3 lay the coefficients out as [10, nb_df, T]; v1 as [nb_df, 10, T].
        for (int i = 0; i < n; ++i) {
            for (int f = 0; f < nb_df; ++f) {
                for (int o2 = 0; o2 < 10; ++o2) {
                    const size_t dst = ((size_t) (base + i) * nb_df + f) * 10 + o2;
                    const size_t src = (cfg_.version == 1)
                                           ? (size_t) f + (size_t) nb_df * o2 + (size_t) nb_df * 10 * i
                                           : (size_t) o2 + 10 * (size_t) f + 10 * (size_t) nb_df * i;
                    coefs_[dst] = cf[src];
                }
            }
        }
        if (graph_->out_alpha() != nullptr) {
            const float* al = static_cast<const float*>(graph_->out_alpha()->data);
            for (int i = 0; i < n; ++i) alpha_[base + i] = al[i];
        }
    }
}

void Enhancer::apply_output_stage() {
    const int T = frames_;
    const int nb_erb = cfg_.nb_erb;
    const int nb_df = cfg_.nb_df;
    const int bins = cfg_.freq_bins;
    const int order = cfg_.df_order;
    const int look = cfg_.df_lookahead;
    const std::vector<float>& inv = model_->erb_inv_fb();  // [nb_erb][freq_bins]
    spec_out_.assign((size_t) T * bins * 2, 0.0f);
    std::vector<float> mask_full((size_t) bins);
    // v1 deep-filters the *masked* spectrum, v2/v3 the noisy one (see pass 2).

    // Pass 1: apply the ERB mask to every frame.
    masked_all_.assign((size_t) T * bins, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < bins; ++b) {
            float acc = 0.0f;
            for (int e = 0; e < nb_erb; ++e) acc += mask_[(size_t) t * nb_erb + e] * inv[(size_t) e * bins + b];
            mask_full[b] = acc;
        }
        for (int b = 0; b < bins; ++b) {
            const std::complex<float> s = spec_in_[(size_t) t * bins + b];
            masked_all_[(size_t) t * bins + b] = std::complex<float>(s.real() * mask_full[b], s.imag() * mask_full[b]);
        }
    }

    // Pass 2: deep filter bins [0, nb_df) and copy the masked spectrum above.
    const int window_start = order - 1 - look;
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < bins; ++b) {
            if (b < nb_df) {
                float re = 0.0f;
                float im = 0.0f;
                for (int o = 0; o < order; ++o) {
                    const int tt = t - window_start + o;
                    if (tt < 0 || tt >= T) continue;
                    const std::complex<float> s = (cfg_.version == 1)
                                                      ? masked_all_[(size_t) tt * bins + b]
                                                      : spec_in_[(size_t) tt * bins + b];
                    const float wr = coefs_[((size_t) t * nb_df + b) * 10 + (size_t) o * 2 + 0];
                    const float wi = coefs_[((size_t) t * nb_df + b) * 10 + (size_t) o * 2 + 1];
                    re += s.real() * wr - s.imag() * wi;
                    im += s.real() * wi + s.imag() * wr;
                }
                if (cfg_.version == 1) {
                    const float alpha = alpha_[(size_t) t];
                    const std::complex<float> m = masked_all_[(size_t) t * bins + b];
                    re = alpha * re + (1.0f - alpha) * m.real();
                    im = alpha * im + (1.0f - alpha) * m.imag();
                }
                spec_out_[((size_t) t * bins + b) * 2 + 0] = re;
                spec_out_[((size_t) t * bins + b) * 2 + 1] = im;
            } else {
                const std::complex<float> m = masked_all_[(size_t) t * bins + b];
                spec_out_[((size_t) t * bins + b) * 2 + 0] = m.real();
                spec_out_[((size_t) t * bins + b) * 2 + 1] = m.imag();
            }
        }
    }
}
std::vector<float> Enhancer::process(const std::vector<float>& input) {
    const int hop = cfg_.hop_size;
    const int bins = cfg_.freq_bins;
    std::vector<float> padded;
    padded.reserve(input.size() + (size_t) latency_ + (size_t) hop);
    padded.insert(padded.end(), (size_t) latency_, 0.0f);
    padded.insert(padded.end(), input.begin(), input.end());
    while (padded.size() % (size_t) hop != 0) padded.push_back(0.0f);

    frames_ = (int) (padded.size() / (size_t) hop);
    spec_in_.assign((size_t) frames_ * bins, std::complex<float>(0.0f, 0.0f));
    feat_erb_.assign((size_t) frames_ * cfg_.nb_erb, 0.0f);
    feat_spec_.assign((size_t) frames_ * cfg_.nb_df, std::complex<float>(0.0f, 0.0f));
    frontend_->reset();
    for (int t = 0; t < frames_; ++t) {
        frontend_->analyze(padded.data() + (size_t) t * hop, spec_in_.data() + (size_t) t * bins,
                           feat_erb_.data() + (size_t) t * cfg_.nb_erb,
                           feat_spec_.data() + (size_t) t * cfg_.nb_df);
    }

    run_model();
    apply_output_stage();

    std::vector<float> out((size_t) frames_ * hop, 0.0f);
    for (int t = 0; t < frames_; ++t) {
        std::vector<std::complex<float>> frame((size_t) bins);
        for (int b = 0; b < bins; ++b) {
            frame[(size_t) b] = std::complex<float>(spec_out_[((size_t) t * bins + b) * 2 + 0],
                                                    spec_out_[((size_t) t * bins + b) * 2 + 1]);
        }
        frontend_->synthesize(frame.data(), out.data() + (size_t) t * hop);
    }
    if ((int) out.size() > trim_) out.erase(out.begin(), out.begin() + trim_);
    // Keep the output the same length as the input; the tail needs future samples.
    if (out.size() < input.size()) out.resize(input.size(), 0.0f);
    return out;
}

} // namespace dfn