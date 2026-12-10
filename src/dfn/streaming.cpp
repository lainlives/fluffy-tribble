#include "streaming.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace dfn {

StreamingEngine::StreamingEngine(const Model& model) : model_(&model), cfg_(model.config()) {
    if (cfg_.version == 1) {
        throw std::runtime_error("streaming is implemented for v2/v3 (v1 uses two-tap time kernels)");
    }
    frontend_ = new Frontend(FrontendConfig{ cfg_.sample_rate, cfg_.fft_size, cfg_.hop_size, cfg_.nb_erb,
                                             cfg_.nb_df, 1.0f },
                             model.erb_fb().data());
    graph_.reset(new ModelGraph(model, 1, 0, /*streaming=*/true));
    graph_->warm_up();

    lookahead_ = cfg_.conv_lookahead;
    // Intrinsic delay: one hop for the analysis/synthesis pair plus the network
    // lookahead. A host adds one more hop of block buffering, giving the 1920-sample
    // plug-in latency (hop + (fft - hop) + lookahead * hop).
    delay_hops_ = lookahead_ + 1;

    const int bins = cfg_.freq_bins;
    spec_ring_.assign((size_t) kRing * bins, std::complex<float>(0.0f, 0.0f));
    erb_ring_.assign((size_t) kRing * cfg_.nb_erb, 0.0f);
    fs_ring_.assign((size_t) kRing * cfg_.nb_df, std::complex<float>(0.0f, 0.0f));
    pending_.assign((size_t) kRing * bins, std::complex<float>(0.0f, 0.0f));
    mask_.assign((size_t) cfg_.nb_erb, 0.0f);
    coefs_.assign((size_t) cfg_.nb_df * cfg_.df_order * 2, 0.0f);
    mask_full_.assign((size_t) bins, 0.0f);
    hop_buf_.assign((size_t) cfg_.hop_size, 0.0f);
    frame_spec_.assign((size_t) bins, std::complex<float>(0.0f, 0.0f));
    last_spec_.assign((size_t) bins * 2, 0.0f);
    inv_fb_ = model.erb_inv_fb();
    // Copy the df_convp filter weights (small) so the hot path touches plain arrays.
    ggml_tensor* dw = model.tensor("df_dec.df_convp.dw.weight");
    ggml_tensor* pw = model.tensor("df_dec.df_convp.pw.weight");
    ggml_tensor* pb = model.tensor("df_dec.df_convp.pw.bias");
    if (dw != nullptr && pw != nullptr && pb != nullptr && dw->ne[0] == 1 && pw->ne[0] == 1 &&
        pw->ne[1] == 1) {
        dfp_kt_ = static_cast<int>(dw->ne[1]);
        dfp_ic_ = static_cast<int>(dw->ne[2]);
        dfp_oc_ = static_cast<int>(dw->ne[3]);
        const float* d = static_cast<const float*>(dw->data);
        const float* p = static_cast<const float*>(pw->data);
        // ggml layout (kt, ic, oc) -> packed [kt][ic][oc]; pointwise source is [ic][oc].
        dfp_dw_.assign((size_t) dfp_kt_ * dfp_ic_ * dfp_oc_, 0.0f);
        for (int o = 0; o < dfp_oc_; ++o)
            for (int ic = 0; ic < dfp_ic_; ++ic)
                for (int kt = 0; kt < dfp_kt_; ++kt)
                    dfp_dw_[((size_t) kt * dfp_ic_ + ic) * dfp_oc_ + o] =
                        d[(size_t) kt + (size_t) dfp_kt_ * ((size_t) ic + (size_t) dfp_ic_ * o)];
        dfp_pw_.assign((size_t) dfp_oc_ * dfp_oc_, 0.0f);
        for (int o = 0; o < dfp_oc_; ++o)
            for (int q = 0; q < dfp_oc_; ++q) dfp_pw_[(size_t) q * dfp_oc_ + o] = p[q + dfp_oc_ * o];
        const float* b = static_cast<const float*>(pb->data);
        dfp_bias_.assign(b, b + ggml_nelements(pb));
        c0_ring_.assign((size_t) kRing * (size_t) cfg_.nb_df * (size_t) dfp_ic_, 0.0f);
        c0p_.assign((size_t) cfg_.nb_df * (size_t) dfp_oc_, 0.0f);
        dfp_tmp_.assign((size_t) dfp_oc_, 0.0f);
        dfp_out_.assign((size_t) dfp_oc_, 0.0f);
        dfp_valid_ = true;
    }
    reset();
}

StreamingEngine::~StreamingEngine() {
    delete frontend_;
}

void StreamingEngine::reset() {
    frontend_->reset();
    std::fill(spec_ring_.begin(), spec_ring_.end(), std::complex<float>(0.0f, 0.0f));
    std::fill(erb_ring_.begin(), erb_ring_.end(), 0.0f);
    std::fill(fs_ring_.begin(), fs_ring_.end(), std::complex<float>(0.0f, 0.0f));
    std::fill(pending_.begin(), pending_.end(), std::complex<float>(0.0f, 0.0f));
    std::fill(mask_.begin(), mask_.end(), 0.0f);
    std::fill(coefs_.begin(), coefs_.end(), 0.0f);
    graph_->reset_state();
    frame_ = 0;
    pending_head_ = 0;
    pending_count_ = 0;
    lsnr_db_ = -15.0f;
    mask_mean_ = 0.0f;
}

void StreamingEngine::push_features(int t) {
    const int slot = t & (kRing - 1);
    const int bins = cfg_.freq_bins;
    std::complex<float>* spec = spec_ring_.data() + (size_t) slot * bins;
    frontend_->analyze(hop_buf_.data(), spec, erb_ring_.data() + (size_t) slot * cfg_.nb_erb,
                       fs_ring_.data() + (size_t) slot * cfg_.nb_df);
}

void StreamingEngine::run_model(int t) {
    const int nb_erb = cfg_.nb_erb;
    const int nb_df = cfg_.nb_df;
    const int look = lookahead_;
    float* erb_in = static_cast<float*>(graph_->input_erb()->data);
    float* spec_in = static_cast<float*>(graph_->input_spec()->data);
    const int spec_win = static_cast<int>(graph_->input_spec()->ne[1]);  // 7 in streaming mode
    for (int i = 0; i < spec_win; ++i) {
        const int src = t - (spec_win - 1 - i);
        const int slot = (src & (kRing - 1));
        const bool valid = src >= 2;
        for (int f = 0; f < nb_df; ++f) {
            const std::complex<float> v = valid ? fs_ring_[(size_t) slot * nb_df + f] : std::complex<float>(0.0f, 0.0f);
            spec_in[(size_t) f + (size_t) nb_df * i] = v.real();
            spec_in[(size_t) f + (size_t) nb_df * i + (size_t) nb_df * spec_win] = v.imag();
        }
    }
    for (int i = 0; i < 3; ++i) {
        const int src = t - (2 - i);
        const int slot = (src & (kRing - 1));
        // Match the offline convention: the shifted feature stream starts at frame 2
        // (offline left-pads the batch tensor with zeros, dropping features 0 and 1).
        const bool valid = src >= 2;
        for (int e = 0; e < nb_erb; ++e) {
            erb_in[(size_t) e + (size_t) nb_erb * i] = valid ? erb_ring_[(size_t) slot * nb_erb + e] : 0.0f;
        }
        for (int f = 0; f < nb_df; ++f) {
            const std::complex<float> v = valid ? fs_ring_[(size_t) slot * nb_df + f] : std::complex<float>(0.0f, 0.0f);
            spec_in[(size_t) f + (size_t) nb_df * i] = v.real();
            spec_in[(size_t) f + (size_t) nb_df * i + (size_t) nb_df * 3] = v.imag();
        }
    }
    (void) look;
    graph_->run();

    const float* m = static_cast<const float*>(graph_->out_mask()->data);
    std::memcpy(mask_.data(), m, sizeof(float) * (size_t) nb_erb);
    const float* ls = static_cast<const float*>(graph_->out_lsnr()->data);
    lsnr_db_ = ls[0];

    // v2/v3 pack the coefficients as [10, nb_df, T]; v1 as [nb_df, 10, T].
    const float* cf = static_cast<const float*>(graph_->out_coefs()->data);
    for (int f = 0; f < nb_df; ++f) {
        for (int o2 = 0; o2 < 10; ++o2) {
            const size_t src = (cfg_.version == 1) ? (size_t) f + (size_t) nb_df * o2
                                                   : (size_t) o2 + 10 * (size_t) f;
            coefs_[(size_t) f * 10 + o2] = cf[src];
        }
    }
}

void StreamingEngine::apply_dfp(int j, int t) {
    if (!dfp_valid_) return;
    const int bins = cfg_.nb_df;  // c0 and the df coefficients only cover the low bands
    // Store this frame c0 (one frame in streaming mode) in the history ring.
    ggml_tensor* c0 = graph_->debug("c0");
    const float* c0d = static_cast<const float*>(c0->data);
    std::memcpy(c0_ring_.data() + (size_t) (t & (kRing - 1)) * bins * (size_t) dfp_ic_, c0d,
                sizeof(float) * (size_t) bins * (size_t) dfp_ic_);

    float* tmp = dfp_tmp_.data();
    float* out = dfp_out_.data();
    for (int f = 0; f < bins; ++f) {
        for (int o = 0; o < dfp_oc_; ++o) tmp[o] = 0.0f;
        for (int kt = 0; kt < dfp_kt_; ++kt) {
            // The ring is indexed by feature frame; output frame j was produced from
            // feature frame j + lookahead.
            const int frame = j + lookahead_ - (dfp_kt_ - 1) + kt;
            if (frame < 0) continue;
            // c0 is stored in ggml layout (frequency fastest), like the graph tensor.
            const float* c0frame = c0_ring_.data() + (size_t) (frame & (kRing - 1)) * bins * (size_t) dfp_ic_;
            for (int ic = 0; ic < dfp_ic_; ++ic) {
                const float v = c0frame[(size_t) f + (size_t) bins * (size_t) ic];
                if (v == 0.0f) continue;
                const float* w = dfp_dw_.data() + ((size_t) kt * dfp_ic_ + (size_t) ic) * dfp_oc_;
                for (int o = 0; o < dfp_oc_; ++o) tmp[o] += v * w[o];
            }
        }
        for (int o = 0; o < dfp_oc_; ++o) {
            float acc = dfp_bias_[(size_t) o];
            for (int q = 0; q < dfp_oc_; ++q) acc += tmp[(size_t) q] * dfp_pw_[(size_t) q * dfp_oc_ + (size_t) o];
            out[o] = acc > 0.0f ? acc : 0.0f;
        }
        for (int o = 0; o < dfp_oc_; ++o) {
            coefs_[(size_t) o + (size_t) dfp_oc_ * f] += out[o];
            c0p_[(size_t) f * dfp_oc_ + o] = out[o];
        }
    }
}

void StreamingEngine::enhance_frame(int j) {
    const int bins = cfg_.freq_bins;
    const int nb_df = cfg_.nb_df;
    const int order = cfg_.df_order;
    const int look = cfg_.df_lookahead;
    const int nb_erb = cfg_.nb_erb;

    for (int b = 0; b < bins; ++b) {
        float acc = 0.0f;
        for (int e = 0; e < nb_erb; ++e) acc += mask_[(size_t) e] * inv_fb_[(size_t) e * bins + b];
        mask_full_[b] = acc;
    }
    float mask_sum = 0.0f;
    for (int e = 0; e < nb_erb; ++e) mask_sum += mask_[(size_t) e];
    mask_mean_ = mask_sum / (float) nb_erb;

    std::complex<float>* out = pending_.data() + (size_t) (j & (kRing - 1)) * bins;
    const int window_start = order - 1 - look;
    for (int b = 0; b < bins; ++b) {
        if (b < nb_df) {
            float re = 0.0f;
            float im = 0.0f;
            for (int o = 0; o < order; ++o) {
                const int tt = j - window_start + o;
                if (tt < 0) continue;
                const std::complex<float> s = spec_ring_[(size_t) (tt & (kRing - 1)) * bins + b];
                const float wr = coefs_[(size_t) b * 10 + (size_t) o * 2 + 0];
                const float wi = coefs_[(size_t) b * 10 + (size_t) o * 2 + 1];
                re += s.real() * wr - s.imag() * wi;
                im += s.real() * wi + s.imag() * wr;
            }
            out[b] = std::complex<float>(re, im);
        } else {
            const std::complex<float> s = spec_ring_[(size_t) (j & (kRing - 1)) * bins + b];
            out[b] = s * mask_full_[b];
        }
        last_spec_[(size_t) b * 2 + 0] = out[b].real();
        last_spec_[(size_t) b * 2 + 1] = out[b].imag();
    }
}

void StreamingEngine::emit_hop(float* out) {
    const int bins = cfg_.freq_bins;
    if (pending_count_ > 0) {
        std::memcpy(frame_spec_.data(),
                    pending_.data() + (size_t) (pending_head_ & (kRing - 1)) * bins,
                    sizeof(std::complex<float>) * (size_t) bins);
        ++pending_head_;
        --pending_count_;
    } else {
        std::fill(frame_spec_.begin(), frame_spec_.end(), std::complex<float>(0.0f, 0.0f));
    }
    frontend_->synthesize(frame_spec_.data(), out);
}

void StreamingEngine::process_hop(const float* in, float* out) {
    std::memcpy(hop_buf_.data(), in, sizeof(float) * (size_t) cfg_.hop_size);
    const int t = frame_;
    push_features(t);

    const int j = t - lookahead_;
    if (j >= 0) {
        // The first `lookahead` hops only fill the feature window; running the model
        // there would advance the GRU state for frames the offline pipeline never
        // evaluates.
        run_model(t);
        apply_dfp(j, t);
        enhance_frame(j);
        ++pending_count_;
    }
    // Hold `delay_hops_ - lookahead_ - 1` extra hops before synthesizing.
    if (pending_count_ > (delay_hops_ - lookahead_ - 1)) {
        emit_hop(out);
    } else {
        std::fill(frame_spec_.begin(), frame_spec_.end(), std::complex<float>(0.0f, 0.0f));
        frontend_->synthesize(frame_spec_.data(), out);
    }
    ++frame_;
}

} // namespace dfn