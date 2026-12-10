// Golden-vector tests for the DFN signal front end (M1).
//
// The reference vectors are produced by scripts/gen_golden_frontend.py, which
// implements the exact libDF conventions documented in docs/PLAN.md section 6.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "frontend.h"
#include "npy.h"

#ifndef DFN_GOLDEN_DIR
#define DFN_GOLDEN_DIR "tests/golden"
#endif

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "[ ok ]" : "[FAIL]", what.c_str());
    if (!ok) ++g_failures;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, static_cast<double>(std::fabs(a[i] - b[i])));
    }
    return worst;
}

double max_abs(const std::vector<float>& a) {
    double m = 0.0;
    for (float v : a) m = std::max(m, static_cast<double>(std::fabs(v)));
    return m;
}

NpyArray load(const std::string& dir, const char* name) {
    return load_npy_f32(dir + "/" + name + ".npy");
}

} // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : DFN_GOLDEN_DIR;

    const NpyArray n_window = load(dir, "window");
    const NpyArray n_input = load(dir, "input");
    const NpyArray n_fb = load(dir, "erb_fb");
    const NpyArray n_spec_re = load(dir, "spec_re");
    const NpyArray n_spec_im = load(dir, "spec_im");
    const NpyArray n_erb = load(dir, "erb");
    const NpyArray n_feat_re = load(dir, "feat_re");
    const NpyArray n_feat_im = load(dir, "feat_im");
    const NpyArray n_synth = load(dir, "synth");

    dfn::FrontendConfig cfg;
    cfg.sample_rate = 48000;
    cfg.fft_size = 960;
    cfg.hop_size = 480;
    cfg.nb_erb = 32;
    cfg.nb_df = 96;
    cfg.norm_tau = 1.0f;

    const int freq_bins = cfg.freq_bins();
    const int hop = cfg.hop_size;
    const size_t frames = n_input.count() / static_cast<size_t>(hop);

    check(n_window.count() == static_cast<size_t>(cfg.fft_size), "golden window size");
    check(n_fb.count() == static_cast<size_t>(freq_bins) * cfg.nb_erb, "golden filterbank size");
    check(n_spec_re.count() == frames * static_cast<size_t>(freq_bins), "golden spectrum frames");

    // 1. window + COLA + alpha
    dfn::Frontend fe(cfg, n_fb.data.data());
    {
        const std::vector<float> w = fe.window();
        const double err = max_abs_diff(w, n_window.data);
        std::printf("       window max |diff| = %.3g\n", err);
        check(err < 1e-6, "window matches the golden Vorbis window");
        double worst = 0.0;
        for (int i = 0; i < hop; ++i) {
            const double s = static_cast<double>(w[static_cast<size_t>(i)]) * w[static_cast<size_t>(i)] +
                             static_cast<double>(w[static_cast<size_t>(hop + i)]) * w[static_cast<size_t>(hop + i)];
            worst = std::max(worst, std::fabs(s - 1.0));
        }
        std::printf("       COLA max error = %.3g\n", worst);
        check(worst < 1e-6, "perfect reconstruction (w^2 + shifted w^2 == 1)");
        std::printf("       alpha = %.9f\n", static_cast<double>(fe.alpha()));
        check(std::fabs(fe.alpha() - 0.99f) < 1e-9f, "norm alpha rounds to 0.99");
    }

    // 2. FFT convention: inverse(forward(x)) == N * x
    {
        dfn::RealFft fft(cfg.fft_size);
        std::vector<float> x(static_cast<size_t>(cfg.fft_size));
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = static_cast<float>(std::sin(0.01 * static_cast<double>(i)) + 0.1);
        }
        std::vector<std::complex<float>> spec(static_cast<size_t>(fft.bins()));
        std::vector<float> back(x.size());
        fft.forward(x.data(), spec.data());
        fft.inverse(spec.data(), back.data());
        std::vector<float> expected(x.size());
        for (size_t i = 0; i < x.size(); ++i) expected[i] = x[i] * static_cast<float>(cfg.fft_size);
        const double err = max_abs_diff(back, expected) / max_abs(expected);
        std::printf("       fft round trip rel err = %.3g\n", err);
        check(err < 1e-5, "fft forward/inverse pair is unnormalized");
    }

    // 3. analysis: spectra + features
    const size_t nb_erb = static_cast<size_t>(cfg.nb_erb);
    const size_t nb_df = static_cast<size_t>(cfg.nb_df);
    std::vector<float> spec_re(frames * freq_bins), spec_im(frames * freq_bins);
    std::vector<float> erb(frames * nb_erb);
    std::vector<float> feat_re(frames * nb_df), feat_im(frames * nb_df);
    {
        std::vector<std::complex<float>> spec(static_cast<size_t>(freq_bins));
        std::vector<float> e(nb_erb);
        std::vector<std::complex<float>> feats(nb_df);
        for (size_t t = 0; t < frames; ++t) {
            fe.analyze(n_input.data.data() + t * hop, spec.data(), e.data(), feats.data());
            for (int k = 0; k < freq_bins; ++k) {
                spec_re[t * freq_bins + static_cast<size_t>(k)] = spec[static_cast<size_t>(k)].real();
                spec_im[t * freq_bins + static_cast<size_t>(k)] = spec[static_cast<size_t>(k)].imag();
            }
            for (size_t b = 0; b < nb_erb; ++b) erb[t * nb_erb + b] = e[b];
            for (size_t k = 0; k < nb_df; ++k) {
                feat_re[t * nb_df + k] = feats[k].real();
                feat_im[t * nb_df + k] = feats[k].imag();
            }
        }
        const double re_err = max_abs_diff(spec_re, n_spec_re.data) / max_abs(n_spec_re.data);
        const double im_err = max_abs_diff(spec_im, n_spec_im.data) / max_abs(n_spec_im.data);
        const double erb_err = max_abs_diff(erb, n_erb.data);
        const double fr_err = max_abs_diff(feat_re, n_feat_re.data) / max_abs(n_feat_re.data);
        const double fi_err = max_abs_diff(feat_im, n_feat_im.data) / max_abs(n_feat_im.data);
        std::printf("       spectra rel err re=%.3g im=%.3g | erb abs=%.3g | feat rel=%.3g/%.3g\n",
                    re_err, im_err, erb_err, fr_err, fi_err);
        check(re_err < 1e-5 && im_err < 1e-5, "analysis spectra match");
        check(erb_err < 1e-5, "ERB features match");
        check(fr_err < 1e-5 && fi_err < 1e-5, "complex unit-norm features match");
    }

    // 4. synthesis of the golden spectra reproduces the golden output
    {
        std::vector<std::complex<float>> spec(static_cast<size_t>(freq_bins));
        std::vector<float> out(frames * static_cast<size_t>(hop));
        for (size_t t = 0; t < frames; ++t) {
            for (int k = 0; k < freq_bins; ++k) {
                const size_t idx = t * static_cast<size_t>(freq_bins) + static_cast<size_t>(k);
                spec[static_cast<size_t>(k)] =
                    std::complex<float>(n_spec_re.data[idx], n_spec_im.data[idx]);
            }
            fe.synthesize(spec.data(), out.data() + t * hop);
        }
        const double err = max_abs_diff(out, n_synth.data);
        std::printf("       synthesis max |diff| = %.3g (peak %.3g)\n", err, max_abs(n_synth.data));
        check(err < 1e-5, "synthesis matches the golden output");
    }

    // 5. reset reproduces the first frame bit for bit
    {
        std::vector<std::complex<float>> spec_a(static_cast<size_t>(freq_bins));
        std::vector<std::complex<float>> spec_b(static_cast<size_t>(freq_bins));
        std::vector<float> erb_a(nb_erb), erb_b(nb_erb);
        std::vector<std::complex<float>> feat_a(nb_df), feat_b(nb_df);
        fe.reset();
        fe.analyze(n_input.data.data(), spec_a.data(), erb_a.data(), feat_a.data());
        fe.reset();
        fe.analyze(n_input.data.data(), spec_b.data(), erb_b.data(), feat_b.data());
        bool same = true;
        for (int k = 0; k < freq_bins; ++k) {
            same = same && spec_a[static_cast<size_t>(k)] == spec_b[static_cast<size_t>(k)];
        }
        for (size_t b = 0; b < nb_erb; ++b) same = same && erb_a[b] == erb_b[b];
        check(same, "reset() makes the front end deterministic");
    }

    // 6. rough cost of one analysis+synthesis frame
    {
        const int iterations = 2000;
        std::vector<std::complex<float>> spec(static_cast<size_t>(freq_bins));
        std::vector<float> e(nb_erb);
        std::vector<std::complex<float>> feats(nb_df);
        std::vector<float> out(static_cast<size_t>(hop));
        fe.reset();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            const size_t off = static_cast<size_t>(i % static_cast<int>(frames)) * hop;
            fe.analyze(n_input.data.data() + off, spec.data(), e.data(), feats.data());
            fe.synthesize(spec.data(), out.data());
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iterations;
        std::printf("       analysis+synthesis: %.1f us/frame (frame period 10000 us)\n", us);
        check(us < 1000.0, "front end is well inside the 10 ms frame budget");
    }

    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures,
                g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}