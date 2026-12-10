// Streaming engine checks: latency, click alignment, model parity with the batch
// graph, sample parity with the offline pipeline, and allocation-free processing.

#include "test_math.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "enhance.h"
#include "model.h"
#include "streaming.h"

#ifndef DFN_MODEL_DIR
#define DFN_MODEL_DIR "model/gguf"
#endif

namespace {
std::atomic<long> g_allocations{0};
int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "[ ok ]" : "[FAIL]", what.c_str());
    if (!ok) ++g_failures;
}

std::vector<float> make_signal(int n, int sr) {
    std::vector<float> x((size_t) n);
    for (int i = 0; i < n; ++i) {
        const double t = (double) i / sr;
        x[(size_t) i] = 0.3f * (float) std::sin(2.0 * M_PI * 440.0 * t) +
                        0.05f * (float) std::sin(2.0 * M_PI * 1234.0 * t) +
                        0.02f * (float) std::sin(2.0 * M_PI * 3000.0 * t);
    }
    return x;
}

std::vector<float> run_streaming(dfn::StreamingEngine& engine, const std::vector<float>& in, int extra_hops) {
    const int hop = engine.hop_size();
    std::vector<float> out(in.size() + (size_t) extra_hops * hop, 0.0f);
    std::vector<float> hop_in((size_t) hop, 0.0f);
    const int total = (int) (out.size() / hop);
    for (int k = 0; k < total; ++k) {
        for (int i = 0; i < hop; ++i) {
            const size_t idx = (size_t) k * hop + i;
            hop_in[(size_t) i] = idx < in.size() ? in[idx] : 0.0f;
        }
        engine.process_hop(hop_in.data(), out.data() + (size_t) k * hop);
    }
    return out;
}
} // namespace

void* operator new(std::size_t n) {
    ++g_allocations;
    void* p = std::malloc(n);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() {
    std::string model_path = std::string(DFN_MODEL_DIR) + "/dfn2-f32.gguf";
    {
        std::error_code ec;
        if (!std::filesystem::exists(model_path, ec)) {
            std::printf("[skip]  %s not found, skipping\n", model_path.c_str());
            return 0;
        }
    }
    std::string err;
    dfn::Model model = dfn::Model::load_file(std::string(DFN_MODEL_DIR) + "/dfn2-f32.gguf", &err);
    if (!model.valid()) {
        std::printf("[FAIL]  load model: %s\n", err.c_str());
        return 1;
    }
    const int sr = model.config().sample_rate;
    const int nb_erb = model.config().nb_erb;
    const int nb_df = model.config().nb_df;

    dfn::StreamingEngine engine(model);
    std::printf("       hop %d, latency %d samples (%.1f ms), lookahead %d frames\n", engine.hop_size(),
                engine.latency_samples(), 1000.0 * engine.latency_samples() / sr, engine.lookahead_frames());
    check(engine.latency_samples() == 1440, "engine latency is 1440 samples (one hop of block buffering gives 1920)");

    // A click at sample 10000 must reappear exactly latency_samples() later.
    const int click_at = 10000;
    std::vector<float> click((size_t) (click_at + 48000), 0.0f);
    click[(size_t) click_at] = 1.0f;
    const std::vector<float> click_out = run_streaming(engine, click, 8);
    size_t peak = 0;
    for (size_t i = 0; i < click_out.size(); ++i) {
        if (std::fabs(click_out[i]) > std::fabs(click_out[peak])) peak = i;
    }
    std::printf("       click peak at %zu (input %d, latency %d, offset %+d)\n", peak, click_at,
                engine.latency_samples(), (int) peak - (click_at + engine.latency_samples()));
    check(std::abs((int) peak - (click_at + engine.latency_samples())) <= 2,
          "click is delayed by exactly the latency");

    const int n = sr * 2;
    const std::vector<float> signal = make_signal(n, sr);

    // Offline reference (unpadded, so its frames line up with the streaming ones).
    dfn::Enhancer offline(model, 0, /*pad=*/false);
    const std::vector<float> ref = offline.process(signal);
    const std::vector<float> offline_spec = offline.spec_frames();

    // Model parity: the one-frame streaming graph against a 64-frame batch graph.
    {
        const int hop = model.config().hop_size;
        const int frames = 64;
        const int feed = frames + 2;
        dfn::Frontend fe(dfn::FrontendConfig{ sr, model.config().fft_size, hop, nb_erb, nb_df, 1.0f },
                         model.erb_fb().data());
        std::vector<float> erb((size_t) feed * nb_erb, 0.0f);
        std::vector<std::complex<float>> fs((size_t) feed * nb_df);
        std::vector<std::complex<float>> spec((size_t) model.config().freq_bins);
        for (int k = 0; k < feed; ++k) {
            fe.analyze(signal.data() + (size_t) k * hop, spec.data(), erb.data() + (size_t) k * nb_erb,
                       fs.data() + (size_t) k * nb_df);
        }
        dfn::ModelGraph batch(model, frames);
        batch.reset_state();
        {
            float* in_erb = static_cast<float*>(batch.input_erb()->data);
            float* in_spec = static_cast<float*>(batch.input_spec()->data);
            for (int i = 0; i < frames; ++i) {
                const int src = i + 2;
                for (int e = 0; e < nb_erb; ++e)
                    in_erb[(size_t) e + (size_t) nb_erb * i] = erb[(size_t) src * nb_erb + e];
                for (int f = 0; f < nb_df; ++f) {
                    const std::complex<float> v = fs[(size_t) src * nb_df + f];
                    in_spec[(size_t) f + (size_t) nb_df * i] = v.real();
                    in_spec[(size_t) f + (size_t) nb_df * i + (size_t) nb_df * frames] = v.imag();
                }
            }
        }
        batch.run();

        dfn::StreamingEngine probe(model);
        std::vector<float> hi((size_t) hop, 0.0f), ho((size_t) hop, 0.0f);
        double mask_diff = 0.0, coef_diff = 0.0, lsnr_diff = 0.0;
        const float* bm = static_cast<const float*>(batch.out_mask()->data);
        const float* bc = static_cast<const float*>(batch.out_coefs()->data);
        const float* bl = static_cast<const float*>(batch.out_lsnr()->data);
        for (int k = 0; k < feed; ++k) {
            std::memcpy(hi.data(), signal.data() + (size_t) k * hop, sizeof(float) * (size_t) hop);
            probe.process_hop(hi.data(), ho.data());
            const int j = k - probe.lookahead_frames();
            if (j < 0 || j >= frames) continue;
            for (int e = 0; e < nb_erb; ++e)
                mask_diff = std::max(mask_diff, (double) std::fabs(probe.last_mask()[(size_t) e] -
                                                                 bm[(size_t) e + (size_t) nb_erb * j]));
            for (int f = 0; f < nb_df; ++f) {
                for (int o2 = 0; o2 < 10; ++o2) {
                    const size_t raw = (size_t) o2 + 10 * (size_t) f;  // v2/v3 layout
                    coef_diff = std::max(coef_diff, (double) std::fabs(probe.last_coefs()[(size_t) f * 10 + o2] -
                                                                      bc[raw + (size_t) nb_df * 10 * j]));
                }
            }
            lsnr_diff = std::max(lsnr_diff, (double) std::fabs(probe.last_lsnr_db() - bl[j]));
            if (j == 3 || j == 20 || j == 40 || j == 60) {
                const std::vector<float>& os = offline_spec;
                double sd = 0.0;
                for (int b = 0; b < model.config().freq_bins * 2; ++b)
                    sd = std::max(sd, (double) std::fabs(probe.last_frame_spec()[(size_t) b] -
                                                       os[(size_t) j * model.config().freq_bins * 2 + b]));
                std::printf("       spec frame %d: max|diff| %.3g\n", j, sd);
            }
        }
        std::printf("       model parity: mask %.3g, coefs %.3g, lsnr %.3g\n", mask_diff, coef_diff, lsnr_diff);
        check(mask_diff < 1e-4 && coef_diff < 1e-4 && lsnr_diff < 1e-3,
              "streaming graph matches the batch graph frame by frame");
    }

    // Sample parity with the offline pipeline. The unpadded offline path keeps the
    // front-end one-hop delay, and the streaming engine synthesizes frame j at hop
    // j + lookahead, so the streams align at (lookahead + 1) hops.
    {
        engine.reset();
        const std::vector<float> stream = run_streaming(engine, signal, 8);
        // The unpadded offline reference is one hop behind its own frames (front end
        // delay), so compare with the engine stream shifted by latency - one hop.
        const int delay = engine.latency_samples() - engine.hop_size();
        const int limit = std::min((int) ref.size(), (int) stream.size() - delay) - 3 * engine.hop_size();
        double max_diff = 0.0;
        int worst = 0;
        for (int i = 0; i < limit; ++i) {
            const double dd = std::fabs(stream[(size_t) (i + delay)] - ref[(size_t) i]);
            if (dd > max_diff) { max_diff = dd; worst = i; }
        }
        std::printf("       offline parity: max |diff| = %.3g over %d samples (worst at %d)\n", max_diff, limit,
                    worst);
        // The one-frame graph carries the GRU state through memory instead of an
        // in-graph chain, so the two agree to float noise rather than bit-exactly.
        check(max_diff < 1e-3, "streaming output equals the offline pipeline");
    }
    // Allocation-free processing after warm-up.
    {
        std::vector<float> hop_in((size_t) engine.hop_size(), 0.0f);
        std::vector<float> hop_out((size_t) engine.hop_size(), 0.0f);
        engine.reset();
        for (int i = 0; i < 20; ++i) engine.process_hop(hop_in.data(), hop_out.data());
        const long before = g_allocations.load();
        for (int i = 0; i < 200; ++i) engine.process_hop(hop_in.data(), hop_out.data());
        const long during = g_allocations.load() - before;
        std::printf("       allocations during 200 hops: %ld\n", during);
        check(during == 0, "process_hop performs no heap allocation");
    }

    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures,
                g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}