// Every shipped precision must run through the same graph and stay close to f32.

#include "test_math.h"
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "enhance.h"
#include "model.h"

#ifndef DFN_MODEL_DIR
#define DFN_MODEL_DIR "model/gguf"
#endif

namespace {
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
                        0.08f * (float) std::sin(2.0 * M_PI * 1770.0 * t) +
                        0.05f * (float) std::sin(2.0 * M_PI * 97.0 * t);
    }
    return x;
}

double snr_db(const std::vector<float>& ref, const std::vector<float>& x) {
    double sig = 0.0;
    double err = 0.0;
    const size_t n = std::min(ref.size(), x.size());
    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i];
        const double d = (double) x[i] - r;
        sig += r * r;
        err += d * d;
    }
    if (err <= 0.0) return 200.0;
    return 10.0 * std::log10(sig / err);
}
} // namespace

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
    const std::string dir = DFN_MODEL_DIR;
    dfn::Model ref_model = dfn::Model::load_file(dir + "/dfn2-f32.gguf", &err);
    if (!ref_model.valid()) {
        std::printf("[FAIL]  load f32 model: %s\n", err.c_str());
        return 1;
    }
    const int sr = ref_model.config().sample_rate;
    const std::vector<float> signal = make_signal(sr, sr);

    dfn::Enhancer ref(ref_model);
    const std::vector<float> ref_out = ref.process(signal);

    struct Case {
        const char* name;
        double min_snr;
    };
    // Regression guards, not quality targets: the graph must stay numerically stable
    // for every shipped precision (values measured on this synthetic signal).
    const Case cases[] = {{"f16", 40.0}, {"bf16", 18.0}, {"q8_0", 12.0}, {"q4_1", 3.0}};
    for (const Case& c : cases) {
        dfn::Model m = dfn::Model::load_file(dir + "/dfn2-" + c.name + ".gguf", &err);
        if (!m.valid()) {
            std::printf("[FAIL]  load %s: %s\n", c.name, err.c_str());
            ++g_failures;
            continue;
        }
        dfn::Enhancer enh(m);
        const std::vector<float> out = enh.process(signal);
        const double snr = snr_db(ref_out, out);
        std::printf("       %-5s SNR %.1f dB (>= %.0f dB)\n", c.name, snr, c.min_snr);
        check(snr >= c.min_snr, std::string(c.name) + " matches f32");
    }

    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures,
                g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}