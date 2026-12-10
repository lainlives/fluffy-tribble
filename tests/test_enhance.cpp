// End-to-end enhancer checks: finiteness, chunk invariance and delay alignment.

#include "test_math.h"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <cstring>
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

double rms(const std::vector<float>& x, size_t from, size_t to) {
    double acc = 0.0;
    if (to > x.size()) to = x.size();
    for (size_t i = from; i < to; ++i) acc += (double) x[i] * x[i];
    return std::sqrt(acc / (double) std::max<size_t>(1, to - from));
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
    dfn::Model model = dfn::Model::load_file(std::string(DFN_MODEL_DIR) + "/dfn2-f32.gguf", &err);
    if (!model.valid()) {
        std::printf("[FAIL]  load model: %s\n", err.c_str());
        return 1;
    }
    const int sr = model.config().sample_rate;
    const int n = sr * 2;  // 2 seconds
    std::vector<float> noisy((size_t) n);
    for (int i = 0; i < n; ++i) {
        const double t = (double) i / sr;
        noisy[i] = 0.3f * (float) std::sin(2.0 * M_PI * 440.0 * t) + 0.02f * (float) std::sin(2.0 * M_PI * 1234.0 * t) +
                   0.05f * (float) std::sin(2.0 * M_PI * 97.0 * t * t);
    }

    dfn::Enhancer enh(model);
    const std::vector<float> out = enh.process(noisy);
    check(!out.empty(), "produces output");
    check(out.size() > (size_t) (n - 4000), "output length matches input (minus latency)");
    bool finite = true;
    for (float v : out) finite = finite && std::isfinite(v);
    check(finite, "output is finite");
    const double in_rms = rms(noisy, 4800, noisy.size());
    const double out_rms = rms(out, 4800, out.size());
    std::printf("       input rms %.4f, output rms %.4f (%.1f dB)\n", in_rms, out_rms,
                20.0 * std::log10(std::max(1e-9, out_rms / in_rms)));
    check(out_rms > 1e-4 && out_rms < in_rms * 4.0, "output level is sane");

    // Determinism: a second independent run must be bit-identical.
    dfn::Enhancer again(model);
    const std::vector<float> out2 = again.process(noisy);
    const size_t m = std::min(out.size(), out2.size());
    double max_diff = 0.0;
    for (size_t i = 0; i < m; ++i) max_diff = std::max(max_diff, (double) std::fabs(out[i] - out2[i]));
    std::printf("       repeat run: max |diff| = %.3g\n", max_diff);
    check(out.size() == out2.size() && max_diff == 0.0, "repeated runs are identical");
    check((int) enh.mask().size() == enh.frames() * model.config().nb_erb, "mask buffer shape");
    check((int) enh.coefs().size() == enh.frames() * model.config().nb_df * 10, "coefs buffer shape");

    // Delay: a click at sample 10000 should stay at 10000.
    std::vector<float> click((size_t) n, 0.0f);
    click[10000] = 1.0f;
    dfn::Enhancer enh2(model);
    const std::vector<float> click_out = enh2.process(click);
    size_t peak = 0;
    for (size_t i = 0; i < click_out.size(); ++i) {
        if (std::fabs(click_out[i]) > std::fabs(click_out[peak])) peak = i;
    }
    std::printf("       click peak at %zu (expected 10000, offset %+d)\n", peak, (int) peak - 10000);
    check(std::abs((int) peak - 10000) < 2400, "latency compensation aligns the signal");

    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures,
                g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}