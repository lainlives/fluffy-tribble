// Model binder test: GGUF metadata, tensor shapes and latency.

#include <cstdio>
#include <string>
#include <vector>

#include <filesystem>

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
} // namespace

static bool model_available(const std::string& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec);
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : DFN_MODEL_DIR;
    std::string model_path = std::string(dir) + "/dfn2-f32.gguf";
    {
        std::error_code ec;
        if (!std::filesystem::exists(model_path, ec)) {
            std::printf("[skip]  %s not found, skipping\n", model_path.c_str());
            return 0;
        }
    }
    const std::string path = dir + "/dfn2-q8_0.gguf";
    std::string err;
    dfn::Model m = dfn::Model::load_file(path, &err);
    check(m.valid(), "loads " + path + (err.empty() ? "" : (" (" + err + ")")));
    if (!m.valid()) return 1;

    const dfn::ModelConfig& c = m.config();
    std::printf("       %s v%d %s: sr=%d fft=%d hop=%d bins=%d erb=%d df=%d order=%d\n",
                m.name().c_str(), c.version, c.quantization.c_str(), c.sample_rate, c.fft_size,
                c.hop_size, c.freq_bins, c.nb_erb, c.nb_df, c.df_order);
    check(c.version == 2, "version is 2");
    check(c.sample_rate == 48000 && c.fft_size == 960 && c.hop_size == 480, "STFT geometry");
    check(c.nb_erb == 32 && c.nb_df == 96 && c.df_order == 5, "band counts");
    check(c.conv_lookahead == 2 && c.df_lookahead == 2, "lookaheads parsed");
    check(c.latency_samples() == 1920, "latency is 1920 samples (40 ms)");
    check(c.erb_widths.size() == 32 && c.erb_widths.back() == 67, "ERB widths present");
    check(m.erb_fb().size() == 481u * 32u, "analysis filterbank size");
    check(m.erb_inv_fb().size() == 32u * 481u, "inverse filterbank size");

    struct Expect { const char* name; int64_t ne[4]; };
    const Expect expects[] = {
        {"enc.erb_conv0.conv.weight", {3, 3, 1, 64}},
        {"enc.erb_conv1.dw.weight", {3, 1, 1, 64}},
        {"enc.erb_conv1.pw.weight", {1, 1, 64, 64}},
        {"enc.df_fc_emb.0.weight", {384, 64, 8, 1}},
        {"enc.emb_gru.linear_in.0.weight", {128, 32, 8, 1}},
        {"enc.emb_gru.gru.weight_ih_l0", {256, 768, 1, 1}},
        {"enc.emb_gru.gru.weight_hh_l0", {256, 768, 1, 1}},
        {"erb_dec.convt2.dw.weight", {3, 1, 1, 64}},
        {"df_dec.df_convp.dw.weight", {1, 5, 64, 10}},
        {"df_dec.df_out.0.weight", {32, 120, 8, 1}},
        {"enc.lsnr_fc.0.weight", {256, 1, 1, 1}},
    };
    for (const Expect& e : expects) {
        ggml_tensor* t = m.tensor(e.name);
        if (t == nullptr) {
            check(false, std::string("missing ") + e.name);
            continue;
        }
        bool ok = true;
        for (int i = 0; i < 4; ++i) ok = ok && (t->ne[i] == e.ne[i]);
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s ne=(%lld,%lld,%lld,%lld)", e.name, (long long) t->ne[0],
                      (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
        check(ok, buf);
    }

    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures,
                g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}