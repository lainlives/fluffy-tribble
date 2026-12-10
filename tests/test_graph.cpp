// Model graph parity test against the ONNX-exported reference tensors.
//
// Usage: test_graph <model.gguf> <tests/golden/model/vN>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <cstring>
#include <string>
#include <vector>

#include "graph.h"
#include "model.h"
#include "npy.h"

#include <sys/stat.h>

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "[ ok ]" : "[FAIL]", what.c_str());
    if (!ok) ++g_failures;
}

double max_abs_diff(const float* a, const float* b, size_t n) {
    double worst = 0.0;
    for (size_t i = 0; i < n; ++i) worst = std::max(worst, (double) std::fabs(a[i] - b[i]));
    return worst;
}

double max_abs(const std::vector<float>& v) {
    double m = 0.0;
    for (float x : v) m = std::max(m, (double) std::fabs(x));
    return m;
}

void compare(const char* name, const std::vector<float>& expected, const ggml_tensor* actual,
             double tol, double scale = 1.0) {
    if (actual == nullptr) {
        check(false, std::string(name) + " present");
        return;
    }
    const size_t n = expected.size();
    if ((size_t) ggml_nelements(actual) != n) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s element count: graph %lld vs golden %zu", name,
                      (long long) ggml_nelements(actual), n);
        check(false, buf);
        return;
    }
    const double err = max_abs_diff(static_cast<const float*>(actual->data), expected.data(), n);
    const double peak = std::max(max_abs(expected), 1e-9);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s: max|err|=%.3g (peak %.3g, rel %.2g)", name, err, peak,
                  err / peak);
    check(err <= tol * std::max(1.0, peak) * scale, buf);
}

NpyArray load(const std::string& dir, const char* name) { return load_npy_f32(dir + "/" + name + ".npy"); }

// Reference arrays produced by scripts/check_decoder_numpy.py (an independent
// NumPy port of the reference PyTorch modules) take precedence over the ONNX
// exports for the decoder outputs: the v2 ONNX export fuses the separable convs
// into grouped convs, so its decoder numbers are a different network.
bool has_ref(const std::string& dir, const char* name) {
    struct stat st;
    return ::stat((dir + "/" + name + "_ref.npy").c_str(), &st) == 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path = std::string(argc > 1 ? argv[1] : ".");
    {
        std::error_code ec;
        if (!std::filesystem::exists(model_path, ec)) {
            std::printf("[skip]  %s not found, skipping\n", model_path.c_str());
            return 0;
        }
    }
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s model.gguf golden-dir\n", argv[0]);
        return 2;
    }
    std::string err;
    dfn::Model model = dfn::Model::load_file(argv[1], &err);
    if (!model.valid()) {
        std::printf("[FAIL]  cannot load %s: %s\n", argv[1], err.c_str());
        return 1;
    }
    const std::string dir = argv[2];
    const NpyArray feat_erb = load(dir, "feat_erb");
    const NpyArray feat_spec = load(dir, "feat_spec");
    const NpyArray g_e0 = load(dir, "e0");
    const NpyArray g_e1 = load(dir, "e1");
    const NpyArray g_e2 = load(dir, "e2");
    const NpyArray g_e3 = load(dir, "e3");
    const NpyArray g_emb = load(dir, "emb");
    const NpyArray g_lsnr = load(dir, "lsnr");
    const NpyArray g_c0 = load(dir, "c0");
    const NpyArray g_mask = load(dir, "mask");
    const NpyArray g_coefs = load(dir, "coefs");
    const NpyArray g_alpha = load(dir, "alpha");

    const dfn::ModelConfig& c = model.config();
    const int T = static_cast<int>(feat_erb.shape[0]);
    std::printf("model %s v%d, T=%d, H=%lld\n", model.name().c_str(), c.version, T,
                (long long) g_emb.shape[1]);

    dfn::ModelGraph graph(model, T);
    graph.reset_state();

    if ((size_t) ggml_nelements(graph.input_erb()) != feat_erb.count()) {
        std::printf("[FAIL]  input erb size\n");
        return 1;
    }
    std::memcpy(graph.input_erb()->data, feat_erb.data.data(), feat_erb.count() * sizeof(float));
    {
        const float* src = feat_spec.data.data();
        float* dst = static_cast<float*>(graph.input_spec()->data);
        const int64_t f = c.nb_df;
        for (int t = 0; t < T; ++t) {
            for (int64_t b = 0; b < f; ++b) {
                for (int ri = 0; ri < 2; ++ri) {
                    dst[b + f * t + f * T * ri] = src[(t * f + b) * 2 + ri];
                }
            }
        }
    }

    if (!graph.run()) {
        std::printf("[FAIL]  graph compute failed\n");
        return 1;
    }

    if (const char* dump = std::getenv("DFN_DUMP_DIR")) {
        auto write_raw = [&](const std::string& name, const ggml_tensor* t) {
            if (t == nullptr) return;
            const std::string path = std::string(dump) + "/" + name + ".f32";
            FILE* f = std::fopen(path.c_str(), "wb");
            if (f == nullptr) return;
            std::fwrite(t->data, sizeof(float), (size_t) ggml_nelements(t), f);
            std::fclose(f);
            FILE* fm = std::fopen((std::string(dump) + "/" + name + ".shape").c_str(), "w");
            if (fm != nullptr) {
                std::fprintf(fm, "%lld %lld %lld %lld\n", (long long) t->ne[0], (long long) t->ne[1],
                             (long long) t->ne[2], (long long) t->ne[3]);
                std::fclose(fm);
            }
        };
        write_raw("e0", graph.debug("e0"));
        write_raw("e1", graph.debug("e1"));
        write_raw("e2", graph.debug("e2"));
        write_raw("e3", graph.debug("e3"));
        write_raw("c0", graph.debug("c0"));
        write_raw("dec_embd", graph.debug("dec_embd"));
        write_raw("h3", graph.debug("h3"));
        write_raw("conv3p", graph.debug("conv3p"));
        write_raw("x8", graph.debug("x8"));
        write_raw("h2", graph.debug("h2"));
        write_raw("h1", graph.debug("h1"));
        write_raw("emb", graph.debug("emb"));
        write_raw("mask", graph.out_mask());
        write_raw("coefs", graph.out_coefs());
        if (graph.out_alpha() != nullptr) write_raw("alpha", graph.out_alpha());
        std::printf("dumped intermediates to %s\n", dump);
    }

    compare("e0", g_e0.data, graph.debug("e0"), 2e-4);
    compare("e1", g_e1.data, graph.debug("e1"), 2e-4);
    compare("e2", g_e2.data, graph.debug("e2"), 2e-4);
    compare("e3", g_e3.data, graph.debug("e3"), 2e-4);
    compare("c0", g_c0.data, graph.debug("c0"), 2e-4);
    compare("emb", g_emb.data, graph.debug("emb"), 2e-4);
    compare("lsnr", g_lsnr.data, graph.out_lsnr(), 2e-4);
    if (has_ref(dir, "mask")) {
        compare("mask", load(dir, "mask_ref").data, graph.out_mask(), 2e-4);
        compare("coefs", load(dir, "coefs_ref").data, graph.out_coefs(), 2e-4);
        if (c.version != 3) compare("alpha", load(dir, "alpha_ref").data, graph.out_alpha(), 2e-4);
    } else {
        compare("mask", g_mask.data, graph.out_mask(), 2e-4);
        compare("coefs", g_coefs.data, graph.out_coefs(), 2e-4);
        if (c.version != 3) compare("alpha", g_alpha.data, graph.out_alpha(), 2e-4);
    }

    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures,
                g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}