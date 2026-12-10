#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "enhance.h"
#include "model.h"
#include "wav.h"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <input.wav> <output.wav> [--bits 16|32]\n", argv[0]);
        return 2;
    }
    int bits = 16;
    const char* dump_dir = nullptr;
    for (int i = 4; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--bits") == 0) bits = std::atoi(argv[i + 1]);
        if (std::strcmp(argv[i], "--dump") == 0) dump_dir = argv[i + 1];
    }

    std::string err;
    dfn::Model model = dfn::Model::load_file(argv[1], &err);
    if (!model.valid()) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    dfn::AudioBuffer in;
    if (!dfn::read_wav(argv[2], &in, &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const dfn::ModelConfig& cfg = model.config();
    if (in.sample_rate != cfg.sample_rate) {
        std::fprintf(stderr, "error: input is %d Hz, model expects %d Hz\n", in.sample_rate, cfg.sample_rate);
        return 1;
    }

    std::printf("model %s (v%d), %zu samples (%.2f s)\n", model.name().c_str(), cfg.version, in.samples.size(),
                (double) in.samples.size() / cfg.sample_rate);
    const auto t0 = std::chrono::steady_clock::now();
    dfn::Enhancer enh(model);  // whole file in one graph: exact, no chunk seams
    std::vector<float> out = enh.process(in.samples);
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double audio_secs = (double) in.samples.size() / cfg.sample_rate;
    std::printf("frames %d, latency %d samples, processed in %.3f s (RTF %.3f)\n", enh.frames(), enh.latency_samples(),
                secs, secs / audio_secs);

    if (dump_dir != nullptr) {
        auto dump = [&](const char* name, const float* data, size_t n) {
            const std::string path = std::string(dump_dir) + "/" + name + ".f32";
            FILE* f = std::fopen(path.c_str(), "wb");
            if (f == nullptr) return;
            std::fwrite(data, sizeof(float), n, f);
            std::fclose(f);
        };
        dump("mask", enh.mask().data(), enh.mask().size());
        dump("coefs", enh.coefs().data(), enh.coefs().size());
        dump("alpha", enh.alpha().data(), enh.alpha().size());
        dump("lsnr", enh.lsnr().data(), enh.lsnr().size());
        auto dump_tensor = [&](const char* name) {
            const ggml_tensor* t = enh.debug_tensor(name);
            if (t == nullptr) return;
            dump(name, static_cast<const float*>(t->data), (size_t) ggml_nelements(t));
            FILE* f = std::fopen((std::string(dump_dir) + "/" + name + ".shape").c_str(), "w");
            if (f != nullptr) {
                std::fprintf(f, "%lld %lld %lld\n", (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
                std::fclose(f);
            }
        };
        dump("feat_erb", enh.features_erb().data(), enh.features_erb().size());
        dump("spec_out", enh.spec_frames().data(), enh.spec_frames().size());
        {
            // input spectra as interleaved re/im
            std::vector<float> si;
            si.reserve(enh.spec_in().size() * 2);
            for (const auto& v : enh.spec_in()) {
                si.push_back(v.real());
                si.push_back(v.imag());
            }
            dump("spec_in", si.data(), si.size());
        }
        {
            std::vector<float> fs(enh.features_spec().size() * 2);
            for (size_t i = 0; i < enh.features_spec().size(); ++i) {
                fs[i * 2] = enh.features_spec()[i].real();
                fs[i * 2 + 1] = enh.features_spec()[i].imag();
            }
            dump("feat_spec", fs.data(), fs.size());
        }
        dump_tensor("e0");
        dump_tensor("c0");
        dump_tensor("c0p");
        dump_tensor("c1flat");
        dump_tensor("c1");
        dump_tensor("cemb");
        dump_tensor("e1");
        dump_tensor("e3");
        dump_tensor("emb");
        std::printf("dumped %d frames of diagnostics to %s\n", enh.frames(), dump_dir);
    }

    dfn::AudioBuffer res;
    res.sample_rate = cfg.sample_rate;
    res.samples = std::move(out);
    if (!dfn::write_wav(argv[3], res, bits, &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    std::printf("wrote %s (%zu samples)\n", argv[3], res.samples.size());
    return 0;
}