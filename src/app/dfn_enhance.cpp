#include <chrono>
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
    for (int i = 4; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--bits") == 0) bits = std::atoi(argv[i + 1]);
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
    dfn::Enhancer enh(model, 64);
    std::vector<float> out = enh.process(in.samples);
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double audio_secs = (double) in.samples.size() / cfg.sample_rate;
    std::printf("frames %d, latency %d samples, processed in %.3f s (RTF %.3f)\n", enh.frames(), enh.latency_samples(),
                secs, secs / audio_secs);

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