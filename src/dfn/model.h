#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ggml.h"
#include "gguf.h"

namespace dfn {

struct ModelConfig {
    int version = 2;
    int sample_rate = 48000;
    int fft_size = 960;
    int hop_size = 480;
    int frame_length = 480;
    int freq_bins = 481;
    int nb_erb = 32;
    int nb_df = 96;
    int df_order = 5;
    int df_lookahead = 2;
    int conv_lookahead = 2;
    int conv_ch = 64;
    int emb_hidden = 256;
    int emb_layers = 3;
    int df_hidden = 256;
    int df_layers = 2;
    int gru_groups = 1;
    int linear_groups = 1;
    int enc_linear_groups = 1;
    bool enc_concat = false;
    bool mask_pf = false;
    std::string gru_type;
    std::string df_output_layer;
    std::string dfop_method;
    std::string df_gru_skip;
    std::string quantization;
    std::vector<int> erb_widths;

    // hop (input buffering) + STFT overlap + model lookahead
    int latency_samples() const;
};

// Owns the GGUF file contents and exposes the tensors by name.
class Model {
public:
    Model() = default;
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&& other) noexcept;
    Model& operator=(Model&& other) noexcept;

    static Model load_file(const std::string& path, std::string* err);
    static Model load_memory(const void* data, size_t size, std::string* err);

    bool valid() const { return gctx_ != nullptr; }
    const ModelConfig& config() const { return cfg_; }
    ggml_context* ctx() const { return ctx_; }
    const std::string& name() const { return name_; }

    ggml_tensor* tensor(const char* name) const;       // nullptr when absent
    ggml_tensor* require(const char* name) const;      // throws when absent
    bool has(const char* name) const { return tensor(name) != nullptr; }

    const std::vector<float>& erb_fb() const { return erb_fb_; }
    const std::vector<float>& erb_inv_fb() const { return erb_inv_fb_; }

private:
    void parse(std::string* err);
    void copy_feature_tensor(const char* name, std::vector<float>& out);

    std::vector<uint8_t> blob_;
    ggml_context* ctx_ = nullptr;
    gguf_context* gctx_ = nullptr;
    ModelConfig cfg_;
    std::string name_;
    std::vector<float> erb_fb_;
    std::vector<float> erb_inv_fb_;
};

} // namespace dfn