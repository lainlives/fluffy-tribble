#include "model.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace dfn {

int ModelConfig::latency_samples() const {
    const int lookahead = std::max(conv_lookahead, df_lookahead);
    return hop_size + (fft_size - hop_size) + lookahead * hop_size;
}

namespace {

int64_t key(const gguf_context* g, const char* name) { return gguf_find_key(g, name); }

int read_u32(const gguf_context* g, const char* name, int fallback) {
    const int64_t id = key(g, name);
    return id < 0 ? fallback : static_cast<int>(gguf_get_val_u32(g, id));
}

int read_i32(const gguf_context* g, const char* name, int fallback) {
    const int64_t id = key(g, name);
    return id < 0 ? fallback : static_cast<int>(gguf_get_val_i32(g, id));
}

bool read_bool(const gguf_context* g, const char* name, bool fallback) {
    const int64_t id = key(g, name);
    return id < 0 ? fallback : gguf_get_val_bool(g, id);
}

std::string read_str(const gguf_context* g, const char* name, const char* fallback) {
    const int64_t id = key(g, name);
    return id < 0 ? std::string(fallback) : std::string(gguf_get_val_str(g, id));
}

std::vector<int> read_i32_array(const gguf_context* g, const char* name) {
    std::vector<int> out;
    const int64_t id = key(g, name);
    if (id < 0 || gguf_get_arr_type(g, id) != GGUF_TYPE_INT32) return out;
    const size_t n = gguf_get_arr_n(g, id);
    const int32_t* data = static_cast<const int32_t*>(gguf_get_arr_data(g, id));
    out.assign(data, data + n);
    return out;
}

} // namespace

Model::~Model() {
    if (gctx_ != nullptr) gguf_free(gctx_);
    if (ctx_ != nullptr) ggml_free(ctx_);
}

Model::Model(Model&& other) noexcept
    : blob_(std::move(other.blob_)),
      ctx_(other.ctx_),
      gctx_(other.gctx_),
      cfg_(std::move(other.cfg_)),
      name_(std::move(other.name_)),
      erb_fb_(std::move(other.erb_fb_)),
      erb_inv_fb_(std::move(other.erb_inv_fb_)) {
    other.ctx_ = nullptr;
    other.gctx_ = nullptr;
}

Model& Model::operator=(Model&& other) noexcept {
    if (this != &other) {
        if (gctx_ != nullptr) gguf_free(gctx_);
        if (ctx_ != nullptr) ggml_free(ctx_);
        blob_ = std::move(other.blob_);
        ctx_ = other.ctx_;
        gctx_ = other.gctx_;
        cfg_ = std::move(other.cfg_);
        name_ = std::move(other.name_);
        erb_fb_ = std::move(other.erb_fb_);
        erb_inv_fb_ = std::move(other.erb_inv_fb_);
        other.ctx_ = nullptr;
        other.gctx_ = nullptr;
    }
    return *this;
}

Model Model::load_file(const std::string& path, std::string* err) {
    FILE* f = ggml_fopen(path.c_str(), "rb");
    if (f == nullptr) {
        if (err) *err = "cannot open model: " + path;
        return Model();
    }
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> blob(static_cast<size_t>(size));
    const size_t read = std::fread(blob.data(), 1, blob.size(), f);
    std::fclose(f);
    if (read != blob.size()) {
        if (err) *err = "short read on model: " + path;
        return Model();
    }
    return load_memory(blob.data(), blob.size(), err);
}

Model Model::load_memory(const void* data, size_t size, std::string* err) {
    Model m;
    m.blob_.assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + size);

    gguf_init_params params{};
    params.no_alloc = false;
    params.ctx = &m.ctx_;
    m.gctx_ = gguf_init_from_buffer(m.blob_.data(), m.blob_.size(), params);
    if (m.gctx_ == nullptr || m.ctx_ == nullptr) {
        if (err) *err = "gguf parse failed";
        m.gctx_ = nullptr;
        m.ctx_ = nullptr;
        return Model();
    }
    try {
        m.parse(err);
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        gguf_free(m.gctx_);
        ggml_free(m.ctx_);
        m.gctx_ = nullptr;
        m.ctx_ = nullptr;
        return Model();
    }
    return m;
}

void Model::parse(std::string* err) {
    const gguf_context* g = gctx_;
    cfg_.version = read_u32(g, "deepfilternet.version", 0);
    if (cfg_.version < 1 || cfg_.version > 3) {
        throw std::runtime_error("unsupported model version");
    }
    name_ = read_str(g, "general.name", "");
    cfg_.quantization = read_str(g, "deepfilternet.quantization", "?source");
    cfg_.sample_rate = read_u32(g, "deepfilternet.sample_rate", 48000);
    cfg_.fft_size = read_u32(g, "deepfilternet.fft_size", 960);
    cfg_.hop_size = read_u32(g, "deepfilternet.hop_size", 480);
    cfg_.frame_length = read_u32(g, "deepfilternet.frame_length", cfg_.fft_size - cfg_.hop_size);
    cfg_.freq_bins = read_u32(g, "deepfilternet.freq_bins", cfg_.fft_size / 2 + 1);
    cfg_.nb_erb = read_u32(g, "deepfilternet.nb_erb", 32);
    cfg_.nb_df = read_u32(g, "deepfilternet.nb_df", 96);
    cfg_.df_order = read_u32(g, "deepfilternet.df_order", 5);
    cfg_.df_lookahead = read_u32(g, "deepfilternet.df_lookahead", 2);
    cfg_.conv_lookahead = read_u32(g, "deepfilternet.conv_lookahead", 2);
    cfg_.conv_ch = read_u32(g, "deepfilternet.conv_channels", 64);
    cfg_.emb_hidden = read_u32(g, "deepfilternet.emb_hidden_dim", 256);
    cfg_.emb_layers = read_u32(g, "deepfilternet.emb_num_layers", 3);
    cfg_.df_hidden = read_u32(g, "deepfilternet.df_hidden_dim", 256);
    cfg_.df_layers = read_u32(g, "deepfilternet.df_num_layers", 2);
    cfg_.gru_groups = read_u32(g, "deepfilternet.gru_groups", 1);
    cfg_.linear_groups = read_u32(g, "deepfilternet.linear_groups", 1);
    cfg_.enc_linear_groups = read_u32(g, "deepfilternet.enc_linear_groups", cfg_.linear_groups);
    cfg_.enc_concat = read_bool(g, "deepfilternet.enc_concat", false);
    cfg_.mask_pf = read_bool(g, "deepfilternet.mask_pf", false);
    cfg_.gru_type = read_str(g, "deepfilternet.gru_type", "squeeze");
    cfg_.df_output_layer = read_str(g, "deepfilternet.df_output_layer", "groupedlinear");
    cfg_.dfop_method = read_str(g, "deepfilternet.dfop_method", "df");
    cfg_.df_gru_skip = read_str(g, "deepfilternet.df_gru_skip", "none");
    cfg_.erb_widths = read_i32_array(g, "deepfilternet.erb_widths");

    copy_feature_tensor("feat.erb_fb", erb_fb_);
    copy_feature_tensor("feat.erb_inv_fb", erb_inv_fb_);

    const size_t expect_fb = static_cast<size_t>(cfg_.freq_bins) * cfg_.nb_erb;
    if (erb_fb_.size() != expect_fb) {
        if (err) *err = "feat.erb_fb has the wrong size";
        throw std::runtime_error("feat.erb_fb has the wrong size");
    }
    const size_t expect_inv = static_cast<size_t>(cfg_.nb_erb) * cfg_.freq_bins;
    if (erb_inv_fb_.size() != expect_inv) {
        if (err) *err = "feat.erb_inv_fb has the wrong size";
        throw std::runtime_error("feat.erb_inv_fb has the wrong size");
    }
}

void Model::copy_feature_tensor(const char* name, std::vector<float>& out) {
    ggml_tensor* t = tensor(name);
    if (t == nullptr) return;
    const int64_t n = ggml_nelements(t);
    out.resize(static_cast<size_t>(n));
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), t->data, sizeof(float) * static_cast<size_t>(n));
        return;
    }
    const ggml_type_traits* traits = ggml_get_type_traits(t->type);
    if (traits == nullptr || traits->to_float == nullptr) {
        throw std::runtime_error(std::string("cannot dequantize ") + name);
    }
    traits->to_float(t->data, out.data(), n);
}

ggml_tensor* Model::tensor(const char* name) const {
    if (ctx_ == nullptr) return nullptr;
    return ggml_get_tensor(ctx_, name);
}

ggml_tensor* Model::require(const char* name) const {
    ggml_tensor* t = tensor(name);
    if (t == nullptr) throw std::runtime_error(std::string("missing tensor: ") + name);
    return t;
}

} // namespace dfn