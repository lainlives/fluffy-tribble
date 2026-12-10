// Minimal ggml/GGUF compatibility checker for the DeepFilterNet models.
//
// Verifies that the vendored ggml can load a produced .gguf, that tensor
// metadata round-trips, that quantized tensors dequantize sensibly, and that
// a quantized matmul executes with results close to an f32 reference.
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static struct ggml_tensor * find_tensor(struct ggml_context * ctx, const char * name) {
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (std::strcmp(t->name, name) == 0) {
            return t;
        }
    }
    return nullptr;
}

static std::vector<float> to_f32(const struct ggml_tensor * t) {
    const int64_t n = ggml_nelements(t);
    std::vector<float> out(n);
    const struct ggml_type_traits * traits = ggml_get_type_traits(t->type);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), t->data, sizeof(float) * n);
    } else if (traits && traits->to_float) {
        traits->to_float(t->data, out.data(), n);
    } else {
        std::fprintf(stderr, "no to_float for %s (%s)\n", t->name, ggml_type_name(t->type));
        out.clear();
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s model.gguf [matmul-tensor]\n", argv[0]);
        return 2;
    }

    struct ggml_context * ctx_data = nullptr;
    struct gguf_init_params iparams = { /* no_alloc */ false, /* ctx */ &ctx_data };
    struct gguf_context * gctx = gguf_init_from_file(argv[1], iparams);
    if (gctx == nullptr) {
        std::fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    std::printf("file: %s\n", argv[1]);
    std::printf("  gguf version: %u, alignment: %zu\n", gguf_get_version(gctx), gguf_get_alignment(gctx));
    std::printf("  n_kv: %lld, n_tensors: %lld\n", (long long) gguf_get_n_kv(gctx), (long long) gguf_get_n_tensors(gctx));

    const char * keys[] = { "general.architecture", "general.name", "deepfilternet.version",
                            "deepfilternet.sample_rate", "deepfilternet.fft_size", "deepfilternet.hop_size",
                            "deepfilternet.nb_erb", "deepfilternet.nb_df", "deepfilternet.df_order",
                            "deepfilternet.quantization", "deepfilternet.erb_fb_normalized" };
    for (const char * key : keys) {
        const int64_t id = gguf_find_key(gctx, key);
        if (id < 0) {
            std::printf("  MISSING metadata: %s\n", key);
            continue;
        }
        const enum gguf_type type = gguf_get_kv_type(gctx, id);
        switch (type) {
            case GGUF_TYPE_STRING: std::printf("  %-32s = %s\n", key, gguf_get_val_str(gctx, id)); break;
            case GGUF_TYPE_UINT32: std::printf("  %-32s = %u\n", key, gguf_get_val_u32(gctx, id)); break;
            case GGUF_TYPE_INT32:  std::printf("  %-32s = %d\n", key, gguf_get_val_i32(gctx, id));  break;
            case GGUF_TYPE_BOOL:   std::printf("  %-32s = %s\n", key, gguf_get_val_bool(gctx, id) ? "true" : "false"); break;
            default: std::printf("  %-32s = <%s>\n", key, gguf_type_name(type)); break;
        }
    }

    int64_t by_type[GGML_TYPE_COUNT] = { 0 };
    int64_t bytes_total = 0;
    int64_t n_bad = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(gctx); ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        struct ggml_tensor * t = find_tensor(ctx_data, name);
        if (t == nullptr) {
            std::printf("  MISSING tensor: %s\n", name);
            n_bad++;
            continue;
        }
        by_type[t->type]++;
        bytes_total += (int64_t) ggml_nbytes(t);
        if (ggml_nelements(t) <= 0) {
            std::printf("  EMPTY tensor: %s\n", name);
            n_bad++;
        }
    }
    std::printf("  tensor bytes: %.2f MB, missing: %lld\n", (double) bytes_total / 1e6, (long long) n_bad);
    std::printf("  types:");
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        if (by_type[i]) {
            std::printf(" %s=%lld", ggml_type_name((enum ggml_type) i), (long long) by_type[i]);
        }
    }
    std::printf("\n");

    // dequantize sanity: print checksum and range of a few tensors
    for (int64_t i = 0; i < gguf_get_n_tensors(gctx); ++i) {
        struct ggml_tensor * t = find_tensor(ctx_data, gguf_get_tensor_name(gctx, i));
        if (t == nullptr || !ggml_is_quantized(t->type) || ggml_nelements(t) < 1024) {
            continue;
        }
        std::vector<float> f = to_f32(t);
        if (f.empty()) {
            continue;
        }
        double sum = 0.0, amax = 0.0;
        for (float v : f) {
            sum += v;
            amax = std::max(amax, (double) std::fabs(v));
        }
        std::printf("  dequant %-40s %-6s n=%lld sum=%.6f absmax=%.6f\n", t->name,
                    ggml_type_name(t->type), (long long) ggml_nelements(t), sum, amax);
    }

    // matmul check against a naive f32 reference
    const char * want = argc > 2 ? argv[2] : "enc.emb_gru.gru.weight_ih_l0";
    struct ggml_tensor * w = find_tensor(ctx_data, want);
    if (w == nullptr || w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] % 32 != 0 || w->ne[0] > 4096 ||
        w->ne[1] > 4096) {
        std::printf("  (skipping matmul check for %s)\n", want);
    } else {
        const int64_t k = w->ne[0];
        const int64_t n = w->ne[1];
        struct ggml_init_params gp = { /* mem_size */ (size_t) 64 * 1024 * 1024, /* mem_buffer */ nullptr, /* no_alloc */ false };
        struct ggml_context * ctx2 = ggml_init(gp);
        struct ggml_tensor * b = ggml_new_tensor_2d(ctx2, GGML_TYPE_F32, k, 1);
        std::vector<float> host_b(k);
        for (int64_t i = 0; i < k; ++i) {
            host_b[i] = std::sin(0.01f * (float) i) + 0.5f;
        }
        std::memcpy(b->data, host_b.data(), sizeof(float) * k);
        struct ggml_tensor * y = ggml_mul_mat(ctx2, w, b);
        struct ggml_cgraph * graph = ggml_new_graph(ctx2);
        ggml_build_forward_expand(graph, y);
        const enum ggml_status st = ggml_graph_compute_with_ctx(ctx2, graph, 4);
        if (st != GGML_STATUS_SUCCESS) {
            std::printf("  matmul compute failed (%d)\n", (int) st);
        } else {
            std::vector<float> ref(n, 0.0f);
            std::vector<float> wf = to_f32(w);
            for (int64_t j = 0; j < n; ++j) {
                double acc = 0.0;
                for (int64_t i = 0; i < k; ++i) {
                    acc += (double) wf[j * k + i] * (double) host_b[i];
                }
                ref[j] = (float) acc;
            }
            double max_err = 0.0, max_ref = 1e-9;
            for (int64_t j = 0; j < n; ++j) {
                max_err = std::max(max_err, (double) std::fabs(ref[j] - ((float *) y->data)[j]));
                max_ref = std::max(max_ref, (double) std::fabs(ref[j]));
            }
            std::printf("  matmul %s [%lld x %lld] %s: max_err=%.6g (rel %.3g)\n", want, (long long) k,
                        (long long) n, ggml_type_name(w->type), max_err, max_err / max_ref);
        }
        ggml_free(ctx2);
    }

    gguf_free(gctx);
    ggml_free(ctx_data);
    return n_bad == 0 ? 0 : 1;
}
