// Golden tests for the ggml op wrappers (M1).
//
// Vectors come from scripts/gen_golden_ops.py: a matmul, a depthwise 1x3
// convolution and one PyTorch-compatible GRU step.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "npy.h"
#include "ops.h"

#ifndef DFN_OPS_DIR
#define DFN_OPS_DIR "tests/golden/ops"
#endif

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "[ ok ]" : "[FAIL]", what.c_str());
    if (!ok) ++g_failures;
}

std::vector<float> diff(const std::vector<float>& a, const std::vector<float>& b) {
    std::vector<float> d(a.size());
    for (size_t i = 0; i < a.size(); ++i) d[i] = a[i] - b[i];
    return d;
}

double max_abs(const std::vector<float>& v) {
    double m = 0.0;
    for (float x : v) m = std::max(m, static_cast<double>(std::fabs(x)));
    return m;
}

NpyArray load(const std::string& dir, const char* name) { return load_npy_f32(dir + "/" + name + ".npy"); }

} // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : DFN_OPS_DIR;
    const NpyArray mm_w = load(dir, "mm_w");
    const NpyArray mm_x = load(dir, "mm_x");
    const NpyArray mm_y = load(dir, "mm_y");
    const NpyArray dw_w = load(dir, "dw_w");
    const NpyArray dw_x = load(dir, "dw_x");
    const NpyArray dw_y = load(dir, "dw_y");
    const NpyArray w_ih = load(dir, "gru_w_ih");
    const NpyArray w_hh = load(dir, "gru_w_hh");
    const NpyArray b_ih = load(dir, "gru_b_ih");
    const NpyArray b_hh = load(dir, "gru_b_hh");
    const NpyArray gx = load(dir, "gru_x");
    const NpyArray gh = load(dir, "gru_h");
    const NpyArray gh_next = load(dir, "gru_h_next");
    const NpyArray dw4_w = load(dir, "dw4_w");
    const NpyArray convt_w = load(dir, "convt_w");
    const NpyArray convt_x = load(dir, "convt_x");
    const NpyArray convt_y = load(dir, "convt_y");
    const NpyArray pw_w = load(dir, "pw_w");
    const NpyArray pw_b = load(dir, "pw_b");
    const NpyArray pw_x = load(dir, "pw_x");
    const NpyArray pw_y = load(dir, "pw_y");
    const NpyArray dw4_x = load(dir, "dw4_x");
    const NpyArray dw4_y = load(dir, "dw4_y");

    dfn::OpsContext ops(64u * 1024u * 1024u, 2);

    // matmul
    {
        const int64_t m = mm_w.shape[0];
        const int64_t k = mm_w.shape[1];
        ggml_tensor* w = ops.tensor({k, m}, mm_w.data.data(), "w");
        ggml_tensor* x = ops.tensor({k, 1}, mm_x.data.data(), "x");
        ggml_tensor* y = ops.mul_mat(w, x);
        std::vector<float> out(static_cast<size_t>(m));
        check(ops.compute(y, out.data()), "matmul computes");
        const std::vector<float> d = diff(out, mm_y.data);
        std::printf("       matmul max |err| = %.3g\n", max_abs(d));
        check(max_abs(d) < 1e-6, "matmul matches numpy");
    }

    // depthwise conv
    {
        ggml_tensor* w = ops.tensor({3, dw_w.shape[0]}, dw_w.data.data(), "dw");
        ggml_tensor* x = ops.tensor({dw_x.shape[1], dw_x.shape[0]}, dw_x.data.data(), "x");
        ggml_tensor* y = ops.dw_conv_1x3(w, x);
        std::vector<float> out(dw_y.data.size());
        check(ops.compute(y, out.data()), "dw_conv_1x3 computes");
        const std::vector<float> d = diff(out, dw_y.data);
        std::printf("       dw conv max |err| = %.3g\n", max_abs(d));
        check(max_abs(d) < 1e-6, "dw_conv_1x3 matches numpy");
    }

    // 4-D depthwise conv (stride 2, pad 1), the encoder building block
    {
        const int64_t c = dw4_w.shape[0];
        const int64_t f = dw4_x.shape[2];
        const int64_t t_dim = dw4_x.shape[1];
        ggml_tensor* w = ops.tensor({3, 1, 1, c}, dw4_w.data.data(), "dw4_w");
        ggml_tensor* x = ops.tensor({f, t_dim, c, 1}, dw4_x.data.data(), "dw4_x");
        ggml_tensor* y = ops.conv2d_dw(w, x, 2);
        std::printf("       conv2d_dw out ne = (%lld,%lld,%lld,%lld), expected (%lld,%lld,%lld)\n",
                    (long long) y->ne[0], (long long) y->ne[1], (long long) y->ne[2], (long long) y->ne[3],
                    (long long) dw4_y.shape[2], (long long) dw4_y.shape[1], (long long) dw4_y.shape[0]);
        std::vector<float> out(static_cast<size_t>(y->ne[0] * y->ne[1] * y->ne[2] * y->ne[3]));
        check(ops.compute(y, out.data()), "conv_2d_dw computes");
        const std::vector<float> d = diff(out, dw4_y.data);
        std::printf("       conv_2d_dw max |err| = %.3g\n", max_abs(d));
        check(max_abs(d) < 1e-6, "conv_2d_dw matches numpy");
    }

    // transposed depthwise conv
    {
        const int64_t c = convt_w.shape[0];
        const int64_t f = convt_x.shape[2];
        const int64_t t_dim = convt_x.shape[1];
        ggml_tensor* w = ops.tensor({3, 1, 1, c}, convt_w.data.data(), "convt_w");
        ggml_tensor* x = ops.tensor({f, t_dim, c, 1}, convt_x.data.data(), "convt_x");
        ggml_tensor* y = ops.conv2d_transpose_dw(w, x);
        std::vector<float> out(static_cast<size_t>(ggml_nelements(y)));
        check(y->ne[0] == 2 * f, "convt output is 2F wide");
        check(ops.compute(y, out.data()), "convt computes");
        const std::vector<float> d = diff(out, convt_y.data);
        std::printf("       convt max |err| = %.3g\n", max_abs(d));
        check(max_abs(d) < 1e-6, "convt matches numpy");
    }

    // pointwise conv
    {
        const int64_t cout_pw = pw_w.shape[0];
        const int64_t cin_pw = pw_w.shape[1];
        const int64_t f = pw_x.shape[2];
        const int64_t t_dim = pw_x.shape[1];
        ggml_tensor* w = ops.tensor({1, 1, cin_pw, cout_pw}, pw_w.data.data(), "pw_w");
        ggml_tensor* b = ops.tensor({cout_pw}, pw_b.data.data(), "pw_b");
        ggml_tensor* x = ops.tensor({f, t_dim, cin_pw, 1}, pw_x.data.data(), "pw_x");
        ggml_tensor* y = ops.conv2d_pointwise(w, b, x);
        std::vector<float> out(static_cast<size_t>(ggml_nelements(y)));
        check(ops.compute(y, out.data()), "pointwise computes");
        const std::vector<float> d = diff(out, pw_y.data);
        std::printf("       pointwise max |err| = %.3g\n", max_abs(d));
        check(max_abs(d) < 1e-6, "pointwise matches numpy");
    }

    // GRU step
    {
        const int64_t hid = gh.shape[0];
        const int64_t inp = gx.shape[0];
        ggml_tensor* t_w_ih = ops.tensor({inp, 3 * hid}, w_ih.data.data(), "w_ih");
        ggml_tensor* t_w_hh = ops.tensor({hid, 3 * hid}, w_hh.data.data(), "w_hh");
        ggml_tensor* t_b_ih = ops.tensor({3 * hid, 1}, b_ih.data.data(), "b_ih");
        ggml_tensor* t_b_hh = ops.tensor({3 * hid, 1}, b_hh.data.data(), "b_hh");
        ggml_tensor* t_x = ops.tensor({inp, 1}, gx.data.data(), "x");
        ggml_tensor* t_h = ops.tensor({hid, 1}, gh.data.data(), "h");
        ggml_tensor* h_next = ops.gru_step(t_w_ih, t_w_hh, t_b_ih, t_b_hh, t_x, t_h);
        std::vector<float> out(static_cast<size_t>(hid));
        check(ops.compute(h_next, out.data()), "gru_step computes");
        const std::vector<float> d = diff(out, gh_next.data);
        std::printf("       gru step max |err| = %.3g\n", max_abs(d));
        check(max_abs(d) < 1e-6, "gru_step matches PyTorch semantics");
    }

    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures,
                g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}