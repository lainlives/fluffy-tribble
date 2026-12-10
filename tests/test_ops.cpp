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