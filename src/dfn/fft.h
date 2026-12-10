#pragma once

#include <complex>
#include <memory>
#include <vector>

namespace dfn {

// Fixed-size real FFT. Forward and inverse are both unnormalized (the same
// convention as rustfft/FFTW and the reference libDF implementation):
// `inverse(forward(x)) == N * x`. The DC and Nyquist bins are forced real.
class RealFft {
public:
    explicit RealFft(int size);
    ~RealFft();
    RealFft(const RealFft&) = delete;
    RealFft& operator=(const RealFft&) = delete;

    int size() const { return size_; }
    int bins() const { return size_ / 2 + 1; }

    // in: size() real samples. out: bins() complex values.
    void forward(const float* in, std::complex<float>* out) const;
    // in: bins() complex values (imaginary parts of DC/Nyquist are ignored).
    // out: size() real samples.
    void inverse(const std::complex<float>* in, float* out) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int size_;
    mutable std::vector<float> scratch_;
};

} // namespace dfn