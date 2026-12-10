#include "fft.h"

#include <cstring>

#include "pocketfft_hdronly.h"

namespace dfn {

struct RealFft::Impl {
    explicit Impl(int n) : plan(static_cast<size_t>(n)) {}
    pocketfft::detail::pocketfft_r<float> plan;
};

RealFft::RealFft(int size) : impl_(new Impl(size)), size_(size) {
    scratch_.resize(static_cast<size_t>(size));
}

RealFft::~RealFft() = default;

// pocketfft/FFTPACK packed layout after a real-to-complex transform:
//   scratch[0]           = DC (real)
//   scratch[2k-1], [2k]  = re, im of bin k, k = 1 .. N/2-1
//   scratch[N-1]         = Nyquist (real)
void RealFft::forward(const float* in, std::complex<float>* out) const {
    std::memcpy(scratch_.data(), in, sizeof(float) * static_cast<size_t>(size_));
    impl_->plan.exec(scratch_.data(), 1.0f, true);
    out[0] = std::complex<float>(scratch_[0], 0.0f);
    const int half = size_ / 2;
    for (int k = 1; k < half; ++k) {
        out[k] = std::complex<float>(scratch_[2 * k - 1], scratch_[2 * k]);
    }
    out[half] = std::complex<float>(scratch_[size_ - 1], 0.0f);
}

void RealFft::inverse(const std::complex<float>* in, float* out) const {
    const int half = size_ / 2;
    scratch_[0] = in[0].real();
    for (int k = 1; k < half; ++k) {
        scratch_[2 * k - 1] = in[k].real();
        scratch_[2 * k] = in[k].imag();
    }
    scratch_[size_ - 1] = in[half].real();
    impl_->plan.exec(scratch_.data(), 1.0f, false);
    std::memcpy(out, scratch_.data(), sizeof(float) * static_cast<size_t>(size_));
}

} // namespace dfn