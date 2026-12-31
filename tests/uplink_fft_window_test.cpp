#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#include <fftw3.h>

#include "UplinkFftWindow.hpp"

namespace {
using Sample = std::complex<float>;
using Samples = std::vector<Sample>;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void reject(size_t n, size_t cp, int advance) {
    try {
        UplinkFftWindow window(n, cp, advance);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid FFT window accepted");
}

// Distinct CP and body samples exercise every offset, including a window that
// starts at the very first sample and one that ends at the frame boundary.
void test_slices(size_t n, size_t cp, size_t advance) {
    const UplinkFftWindow window(n, cp, static_cast<int>(advance));
    constexpr size_t rows = 5;
    const size_t pitch = n + cp;
    Samples frame(rows * pitch), cpu(rows * n), batch(rows * n);
    for (size_t i = 0; i < frame.size(); ++i)
        frame[i] = Sample(static_cast<float>(i + 1), -static_cast<float>(3 * i));
    const Samples original = frame;
    for (size_t row = 0; row < rows; ++row)
        window.copy_symbol(frame.data() + row * pitch, cpu.data() + row * n);

    // Exercise the pitched transfers used for the GPU batch.
    size_t transfers = 0;
    window.for_each_slice([&](size_t src, size_t dst, size_t width) {
        require(width && width <= n && src <= pitch - width && dst <= n - width, "invalid batch slice");
        ++transfers;
        for (size_t row = 0; row < rows; ++row)
            std::copy_n(frame.data() + row * pitch + src, width, batch.data() + row * n + dst);
    });
    require(transfers == (advance && advance != n ? 2 : 1), "unexpected transfer count");
    require(frame == original, "FFT gather modified raw RX");
    require(batch == cpu, "batch and CPU windows differ");
    for (size_t row = 0; row < rows; ++row) {
        const size_t start = row * pitch + cp - advance;
        for (size_t i = 0; i < n; ++i)
            require(cpu[row * n + i] == original[start + (i + advance) % n], "wrong FFT time origin");
    }
}

// A ZC sync symbol followed by payload symbols through a known channel.
// Make the discarded suffix unusable, then check both gain and phase in
// every bin. An uncompensated early FFT would shift the inferred UL delay.
void test_channel(size_t advance) {
    constexpr size_t n = 1024, cp = 128, pitch = n + cp, rows = 9;
    constexpr size_t offset = 91 * pitch; // TDD symbols 0..90 precede the uplink
    constexpr double pi = 3.14159265358979323846;
    const UplinkFftWindow window(n, cp, static_cast<int>(advance));
    Samples frame(offset + rows * pitch, Sample(-7, 31)), bins(n), time(n), actual(n);
    using Plan = std::unique_ptr<fftwf_plan_s, decltype(&fftwf_destroy_plan)>;
    auto plan = [](Samples& in, Samples& out, int direction) {
        return Plan(fftwf_plan_dft_1d(static_cast<int>(in.size()),
                                      reinterpret_cast<fftwf_complex*>(in.data()),
                                      reinterpret_cast<fftwf_complex*>(out.data()), direction, FFTW_ESTIMATE),
                    fftwf_destroy_plan);
    };
    const auto inverse = plan(bins, time, FFTW_BACKWARD);
    const auto forward = plan(time, actual, FFTW_FORWARD);
    require(inverse && forward, "FFTW initialization failed");
    for (size_t row = 0; row < rows; ++row) {
        for (size_t k = 0; k < n; ++k) {
            const auto tx = row == 0 ? std::polar(1., -pi * 31 * k * k / n)
                                     : std::polar(1., pi * (0.25 + 0.5 * ((k + row * k + row) % 4)));
            const auto h =
                std::polar(0.9, 0.31 - 2 * pi * k * 3 / n) + std::polar(0.2, -0.29 - 2 * pi * k * 7 / n);
            bins[k] = static_cast<Sample>(tx * h);
        }
        fftwf_execute(inverse.get());
        Sample* symbol = frame.data() + offset + row * pitch;
        std::copy_n(time.data() + n - cp, cp, symbol);
        std::copy_n(time.data(), n, symbol + cp);
        std::fill_n(symbol + pitch - advance, advance, Sample(1000, -400));
        window.copy_symbol(symbol, time.data());
        fftwf_execute(forward.get());
        for (size_t k = 0; k < n; ++k)
            require(std::abs(actual[k] / static_cast<float>(n) - bins[k]) < 2e-6f, "UL spectrum changed");
    }
}
} // namespace

int main() {
    try {
        reject(0, 0, 0);
        reject(32, 33, 0);
        reject(32, 8, -1);
        reject(32, 8, 9);
        reject(32, 0, 1);
        test_slices(32, 0, 0);
        for (size_t a = 0; a <= 17; ++a) {
            test_slices(17, 17, a);
            test_slices(64, 17, a);
        }
        for (size_t a : {0, 1, 5, 32, 128})
            test_channel(a);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
