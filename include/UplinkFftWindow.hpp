#ifndef OPENISAC_UPLINK_FFT_WINDOW_HPP
#define OPENISAC_UPLINK_FFT_WINDOW_HPP

#include <complex>
#include <cstddef>
#include <cstring>
#include <stdexcept>

/**
 * @brief BS uplink FFT window, independent of frame timing and DUTI.
 *
 * A window starting A samples early sees A samples from the cyclic prefix,
 * followed by N-A samples of the body. Put those prefix samples at the end
 * of the FFT input to retain the nominal phase reference for H_UL and eRTM.
 * The received frame remains available unchanged for AGC and diagnostics.
 */
class UplinkFftWindow {
public:
    /** @brief Validate the advance once, before starting the RX workers. */
    UplinkFftWindow(size_t fft_size, size_t cp_length, int advance)
        : _fft_size(fft_size), _cp_length(cp_length), _advance(static_cast<size_t>(advance)) {
        if (fft_size == 0 || cp_length > fft_size)
            throw std::invalid_argument("Invalid uplink FFT or cyclic prefix length");
        if (advance < 0 || _advance > cp_length)
            throw std::invalid_argument("uplink.bs_fft_advance_samples must be in [0, cp_length]");
    }

    /**
     * @brief Visit nonempty slices as (source offset, FFT offset, count) in samples.
     * Source offsets include the prefix. For a batch each slice spans the
     * same columns in all rows, with input pitch N+CP and output pitch N.
     */
    template <class Copy> void for_each_slice(Copy&& copy) const {
        const size_t keep = _fft_size - _advance;
        if (keep)
            copy(_cp_length, 0, keep);
        if (_advance)
            copy(_cp_length - _advance, keep, _advance);
    }

    /** @brief Copy one CP-prefixed symbol into a separate FFT input buffer. */
    void copy_symbol(const std::complex<float>* symbol, std::complex<float>* input) const noexcept {
        for_each_slice([&](size_t src, size_t dst, size_t width) {
            std::memcpy(input + dst, symbol + src, width * sizeof(*input));
        });
    }

private:
    const size_t _fft_size, _cp_length, _advance;
};

#endif // OPENISAC_UPLINK_FFT_WINDOW_HPP
