#ifndef OPENISAC_SENSING_SENSINGDSP_HPP
#define OPENISAC_SENSING_SENSINGDSP_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <stdexcept>
#include <vector>
#include <fftw3.h>
#include "AlignedVector.hpp"
#include "config/Config.hpp"
#include "sensing/RdMti.hpp"

/**
 * @brief Symmetric windows for range and slow-time processing.
 */
class WindowGenerator {
public:
    /** @brief Coherent gain shared by all normalized RD windows. */
    static float rd_gain(size_t length) {
        if (length <= 1)
            return 1.f;
        // At N=2 both samples are endpoints of the symmetric Hamming window.
        return length == 2 ? 0.08f : 0.54f - 0.46f / static_cast<float>(length);
    }

    /** @brief Upload all four windows once so GPU frames can switch by pointer. */
    static void generate_bank(AlignedFloatVector& bank, size_t length) {
        bank.resize(4 * length);
        AlignedFloatVector window;
        for (unsigned k = 0; k < 4; ++k) {
            generate(window, length, k, true);
            std::copy(window.begin(), window.end(), bank.begin() + k * length);
        }
    }
    /**
     * @brief Generate Hamming window of given size.
     * Formula: w(n) = 0.54 - 0.46*cos(2πn/(N-1))
     */
    static void generate_hamming(AlignedFloatVector& output, size_t length) { generate(output, length, 0); }

    /** @brief Match the existing RD Hamming normalization when requested. */
    static void generate(AlignedFloatVector& output, size_t length, unsigned kind, bool rd = false) {
        output.resize(length);
        if (!length)
            return;
        if (length < 3 && kind != 0)
            kind = 3;
        const double reference = rd_gain(length) * length;
        const double sum = kind == 1   ? 0.5 * (length - 1)
                           : kind == 2 ? (length == 3 ? 1.0 : 0.42 * (length - 1))
                                       : length;
        const float scale = rd && kind ? reference / sum : 1;
        if (length == 1 || kind == 3) {
            std::fill(output.begin(), output.end(), length == 1 ? 1.f : scale);
            return;
        }
        const float factor = 2.0f * static_cast<float>(M_PI) / (length - 1);

#pragma omp simd simdlen(16)
        for (size_t i = 0; i < length; ++i) {
            const float cosine = std::cos(factor * i);
            output[i] = scale * (kind == 1   ? 0.5f * (1 - cosine)
                                 : kind == 2 ? 0.42f - 0.5f * cosine + 0.08f * std::cos(2 * factor * i)
                                             : 0.54f - 0.46f * cosine);
        }
    }
};

/**
 * @brief Moving Target Indication (MTI) Filter.
 *
 * Implements an 8-stage IIR filter for clutter suppression in sensing applications.
 * Uses AVX/OpenMP SIMD for efficient processing of subcarriers.
 */
class MTIFilter {
    RdMti _design{};

public:
    MTIFilter(size_t range_fft_size = 1024) { resize(range_fft_size); }

    void resize(size_t range_fft_size) {
        _range_fft_size = range_fft_size;
        _state.assign(8 * 2 * 2 * range_fft_size, 0.0f);
    }

    /** @brief Clear only MTI delays at a rate, cutoff or enable transition. */
    void configure(const RdMti& design) {
        _design = design;
        reset();
    }

    void reset() { std::fill(_state.begin(), _state.end(), 0.0f); }

    /**
     * @brief Apply MTI filter to the buffer.
     *
     * @param buffer Input/Output buffer (Channel Response)
     * @param N_proc Number of start subcarriers to process (e.g., fft_size)
     * @param num_symbols Number of symbols in the buffer
     */
    void apply(AlignedVector& buffer, size_t N_proc, size_t num_symbols) {

        // The coefficients are real. I and Q are independent SIMD lanes with identical
        // recurrences, so preserve the interleaved complex layout throughout the cascade.
        const size_t pitch = 2 * _range_fft_size;
        const size_t width = 2 * N_proc;
        auto* data = reinterpret_cast<float*>(buffer.data());
        for (size_t stage = 0; stage < 8; ++stage) {
            const auto& c = _design.sos[stage];
            float* __restrict__ a = _state.data() + (2 * stage) * pitch;
            float* __restrict__ b = a + pitch;
            for (size_t i = 0; i < num_symbols; ++i) {
                auto* __restrict__ row = data + i * pitch;
#pragma omp simd
                for (size_t j = 0; j < width; ++j) {
                    if (_design.decihz) {
                        row[j] = _design.step(stage, row[j], a[j], b[j]);
                        continue;
                    }
                    const float x = row[j], y = x * c[0] + a[j];
                    a[j] = x * c[1] - y * c[4] + b[j];
                    b[j] = x * c[2] - y * c[5];
                    row[j] = y;
                }
            }
        }
    }

private:
    AlignedFloatVector _state;
    size_t _range_fft_size;
};

/**
 * @brief FFT-based Zoom FFT / CZT evaluator for contiguous DFT-bin segments.
 *
 * This computes a contiguous subset of a length-@p fft_length DFT or inverse DFT
 * without materializing the full transform. Internally it uses the Bluestein /
 * chirp-z identity and reuses FFTW plans across calls.
 */
class ZoomFFTProcessor {
public:
    enum class Direction { Forward, Backward };

    struct Params {
        size_t input_size = 0;
        size_t fft_length = 0;
        size_t output_start_bin = 0;
        size_t output_size = 0;
        Direction direction = Direction::Forward;
    };

    explicit ZoomFFTProcessor(const Params& params) : _params(params) {
        if (_params.input_size == 0 || _params.fft_length == 0 || _params.output_size == 0) {
            throw std::runtime_error("ZoomFFTProcessor requires non-zero input/output/FFT sizes.");
        }
        if (_params.input_size > _params.fft_length) {
            throw std::runtime_error("ZoomFFTProcessor input_size exceeds fft_length.");
        }
        if (_params.output_start_bin >= _params.fft_length || _params.output_size > _params.fft_length ||
            _params.output_start_bin + _params.output_size > _params.fft_length) {
            throw std::runtime_error("ZoomFFTProcessor output bin range exceeds fft_length.");
        }

        _conv_size = next_power_of_two(_params.input_size + _params.output_size - 1);
        _time_buffer.assign(_conv_size, std::complex<float>(0.0f, 0.0f));
        _freq_buffer.assign(_conv_size, std::complex<float>(0.0f, 0.0f));
        _kernel_fft.assign(_conv_size, std::complex<float>(0.0f, 0.0f));
        _input_chirp.resize(_params.input_size);
        _output_chirp.resize(_params.output_size);

        _forward_plan = fftwf_plan_dft_1d(
            static_cast<int>(_conv_size), reinterpret_cast<fftwf_complex*>(_time_buffer.data()),
            reinterpret_cast<fftwf_complex*>(_freq_buffer.data()), FFTW_FORWARD, FFTW_MEASURE);
        _inverse_plan = fftwf_plan_dft_1d(
            static_cast<int>(_conv_size), reinterpret_cast<fftwf_complex*>(_freq_buffer.data()),
            reinterpret_cast<fftwf_complex*>(_time_buffer.data()), FFTW_BACKWARD, FFTW_MEASURE);

        initialize_kernel();
    }

    ~ZoomFFTProcessor() {
        if (_forward_plan) {
            fftwf_destroy_plan(_forward_plan);
            _forward_plan = nullptr;
        }
        if (_inverse_plan) {
            fftwf_destroy_plan(_inverse_plan);
            _inverse_plan = nullptr;
        }
    }

    ZoomFFTProcessor(const ZoomFFTProcessor&) = delete;
    ZoomFFTProcessor& operator=(const ZoomFFTProcessor&) = delete;

    ZoomFFTProcessor(ZoomFFTProcessor&& other) noexcept
        : _params(other._params), _conv_size(other._conv_size), _forward_plan(other._forward_plan),
          _inverse_plan(other._inverse_plan), _time_buffer(std::move(other._time_buffer)),
          _freq_buffer(std::move(other._freq_buffer)), _kernel_fft(std::move(other._kernel_fft)),
          _input_chirp(std::move(other._input_chirp)), _output_chirp(std::move(other._output_chirp)) {
        other._forward_plan = nullptr;
        other._inverse_plan = nullptr;
        other._conv_size = 0;
    }

    /**
     * @brief Evaluate the configured transform segment for a strided input vector.
     *
     * @param input Pointer to the first complex input sample
     * @param input_stride Stride, in complex samples, between consecutive inputs
     * @param output Pointer to the first complex output sample
     * @param output_stride Stride, in complex samples, between consecutive outputs
     */
    void execute(const std::complex<float>* input, size_t input_stride, std::complex<float>* output,
                 size_t output_stride = 1) {
        if (input == nullptr || output == nullptr) {
            return;
        }

        std::fill(_time_buffer.begin(), _time_buffer.end(), std::complex<float>(0.0f, 0.0f));
        for (size_t n = 0; n < _params.input_size; ++n) {
            _time_buffer[n] = input[n * input_stride] * _input_chirp[n];
        }

        fftwf_execute(_forward_plan);

#pragma omp simd simdlen(16)
        for (size_t i = 0; i < _conv_size; ++i) {
            _freq_buffer[i] *= _kernel_fft[i];
        }

        fftwf_execute(_inverse_plan);

        const float scale = 1.0f / static_cast<float>(_conv_size);
        const size_t output_offset = _params.input_size - 1;
        for (size_t k = 0; k < _params.output_size; ++k) {
            output[k * output_stride] = _time_buffer[output_offset + k] * _output_chirp[k] * scale;
        }
    }

    const Params& params() const { return _params; }

private:
    static size_t next_power_of_two(size_t value) {
        size_t out = 1;
        while (out < value) {
            out <<= 1;
        }
        return out;
    }

    void initialize_kernel() {
        const double sign = (_params.direction == Direction::Forward) ? -1.0 : 1.0;
        const double fft_length = static_cast<double>(_params.fft_length);
        const double start_bin = static_cast<double>(_params.output_start_bin);
        const double two_pi_over_n = (2.0 * M_PI) / fft_length;
        const double pi_over_n = M_PI / fft_length;

        for (size_t n = 0; n < _params.input_size; ++n) {
            const double nd = static_cast<double>(n);
            const double phase = sign * (two_pi_over_n * start_bin * nd + pi_over_n * nd * nd);
            _input_chirp[n] = std::polar(1.0f, static_cast<float>(phase));
        }

        for (size_t k = 0; k < _params.output_size; ++k) {
            const double kd = static_cast<double>(k);
            const double phase = sign * pi_over_n * kd * kd;
            _output_chirp[k] = std::polar(1.0f, static_cast<float>(phase));
        }

        std::fill(_time_buffer.begin(), _time_buffer.end(), std::complex<float>(0.0f, 0.0f));
        for (int64_t diff = -static_cast<int64_t>(_params.input_size) + 1;
             diff <= static_cast<int64_t>(_params.output_size) - 1; ++diff) {
            const size_t idx = static_cast<size_t>(diff + static_cast<int64_t>(_params.input_size) - 1);
            const double delta = static_cast<double>(diff);
            const double phase = -sign * pi_over_n * delta * delta;
            _time_buffer[idx] = std::polar(1.0f, static_cast<float>(phase));
        }

        fftwf_execute(_forward_plan);
        std::copy(_freq_buffer.begin(), _freq_buffer.end(), _kernel_fft.begin());
    }

    Params _params{};
    size_t _conv_size = 0;
    fftwf_plan _forward_plan = nullptr;
    fftwf_plan _inverse_plan = nullptr;
    AlignedVector _time_buffer;
    AlignedVector _freq_buffer;
    AlignedVector _kernel_fft;
    AlignedVector _input_chirp;
    AlignedVector _output_chirp;
};

/**
 * @brief Remove residual common phase from CPU dense bistatic CSI before MTI.
 * Requires a stable LoS path and no relative motion between TX and RX.
 * Doppler is measured relative to that path; echo targets may still move.
 */
class SensingPhaseReference {
public:
    /** @brief Preallocate Hamming weights and per-row unit rotations. */
    SensingPhaseReference(size_t bins, size_t max_rows)
        : _weights(bins), _reference_weights(bins), _rotations(max_rows) {
        for (size_t k = 0; k < bins; ++k) {
            _weights[k] = bins > 1 ? 0.54f - 0.46f * std::cos(2.0 * M_PI * k / (bins - 1)) : 1.0f;
            _weight_sum += _weights[k];
        }
        set_user_delay_offset(0.0f);
    }

    /** @brief Follow a known display shift when measuring the LoS reference.
     * The channel output retains the ramp, so ALGN still moves displayed delay.
     * @return False for non-finite shifts or an empty reference geometry.
     */
    bool set_user_delay_offset(float samples) {
        if (!finite(samples) || _weights.empty())
            return false;
        const double delay = std::remainder(double(samples), double(_weights.size()));
        for (size_t k = 0; k < _weights.size(); ++k) {
            const double bin = double(k) - double(_weights.size() / 2);
            const double phase = -2.0 * M_PI * bin * delay / _weights.size();
            _reference_weights[k] = _weights[k] * std::polar(1.0f, static_cast<float>(phase));
        }
        return true;
    }

    /** @brief Validate the whole batch, then apply phase-only correction in place.
     * No allocation; a rejected batch is unchanged. row_stride includes padding.
     * @param weakest_coherence Minimum reference coherence inspected in this batch.
     * @return True when every row has a finite, sufficiently coherent reference.
     */
    bool apply(std::complex<float>* data, size_t rows, size_t row_stride, float min_coherence,
               float& weakest_coherence) {
        weakest_coherence = 0.0f;
        if (!data || rows == 0 || rows > _rotations.size() || _weights.empty() ||
            row_stride < _weights.size() || !finite(min_coherence) || min_coherence <= 0.0f ||
            min_coherence > 1.0f)
            return false;
        weakest_coherence = 1.0f;
        for (size_t m = 0; m < rows; ++m) {
            const auto* row = data + m * row_stride;
            double re = 0.0, im = 0.0, power = 0.0;
            for (size_t k = 0; k < _weights.size(); ++k) {
                if (!finite(row[k].real()) || !finite(row[k].imag())) {
                    weakest_coherence = 0.0f;
                    return false;
                }
                const double r = row[k].real(), i = row[k].imag(), w = _weights[k];
                const double wr = _reference_weights[k].real(), wi = _reference_weights[k].imag();
                re += wr * r - wi * i;
                im += wr * i + wi * r;
                power += w * (r * r + i * i);
            }
            const double reference_power = re * re + im * im;
            const float coherence = power > 1e-20 * _weight_sum
                                        ? static_cast<float>(reference_power / (_weight_sum * power))
                                        : 0.0f;
            weakest_coherence = std::min(weakest_coherence, coherence);
            if (coherence < min_coherence)
                return false;
            const double scale = 1.0 / std::sqrt(reference_power);
            _rotations[m] = {static_cast<float>(re * scale), static_cast<float>(-im * scale)};
        }
        for (size_t m = 0; m < rows; ++m) {
            auto* row = data + m * row_stride;
            const float cr = _rotations[m].real(), ci = _rotations[m].imag();
#pragma omp simd
            for (size_t k = 0; k < _weights.size(); ++k) {
                const float re = row[k].real(), im = row[k].imag();
                row[k] = {re * cr - im * ci, re * ci + im * cr};
            }
        }
        return true;
    }

private:
    // The CPU UE uses -ffast-math; std::isfinite may be optimized away.
    static bool finite(float value) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & 0x7f800000u) != 0x7f800000u;
    }
    AlignedFloatVector _weights;
    AlignedVector _reference_weights;
    AlignedVector _rotations;
    double _weight_sum = 0.0;
};

class SensingProcessor {
public:
    struct Params {
        size_t fft_size;
        size_t range_fft_size;
        size_t doppler_fft_size;
        size_t sensing_symbol_num;
    };

private:
    Params _params;
    fftwf_plan _range_ifft_plan = nullptr;
    fftwf_plan _doppler_fft_plan = nullptr;
    AlignedVector _channel_buffer;
    MTIFilter _mti_filter;

public:
    explicit SensingProcessor(const Params& params)
        : _params(params),
          _channel_buffer(params.range_fft_size * params.doppler_fft_size, std::complex<float>(0.0f, 0.0f)),
          _mti_filter(params.range_fft_size) {
        // Create batch Range IFFT plan
        const int fft_size_int = static_cast<int>(params.range_fft_size);
        const int doppler_fft_size_int = static_cast<int>(params.doppler_fft_size);

        _range_ifft_plan = fftwf_plan_many_dft(1,                    // rank
                                               &fft_size_int,        // n (FFT size)
                                               doppler_fft_size_int, // howmany (number of symbols)
                                               reinterpret_cast<fftwf_complex*>(_channel_buffer.data()),
                                               nullptr,      // inembed (contiguous)
                                               1,            // istride
                                               fft_size_int, // idist (distance between FFTs)
                                               reinterpret_cast<fftwf_complex*>(_channel_buffer.data()),
                                               nullptr,       // onembed
                                               1,             // ostride
                                               fft_size_int,  // odist
                                               FFTW_BACKWARD, // sign (IFFT)
                                               FFTW_MEASURE);

        // Create Doppler FFT plan
        _doppler_fft_plan = fftwf_plan_many_dft(1,                     // rank
                                                &doppler_fft_size_int, // n (number of symbols)
                                                fft_size_int,          // howmany (number of subcarriers)
                                                reinterpret_cast<fftwf_complex*>(_channel_buffer.data()),
                                                nullptr,      // inembed
                                                fft_size_int, // istride (stride between symbols)
                                                1,            // idist (distance between subcarriers)
                                                reinterpret_cast<fftwf_complex*>(_channel_buffer.data()),
                                                nullptr,      // onembed
                                                fft_size_int, // ostride
                                                1,            // odist
                                                FFTW_FORWARD, // sign (FFT)
                                                FFTW_MEASURE);
    }

    ~SensingProcessor() {
        if (_range_ifft_plan)
            fftwf_destroy_plan(_range_ifft_plan);
        if (_doppler_fft_plan)
            fftwf_destroy_plan(_doppler_fft_plan);
    }

    // Non-copyable due to FFTW plans
    SensingProcessor(const SensingProcessor&) = delete;
    SensingProcessor& operator=(const SensingProcessor&) = delete;

    // Move constructible
    SensingProcessor(SensingProcessor&& other) noexcept
        : _params(other._params), _range_ifft_plan(other._range_ifft_plan),
          _doppler_fft_plan(other._doppler_fft_plan), _channel_buffer(std::move(other._channel_buffer)) {
        other._range_ifft_plan = nullptr;
        other._doppler_fft_plan = nullptr;
    }

    /**
     * @brief Get the internal channel buffer for external data input.
     */
    AlignedVector& channel_buffer() { return _channel_buffer; }
    const AlignedVector& channel_buffer() const { return _channel_buffer; }

    /**
     * @brief Execute Range IFFT on internal channel buffer.
     */
    void execute_range_ifft() { fftwf_execute(_range_ifft_plan); }

    /**
     * @brief Execute Doppler FFT on internal channel buffer.
     */
    void execute_doppler_fft() { fftwf_execute(_doppler_fft_plan); }

    /**
     * @brief Clear the channel buffer to zeros.
     */
    void clear_channel_buffer() {
        _channel_buffer.assign(_params.range_fft_size * _params.doppler_fft_size,
                               std::complex<float>(0.0f, 0.0f));
    }

    /** @brief Clear channel and MTI history when the input timeline restarts. */
    void reset_history() {
        clear_channel_buffer();
        _mti_filter.reset();
    }

    /**
     * @brief Copy frequency-domain symbols directly to internal channel buffer.
     * Used by UE where symbols are already in frequency domain.
     *
     * @param rx_symbols Vector of frequency-domain symbols to copy
     */
    void copy_symbols_to_buffer(const std::vector<AlignedVector>& rx_symbols, size_t symbol_count = 0) {
        size_t num_symbols = symbol_count > 0 ? symbol_count : rx_symbols.size();
        num_symbols = std::min(num_symbols, std::min(rx_symbols.size(), _params.sensing_symbol_num));
        for (size_t i = 0; i < num_symbols; ++i) {
            auto* dest = _channel_buffer.data() + i * _params.range_fft_size;
            std::copy(rx_symbols[i].begin(), rx_symbols[i].end(), dest);
            if (_params.range_fft_size > _params.fft_size) {
                std::fill(dest + _params.fft_size, dest + _params.range_fft_size,
                          std::complex<float>(0.0f, 0.0f));
            }
        }
    }

    /**
     * @brief Copy a single FFT output to the internal channel buffer at specified index.
     * Used by BS where FFT is executed externally per symbol.
     *
     * @param symbol_idx Index of the symbol in the buffer
     * @param fft_output FFT output data to copy
     */
    void copy_fft_result_to_buffer(size_t symbol_idx, const AlignedVector& fft_output) {
        if (symbol_idx >= _params.doppler_fft_size)
            return;
        auto* dest = _channel_buffer.data() + symbol_idx * _params.range_fft_size;
        std::copy(fft_output.begin(), fft_output.end(), dest);
        if (_params.range_fft_size > _params.fft_size) {
            std::fill(dest + _params.fft_size, dest + _params.range_fft_size,
                      std::complex<float>(0.0f, 0.0f));
        }
    }

    /** @brief Update only the slow-time filter for the next frame. */
    void configure_mti(const RdMti& design) { _mti_filter.configure(design); }

    /**
     * @brief Apply MTI filter to the internal channel buffer.
     *
     * @param enabled Whether to enable MTI filtering. If false, does nothing.
     */
    void apply_mti(bool enabled, size_t symbol_count = 0) {
        if (enabled) {
            const size_t num_symbols = (symbol_count > 0) ? std::min(symbol_count, _params.sensing_symbol_num)
                                                          : _params.sensing_symbol_num;
            _mti_filter.apply(_channel_buffer, _params.fft_size, num_symbols);
        }
    }

    /** @brief Least-squares sensing channel on one RE, with zero output for an unexcited carrier. */
    static std::complex<float> estimate_sensing_bin(std::complex<float> rx, std::complex<float> tx) {
        const float power = std::norm(tx);
        if (power == 0.0f)
            return {};
        const float scale = 1.0f / power;
        return {(rx.real() * tx.real() + rx.imag() * tx.imag()) * scale,
                (rx.imag() * tx.real() - rx.real() * tx.imag()) * scale};
    }

    /** @brief LS and FFT shift for one row shared by dense RD and DD before calibration or MTI. */
    static void estimate_shifted_row(std::complex<float>* __restrict__ ch_data,
                                     const std::complex<float>* __restrict__ tx_data, size_t fft_size) {
        const size_t half_size = fft_size / 2;
        if (fft_size % 2 == 0) {
#pragma omp simd simdlen(16)
            for (size_t k = 0; k < half_size; ++k) {
                const auto first = estimate_sensing_bin(ch_data[k], tx_data[k]);
                ch_data[k] = estimate_sensing_bin(ch_data[k + half_size], tx_data[k + half_size]);
                ch_data[k + half_size] = first;
            }
        } else {
            // A regular compact mask may select an odd number of subcarriers.
#pragma omp simd simdlen(16)
            for (size_t k = 0; k < fft_size; ++k)
                ch_data[k] = estimate_sensing_bin(ch_data[k], tx_data[k]);
            std::rotate(ch_data, ch_data + fft_size - half_size, ch_data + fft_size);
        }
    }

    /** @brief Estimate Y conj(X) / |X|² on each occupied RE and FFT-shift the result in place. */
    void channel_estimate_with_shift(const std::vector<AlignedVector>& tx_symbols, size_t symbol_count = 0) {
        const size_t fft_size = _params.fft_size;

        size_t num_symbols = symbol_count > 0 ? symbol_count : tx_symbols.size();
        num_symbols = std::min(num_symbols, std::min(tx_symbols.size(), _params.sensing_symbol_num));
        for (size_t i = 0; i < num_symbols; ++i) {
            auto* __restrict__ ch_data = _channel_buffer.data() + i * _params.range_fft_size;
            const auto* __restrict__ tx_data = tx_symbols[i].data();

            estimate_shifted_row(ch_data, tx_data, fft_size);
            if (_params.range_fft_size > fft_size) {
                std::fill(ch_data + fft_size, ch_data + _params.range_fft_size,
                          std::complex<float>(0.0f, 0.0f));
            }
        }
    }

    /**
     * @brief Apply range and Doppler windows to channel buffer.
     */
    void apply_windows(AlignedVector& buffer, const AlignedFloatVector& range_window,
                       const AlignedFloatVector& doppler_window, size_t symbol_count = 0) {
        const size_t num_symbols = (symbol_count > 0) ? std::min(symbol_count, _params.sensing_symbol_num)
                                                      : _params.sensing_symbol_num;
        // Fuse range and Doppler windows into a single contiguous per-symbol pass.
        // The Doppler weight is constant across a symbol row (broadcast scalar), so
        // symbol_data[j] *= range_window[j] * doppler_window[i] yields the same product
        // as the previous two passes while avoiding the strided Doppler access (which
        // walked the buffer with stride range_fft_size, i.e. a gather) and halving the
        // buffer traffic.
        for (size_t i = 0; i < num_symbols; ++i) {
            auto* __restrict__ symbol_data = buffer.data() + i * _params.range_fft_size;
            const float dw = doppler_window[i];
#pragma omp simd simdlen(16) aligned(symbol_data : 64)
            for (size_t j = 0; j < _params.fft_size; ++j) {
                symbol_data[j] *= range_window[j] * dw;
            }
        }
    }

    const Params& params() const { return _params; }
};

class MicroDopplerState {
public:
    static constexpr size_t kBufferLength = 5000;
    static constexpr size_t kWindowLength = 256;
    static constexpr size_t kOverlap = 192;
    static constexpr size_t kStep = kWindowLength - kOverlap;
    static constexpr size_t kFftSize = 256;

    static constexpr std::array<size_t, 4> kSizes{256, 512, 1024, 2048};

    explicit MicroDopplerState(size_t buffer_length = kBufferLength)
        : _buffer_length(buffer_length), _ring(buffer_length, std::complex<float>(0.0f, 0.0f)),
          _window(kWindowLength), _fft_in(kSizes.back()), _fft_out(kSizes.back()) {
        WindowGenerator::generate_hamming(_window, kWindowLength);
        // Plan once before workers start. All sizes share the same aligned buffers.
        for (size_t i = 0; i < kSizes.size(); ++i) {
            _plans[i].reset(fftwf_plan_dft_1d(
                static_cast<int>(kSizes[i]), reinterpret_cast<fftwf_complex*>(_fft_in.data()),
                reinterpret_cast<fftwf_complex*>(_fft_out.data()), FFTW_FORWARD, FFTW_ESTIMATE));
            if (!_plans[i])
                throw std::runtime_error("Cannot plan micro-Doppler FFT");
        }
    }

    /** @brief Select the zero-padded STFT length without resetting slow-time history. */
    void set_fft_size(size_t size) {
        const auto it = std::find(kSizes.begin(), kSizes.end(), size);
        if (it != kSizes.end())
            _index = static_cast<size_t>(it - kSizes.begin());
    }

    MicroDopplerState(const MicroDopplerState&) = delete;
    MicroDopplerState& operator=(const MicroDopplerState&) = delete;

    MicroDopplerState(MicroDopplerState&&) noexcept = default;

    void clear() {
        _write_pos = 0;
        _size = 0;
        std::fill(_ring.begin(), _ring.end(), std::complex<float>(0.0f, 0.0f));
    }

    size_t size() const { return _size; }

    void append_samples(const std::complex<float>* samples, size_t count) {
        if (samples == nullptr || count == 0 || _ring.empty()) {
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            _ring[_write_pos] = samples[i];
            _write_pos = (_write_pos + 1) % _buffer_length;
            if (_size < _buffer_length) {
                ++_size;
            }
        }
    }

    bool compute_spectrum(std::vector<float>& out_spectrum, uint32_t& out_rows, uint32_t& out_cols,
                          std::array<float, 4>& out_extent) {
        out_spectrum.clear();
        out_rows = 0;
        out_cols = 0;
        out_extent = {0.0f, 0.0f, 0.0f, 0.0f};
        const auto fft_size = kSizes[_index];
        if (_size < kWindowLength || !_plans[_index]) {
            return false;
        }

        _signal_scratch.resize(_size);
        const size_t start = (_size == _buffer_length) ? _write_pos : 0;
        for (size_t i = 0; i < _size; ++i) {
            _signal_scratch[i] = _ring[(start + i) % _buffer_length];
        }

        const size_t n_frames = 1 + (_size - kWindowLength) / kStep;
        if (n_frames == 0) {
            return false;
        }

        out_rows = static_cast<uint32_t>(fft_size);
        out_cols = static_cast<uint32_t>(n_frames);
        out_spectrum.assign(fft_size * n_frames, 0.0f);

        const size_t half_fft = fft_size / 2;
        for (size_t frame_idx = 0; frame_idx < n_frames; ++frame_idx) {
            const size_t start_idx = frame_idx * kStep;
            std::fill(_fft_in.begin() + kWindowLength, _fft_in.begin() + fft_size,
                      std::complex<float>(0.0f, 0.0f));
#pragma omp simd simdlen(16)
            for (size_t i = 0; i < kWindowLength; ++i) {
                _fft_in[i] = _signal_scratch[start_idx + i] * _window[i];
            }
            fftwf_execute(_plans[_index].get());

            for (size_t row = 0; row < fft_size; ++row) {
                const size_t shifted_row = (row + half_fft) % fft_size;
                out_spectrum[row * n_frames + frame_idx] =
                    20.0f * std::log10(std::abs(_fft_out[shifted_row]) + 1e-12f);
            }
        }

        const float x0 = 0.0f;
        const float x1 = (n_frames > 1) ? static_cast<float>((n_frames - 1) * kStep) : 1.0f;
        const float y0 = -0.5f;
        const float y1 = (static_cast<float>(half_fft) - 1.0f) / static_cast<float>(fft_size);
        out_extent = {x0, x1, y0, y1};
        return true;
    }

private:
    size_t _buffer_length = kBufferLength;
    std::vector<std::complex<float>> _ring;
    size_t _write_pos = 0;
    size_t _size = 0;
    AlignedFloatVector _window;
    AlignedVector _fft_in;
    AlignedVector _fft_out;
    std::vector<std::complex<float>> _signal_scratch;
    struct PlanDeleter {
        void operator()(fftwf_plan p) const { fftwf_destroy_plan(p); }
    };
    std::array<std::unique_ptr<std::remove_pointer_t<fftwf_plan>, PlanDeleter>, kSizes.size()> _plans;
    size_t _index = 0;
};

inline void compute_shifted_magnitude_db(const std::complex<float>* rd_data, size_t rows, size_t cols,
                                         AlignedFloatVector& out_db) {
    out_db.resize(rows * cols);
    if (rd_data == nullptr || rows == 0 || cols == 0) {
        return;
    }
    const size_t half_rows = rows / 2;
    for (size_t row = 0; row < rows; ++row) {
        const size_t shifted_row = (row + half_rows) % rows;
        const auto* __restrict__ src = rd_data + shifted_row * cols;
        auto* __restrict__ dst = out_db.data() + row * cols;
#pragma omp simd simdlen(16)
        for (size_t col = 0; col < cols; ++col) {
            const float re = src[col].real();
            const float im = src[col].imag();
            dst[col] = 10.0f * std::log10(re * re + im * im + 1e-24f);
        }
    }
}

inline void extract_range_bin_trace(const std::complex<float>* range_time_rows, size_t num_symbols,
                                    size_t stride, size_t range_bin, AlignedVector& out_trace) {
    out_trace.resize(num_symbols);
    if (range_time_rows == nullptr || stride == 0) {
        return;
    }
    // No omp simd: strided (stride=range_fft_size) gather; scalar is equal-or-faster.
    for (size_t row = 0; row < num_symbols; ++row) {
        out_trace[row] = range_time_rows[row * stride + range_bin];
    }
}

inline void run_ca_cfar_2d_full(const AlignedFloatVector& rd_db, size_t rows, size_t cols,
                                const SensingCfarParams& params,
                                std::vector<SensingDetectionPoint>& out_points, uint32_t& raw_hits,
                                uint32_t& shown_hits, SensingCfarStats& out_stats) {
    out_points.clear();
    raw_hits = 0;
    shown_hits = 0;
    out_stats = SensingCfarStats{};
    out_stats.power_min_db = params.min_power_db;

    if (!params.enabled || rows == 0 || cols == 0) {
        return;
    }

    const int td = std::max(0, params.train_doppler);
    const int tr = std::max(0, params.train_range);
    const int gd = std::max(0, params.guard_doppler);
    const int gr = std::max(0, params.guard_range);
    const int outer_h = td + gd;
    const int outer_w = tr + gr;
    if (rows <= static_cast<size_t>(2 * outer_h) || cols <= static_cast<size_t>(2 * outer_w)) {
        return;
    }

    const double alpha = std::max(1e-12, std::pow(10.0, static_cast<double>(params.alpha_db) / 10.0));
    const double eps = 1e-12;
    std::vector<double> power(rows * cols, 0.0);
#pragma omp simd simdlen(16)
    for (size_t idx = 0; idx < rd_db.size(); ++idx) {
        power[idx] = std::pow(10.0, static_cast<double>(rd_db[idx]) / 10.0);
    }

    std::vector<double> integral((rows + 1) * (cols + 1), 0.0);
    for (size_t row = 0; row < rows; ++row) {
        double row_accum = 0.0;
        const size_t row_offset = row * cols;
        for (size_t col = 0; col < cols; ++col) {
            row_accum += power[row_offset + col];
            integral[(row + 1) * (cols + 1) + (col + 1)] = integral[row * (cols + 1) + (col + 1)] + row_accum;
        }
    }

    auto rect_sum = [&](int top, int left, int bottom, int right) -> double {
        const size_t top_u = static_cast<size_t>(top);
        const size_t left_u = static_cast<size_t>(left);
        const size_t bottom_u = static_cast<size_t>(bottom + 1);
        const size_t right_u = static_cast<size_t>(right + 1);
        return integral[bottom_u * (cols + 1) + right_u] - integral[top_u * (cols + 1) + right_u] -
               integral[bottom_u * (cols + 1) + left_u] + integral[top_u * (cols + 1) + left_u];
    };

    const int outer_cells = (2 * outer_h + 1) * (2 * outer_w + 1);
    const int guard_cells = (2 * gd + 1) * (2 * gr + 1);
    const int training_cells = std::max(1, outer_cells - guard_cells);
    const int center_row = static_cast<int>(rows / 2);

    double noise_min = std::numeric_limits<double>::infinity();
    double noise_max = 0.0;
    double thresh_min = std::numeric_limits<double>::infinity();
    double thresh_max = 0.0;
    uint32_t invalid_cells = 0;
    uint32_t nonfinite_cells = 0;
    uint32_t nonpositive_cells = 0;

    struct RankedPoint {
        float value_db = 0.0f;
        SensingDetectionPoint point;
    };
    std::vector<RankedPoint> ranked_points;

    for (int row = outer_h; row < static_cast<int>(rows) - outer_h; ++row) {
        for (int col = outer_w; col < static_cast<int>(cols) - outer_w; ++col) {
            if (params.min_range_bin > 0 && col < params.min_range_bin) {
                continue;
            }
            if (params.dc_exclusion_bins > 0 && std::abs(row - center_row) <= params.dc_exclusion_bins) {
                continue;
            }

            const double outer_sum = rect_sum(row - outer_h, col - outer_w, row + outer_h, col + outer_w);
            const double guard_sum = rect_sum(row - gd, col - gr, row + gd, col + gr);
            const double noise_mean = (outer_sum - guard_sum) / static_cast<double>(training_cells);
            const double cut_power = power[static_cast<size_t>(row) * cols + static_cast<size_t>(col)];
            const bool finite = std::isfinite(noise_mean) && std::isfinite(cut_power);
            const bool positive = noise_mean > eps;
            if (!finite) {
                ++nonfinite_cells;
                ++invalid_cells;
                continue;
            }
            if (!positive) {
                ++nonpositive_cells;
                ++invalid_cells;
                continue;
            }

            const double threshold = alpha * noise_mean;
            noise_min = std::min(noise_min, noise_mean);
            noise_max = std::max(noise_max, noise_mean);
            thresh_min = std::min(thresh_min, threshold);
            thresh_max = std::max(thresh_max, threshold);

            const float value_db = rd_db[static_cast<size_t>(row) * cols + static_cast<size_t>(col)];
            if (value_db < params.min_power_db || cut_power <= threshold) {
                continue;
            }

            RankedPoint ranked{};
            ranked.value_db = value_db;
            ranked.point.doppler_idx = row;
            ranked.point.range_idx = col;
            ranked_points.push_back(ranked);
        }
    }

    raw_hits = static_cast<uint32_t>(ranked_points.size());
    std::sort(ranked_points.begin(), ranked_points.end(),
              [](const RankedPoint& lhs, const RankedPoint& rhs) { return lhs.value_db > rhs.value_db; });
    if (ranked_points.size() > static_cast<size_t>(std::max(1, params.max_points))) {
        ranked_points.resize(static_cast<size_t>(std::max(1, params.max_points)));
    }

    shown_hits = static_cast<uint32_t>(ranked_points.size());
    out_points.reserve(ranked_points.size());
    for (const auto& ranked : ranked_points) {
        out_points.push_back(ranked.point);
    }

    if (!std::isfinite(noise_min)) {
        noise_min = 0.0;
    }
    if (!std::isfinite(thresh_min)) {
        thresh_min = 0.0;
    }
    out_stats.noise_min = static_cast<float>(noise_min);
    out_stats.noise_max = static_cast<float>(noise_max);
    out_stats.thresh_min = static_cast<float>(thresh_min);
    out_stats.thresh_max = static_cast<float>(thresh_max);
    out_stats.invalid_cells = invalid_cells;
    out_stats.nonfinite_cells = nonfinite_cells;
    out_stats.nonpositive_cells = nonpositive_cells;
    out_stats.power_min_db = params.min_power_db;
}

inline void run_os_cfar_2d_full(const AlignedFloatVector& rd_db, size_t rows, size_t cols,
                                const SensingCfarParams& params,
                                std::vector<SensingDetectionPoint>& out_points, uint32_t& raw_hits,
                                uint32_t& shown_hits, SensingCfarStats& out_stats) {
    out_points.clear();
    raw_hits = 0;
    shown_hits = 0;
    out_stats = SensingCfarStats{};
    out_stats.power_min_db = params.min_power_db;

    if (!params.enabled || rows == 0 || cols == 0) {
        return;
    }

    const int td = std::max(0, params.train_doppler);
    const int tr = std::max(0, params.train_range);
    const int gd = std::max(0, params.guard_doppler);
    const int gr = std::max(0, params.guard_range);
    const int outer_h = td + gd;
    const int outer_w = tr + gr;
    if (rows <= static_cast<size_t>(2 * outer_h) || cols <= static_cast<size_t>(2 * outer_w)) {
        return;
    }

    const double alpha = std::max(1e-12, std::pow(10.0, static_cast<double>(params.alpha_db) / 10.0));
    const double eps = 1e-12;
    std::vector<double> power(rows * cols, 0.0);
#pragma omp simd simdlen(16)
    for (size_t idx = 0; idx < rd_db.size(); ++idx) {
        power[idx] = std::pow(10.0, static_cast<double>(rd_db[idx]) / 10.0);
    }

    struct WindowOffset {
        int row = 0;
        int col = 0;
    };
    std::vector<WindowOffset> training_offsets;
    training_offsets.reserve(static_cast<size_t>((2 * outer_h + 1) * (2 * outer_w + 1)));
    for (int row = -outer_h; row <= outer_h; ++row) {
        for (int col = -outer_w; col <= outer_w; ++col) {
            if (std::abs(row) <= gd && std::abs(col) <= gr) {
                continue;
            }
            training_offsets.push_back(WindowOffset{row, col});
        }
    }
    const int training_cells = static_cast<int>(training_offsets.size());
    if (training_cells <= 0) {
        return;
    }

    const double clamped_rank = std::clamp(static_cast<double>(params.os_rank_percent), 0.0, 100.0);
    const size_t rank_index =
        static_cast<size_t>(std::llround((clamped_rank / 100.0) * static_cast<double>(training_cells - 1)));
    const int center_row = static_cast<int>(rows / 2);

    struct CandidatePoint {
        float value_db = 0.0f;
        int row = 0;
        int col = 0;
    };
    std::vector<CandidatePoint> candidates;
    candidates.reserve((rows - static_cast<size_t>(2 * outer_h)) * (cols - static_cast<size_t>(2 * outer_w)));
    for (int row = outer_h; row < static_cast<int>(rows) - outer_h; ++row) {
        if (params.dc_exclusion_bins > 0 && std::abs(row - center_row) <= params.dc_exclusion_bins) {
            continue;
        }
        for (int col = outer_w; col < static_cast<int>(cols) - outer_w; ++col) {
            if (params.min_range_bin > 0 && col < params.min_range_bin) {
                continue;
            }
            candidates.push_back(
                CandidatePoint{rd_db[static_cast<size_t>(row) * cols + static_cast<size_t>(col)], row, col});
        }
    }
    if (candidates.empty()) {
        return;
    }

    const size_t candidate_limit = std::min<size_t>(
        candidates.size(),
        std::max<size_t>(static_cast<size_t>(std::max(1, params.max_points)) * static_cast<size_t>(32),
                         static_cast<size_t>(1024)));
    auto candidate_desc = [](const CandidatePoint& lhs, const CandidatePoint& rhs) {
        return lhs.value_db > rhs.value_db;
    };
    std::partial_sort(candidates.begin(), candidates.begin() + candidate_limit, candidates.end(),
                      candidate_desc);
    candidates.resize(candidate_limit);

    const int active_rows = static_cast<int>(rows) - 2 * outer_h;
    const int active_cols = static_cast<int>(cols) - 2 * outer_w;
    std::vector<uint8_t> suppressed(static_cast<size_t>(active_rows) * static_cast<size_t>(active_cols), 0);
    const int suppress_d = std::max(0, params.os_suppress_doppler);
    const int suppress_r = std::max(0, params.os_suppress_range);
    double noise_min = std::numeric_limits<double>::infinity();
    double noise_max = 0.0;
    double thresh_min = std::numeric_limits<double>::infinity();
    double thresh_max = 0.0;
    uint32_t invalid_cells = 0;
    uint32_t nonfinite_cells = 0;
    uint32_t nonpositive_cells = 0;

    struct RankedPoint {
        float value_db = 0.0f;
        SensingDetectionPoint point;
    };
    std::vector<RankedPoint> ranked_points;
    ranked_points.reserve(candidate_limit);
    std::vector<double> training_values;
    training_values.reserve(static_cast<size_t>(training_cells));

    for (const auto& candidate : candidates) {
        const int local_row = candidate.row - outer_h;
        const int local_col = candidate.col - outer_w;
        if (suppressed[static_cast<size_t>(local_row) * static_cast<size_t>(active_cols) +
                       static_cast<size_t>(local_col)] != 0) {
            continue;
        }

        const float cut_db = candidate.value_db;
        if (!std::isfinite(cut_db) || cut_db < params.min_power_db) {
            continue;
        }

        training_values.clear();
        for (const auto& offset : training_offsets) {
            const double value = power[static_cast<size_t>(candidate.row + offset.row) * cols +
                                       static_cast<size_t>(candidate.col + offset.col)];
            if (std::isfinite(value)) {
                training_values.push_back(value);
            }
        }
        if (training_values.empty()) {
            ++nonfinite_cells;
            ++invalid_cells;
            continue;
        }

        const size_t local_rank_index = std::min(rank_index, training_values.size() - 1);
        std::nth_element(training_values.begin(),
                         training_values.begin() + static_cast<std::ptrdiff_t>(local_rank_index),
                         training_values.end());
        const double noise_order = training_values[local_rank_index];
        if (!std::isfinite(noise_order)) {
            ++nonfinite_cells;
            ++invalid_cells;
            continue;
        }
        if (noise_order <= eps) {
            ++nonpositive_cells;
            ++invalid_cells;
            continue;
        }

        const double threshold = alpha * noise_order;
        noise_min = std::min(noise_min, noise_order);
        noise_max = std::max(noise_max, noise_order);
        thresh_min = std::min(thresh_min, threshold);
        thresh_max = std::max(thresh_max, threshold);

        const double cut_power =
            power[static_cast<size_t>(candidate.row) * cols + static_cast<size_t>(candidate.col)];
        if (cut_power <= threshold) {
            continue;
        }

        RankedPoint ranked{};
        ranked.value_db = cut_db;
        ranked.point.doppler_idx = candidate.row;
        ranked.point.range_idx = candidate.col;
        ranked_points.push_back(ranked);

        const int lo_r = std::max(0, local_row - suppress_d);
        const int hi_r = std::min(active_rows, local_row + suppress_d + 1);
        const int lo_c = std::max(0, local_col - suppress_r);
        const int hi_c = std::min(active_cols, local_col + suppress_r + 1);
        for (int row = lo_r; row < hi_r; ++row) {
            auto* suppress_row =
                suppressed.data() + static_cast<size_t>(row) * static_cast<size_t>(active_cols);
            std::fill(suppress_row + static_cast<size_t>(lo_c), suppress_row + static_cast<size_t>(hi_c),
                      static_cast<uint8_t>(1));
        }
    }

    raw_hits = static_cast<uint32_t>(ranked_points.size());
    if (ranked_points.size() > static_cast<size_t>(std::max(1, params.max_points))) {
        ranked_points.resize(static_cast<size_t>(std::max(1, params.max_points)));
    }

    shown_hits = static_cast<uint32_t>(ranked_points.size());
    out_points.reserve(ranked_points.size());
    for (const auto& ranked : ranked_points) {
        out_points.push_back(ranked.point);
    }

    if (!std::isfinite(noise_min)) {
        noise_min = 0.0;
    }
    if (!std::isfinite(thresh_min)) {
        thresh_min = 0.0;
    }
    out_stats.noise_min = static_cast<float>(noise_min);
    out_stats.noise_max = static_cast<float>(noise_max);
    out_stats.thresh_min = static_cast<float>(thresh_min);
    out_stats.thresh_max = static_cast<float>(thresh_max);
    out_stats.invalid_cells = invalid_cells;
    out_stats.nonfinite_cells = nonfinite_cells;
    out_stats.nonpositive_cells = nonpositive_cells;
    out_stats.power_min_db = params.min_power_db;
}

inline std::vector<SensingCluster> cluster_detected_targets(const std::vector<SensingDetectionPoint>& points,
                                                            const AlignedFloatVector& rd_db, size_t rows,
                                                            size_t cols, int doppler_gap = 2,
                                                            int range_gap = 2) {
    if (points.empty() || rd_db.empty() || rows == 0 || cols == 0) {
        return {};
    }

    std::vector<uint8_t> visited(points.size(), 0);
    std::vector<SensingCluster> clusters;
    clusters.reserve(points.size());

    auto rd_value = [&](int row, int col) -> float {
        if (row < 0 || col < 0 || row >= static_cast<int>(rows) || col >= static_cast<int>(cols)) {
            return -std::numeric_limits<float>::infinity();
        }
        return rd_db[static_cast<size_t>(row) * cols + static_cast<size_t>(col)];
    };

    for (size_t seed_idx = 0; seed_idx < points.size(); ++seed_idx) {
        if (visited[seed_idx]) {
            continue;
        }

        std::vector<size_t> queue;
        std::vector<size_t> cluster_indices;
        queue.push_back(seed_idx);
        visited[seed_idx] = 1;
        while (!queue.empty()) {
            const size_t cur_idx = queue.back();
            queue.pop_back();
            cluster_indices.push_back(cur_idx);
            const int cur_d = points[cur_idx].doppler_idx;
            const int cur_r = points[cur_idx].range_idx;

            for (size_t nbr_idx = 0; nbr_idx < points.size(); ++nbr_idx) {
                if (visited[nbr_idx]) {
                    continue;
                }
                if (std::abs(points[nbr_idx].doppler_idx - cur_d) <= doppler_gap &&
                    std::abs(points[nbr_idx].range_idx - cur_r) <= range_gap) {
                    visited[nbr_idx] = 1;
                    queue.push_back(nbr_idx);
                }
            }
        }

        if (cluster_indices.empty()) {
            continue;
        }

        size_t peak_local_idx = 0;
        float peak_strength = -std::numeric_limits<float>::infinity();
        double weight_sum = 0.0;
        double centroid_d = 0.0;
        double centroid_r = 0.0;
        for (size_t i = 0; i < cluster_indices.size(); ++i) {
            const auto& point = points[cluster_indices[i]];
            const float value_db = rd_value(point.doppler_idx, point.range_idx);
            if (value_db > peak_strength) {
                peak_strength = value_db;
                peak_local_idx = i;
            }
            const double weight = std::pow(10.0, static_cast<double>(value_db) / 20.0);
            weight_sum += weight;
            centroid_d += static_cast<double>(point.doppler_idx) * weight;
            centroid_r += static_cast<double>(point.range_idx) * weight;
        }

        SensingCluster cluster{};
        const auto& peak_point = points[cluster_indices[peak_local_idx]];
        cluster.peak_doppler_idx = peak_point.doppler_idx;
        cluster.peak_range_idx = peak_point.range_idx;
        cluster.peak_strength_db = peak_strength;
        cluster.cluster_size = static_cast<uint32_t>(cluster_indices.size());
        if (weight_sum > 0.0) {
            cluster.centroid_doppler_idx = static_cast<float>(centroid_d / weight_sum);
            cluster.centroid_range_idx = static_cast<float>(centroid_r / weight_sum);
        } else {
            cluster.centroid_doppler_idx = static_cast<float>(peak_point.doppler_idx);
            cluster.centroid_range_idx = static_cast<float>(peak_point.range_idx);
        }
        clusters.push_back(cluster);
    }

    std::sort(clusters.begin(), clusters.end(), [](const SensingCluster& lhs, const SensingCluster& rhs) {
        return lhs.peak_strength_db > rhs.peak_strength_db;
    });
    return clusters;
}

#endif // OPENISAC_SENSING_SENSINGDSP_HPP
