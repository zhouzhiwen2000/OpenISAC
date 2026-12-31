#ifndef OPENISAC_DSP_OFDM_HPP
#define OPENISAC_DSP_OFDM_HPP

#include <complex>
#include <vector>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <fftw3.h>
#include "config/FrameLayout.hpp"
#include "runtime/Frames.hpp"
#include "dsp/SignalMetrics.hpp"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440
#endif

/**
 * @brief Check if a float is NaN using bit manipulation.
 * Compatible with -ffast-math compiler flag.
 */
inline bool isNaN(float x) {
    uint32_t bits;
    static_assert(sizeof(float) == sizeof(uint32_t), "Unexpected float size");
    std::memcpy(&bits, &x, sizeof(float));
    constexpr uint32_t exponent_mask = 0x7F800000;
    constexpr uint32_t mantissa_mask = 0x007FFFFF;
    return ((bits & exponent_mask) == exponent_mask) && (bits & mantissa_mask);
}

/**
 * @brief Calculate effective RX center frequency in Hz for UHD tuning.
 *
 * UHD RX path effective center is RF - DSP.
 */
inline double rx_effective_center_hz(double actual_rf_freq_hz, double actual_dsp_freq_hz) {
    return actual_rf_freq_hz - actual_dsp_freq_hz;
}

/**
 * @brief Calculate tune-chain systematic CFO in Hz.
 *
 * Assumes TX carrier is exactly at target_tx_center_freq_hz.
 */
inline double rx_tune_system_cfo_hz(double target_tx_center_freq_hz, double actual_rx_rf_freq_hz,
                                    double actual_rx_dsp_freq_hz) {
    return target_tx_center_freq_hz - rx_effective_center_hz(actual_rx_rf_freq_hz, actual_rx_dsp_freq_hz);
}

struct NormalCfoDealiasResult {
    bool valid = false;
    double modulo_hz = 0.0;
    double dealiased_hz = 0.0;
    int64_t alias_index = 0;
};

/** Resolve adjacent-symbol CFO onto the branch nearest the current tune offset. */
inline NormalCfoDealiasResult dealias_normal_cfo_hz(double modulo_cfo_hz, double alias_period_hz,
                                                    double reference_cfo_hz) {
    NormalCfoDealiasResult out;
    out.modulo_hz = modulo_cfo_hz;
    if (!std::isfinite(modulo_cfo_hz) || !std::isfinite(alias_period_hz) || alias_period_hz <= 0.0 ||
        !std::isfinite(reference_cfo_hz)) {
        return out;
    }
    const double branch = std::round((reference_cfo_hz - modulo_cfo_hz) / alias_period_hz);
    if (branch < static_cast<double>(std::numeric_limits<int64_t>::min()) ||
        branch > static_cast<double>(std::numeric_limits<int64_t>::max())) {
        return out;
    }
    out.alias_index = static_cast<int64_t>(branch);
    out.dealiased_hz = modulo_cfo_hz + branch * alias_period_hz;
    out.valid = std::isfinite(out.dealiased_hz);
    return out;
}

/**
 * @brief Track residual CFO across acquisition, phase wrapping and RX retunes.
 *
 * The tune offset alone is not a residual-CFO reference: an external LO or
 * oscillator error can be much larger than the adjacent-symbol alias period.
 * Anchor the reference to a full acquisition estimate, then translate it by
 * the actual tune-chain change. Only averaged, valid observations advance it.
 * Owned by the demod/control thread; no allocation or additional IQ processing.
 */
class NormalCfoTracker {
public:
    /** @brief Invalidate the old acquisition before searching for a new frame. */
    void reset() { _valid = false; }

    /** @brief Anchor full acquisition or averaged CFO to its capture tune. */
    void acquire(double cfo_hz, double tune_cfo_hz) {
        _valid = std::isfinite(cfo_hz) && std::isfinite(tune_cfo_hz);
        _reference_hz = cfo_hz;
        _reference_tune_hz = tune_cfo_hz;
    }

    /**
     * @brief Resolve fresh modulo CFO without letting single frames move the anchor.
     * @param observation_valid False for stale or invalid demod results; these
     * leave the reference unchanged and return an invalid result.
     */
    NormalCfoDealiasResult resolve(double modulo_hz, double alias_period_hz, double tune_cfo_hz,
                                   bool observation_valid) const {
        if (!_valid || !observation_valid || !std::isfinite(tune_cfo_hz)) {
            return {};
        }
        const double expected_hz = _reference_hz + (tune_cfo_hz - _reference_tune_hz);
        return dealias_normal_cfo_hz(modulo_hz, alias_period_hz, expected_hz);
    }

private:
    bool _valid = false;
    double _reference_hz = 0.0;
    double _reference_tune_hz = 0.0;
};

/** Require a short continuous run before de-aliased normal CFO drives OCXO. */
class NormalCfoQualityGate {
public:
    explicit NormalCfoQualityGate(size_t min_consecutive = 3, double max_step_fraction = 0.25)
        : _min_consecutive(std::max<size_t>(min_consecutive, 1)),
          _max_step_fraction(std::max(max_step_fraction, 0.0)) {}

    void reset() {
        _has_previous = false;
        _previous_hz = 0.0;
        _consecutive = 0;
    }

    bool update(const NormalCfoDealiasResult& estimate, double alias_period_hz, bool upstream_valid = true) {
        if (!upstream_valid || !estimate.valid || !std::isfinite(estimate.dealiased_hz) ||
            !std::isfinite(alias_period_hz) || alias_period_hz <= 0.0) {
            reset();
            return false;
        }
        const double max_step_hz = _max_step_fraction * alias_period_hz;
        if (!_has_previous || std::abs(estimate.dealiased_hz - _previous_hz) > max_step_hz) {
            _consecutive = 1;
        } else {
            ++_consecutive;
        }
        _previous_hz = estimate.dealiased_hz;
        _has_previous = true;
        return _consecutive >= _min_consecutive;
    }

private:
    size_t _min_consecutive = 3;
    double _max_step_fraction = 0.25;
    bool _has_previous = false;
    double _previous_hz = 0.0;
    size_t _consecutive = 0;
};

/**
 * @brief Predict delay correction in samples from observed CFO and elapsed frame time.
 */
inline int _predictive_delay_samples_from_cfo(const Config& cfg, int64_t source_frame_time_ns,
                                              double detected_freq_offset_hz, double actual_rx_rf_freq_hz,
                                              double actual_rx_dsp_freq_hz, int64_t now_ns) {
    if (!cfg.sync_tracking.predictive_delay || source_frame_time_ns < 0 ||
        !std::isfinite(detected_freq_offset_hz) || cfg.rf_sampling.sample_rate <= 0.0 ||
        cfg.samples_per_frame() == 0 || std::abs(cfg.downlink.center_freq) <= 0.0) {
        return 0;
    }

    const double tune_system_cfo_hz =
        rx_tune_system_cfo_hz(cfg.downlink.center_freq, actual_rx_rf_freq_hz, actual_rx_dsp_freq_hz);
    const double clock_error_hz = detected_freq_offset_hz - tune_system_cfo_hz;
    const double clock_error_ratio = clock_error_hz / cfg.downlink.center_freq;
    const double predicted_samples_per_frame =
        clock_error_ratio * static_cast<double>(cfg.samples_per_frame());
    if (!std::isfinite(predicted_samples_per_frame) || std::abs(predicted_samples_per_frame) < 1e-6) {
        return 0;
    }

    const double frame_duration_ns = frame_duration_from_cfg(cfg) * 1.0e9;
    if (!(frame_duration_ns > 0.0)) {
        return 0;
    }

    const double frame_gap_real =
        (static_cast<double>(now_ns) - static_cast<double>(source_frame_time_ns)) / frame_duration_ns;
    const int64_t frame_gap = std::max<int64_t>(1, static_cast<int64_t>(std::floor(frame_gap_real)) + 1);

    return static_cast<int>(std::llround(-predicted_samples_per_frame * static_cast<double>(frame_gap)));
}

/**
 * @brief Generate frequency-domain Zadoff-Chu sequence.
 */
inline AlignedVector generate_zc_freq(size_t fft_size, int zc_root) {
    AlignedVector zc_freq(fft_size);
    const int n = static_cast<int>(fft_size);
    const int q = zc_root;
    const int delta = (n & 1);
    const double base = -M_PI * static_cast<double>(q) / static_cast<double>(n);
    for (int i = 0; i < n; ++i) {
        const double id = static_cast<double>(i);
        const double phase = base * id * (id + static_cast<double>(delta));
        zc_freq[static_cast<size_t>(i)] = std::polar(1.0f, static_cast<float>(phase));
    }
    return zc_freq;
}

inline int normalize_zc_root(int zc_root, size_t fft_size) {
    if (fft_size == 0) {
        return zc_root;
    }
    const int n = static_cast<int>(fft_size);
    int normalized = zc_root % n;
    if (normalized < 0) {
        normalized += n;
    }
    return normalized;
}

inline int select_known_sensing_pilot_zc_root(size_t fft_size, int sync_zc_root) {
    if (fft_size <= 1) {
        return sync_zc_root + 1;
    }

    const int n = static_cast<int>(fft_size);
    const int normalized_sync_root = normalize_zc_root(sync_zc_root, fft_size);
    for (int step = 1; step < n; ++step) {
        const int candidate = (normalized_sync_root + step) % n;
        if (candidate == 0 || candidate == normalized_sync_root) {
            continue;
        }
        if (std::gcd(candidate, n) == 1) {
            return candidate;
        }
    }

    for (int candidate = 1; candidate < n; ++candidate) {
        if (candidate != normalized_sync_root) {
            return candidate;
        }
    }

    return sync_zc_root + 1;
}

inline AlignedVector generate_sensing_pilot_freq(size_t fft_size, int sync_zc_root) {
    return generate_zc_freq(fft_size, select_known_sensing_pilot_zc_root(fft_size, sync_zc_root));
}

inline uint32_t splitmix32(uint32_t x) {
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    return x ^ (x >> 16);
}

inline AlignedVector generate_cfo_training_freq(size_t fft_size, size_t period_samples,
                                                uint32_t seed = 0x43464F54u) {
    if (fft_size == 0 || period_samples == 0 || period_samples >= fft_size ||
        (fft_size % period_samples) != 0) {
        throw std::runtime_error(
            "generate_cfo_training_freq requires period_samples to divide fft_size and be in [1, fft_size).");
    }

    AlignedVector symbol(fft_size, std::complex<float>(0.0f, 0.0f));
    const size_t comb_spacing = fft_size / period_samples;
    const float amp = std::sqrt(static_cast<float>(comb_spacing));
    for (size_t m = 0; m < period_samples; ++m) {
        const size_t k = m * comb_spacing;
        const uint32_t rnd = splitmix32(seed ^ static_cast<uint32_t>(m));
        const float re = (rnd & 1u) ? -M_SQRT1_2 : M_SQRT1_2;
        const float im = (rnd & 2u) ? -M_SQRT1_2 : M_SQRT1_2;
        symbol[k] = std::complex<float>(re * amp, im * amp);
    }
    return symbol;
}

/**
 * @brief Generate a deterministic BPSK pilot sequence for a frame symbol.
 *
 * The sequence is indexed by absolute OFDM symbol number and subcarrier, so TX and
 * RX can derive the same reference from YAML alone.
 */
inline AlignedVector generate_midframe_bpsk_pilot_freq(size_t fft_size, uint32_t seed, size_t symbol_index) {
    AlignedVector pilot(fft_size);
    const uint32_t sym_mix = splitmix32(seed ^ static_cast<uint32_t>(symbol_index));
    for (size_t k = 0; k < fft_size; ++k) {
        const uint32_t rnd = splitmix32(sym_mix ^ static_cast<uint32_t>(k));
        pilot[k] = (rnd & 1u) ? std::complex<float>(-1.0f, 0.0f) : std::complex<float>(1.0f, 0.0f);
    }
    return pilot;
}

inline void overlay_comb_pilot_re(AlignedVector& symbol, const std::vector<size_t>& pilot_positions,
                                  const AlignedVector& comb_pilot_seq) {
    for (const size_t k : pilot_positions) {
        if (k < symbol.size() && k < comb_pilot_seq.size()) {
            symbol[k] = comb_pilot_seq[k];
        }
    }
}

/**
 * @brief Generate a mid-frame pilot while preserving comb-pilot RE.
 *
 * The non-comb-pilot subcarriers use deterministic BPSK, and the configured
 * comb pilot positions keep the regular known pilot sequence. This preserves
 * the normal pilot-phase tracking path on mid-frame pilot symbols.
 */
inline AlignedVector generate_midframe_bpsk_pilot_freq(size_t fft_size, uint32_t seed, size_t symbol_index,
                                                       const std::vector<size_t>& pilot_positions,
                                                       const AlignedVector& comb_pilot_seq) {
    AlignedVector pilot = generate_midframe_bpsk_pilot_freq(fft_size, seed, symbol_index);
    overlay_comb_pilot_re(pilot, pilot_positions, comb_pilot_seq);
    return pilot;
}

/** @brief Build the configured mid-frame pilot references in layout order. */
inline std::vector<AlignedVector> make_midframe_pilot_sequences(const Config& cfg,
                                                                const DataResourceGridLayout& layout) {
    std::vector<AlignedVector> sequences;
    sequences.reserve(layout.midframe_pilot_symbols.size());
    const AlignedVector comb_pilot_seq = generate_zc_freq(cfg.ofdm.fft_size, cfg.ofdm.zc_root);
    for (const int sym : layout.midframe_pilot_symbols) {
        sequences.push_back(generate_midframe_bpsk_pilot_freq(cfg.ofdm.fft_size, cfg.ofdm.midframe_pilot_seed,
                                                              static_cast<size_t>(sym),
                                                              cfg.ofdm.pilot_positions, comb_pilot_seq));
    }
    return sequences;
}

/** @brief Build the CFO training reference when enabled. */
inline AlignedVector make_cfo_training_sequence(const Config& cfg) {
    if (!cfo_training_sequence_enabled(cfg)) {
        return {};
    }
    return generate_cfo_training_freq(cfg.ofdm.fft_size, cfg.ofdm.cfo_training_period_samples);
}

/**
 * @brief QPSK Modulator/Demodulator.
 *
 * Provides QPSK modulation and demodulation operations using a pre-computed
 * lookup table for maximum performance.
 */
class QPSKModulator {
public:
    static constexpr float SQRT_2_INV = 0.7071067811865476f;

    // Pre-computed QPSK constellation lookup table
    static constexpr std::array<float, 8> QPSK_TABLE_FLAT = {{
        SQRT_2_INV, SQRT_2_INV,  // 00: (+, +)
        SQRT_2_INV, -SQRT_2_INV, // 01: (+, -)
        -SQRT_2_INV, SQRT_2_INV, // 10: (-, +)
        -SQRT_2_INV, -SQRT_2_INV // 11: (-, -)
    }};

    /**
     * @brief Map 2-bit symbol (0-3) to complex constellation point.
     */
    inline std::complex<float> modulate(int symbol) const {
        const int idx = (symbol & 3) * 2;
        return std::complex<float>(QPSK_TABLE_FLAT[idx], QPSK_TABLE_FLAT[idx + 1]);
    }

    /**
     * @brief Hard decision demodulation (constellation point to 0-3).
     */
    inline int demodulate(std::complex<float> symbol) const {
        // MSB from real part, LSB from imaginary part
        return ((symbol.real() < 0.0f) ? 2 : 0) | ((symbol.imag() < 0.0f) ? 1 : 0);
    }

    /**
     * @brief Remodulate equalized symbol using hard decision.
     * Returns the closest QPSK constellation point.
     */
    inline std::complex<float> remodulate(std::complex<float> equalized_symbol) const {
        return std::complex<float>(std::copysign(SQRT_2_INV, equalized_symbol.real()),
                                   std::copysign(SQRT_2_INV, equalized_symbol.imag()));
    }

    /**
     * @brief Remodulate entire symbol using hard decision QPSK mapping.
     * Replaces pilot positions with known pilot values.
     */
    static void remodulate_symbol(const AlignedVector& equalized_symbol, const AlignedVector& pilots,
                                  const std::vector<size_t>& pilot_positions, AlignedVector& output) {
        const size_t fft_size = equalized_symbol.size();
        output.resize(fft_size);

        auto* __restrict__ out_ptr = output.data();
        const auto* __restrict__ sym_ptr = equalized_symbol.data();

// SIMD-friendly hard decision QPSK remodulation
#pragma omp simd simdlen(16)
        for (size_t j = 0; j < fft_size; ++j) {
            const float re = sym_ptr[j].real();
            const float im = sym_ptr[j].imag();
            out_ptr[j] = std::complex<float>(std::copysign(SQRT_2_INV, re), std::copysign(SQRT_2_INV, im));
        }

        // Replace pilot positions with known pilots
        for (auto pilot : pilot_positions) {
            out_ptr[pilot] = pilots[pilot];
        }
    }
};

/**
 * @brief Zadoff-Chu Sequence Generator.
 *
 * Generates Zadoff-Chu sequences for synchronization and pilot symbols.
 * ZC sequences have constant amplitude and zero autocorrelation.
 */
class ZadoffChuGenerator {
public:
    /**
     * @brief Generate ZC sequence of given length and root.
     *
     * @param output Output buffer (will be resized to length)
     * @param length Sequence length (typically FFT size)
     * @param root ZC sequence root index
     */
    static void generate(AlignedVector& output, size_t length, int root) {
        output.resize(length);

        const int N = static_cast<int>(length);
        const int q = root;

        // delta: even N -> 0, odd N -> 1
        const int delta = (N & 1);

        // Pre-calculate constant coefficient
        const double base = -M_PI * static_cast<double>(q) / static_cast<double>(N);

#pragma omp simd simdlen(16)
        for (int n = 0; n < N; ++n) {
            const double nd = static_cast<double>(n);
            const double arg = nd * (nd + static_cast<double>(delta));
            const double phase = base * arg;
            output[n] = std::polar(1.0f, static_cast<float>(phase));
        }
    }
};

/**
 * @brief Channel Estimator.
 *
 * Provides various channel estimation methods for OFDM receivers.
 * LMMSE estimation requires instance with internal FFT plans.
 * LS estimation and equalization are static (no FFT needed).
 */
class ChannelEstimator {
public:
    /**
     * @brief Construct a ChannelEstimator with internal FFT plans for LMMSE.
     * @param fft_size FFT size for the plans
     */
    explicit ChannelEstimator(size_t fft_size)
        : _fft_size(fft_size), _scratch_buf1(fft_size), _scratch_buf2(fft_size), _H_est_internal(fft_size) {
        _fft_plan = fftwf_plan_dft_1d(
            static_cast<int>(fft_size), reinterpret_cast<fftwf_complex*>(_scratch_buf1.data()),
            reinterpret_cast<fftwf_complex*>(_scratch_buf2.data()), FFTW_FORWARD, FFTW_MEASURE);

        _ifft_plan = fftwf_plan_dft_1d(
            static_cast<int>(fft_size), reinterpret_cast<fftwf_complex*>(_scratch_buf1.data()),
            reinterpret_cast<fftwf_complex*>(_scratch_buf2.data()), FFTW_BACKWARD, FFTW_MEASURE);
    }

    ~ChannelEstimator() {
        if (_fft_plan)
            fftwf_destroy_plan(_fft_plan);
        if (_ifft_plan)
            fftwf_destroy_plan(_ifft_plan);
    }

    // Non-copyable due to FFTW plans
    ChannelEstimator(const ChannelEstimator&) = delete;
    ChannelEstimator& operator=(const ChannelEstimator&) = delete;

    // Move constructible
    ChannelEstimator(ChannelEstimator&& other) noexcept
        : _fft_size(other._fft_size), _fft_plan(other._fft_plan), _ifft_plan(other._ifft_plan),
          _scratch_buf1(std::move(other._scratch_buf1)), _scratch_buf2(std::move(other._scratch_buf2)),
          _H_est_internal(std::move(other._H_est_internal)) {
        other._fft_plan = nullptr;
        other._ifft_plan = nullptr;
    }

    /**
     * @brief Estimate SNR from time-domain channel impulse response.
     * Assumes channel energy is concentrated within CP length, and the rest is noise.
     *
     * @param h_time Time-domain channel estimate (impulse response)
     * @param cp_length Cyclic prefix length (assumed delay spread boundary)
     * @return Estimated SNR (linear scale)
     */
    static float estimate_snr_from_impulse_response(const AlignedVector& h_time, size_t cp_length) {
        const size_t fft_size = h_time.size();
        if (fft_size <= cp_length)
            return 10.0f; // Fallback

        double signal_energy = 0.0;
        double noise_energy = 0.0;

#pragma omp simd simdlen(16) reduction(+ : signal_energy)
        for (size_t i = 0; i < cp_length; ++i) {
            signal_energy += std::norm(h_time[i]);
        }

#pragma omp simd simdlen(16) reduction(+ : noise_energy)
        for (size_t i = cp_length; i < fft_size; ++i) {
            noise_energy += std::norm(h_time[i]);
        }

        double noise_power = noise_energy / (fft_size - cp_length);
        double signal_power = (signal_energy / cp_length) - noise_power;

        if (signal_power < 0.0)
            signal_power = 0.0;
        if (noise_power < 1e-10)
            noise_power = 1e-10;

        return static_cast<float>(signal_power / noise_power);
    }

    /**
     * @brief Estimate channel using LMMSE (DFT-based with Wiener smoothing).
     * Algorithm: H_ls -> IFFT -> Window/Denoise -> FFT -> H_lmmse
     * SNR is estimated dynamically from the Time-Domain Channel Impulse Response.
     *
     * @param rx_symbol Received frequency domain symbol
     * @param tx_zc Known transmitted ZC sequence
     * @param H_est Output channel estimate (will be resized)
     * @param cp_length Cyclic prefix length (assumed max delay spread)
     */
    void estimate_from_sync_lmmse(const AlignedVector& rx_symbol, const AlignedVector& tx_zc,
                                  AlignedVector& H_est, size_t cp_length,
                                  float* corrected_snr_linear_out = nullptr) {
        H_est.resize(_fft_size);

// 1. LS Estimation into scratch_buf1
#pragma omp simd simdlen(16)
        for (size_t i = 0; i < _fft_size; ++i) {
            float rx_real = rx_symbol[i].real();
            float rx_imag = rx_symbol[i].imag();
            float tx_real = tx_zc[i].real();
            float tx_imag = tx_zc[i].imag();
            float denom = tx_real * tx_real + tx_imag * tx_imag;
            float inv_denom = 1.0f / denom;
            _scratch_buf1[i] = std::complex<float>((rx_real * tx_real + rx_imag * tx_imag) * inv_denom,
                                                   (rx_imag * tx_real - rx_real * tx_imag) * inv_denom);
        }

        // 2. IFFT: scratch_buf1 (H_ls) -> scratch_buf2 (h_ls)
        fftwf_execute_dft(_ifft_plan, reinterpret_cast<fftwf_complex*>(_scratch_buf1.data()),
                          reinterpret_cast<fftwf_complex*>(_scratch_buf2.data()));

        // 3. SNR Estimation & Wiener Smoothing
        float n_float = static_cast<float>(_fft_size);
        // Normalize FFTW output (1/N) for SNR estimation
        float scale = 1.0f / n_float;
#pragma omp simd simdlen(16)
        for (size_t i = 0; i < _fft_size; ++i) {
            _scratch_buf2[i] *= scale;
        }

        float snr_est = estimate_snr_from_impulse_response(_scratch_buf2, cp_length);
        if (snr_est < 1e-4f)
            snr_est = 1e-4f;
        if (corrected_snr_linear_out != nullptr) {
            *corrected_snr_linear_out = corrected_impulse_snr_linear(snr_est, _fft_size, cp_length);
        }

        // Wiener coefficient: w = SNR / (SNR + 1)
        float w_pass = snr_est / (snr_est + 1.0f);

#pragma omp simd simdlen(16)
        for (size_t i = 0; i < _fft_size; ++i) {
            if (i < cp_length || i >= (_fft_size - cp_length)) {
                _scratch_buf2[i] *= w_pass;
            } else {
                _scratch_buf2[i] = {0.0f, 0.0f};
            }
        }

        // 4. FFT: scratch_buf2 (h_denoised) -> H_est (H_lmmse)
        fftwf_execute_dft(_fft_plan, reinterpret_cast<fftwf_complex*>(_scratch_buf2.data()),
                          reinterpret_cast<fftwf_complex*>(H_est.data()));
    }

    /**
     * @brief Estimate channel from sync symbol using conjugate multiplication: H = Rx * conj(Tx)
     * Optimized for unit-magnitude sync sequences (e.g., ZC sequences where |Tx| = 1).
     *
     * @param rx_symbol Received frequency domain symbol
     * @param tx_zc Known transmitted ZC sequence (unit magnitude)
     * @param H_est Output channel estimate (will be resized)
     */
    static void estimate_from_sync_ls(const AlignedVector& rx_symbol, const AlignedVector& tx_zc,
                                      AlignedVector& H_est) {
        const size_t fft_size = rx_symbol.size();
        H_est.resize(fft_size);

        const auto* __restrict__ rx_ptr = rx_symbol.data();
        const auto* __restrict__ tx_ptr = tx_zc.data();
        auto* __restrict__ h_ptr = H_est.data();

#pragma omp simd simdlen(16) aligned(rx_ptr, tx_ptr, h_ptr : 64)
        for (size_t i = 0; i < fft_size; ++i) {
            float rx_real = rx_ptr[i].real();
            float rx_imag = rx_ptr[i].imag();
            float tx_real = tx_ptr[i].real();
            float tx_imag = tx_ptr[i].imag();

            // Multiply by conjugate: (a+bi)*(c-di) = (ac+bd) + (bc-ad)i
            h_ptr[i] = std::complex<float>(rx_real * tx_real + rx_imag * tx_imag,
                                           rx_imag * tx_real - rx_real * tx_imag);
        }
    }

    /**
     * @brief Compute ZF equalizer inverse: H_inv = conj(H) / |H|^2 = 1/H
     */
    static void compute_zf_inverse(const AlignedVector& H_est, AlignedVector& H_inv,
                                   float mag_sq_floor = 1e-6f) {
        const size_t fft_size = H_est.size();
        H_inv.resize(fft_size);
        const float floor_val = std::max(mag_sq_floor, 1e-12f);

#pragma omp simd simdlen(16)
        for (size_t j = 0; j < fft_size; ++j) {
            const float h_real = H_est[j].real();
            const float h_imag = H_est[j].imag();
            const float mag_sq = std::max(h_real * h_real + h_imag * h_imag, floor_val);
            const float inv_mag_sq = 1.0f / mag_sq;
            H_inv[j] = std::complex<float>(h_real * inv_mag_sq, -h_imag * inv_mag_sq);
        }
    }

    /**
     * @brief Compute MMSE/regularized inverse: H_inv = conj(H) / (|H|^2 + noise_var).
     *
     * `noise_var` must be in the same received-frequency-domain scale as |H|^2
     * for unit-power transmitted constellation symbols.
     */
    static void compute_mmse_inverse(const AlignedVector& H_est, AlignedVector& H_inv, float noise_var,
                                     float mag_sq_floor = 1e-6f) {
        const size_t fft_size = H_est.size();
        H_inv.resize(fft_size);
        const float regularization = std::max(noise_var, 0.0f);
        const float floor_val = std::max(mag_sq_floor, 1e-12f);

#pragma omp simd simdlen(16)
        for (size_t j = 0; j < fft_size; ++j) {
            const float h_real = H_est[j].real();
            const float h_imag = H_est[j].imag();
            const float mag_sq = std::max(h_real * h_real + h_imag * h_imag, floor_val);
            const float inv_denom = 1.0f / (mag_sq + regularization);
            H_inv[j] = std::complex<float>(h_real * inv_denom, -h_imag * inv_denom);
        }
    }

    /**
     * @brief Equalize symbol with channel inverse and phase compensation.
     * symbol = symbol * H_inv * exp(-j*phase)
     */
    static void equalize_symbol(AlignedVector& symbol, const AlignedVector& H_inv, float phase_diff_CFO,
                                float beta_rel, const std::vector<int>& subcarrier_indices) {
        const size_t fft_size = symbol.size();
        if (fft_size == 0)
            return;

        // The derotation phase is phase(j) = phase_diff_CFO + beta_rel * idx(j).
        // For the standard FFT-shift layout idx(j) increments by exactly 1 within
        // each contiguous run, so the derotation phasor exp(-j*phase) follows a
        // geometric recurrence: phasor(j+1) = phasor(j) * step, step = exp(-j*beta_rel).
        // We exploit this with a *blocked* recurrence: a width-W lane vector is
        // advanced by step^W per block, so the per-element transcendentals (one
        // sin/cos pair per subcarrier in the old code, ~100K per frame) collapse to
        // W sincos per run. Each block stays vectorizable (no cross-lane dependency).
        constexpr size_t W = 16;
        const std::complex<float> step = std::polar(1.0f, -beta_rel);
        const std::complex<float> step_block = std::polar(1.0f, -beta_rel * static_cast<float>(W));

        auto* __restrict__ sym_ptr = symbol.data();
        const auto* __restrict__ hinv_ptr = H_inv.data();

        if (std::abs(phase_diff_CFO) <= 1e-12f && std::abs(beta_rel) <= 1e-12f) {
#pragma omp simd simdlen(16)
            for (size_t j = 0; j < fft_size; ++j) {
                const float hinv_real = hinv_ptr[j].real();
                const float hinv_imag = hinv_ptr[j].imag();
                const float sym_real = sym_ptr[j].real();
                const float sym_imag = sym_ptr[j].imag();
                sym_ptr[j] = std::complex<float>(sym_real * hinv_real - sym_imag * hinv_imag,
                                                 sym_real * hinv_imag + sym_imag * hinv_real);
            }
            return;
        }

        // Process a contiguous run [start, end) whose subcarrier index increments by
        // +1 each step, starting from idx0 = subcarrier_indices[start].
        auto process_run = [&](size_t start, size_t end, int idx0) {
            if (start >= end)
                return;
            const float theta0 = phase_diff_CFO + beta_rel * static_cast<float>(idx0);
            // Lane phasors: lane[w] = exp(-j*(theta0 + w*beta_rel)).
            std::complex<float> lane[W];
            for (size_t w = 0; w < W; ++w) {
                lane[w] = std::polar(1.0f, -(theta0 + beta_rel * static_cast<float>(w)));
            }
            size_t j = start;
            // Full vectorizable blocks of W.
            for (; j + W <= end; j += W) {
#pragma omp simd simdlen(16)
                for (size_t w = 0; w < W; ++w) {
                    const size_t idx = j + w;
                    const float hinv_real = hinv_ptr[idx].real();
                    const float hinv_imag = hinv_ptr[idx].imag();
                    const float sym_real = sym_ptr[idx].real();
                    const float sym_imag = sym_ptr[idx].imag();
                    const float eq_re = sym_real * hinv_real - sym_imag * hinv_imag;
                    const float eq_im = sym_real * hinv_imag + sym_imag * hinv_real;
                    const float c = lane[w].real();
                    const float s = lane[w].imag(); // s already carries the -sin sign
                    sym_ptr[idx] = std::complex<float>(eq_re * c - eq_im * s, eq_im * c + eq_re * s);
                }
// Advance every lane by one full block.
#pragma omp simd simdlen(16)
                for (size_t w = 0; w < W; ++w) {
                    lane[w] *= step_block;
                }
            }
            // Scalar tail (run length not a multiple of W).
            std::complex<float> phasor = lane[0];
            for (; j < end; ++j) {
                const float hinv_real = hinv_ptr[j].real();
                const float hinv_imag = hinv_ptr[j].imag();
                const float sym_real = sym_ptr[j].real();
                const float sym_imag = sym_ptr[j].imag();
                const float eq_re = sym_real * hinv_real - sym_imag * hinv_imag;
                const float eq_im = sym_real * hinv_imag + sym_imag * hinv_real;
                const float c = phasor.real();
                const float s = phasor.imag();
                sym_ptr[j] = std::complex<float>(eq_re * c - eq_im * s, eq_im * c + eq_re * s);
                phasor *= step;
            }
        };

        // Split into contiguous +1 runs at the FFT-shift discontinuity. For the
        // standard layout this is [0, half) (idx 0..half-1) and [half, fft) (idx
        // -half..-1); deriving idx0 from subcarrier_indices keeps it correct for the
        // actual layout passed in.
        const size_t half = fft_size / 2;
        process_run(0, half, subcarrier_indices[0]);
        process_run(half, fft_size, subcarrier_indices[half]);
    }

private:
    size_t _fft_size;
    fftwf_plan _fft_plan = nullptr;
    fftwf_plan _ifft_plan = nullptr;
    AlignedVector _scratch_buf1;
    AlignedVector _scratch_buf2;
    AlignedVector _H_est_internal;
};

/**
 * @brief Extract a local-TX ZC symbol from an RX frame and estimate self-channel.
 *
 * The RX frame is treated as a circular frame-period window. `tx_symbol_start`
 * is the local transmitter's ZC symbol start relative to its own frame anchor.
 * `rx_frame_start_offset` is the RX window's first sample relative to that same
 * local TX anchor. Pass zero to sample the ideal local-TX frame position.
 */
class SelfZcChannelDebugEstimator {
public:
    SelfZcChannelDebugEstimator(size_t fft_size, size_t cp_length)
        : _fft_size(fft_size), _cp_length(cp_length), _fft_in(fft_size), _fft_out(fft_size) {
        _fft_plan =
            fftwf_plan_dft_1d(static_cast<int>(_fft_size), reinterpret_cast<fftwf_complex*>(_fft_in.data()),
                              reinterpret_cast<fftwf_complex*>(_fft_out.data()), FFTW_FORWARD, FFTW_MEASURE);
    }

    ~SelfZcChannelDebugEstimator() {
        if (_fft_plan) {
            fftwf_destroy_plan(_fft_plan);
        }
    }

    SelfZcChannelDebugEstimator(const SelfZcChannelDebugEstimator&) = delete;
    SelfZcChannelDebugEstimator& operator=(const SelfZcChannelDebugEstimator&) = delete;

    bool estimate(const AlignedVector& rx_frame, size_t tx_symbol_start, int64_t rx_frame_start_offset,
                  const AlignedVector& tx_zc, AlignedVector& h_est) {
        if (_fft_size == 0 || tx_zc.size() < _fft_size || rx_frame.size() < _fft_size) {
            return false;
        }
        const int64_t period = static_cast<int64_t>(rx_frame.size());
        const int64_t useful_start =
            static_cast<int64_t>(tx_symbol_start + _cp_length) - rx_frame_start_offset;
        int64_t start = useful_start % period;
        if (start < 0) {
            start += period;
        }

        size_t src = static_cast<size_t>(start);
        for (size_t i = 0; i < _fft_size; ++i) {
            _fft_in[i] = rx_frame[src];
            if (++src == rx_frame.size()) {
                src = 0;
            }
        }

        fftwf_execute(_fft_plan);
        _rx_freq.resize(_fft_size);
        const float scale = 1.0f / std::sqrt(static_cast<float>(_fft_size));
        for (size_t k = 0; k < _fft_size; ++k) {
            _rx_freq[k] = _fft_out[k] * scale;
        }
        ChannelEstimator::estimate_from_sync_ls(_rx_freq, tx_zc, h_est);
        return true;
    }

private:
    size_t _fft_size = 0;
    size_t _cp_length = 0;
    AlignedVector _fft_in;
    AlignedVector _fft_out;
    AlignedVector _rx_freq;
    fftwf_plan _fft_plan = nullptr;
};

/**
 * @brief Synchronization Processor.
 *
 * Provides synchronization correlation and CFO estimation.
 * Maintains pre-allocated FFT plans and buffers for efficient reuse.
 */
class SyncProcessor {
public:
    struct SecSyncCoarseSyncResult {
        int coarse_symbol_start = 0;
        int coarse_useful_start = 0;
        float max_metric = 0.0f;
        double coarse_cfo_hz = 0.0;
        bool valid = false;
    };

    struct SecSyncRefineResult {
        struct AliasCandidate {
            int alias_index = 0;
            int max_pos = 0;
            float max_corr = 0.0f;
            float avg_corr = 0.0f;
            double cfo_hz = 0.0;
            bool valid = false;
        };

        int max_pos = 0;
        float max_corr = 0.0f;
        float avg_corr = 0.0f;
        double cfo_hz = 0.0;
        int alias_index = 0;
        bool valid = false;
        std::vector<AliasCandidate> alias_candidates;
    };

    struct CfoTrainingEstimate {
        double cfo_hz = 0.0;
        float metric = 0.0f;
        bool valid = false;
    };

    /** @brief Correlation quality and completeness of the configured sync preamble. */
    struct PreambleValidation {
        bool valid = false;
        float repeated_zc_metric = 0.0f;
        float cfo_training_metric = 0.0f;
    };

    /**
     * @brief Construct a SyncProcessor with pre-allocated FFT plans and sync sequence.
     * @param data_len Expected data length (2 frames worth)
     * @param fft_size FFT size
     * @param cp_length Cyclic prefix length
     * @param zc_freq Pre-generated ZC sequence in frequency domain
     */
    explicit SyncProcessor(size_t data_len, size_t fft_size, size_t cp_length, const AlignedVector& zc_freq)
        : _symbol_len(fft_size + cp_length), _data_len(data_len), _fft_size(fft_size), _cp_length(cp_length) {
        // Calculate FFT size (next power of 2 for linear correlation)
        _fft_len = 1;
        const size_t min_len = data_len + _symbol_len - 1;
        while (_fft_len < min_len)
            _fft_len <<= 1;

        // Allocate buffers
        _x_padded.resize(_fft_len, {0.0f, 0.0f});
        _h_padded.resize(_fft_len, {0.0f, 0.0f});
        _X.resize(_fft_len);
        _H.resize(_fft_len);
        _corr_result.resize(_fft_len);

        // Generate sync sequence and prepare _h_padded using provided zc_freq
        prepare_sync_sequence(zc_freq);

        // Create FFT plans (use FFTW_MEASURE for optimal performance)
        _fft_x =
            fftwf_plan_dft_1d(static_cast<int>(_fft_len), reinterpret_cast<fftwf_complex*>(_x_padded.data()),
                              reinterpret_cast<fftwf_complex*>(_X.data()), FFTW_FORWARD, FFTW_MEASURE);

        _fft_h =
            fftwf_plan_dft_1d(static_cast<int>(_fft_len), reinterpret_cast<fftwf_complex*>(_h_padded.data()),
                              reinterpret_cast<fftwf_complex*>(_H.data()), FFTW_FORWARD, FFTW_MEASURE);

        _ifft_corr = fftwf_plan_dft_1d(
            static_cast<int>(_fft_len), reinterpret_cast<fftwf_complex*>(_X.data()),
            reinterpret_cast<fftwf_complex*>(_corr_result.data()), FFTW_BACKWARD, FFTW_MEASURE);

        // Pre-compute FFT of _h_padded
        fftwf_execute(_fft_h);
    }

    ~SyncProcessor() {
        if (_fft_x)
            fftwf_destroy_plan(_fft_x);
        if (_fft_h)
            fftwf_destroy_plan(_fft_h);
        if (_ifft_corr)
            fftwf_destroy_plan(_ifft_corr);
    }

    // Non-copyable due to FFTW plans
    SyncProcessor(const SyncProcessor&) = delete;
    SyncProcessor& operator=(const SyncProcessor&) = delete;

    // Move constructible
    SyncProcessor(SyncProcessor&& other) noexcept
        : _symbol_len(other._symbol_len), _data_len(other._data_len), _fft_len(other._fft_len),
          _fft_size(other._fft_size), _cp_length(other._cp_length), _fft_x(other._fft_x),
          _fft_h(other._fft_h), _ifft_corr(other._ifft_corr), _x_padded(std::move(other._x_padded)),
          _h_padded(std::move(other._h_padded)), _tx_sync_symbol(std::move(other._tx_sync_symbol)),
          _X(std::move(other._X)), _H(std::move(other._H)), _corr_result(std::move(other._corr_result)) {
        other._fft_x = nullptr;
        other._fft_h = nullptr;
        other._ifft_corr = nullptr;
    }

    /**
     * @brief FFT-based sliding window correlation for sync detection.
     * Uses pre-allocated FFT plans for fast correlation computation.
     *
     * @param sync_data Received data (2 frames worth)
     * @param max_pos Output: position of maximum correlation
     * @param max_corr Output: maximum correlation value
     * @param avg_corr Output: average correlation value
     */
    void find_sync_position(const AlignedVector& sync_data, int& max_pos, float& max_corr, float& avg_corr) {
        find_sync_position_in_range(sync_data, 0,
                                    sync_data.size() >= _symbol_len ? (sync_data.size() - _symbol_len) : 0,
                                    max_pos, max_corr, avg_corr);
    }

    void find_sync_position_in_range(const AlignedVector& sync_data, size_t search_start, size_t search_end,
                                     int& max_pos, float& max_corr, float& avg_corr) {
        const size_t n_windows = sync_data.size() >= _symbol_len ? (sync_data.size() - _symbol_len + 1) : 0;
        if (n_windows == 0) {
            max_pos = 0;
            max_corr = 0.0f;
            avg_corr = 0.0f;
            return;
        }

        run_correlation(sync_data);

        const size_t begin = std::min(search_start, n_windows - 1);
        const size_t end = std::min(search_end, n_windows - 1);
        if (begin > end) {
            max_pos = 0;
            max_corr = 0.0f;
            avg_corr = 0.0f;
            return;
        }

        max_corr = 0.0f;
        avg_corr = 0.0f;
        max_pos = static_cast<int>(begin);
        const size_t sample_count = end - begin + 1;

        for (size_t i = begin; i <= end; ++i) {
            const float corr = std::norm(_corr_result[i + _symbol_len - 1]);
            if (corr > max_corr) {
                max_corr = corr;
                max_pos = static_cast<int>(i);
            }
            avg_corr += corr;
        }
        avg_corr /= static_cast<float>(sample_count);
    }

    // Diagnostic: copy the per-window matched-filter output produced by the most
    // recent find_sync_position[_in_range]() call into `out`, one complex value
    // per candidate ZC-symbol start position i in [0, n_windows). Callers can
    // take std::norm() for a power spectrum. `data_size` is the length of the
    // buffer that was passed to the correlation call.
    void copy_last_correlation(size_t data_size, AlignedVector& out) const {
        const size_t n_windows = data_size >= _symbol_len ? (data_size - _symbol_len + 1) : 0;
        out.resize(n_windows);
        for (size_t i = 0; i < n_windows; ++i) {
            out[i] = _corr_result[i + _symbol_len - 1];
        }
    }

    /**
     * @brief Copy a contiguous slice of the last matched-filter correlation.
     *
     * Same indexing as copy_last_correlation(): sample i is the complex
     * correlation at candidate ZC start i in [0, n_windows).
     *
     * @param data_size Length of the buffer used for the last correlation
     * @param start First window index to copy
     * @param len Number of windows to copy (clamped to available length)
     * @param out Destination; resized to the actual number of copied samples
     * @return Actual start index used after clamping
     */
    size_t copy_last_correlation_slice(size_t data_size, size_t start, size_t len, AlignedVector& out) const {
        const size_t n_windows = data_size >= _symbol_len ? (data_size - _symbol_len + 1) : 0;
        if (n_windows == 0 || len == 0) {
            out.clear();
            return 0;
        }
        const size_t clamped_start = std::min(start, n_windows - 1);
        const size_t clamped_len = std::min(len, n_windows - clamped_start);
        out.resize(clamped_len);
        for (size_t i = 0; i < clamped_len; ++i) {
            out[i] = _corr_result[clamped_start + i + _symbol_len - 1];
        }
        return clamped_start;
    }

    static SecSyncCoarseSyncResult detect_sec_sync_symbol(const AlignedVector& data, size_t fft_size,
                                                          size_t cp_length, double sample_rate) {
        SecSyncCoarseSyncResult result;
        if (fft_size == 0 || sample_rate <= 0.0) {
            return result;
        }
        const size_t symbol_len = fft_size + cp_length;
        if (data.size() < 2 * symbol_len) {
            return result;
        }

        const size_t max_symbol_start = data.size() - 2 * symbol_len;
        std::complex<double> p_sum(0.0, 0.0);
        double r_sum = 0.0;
        const size_t useful_start0 = cp_length;
        const size_t next_useful_start0 = symbol_len + cp_length;
        for (size_t i = 0; i < fft_size; ++i) {
            const auto& a = data[useful_start0 + i];
            const auto& b = data[next_useful_start0 + i];
            p_sum += std::conj(std::complex<double>(a.real(), a.imag())) *
                     std::complex<double>(b.real(), b.imag());
            r_sum += std::norm(b);
        }

        std::complex<double> best_p = p_sum;
        double best_metric = 0.0;
        size_t best_start = 0;
        for (size_t symbol_start = 0; symbol_start <= max_symbol_start; ++symbol_start) {
            const double denom = std::max(r_sum * r_sum, 1e-12);
            const double metric = std::norm(p_sum) / denom;
            if (metric > best_metric) {
                best_metric = metric;
                best_start = symbol_start;
                best_p = p_sum;
            }
            if (symbol_start == max_symbol_start) {
                break;
            }

            const size_t old_useful = symbol_start + cp_length;
            const size_t old_useful_next = old_useful + symbol_len;
            const size_t new_useful = old_useful + fft_size;
            const size_t new_useful_next = old_useful_next + fft_size;
            const auto& old_a = data[old_useful];
            const auto& old_b = data[old_useful_next];
            const auto& new_a = data[new_useful];
            const auto& new_b = data[new_useful_next];
            p_sum -= std::conj(std::complex<double>(old_a.real(), old_a.imag())) *
                     std::complex<double>(old_b.real(), old_b.imag());
            p_sum += std::conj(std::complex<double>(new_a.real(), new_a.imag())) *
                     std::complex<double>(new_b.real(), new_b.imag());
            r_sum -= std::norm(old_b);
            r_sum += std::norm(new_b);
        }

        result.coarse_symbol_start = static_cast<int>(best_start);
        result.coarse_useful_start = static_cast<int>(best_start + cp_length);
        result.max_metric = static_cast<float>(best_metric);
        result.coarse_cfo_hz =
            std::arg(best_p) * sample_rate / (2.0 * M_PI * static_cast<double>(symbol_len));
        result.valid = std::isfinite(result.coarse_cfo_hz) && std::isfinite(best_metric);
        return result;
    }

    static void apply_cfo_compensation(const AlignedVector& input, double sample_rate, double cfo_hz,
                                       AlignedVector& output) {
        output.resize(input.size());
        if (input.empty()) {
            return;
        }
        if (!(sample_rate > 0.0) || !std::isfinite(cfo_hz) || std::abs(cfo_hz) < 1e-12) {
            std::copy(input.begin(), input.end(), output.begin());
            return;
        }

        const double phase_step = -2.0 * M_PI * cfo_hz / sample_rate;
        for (size_t i = 0; i < input.size(); ++i) {
            const float phase = static_cast<float>(phase_step * static_cast<double>(i));
            output[i] = input[i] * std::polar(1.0f, phase);
        }
    }

    static CfoTrainingEstimate estimate_cfo_from_training_symbol(const AlignedVector& data,
                                                                 size_t cfo_symbol_start, size_t fft_size,
                                                                 size_t cp_length, size_t period_samples,
                                                                 double sample_rate) {
        CfoTrainingEstimate result;
        if (fft_size == 0 || period_samples == 0 || period_samples >= fft_size || cp_length + fft_size == 0 ||
            !(sample_rate > 0.0)) {
            return result;
        }
        const size_t symbol_len = fft_size + cp_length;
        if (cfo_symbol_start > data.size() || data.size() - cfo_symbol_start < symbol_len ||
            fft_size <= period_samples) {
            return result;
        }

        const size_t useful_start = cfo_symbol_start + cp_length;
        const size_t pair_count = fft_size - period_samples;
        std::complex<double> p_sum(0.0, 0.0);
        double r0_sum = 0.0;
        double r1_sum = 0.0;
        for (size_t i = 0; i < pair_count; ++i) {
            const auto& a = data[useful_start + i];
            const auto& b = data[useful_start + i + period_samples];
            p_sum += std::conj(std::complex<double>(a.real(), a.imag())) *
                     std::complex<double>(b.real(), b.imag());
            r0_sum += std::norm(a);
            r1_sum += std::norm(b);
        }

        const double denom = std::max(r0_sum * r1_sum, 1e-12);
        result.metric = static_cast<float>(std::norm(p_sum) / denom);
        result.cfo_hz = std::arg(p_sum) * sample_rate / (2.0 * M_PI * static_cast<double>(period_samples));
        result.valid =
            std::isfinite(result.cfo_hz) && std::isfinite(result.metric) && r0_sum > 0.0 && r1_sum > 0.0;
        return result;
    }

    /**
     * @brief Validate the configured fields around a main ZC candidate.
     * @param data Time-domain samples, including cyclic prefixes.
     * @param main_zc_start Candidate main-ZC cyclic-prefix start.
     * @param fft_size Useful samples per OFDM symbol.
     * @param cp_length Cyclic-prefix samples per symbol.
     * @param require_repeated_zc Require a matching ZC immediately before the candidate.
     * @param require_cfo_training Require the periodic field immediately after the candidate.
     * @param period_samples CFO-field repetition period.
     * @param sample_rate Sample rate in samples per second.
     * @param min_metric Minimum normalized correlation for each enabled field.
     * @return Field metrics and whether the complete configured preamble matches.
     */
    static PreambleValidation validate_sync_preamble(const AlignedVector& data, size_t main_zc_start,
                                                     size_t fft_size, size_t cp_length,
                                                     bool require_repeated_zc, bool require_cfo_training,
                                                     size_t period_samples, double sample_rate,
                                                     float min_metric = 0.10f) {
        PreambleValidation result;
        if (fft_size == 0 || cp_length > std::numeric_limits<size_t>::max() - fft_size ||
            !std::isfinite(min_metric) || min_metric < 0.0f || min_metric >= 1.0f) {
            return result;
        }
        const size_t symbol_len = fft_size + cp_length;
        if (main_zc_start > data.size() || data.size() - main_zc_start < symbol_len) {
            return result;
        }
        if (require_repeated_zc) {
            if (main_zc_start < symbol_len) {
                return result;
            }
            const size_t first = main_zc_start - symbol_len + cp_length;
            const size_t second = main_zc_start + cp_length;
            double corr_re = 0.0, corr_im = 0.0, energy0 = 0.0, energy1 = 0.0;
#pragma omp simd reduction(+ : corr_re, corr_im, energy0, energy1)
            for (size_t i = 0; i < fft_size; ++i) {
                const double ar = data[first + i].real(), ai = data[first + i].imag();
                const double br = data[second + i].real(), bi = data[second + i].imag();
                corr_re += ar * br + ai * bi;
                corr_im += ar * bi - ai * br;
                energy0 += ar * ar + ai * ai;
                energy1 += br * br + bi * bi;
            }
            if (!(energy0 > 0.0) || !(energy1 > 0.0)) {
                return result;
            }
            result.repeated_zc_metric =
                static_cast<float>((corr_re * corr_re + corr_im * corr_im) / (energy0 * energy1));
            if (!std::isfinite(result.repeated_zc_metric) || result.repeated_zc_metric <= min_metric) {
                return result;
            }
        }
        if (require_cfo_training) {
            const auto training = estimate_cfo_from_training_symbol(
                data, main_zc_start + symbol_len, fft_size, cp_length, period_samples, sample_rate);
            result.cfo_training_metric = training.metric;
            if (!training.valid || !std::isfinite(training.metric) || training.metric <= min_metric) {
                return result;
            }
        }
        result.valid = true;
        return result;
    }

    static bool select_alias_closest_to_cfo_reference(SecSyncRefineResult& result, double reference_cfo_hz) {
        if (!std::isfinite(reference_cfo_hz) || result.alias_candidates.empty()) {
            return false;
        }

        const SecSyncRefineResult::AliasCandidate* best_candidate = nullptr;
        double best_error = std::numeric_limits<double>::infinity();
        for (const auto& candidate : result.alias_candidates) {
            if (!candidate.valid || !std::isfinite(candidate.cfo_hz)) {
                continue;
            }
            const double err = std::abs(candidate.cfo_hz - reference_cfo_hz);
            if (err < best_error) {
                best_error = err;
                best_candidate = &candidate;
            }
        }

        if (best_candidate == nullptr) {
            return false;
        }

        result.max_pos = best_candidate->max_pos;
        result.max_corr = best_candidate->max_corr;
        result.avg_corr = best_candidate->avg_corr;
        result.cfo_hz = best_candidate->cfo_hz;
        result.alias_index = best_candidate->alias_index;
        result.valid = true;
        return true;
    }

    SecSyncRefineResult refine_sync_cfo_alias(const AlignedVector& sync_data, double modulo_cfo_hz,
                                              double alias_period_hz, double sample_rate, size_t search_start,
                                              size_t search_end, int max_alias_index,
                                              AlignedVector& cfo_compensated_buffer,
                                              bool collect_alias_candidates = false) const {
        SecSyncRefineResult best;
        if (!std::isfinite(modulo_cfo_hz) || !(alias_period_hz > 0.0) || !(sample_rate > 0.0) ||
            _symbol_len == 0) {
            return best;
        }

        const int alias_span = std::max(0, max_alias_index);
        bool have_candidate = false;
        for (int alias = -alias_span; alias <= alias_span; ++alias) {
            const double candidate_cfo_hz = modulo_cfo_hz + static_cast<double>(alias) * alias_period_hz;
            apply_cfo_compensation(sync_data, sample_rate, candidate_cfo_hz, cfo_compensated_buffer);

            int trial_pos = 0;
            float trial_max_corr = 0.0f;
            float trial_avg_corr = 0.0f;
            find_sync_position_in_range_direct(cfo_compensated_buffer, search_start, search_end, trial_pos,
                                               trial_max_corr, trial_avg_corr);
            SecSyncRefineResult::AliasCandidate candidate;
            candidate.alias_index = alias;
            candidate.max_pos = trial_pos;
            candidate.max_corr = trial_max_corr;
            candidate.avg_corr = trial_avg_corr;
            candidate.cfo_hz = candidate_cfo_hz;
            candidate.valid =
                std::isfinite(trial_max_corr) && std::isfinite(trial_avg_corr) && trial_avg_corr > 0.0f;
            if (collect_alias_candidates) {
                best.alias_candidates.push_back(candidate);
            }
            if (!candidate.valid) {
                continue;
            }
            if (!have_candidate || trial_max_corr > best.max_corr) {
                best.max_pos = trial_pos;
                best.max_corr = trial_max_corr;
                best.avg_corr = trial_avg_corr;
                best.cfo_hz = candidate_cfo_hz;
                best.alias_index = alias;
                best.valid = true;
                have_candidate = true;
            }
        }
        return best;
    }

    SecSyncRefineResult refine_sec_sync_with_alias_search(const AlignedVector& sync_data,
                                                          const SecSyncCoarseSyncResult& coarse,
                                                          double sample_rate, size_t search_start,
                                                          size_t search_end, int max_alias_index,
                                                          AlignedVector& cfo_compensated_buffer,
                                                          bool collect_alias_candidates = false) const {
        if (!coarse.valid || _symbol_len == 0) {
            return SecSyncRefineResult{};
        }
        return refine_sync_cfo_alias(
            sync_data, coarse.coarse_cfo_hz, sample_rate / static_cast<double>(_symbol_len), sample_rate,
            search_start, search_end, max_alias_index, cfo_compensated_buffer, collect_alias_candidates);
    }

    /**
     * @brief Estimate coarse CFO using CP correlation.
     * Correlates CP samples with corresponding tail samples.
     *
     * @param data Input time-domain samples
     * @param start_pos Starting position in the buffer
     * @param available_symbols Number of symbols to process
     * @param symbol_len Symbol length (fft_size + cp_length)
     * @param cp_length Cyclic prefix length
     * @param fft_size FFT size
     * @return Phase difference (in radians)
     */
    static double estimate_cfo_phase(const AlignedVector& data, size_t start_pos, size_t available_symbols,
                                     size_t symbol_len, size_t cp_length, size_t fft_size) {
        double total_real = 0.0;
        double total_imag = 0.0;

        for (size_t sym = 0; sym < available_symbols; ++sym) {
            const size_t pos = start_pos + sym * symbol_len;

            double sym_real = 0.0;
            double sym_imag = 0.0;

#pragma omp simd reduction(+ : sym_real, sym_imag)
            for (size_t i = 0; i < cp_length; ++i) {
                const auto& cp_sample = data[pos + i];
                const auto& tail_sample = data[pos + i + fft_size];

                // conj(cp_sample) * tail_sample
                sym_real += cp_sample.real() * tail_sample.real() + cp_sample.imag() * tail_sample.imag();
                sym_imag += cp_sample.real() * tail_sample.imag() - cp_sample.imag() * tail_sample.real();
            }

            total_real += sym_real;
            total_imag += sym_imag;
        }

        return std::atan2(total_imag, total_real);
    }

    /**
     * @brief Convert phase difference to CFO in Hz.
     */
    static double phase_to_cfo(double phase_diff, double sample_rate, size_t fft_size) {
        const double T_symbol = static_cast<double>(fft_size) / sample_rate;
        return phase_diff / (2.0 * M_PI * T_symbol);
    }

private:
    void find_sync_position_in_range_direct(const AlignedVector& sync_data, size_t search_start,
                                            size_t search_end, int& max_pos, float& max_corr,
                                            float& avg_corr) const {
        const size_t n_windows = sync_data.size() >= _symbol_len ? (sync_data.size() - _symbol_len + 1) : 0;
        if (n_windows == 0 || _tx_sync_symbol.size() != _symbol_len) {
            max_pos = 0;
            max_corr = 0.0f;
            avg_corr = 0.0f;
            return;
        }

        const size_t begin = std::min(search_start, n_windows - 1);
        const size_t end = std::min(search_end, n_windows - 1);
        if (begin > end) {
            max_pos = 0;
            max_corr = 0.0f;
            avg_corr = 0.0f;
            return;
        }

        max_corr = 0.0f;
        avg_corr = 0.0f;
        max_pos = static_cast<int>(begin);
        const size_t sample_count = end - begin + 1;

        for (size_t pos = begin; pos <= end; ++pos) {
            double sum_real = 0.0;
            double sum_imag = 0.0;
            for (size_t i = 0; i < _symbol_len; ++i) {
                const auto& x = sync_data[pos + i];
                const auto& s = _tx_sync_symbol[i];
                sum_real += x.real() * s.real() + x.imag() * s.imag();
                sum_imag += x.imag() * s.real() - x.real() * s.imag();
            }
            const float corr = static_cast<float>(sum_real * sum_real + sum_imag * sum_imag);
            if (corr > max_corr) {
                max_corr = corr;
                max_pos = static_cast<int>(pos);
            }
            avg_corr += corr;
        }
        avg_corr /= static_cast<float>(sample_count);
    }

    void run_correlation(const AlignedVector& sync_data) {
        std::fill(_x_padded.begin(), _x_padded.end(), std::complex<float>(0.0f, 0.0f));
        std::copy(sync_data.begin(), sync_data.end(), _x_padded.begin());

        fftwf_execute(_fft_x);

#pragma omp simd simdlen(16)
        for (size_t i = 0; i < _fft_len; ++i) {
            _X[i] *= _H[i];
        }

        fftwf_execute(_ifft_corr);

        const float norm_factor = 1.0f / static_cast<float>(_fft_len);
#pragma omp simd simdlen(16)
        for (size_t i = 0; i < _fft_len; ++i) {
            _corr_result[i] *= norm_factor;
        }
    }

    /**
     * @brief Generate sync sequence and prepare _h_padded for correlation.
     * Uses provided ZC sequence in frequency domain.
     */
    void prepare_sync_sequence(AlignedVector zc_freq) {
        const int N = static_cast<int>(_fft_size);

        // Execute IFFT to get time-domain sync symbol
        AlignedVector ifft_out(N);
        fftwf_plan plan = fftwf_plan_dft_1d(N, reinterpret_cast<fftwf_complex*>(zc_freq.data()),
                                            reinterpret_cast<fftwf_complex*>(ifft_out.data()), FFTW_BACKWARD,
                                            FFTW_ESTIMATE);
        fftwf_execute(plan);
        fftwf_destroy_plan(plan);

        // Add cyclic prefix to create tx_sync_symbol
        _tx_sync_symbol.resize(_symbol_len);
        if (_cp_length > 0) {
            std::copy(ifft_out.end() - _cp_length, ifft_out.end(), _tx_sync_symbol.begin());
        }
        std::copy(ifft_out.begin(), ifft_out.end(), _tx_sync_symbol.begin() + _cp_length);

// Prepare reversed and conjugated sync sequence in _h_padded
// corr[i] = sum_j rx[i+j]*conj(sync[j]) = conv(rx, conj(sync_reversed))
#pragma omp simd simdlen(16)
        for (size_t i = 0; i < _symbol_len; ++i) {
            _h_padded[i] = std::conj(_tx_sync_symbol[_symbol_len - 1 - i]);
        }
    }

    size_t _symbol_len;
    size_t _data_len;
    size_t _fft_len;
    size_t _fft_size;
    size_t _cp_length;

    // FFT plans
    fftwf_plan _fft_x = nullptr;
    fftwf_plan _fft_h = nullptr;
    fftwf_plan _ifft_corr = nullptr;

    // Work buffers
    AlignedVector _x_padded;
    AlignedVector _h_padded; // Pre-computed: reversed + conjugated sync sequence
    AlignedVector _tx_sync_symbol;
    AlignedVector _X;
    AlignedVector _H; // Pre-computed: FFT of _h_padded
    AlignedVector _corr_result;
};

/**
 * @brief QPSK LLR Processor.
 *
 * Provides noise variance estimation and LLR calculation for QPSK modulation.
 */
class QPSK_LLR {
public:
    /**
     * @brief Estimate noise variance from pilot errors.
     *
     * @param symbols Equalized symbols
     * @param pilot_positions Indices of pilot subcarriers
     * @param zc_freq Known ZC sequence in frequency domain
     * @return Estimated noise variance
     */
    static double estimate_noise_variance(const std::vector<AlignedVector>& symbols,
                                          const std::vector<size_t>& pilot_positions,
                                          const AlignedVector& zc_freq) {
        double err_power_acc = 0.0;
        size_t err_count = 0;

        for (const auto& sym : symbols) {
            for (auto p : pilot_positions) {
                if (p < sym.size()) {
                    std::complex<float> y_eq = sym[p];
                    std::complex<float> x_ref = zc_freq[p];
                    auto e = y_eq - x_ref;
                    err_power_acc += std::norm(e);
                    err_count++;
                }
            }
        }

        if (err_count > 8) {
            double noise_var = err_power_acc / err_count;
            return std::max(noise_var, 1e-6);
        }
        return 0.5; // Default value
    }

    /**
     * @brief Compute LLR values for QPSK symbols.
     */
    static void compute_llr(const std::vector<AlignedVector>& symbols,
                            const std::vector<size_t>& data_indices, float llr_scale,
                            AlignedFloatVector& llr_output) {
        const size_t num_data_sc = data_indices.size();
        const size_t total_llr = symbols.size() * num_data_sc * 2;
        llr_output.resize(total_llr);

        float* __restrict__ llr_ptr = llr_output.data();

        for (size_t sym_idx = 0; sym_idx < symbols.size(); ++sym_idx) {
            const auto* __restrict__ sym_ptr = symbols[sym_idx].data();
            float* __restrict__ out_ptr = llr_ptr + sym_idx * num_data_sc * 2;

            // No omp simd: sym_ptr[data_indices[i]] is a gather; scalar matches it.
            for (size_t i = 0; i < num_data_sc; ++i) {
                const size_t k = data_indices[i];
                out_ptr[i * 2] = sym_ptr[k].real() * llr_scale;
                out_ptr[i * 2 + 1] = sym_ptr[k].imag() * llr_scale;
            }
        }
    }

    /**
     * @brief Compute LLR values directly to pre-allocated output buffer.
     */
    static void compute_llr_to_buffer(const std::vector<AlignedVector>& symbols,
                                      const std::vector<size_t>& data_indices, float llr_scale,
                                      float* __restrict__ llr_output) {
        const size_t num_data_sc = data_indices.size();

        for (size_t sym_idx = 0; sym_idx < symbols.size(); ++sym_idx) {
            const auto* __restrict__ sym_ptr = symbols[sym_idx].data();
            float* __restrict__ out_ptr = llr_output + sym_idx * num_data_sc * 2;

            // No omp simd: sym_ptr[data_indices[i]] is a gather; scalar matches it.
            for (size_t i = 0; i < num_data_sc; ++i) {
                const size_t k = data_indices[i];
                out_ptr[i * 2] = sym_ptr[k].real() * llr_scale;
                out_ptr[i * 2 + 1] = sym_ptr[k].imag() * llr_scale;
            }
        }
    }
};

/**
 * @brief Frequency Offset Estimator.
 *
 * Estimates CFO and SFO from pilot phase differences.
 */
class FrequencyOffsetEstimator {
public:
    /**
     * @brief Estimate phase difference between consecutive symbols at each pilot.
     * Returns (beta, alpha) where:
     * - beta: phase slope vs subcarrier (related to SFO)
     * - alpha: constant phase offset (related to CFO)
     *
     * @param symbols Equalized frequency domain symbols
     * @param pilot_positions Indices of pilot subcarriers
     * @param fft_size FFT size
     * @param sync_pos Sync symbol position (to skip)
     * @param pilot_indices Output: actual frequency indices of pilots
     * @param avg_phase_diff Output: average phase difference at each pilot
     * @param weights Output: weights for regression
     * @param actual_symbol_indices Optional actual frame symbol index for each
     *        entry in symbols. When present, only physically adjacent symbol
     *        pairs are accumulated.
     * @param skip_actual_symbol_mask Optional per-actual-symbol mask. When
     *        present, pairs touching masked symbols are ignored.
     * @return true if at least one valid symbol pair and pilot were used.
     */
    static bool compute_pilot_phase_diff(const std::vector<AlignedVector>& symbols,
                                         const std::vector<size_t>& pilot_positions, size_t fft_size,
                                         size_t sync_pos, std::vector<int>& pilot_indices,
                                         std::vector<float>& avg_phase_diff, std::vector<float>& weights,
                                         const std::vector<int>* actual_symbol_indices = nullptr,
                                         const std::vector<uint8_t>* skip_actual_symbol_mask = nullptr) {
        const size_t num_pilots = pilot_positions.size();
        pilot_indices.resize(num_pilots);
        avg_phase_diff.resize(num_pilots);
        weights.assign(num_pilots, 0.0f);

        if (symbols.empty() || num_pilots == 0) {
            return false;
        }
        if (actual_symbol_indices != nullptr && actual_symbol_indices->size() != symbols.size()) {
            return false;
        }

        const bool use_actual_symbols = (actual_symbol_indices != nullptr);
        const size_t first_pair = use_actual_symbols ? 0 : std::min(sync_pos, symbols.size());
        auto pair_allowed = [&](size_t current_idx, size_t next_idx) {
            if (!use_actual_symbols) {
                return true;
            }
            const int current_actual = (*actual_symbol_indices)[current_idx];
            const int next_actual = (*actual_symbol_indices)[next_idx];
            if (current_actual < 0 || next_actual != current_actual + 1) {
                return false;
            }
            if (skip_actual_symbol_mask == nullptr) {
                return true;
            }
            const size_t current_sym = static_cast<size_t>(current_actual);
            const size_t next_sym = static_cast<size_t>(next_actual);
            if (current_sym >= skip_actual_symbol_mask->size() ||
                next_sym >= skip_actual_symbol_mask->size()) {
                return false;
            }
            return (*skip_actual_symbol_mask)[current_sym] == 0 && (*skip_actual_symbol_mask)[next_sym] == 0;
        };

        size_t pair_count = 0;
        for (size_t i = first_pair; i + 1 < symbols.size(); ++i) {
            if (pair_allowed(i, i + 1)) {
                ++pair_count;
            }
        }
        if (pair_count == 0) {
            return false;
        }

        bool used_pilot = false;

        for (size_t j = 0; j < num_pilots; ++j) {
            auto pilot_index = pilot_positions[j];
            std::complex<double> next_current_sum(0.0, 0.0);
            if (pilot_index >= fft_size) {
                pilot_indices[j] = 0;
                avg_phase_diff[j] = 0.0f;
                continue;
            }
            used_pilot = true;

            // NOTE: no omp simd here — the body reduces into a complex<double>
            // accumulator via conj()*mul, which the vectorizer cannot lane-split
            // anyway. The annotation was a no-op and is intentionally omitted.
            for (size_t i = first_pair; i + 1 < symbols.size(); ++i) {
                if (!pair_allowed(i, i + 1)) {
                    continue;
                }
                std::complex<float> current_pilot = symbols[i][pilot_index];
                std::complex<float> next_pilot = symbols[i + 1][pilot_index];
                next_current_sum += std::conj(current_pilot) * next_pilot;
            }

            avg_phase_diff[j] = static_cast<float>(std::arg(next_current_sum));

            // Convert to actual frequency index (-fft_size/2 to fft_size/2-1)
            int freq_index = static_cast<int>(pilot_index);
            if (freq_index >= static_cast<int>(fft_size) / 2) {
                freq_index -= static_cast<int>(fft_size);
            }
            pilot_indices[j] = freq_index;
            weights[j] = static_cast<float>(std::norm(next_current_sum));
        }
        return used_pilot;
    }

    /**
     * @brief Convert alpha (phase per symbol) to CFO in Hz.
     */
    static float alpha_to_cfo(float alpha, size_t fft_size, size_t cp_length, double sample_rate) {
        const float T = static_cast<float>(fft_size + cp_length) / static_cast<float>(sample_rate);
        return alpha / (2.0f * static_cast<float>(M_PI) * T);
    }
};

/**
 * @brief Delay Spectrum Processor.
 *
 * Computes delay (time-domain) spectrum from channel estimate.
 * Manages its own IFFT plan and buffers internally.
 */
class DelayProcessor {
public:
    /**
     * @brief Construct a DelayProcessor with internal IFFT plan.
     * @param fft_size FFT size for the plan
     */
    explicit DelayProcessor(size_t fft_size) : _fft_size(fft_size), _ifft_in(fft_size), _ifft_out(fft_size) {
        _ifft_plan = fftwf_plan_dft_1d(
            static_cast<int>(fft_size), reinterpret_cast<fftwf_complex*>(_ifft_in.data()),
            reinterpret_cast<fftwf_complex*>(_ifft_out.data()), FFTW_BACKWARD, FFTW_MEASURE);
    }

    ~DelayProcessor() {
        if (_ifft_plan)
            fftwf_destroy_plan(_ifft_plan);
    }

    // Non-copyable due to FFTW plans
    DelayProcessor(const DelayProcessor&) = delete;
    DelayProcessor& operator=(const DelayProcessor&) = delete;

    // Move constructible
    DelayProcessor(DelayProcessor&& other) noexcept
        : _fft_size(other._fft_size), _ifft_plan(other._ifft_plan), _ifft_in(std::move(other._ifft_in)),
          _ifft_out(std::move(other._ifft_out)) {
        other._ifft_plan = nullptr;
    }

    /**
     * @brief Compute delay spectrum from channel estimate.
     * Performs FFT shift + IFFT + scaling.
     *
     * @param H_est Channel estimate (frequency domain)
     * @param delay_spectrum Output delay spectrum
     */
    void compute_delay_spectrum(const AlignedVector& H_est, AlignedVector& delay_spectrum) {
        // FFT shift (swap halves)
        const size_t half = _fft_size / 2;

#pragma omp simd
        for (size_t i = 0; i < half; ++i) {
            _ifft_in[i] = H_est[i + half];
            _ifft_in[i + half] = H_est[i];
        }

        // Execute IFFT
        fftwf_execute(_ifft_plan);

        // Scale and copy to output
        const float scale = 1.0f / std::sqrt(static_cast<float>(_fft_size));
        delay_spectrum.resize(_fft_size);

#pragma omp simd
        for (size_t i = 0; i < _fft_size; ++i) {
            delay_spectrum[i] = _ifft_out[i] * scale;
        }
    }

    /**
     * @brief Find peak in delay spectrum and compute statistics.
     *
     * @param delay_spectrum Input delay spectrum
     * @param max_index Output: index of maximum magnitude
     * @param max_mag Output: maximum magnitude value
     * @param avg_mag Output: average magnitude
     * @param cp_length Cyclic prefix length (search range = CP length on both sides)
     */
    static void find_peak(const AlignedVector& delay_spectrum, size_t& max_index, float& max_mag,
                          float& avg_mag, size_t cp_length = 0) {
        const size_t fft_size = delay_spectrum.size();
        max_index = 0;
        max_mag = 0.0f;
        avg_mag = 0.0f;

        // If cp_length is specified, search only within CP range
        // Range: [0, cp_length) and [fft_size - cp_length, fft_size)
        if (cp_length > 0 && cp_length < fft_size) {
            size_t count = 0;

            if (cp_length * 2 >= fft_size) {
                for (size_t i = 0; i < fft_size; ++i) {
                    const float mag = std::abs(delay_spectrum[i]);
                    if (mag > max_mag) {
                        max_mag = mag;
                        max_index = i;
                    }
                    avg_mag += mag;
                    count++;
                }
            } else {
                for (size_t i = 0; i < cp_length; ++i) {
                    const float mag = std::abs(delay_spectrum[i]);
                    if (mag > max_mag) {
                        max_mag = mag;
                        max_index = i;
                    }
                    avg_mag += mag;
                    count++;
                }

                for (size_t i = fft_size - cp_length; i < fft_size; ++i) {
                    const float mag = std::abs(delay_spectrum[i]);
                    if (mag > max_mag) {
                        max_mag = mag;
                        max_index = i;
                    }
                    avg_mag += mag;
                    count++;
                }
            }

            avg_mag /= static_cast<float>(count);
        } else {
            // Original behavior: search entire range
            for (size_t i = 0; i < fft_size; ++i) {
                const float mag = std::abs(delay_spectrum[i]);
                if (mag > max_mag) {
                    max_mag = mag;
                    max_index = i;
                }
                avg_mag += mag;
            }
            avg_mag /= static_cast<float>(fft_size);
        }
    }

    /**
     * @brief Adjust delay index to signed value.
     * Maps indices >= fft_size/2 to negative values.
     */
    static int adjust_delay_index(size_t max_index, size_t fft_size) {
        int adjusted = static_cast<int>(max_index);
        const int half_fft = static_cast<int>(fft_size) / 2;
        if (adjusted >= half_fft) {
            adjusted -= static_cast<int>(fft_size);
        }
        return adjusted;
    }

    /**
     * @brief Quinn's Algorithm for Fractional Delay Estimation.
     * Refines the peak position in the delay spectrum to sub-sample precision.
     *
     * @param spectrum Delay spectrum (complex values)
     * @param max_index Index of the maximum magnitude
     * @return Fractional delay estimate (-0.5 to 0.5 samples)
     */
    static float estimate_fractional_delay(const AlignedVector& spectrum, size_t max_index) {
        const size_t N = spectrum.size();
        if (N < 3)
            return 0.0f;

        const auto& d0 = spectrum[max_index];
        const auto& d_prev = spectrum[(max_index == 0) ? (N - 1) : (max_index - 1)];
        const auto& d_next = spectrum[(max_index == N - 1) ? 0 : (max_index + 1)];
        const auto magnitude = std::abs(d0);

        constexpr float EPSILON = 1e-10f;
        if (magnitude < EPSILON) {
            return 0.0f;
        }

        float alpha1 = 0.0f, alpha2 = 0.0f;
        {
            const float denom = std::real(std::conj(d0) * d0);
            const float num1 = std::real(std::conj(d_prev) * d0);
            const float num2 = std::real(std::conj(d_next) * d0);

            if (denom > EPSILON) {
                alpha1 = num1 / denom;
                alpha2 = num2 / denom;
            } else {
                alpha1 = std::abs(d_prev) / (magnitude + EPSILON);
                alpha2 = std::abs(d_next) / (magnitude + EPSILON);
            }

            // Limit ratio range
            alpha1 = std::max(-0.9999f, std::min(0.9999f, alpha1));
            alpha2 = std::max(-0.9999f, std::min(0.9999f, alpha2));
        }

        const float delta1 = alpha1 / (1.0f - alpha1);
        const float delta2 = -alpha2 / (1.0f - alpha2);

        // Fast NaN check compatible with -ffast-math.
        if (isNaN(delta1) || isNaN(delta2)) {
            return 0.0f;
        }

        const float abs1 = std::abs(delta1);
        const float abs2 = std::abs(delta2);

        float estimate = 0.0f;
        if (abs1 > 2.0f && abs2 > 2.0f) {
            estimate = 0.5f;
        } else if (abs1 > 2.0f) {
            estimate = delta2;
        } else if (abs2 > 2.0f) {
            estimate = delta1;
        } else {
            estimate = (delta1 > 0.0f && delta2 > 0.0f) ? delta2 : delta1;
        }
        // Quinn's estimate is meaningful only within the selected FFT bin.
        // Low-quality/noise peaks can otherwise produce values outside the
        // documented half-bin interval and contaminate SFO tracking.
        return std::max(-0.5f, std::min(0.5f, estimate));
    }

private:
    size_t _fft_size;
    fftwf_plan _ifft_plan = nullptr;
    AlignedVector _ifft_in;
    AlignedVector _ifft_out;
};

// ============== Pure Signal Processing Functions ==============

/**
 * @brief Weighted Linear Regression.
 *
 * Calculates the slope (beta) and intercept (alpha) of a line that best fits the
 * weighted input data points using the least squares method.
 * Used for estimating SFO/SIO and CFO effects where some pilot subcarriers might have higher SNR (weight).
 *
 * @return std::pair<float, float> {slope (beta), intercept (alpha)}
 */
template <typename T>
std::pair<float, float> weightedlinearRegression(const std::vector<T>& x_values,
                                                 const std::vector<float>& y_values,
                                                 const std::vector<float>& weights) {
    if (x_values.size() != y_values.size() || x_values.size() != weights.size() || x_values.empty()) {
        return std::make_pair(0.0f, 0.0f);
    }
    float sum_w = 0.0f, sum_wx = 0.0f, sum_wy = 0.0f;
    float sum_wxx = 0.0f, sum_wxy = 0.0f;
    const int N = x_values.size();

    for (int i = 0; i < N; ++i) {
        const float w = weights[i];
        const float x = static_cast<float>(x_values[i]);
        const float y = y_values[i];
        sum_w += w;
        sum_wx += w * x;
        sum_wy += w * y;
        sum_wxx += w * x * x;
        sum_wxy += w * x * y;
    }

    float beta = 0.0f, alpha = 0.0f;
    float denom = sum_w * sum_wxx - sum_wx * sum_wx;
    if (std::abs(denom) > 1e-10f) {
        beta = (sum_w * sum_wxy - sum_wx * sum_wy) / denom;
        alpha = (sum_wy - beta * sum_wx) / sum_w;
    }
    return std::make_pair(beta, alpha);
}

/**
 * @brief Standard Linear Regression.
 *
 * Calculates the slope (beta) and intercept (alpha) for unweighted data.
 * Used for estimating SFO/SIO across frames using timing offset estimates.
 *
 * @return std::pair<float, float> {slope (beta), intercept (alpha)}
 */
template <typename T>
std::pair<float, float> linearRegression(const std::vector<T>& x_values, const std::vector<float>& y_values) {
    if (x_values.size() != y_values.size() || x_values.empty()) {
        return std::make_pair(0.0f, 0.0f);
    }
    float sum_x = 0.0f, sum_y = 0.0f, sum_xx = 0.0f, sum_xy = 0.0f;
    const int N = x_values.size();

    for (int i = 0; i < N; ++i) {
        const float x = static_cast<float>(x_values[i]);
        const float y = y_values[i];
        sum_x += x;
        sum_y += y;
        sum_xx += x * x;
        sum_xy += x * y;
    }

    float beta = 0.0f, alpha = 0.0f;
    float denom = N * sum_xx - sum_x * sum_x;
    if (std::abs(denom) > 1e-10f) {
        beta = (N * sum_xy - sum_x * sum_y) / denom;
        alpha = (sum_y - beta * sum_x) / N;
    }
    return std::make_pair(beta, alpha);
}

/**
 * @brief Finite Impulse Response (FIR) Filter.
 *
 * Implements a standard FIR filter with a circular buffer for efficiency.
 */
class FIRFilter {
private:
    std::vector<float> coeffs;
    std::vector<float> buffer;
    size_t order;
    size_t index;

public:
    FIRFilter(const std::vector<float>& coefficients)
        : coeffs(coefficients), buffer(coefficients.size(), 0.0f), order(coefficients.size()), index(0) {}

    float process(float input) {
        buffer[index] = input;
        index = (index + 1) % order;

        float output = 0.0f;
        size_t i = index;
        for (size_t j = 0; j < order; j++) {
            output += coeffs[j] * buffer[i];
            i = (i + 1) % order;
        }
        return output;
    }

    void warm_up(float value, size_t samples = 50) {
        for (size_t i = 0; i < samples; i++) {
            process(value);
        }
    }
};

/**
 * @brief Phase Unwrapping Function.
 *
 * Unwraps the phase values in a vector to eliminate 2*pi jumps.
 * Essential for accurate frequency offset estimation from phase differences.
 */
inline void unwrap(std::vector<float>& phase) {
    if (phase.size() > 1) {
        std::vector<float> diffs(phase.size());

#pragma omp simd simdlen(16)
        for (size_t i = 1; i < phase.size(); ++i) {
            float d = phase[i] - phase[i - 1];
            float k = std::round(d / (2 * (float)M_PI));
            d -= k * 2 * (float)M_PI;
            diffs[i] = d;
        }

        for (size_t i = 1; i < phase.size(); ++i) {
            phase[i] = phase[i - 1] + diffs[i];
        }
    }
}

// ============== End of Pure Signal Processing Functions ==============

/**
 * @brief Sampling Frequency Offset (SFO) / Sampling Interval Offset (SIO) Estimator.
 *
 * Estimates the SFO/SIO by tracking the drift of timing offsets over time.
 * Uses a estimation window of timing offset measurements and performs
 * linear regression to determine the rate of change (SIO). Also
 * incorporates a control loop to adjust synchronization.
 */
class SFOEstimator {
public:
    explicit SFOEstimator(size_t window_size)
        : _window_size(window_size), _delay_offsets(window_size, 0.0f), _delay_offsets_indices(window_size) {
        if (window_size < 2) {
            throw std::invalid_argument("SFO regression needs at least two observations");
        }
        std::iota(_delay_offsets_indices.begin(), _delay_offsets_indices.end(), 0);
        reset();
    }

    void reset() {
        _count = 0;
        _err_large_count = 0;
        _pd = 1e-5f;
        _cumulative_delay_offset = 0.0f;
        _cumulative_sensing_delay_offset = 0.0f;
        _sfo_per_frame = 0.0f;
        _physical_sfo_per_frame = 0.0f;
        _timed = {};
        _window_has_gaps = false;
        _has_sfo_estimate = false;
        _first_delay_offset_reading = true;
        std::fill(_delay_offsets.begin(), _delay_offsets.end(), 0.0f);
    }

    /**
     * @brief Observe a delay peak after a known number of physical frames.
     * @param frame_step Frames elapsed since the previous call, including this
     * frame. Zero starts a new timeline with this reading as the first warmup.
     */
    void update(float delay_offset_reading, float alignment, uint64_t frame_step = 1) {
        if (!finite_reading(delay_offset_reading)) {
            apply_alignment_without_observation(alignment, frame_step);
            return;
        }
        advance_frame(alignment, frame_step);
        if (_first_delay_offset_reading) {
            if (++_count >= 10) {
                _first_delay_offset_reading = false;
                _count = 0;
            }
            return;
        }
        const float value = delay_offset_reading + _cumulative_delay_offset;
        _delay_offsets[_count] = value;
        _timed.observe(value, ++_count);
        if (_count == _window_size) {
            // Keep the original observation-index fit and feedback loop.
            // Clamp the two rates independently: a sparse observation stream
            // can move >1 sample per peak but <1 sample per physical frame.
            const float slope = linearRegression(_delay_offsets_indices, _delay_offsets).first;
            _sfo_per_frame = finite_reading(slope) && std::abs(slope) <= 1.0f ? slope : 0.0f;
            _window_has_gaps = _timed.gaps;
            _physical_sfo_per_frame = _window_has_gaps ? _timed.rate() : _sfo_per_frame;
            _timed = {};
            _count = 0;
            _cumulative_delay_offset = 0.0f;
            _has_sfo_estimate = true;
        }
        _cumulative_sensing_delay_offset += _sfo_per_frame;
        const float err = delay_offset_reading - _cumulative_sensing_delay_offset;
        if (std::abs(err) > 0.1f) {
            if (++_err_large_count > 100) {
                _pd = 1e-2f;
            }
        } else {
            _err_large_count = 0;
            _pd = 1e-5f;
        }
        _cumulative_sensing_delay_offset += _pd * err;
    }

    /**
     * @brief Preserve delay-coordinate continuity when an RX alignment commits
     *        on a frame whose delay peak is not trustworthy.
     *
     * The alignment receipt must still update the accumulated coordinate, but
     * the invalid delay observation itself must not enter the SFO regression.
     * This advances the same clock as update(), even for zero alignment.
     */
    void apply_alignment_without_observation(float alignment, uint64_t frame_step = 1) {
        advance_frame(alignment, frame_step);
        if (!_first_delay_offset_reading) {
            _timed.gaps = true;
        }
    }

    /** Legacy rate per valid observation, also used by the delay control loop. */
    float get_sfo_per_frame() const { return _sfo_per_frame; }
    /** Slope in samples per elapsed frame over the last complete observation window. */
    float get_physical_sfo_per_frame() const { return _physical_sfo_per_frame; }
    bool window_has_gaps() const { return _window_has_gaps; }
    float get_sensing_delay_offset() const { return _cumulative_sensing_delay_offset; }
    /** True after the first full regression window has produced an SFO estimate. */
    bool has_estimate() const { return _has_sfo_estimate; }

private:
    struct TimedFit {
        double elapsed = 0, mean_x = 0, mean_y = 0, xx = 0, xy = 0;
        float first = 0;
        bool gaps = false;

        void observe(float value, size_t count) {
#if defined(__clang__) && defined(__FAST_MATH__)
#pragma clang fp reassociate(off)
#endif
            if (count == 1) {
                first = value;
            }
            // Center time and value at the first peak. Welford's sums avoid
            // subtracting two large raw moments on irregular time grids.
            const double y = std::fma(1.0, static_cast<double>(value), -static_cast<double>(first));
            const double dx = elapsed - mean_x, dy = y - mean_y;
            mean_x += dx / count;
            mean_y += dy / count;
            xx += dx * (elapsed - mean_x);
            xy += dy * (elapsed - mean_x);
        }

        float rate() const {
            const double slope = xy / xx;
            return std::abs(slope) <= 1.0 ? static_cast<float>(slope) : 0.0f;
        }
    };

    static bool finite_reading(float value) {
        // The UE is built with -ffast-math.
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & 0x7f800000u) != 0x7f800000u;
    }

    void advance_frame(float alignment, uint64_t frame_step) {
        if (frame_step == 0 || !finite_reading(alignment)) {
            reset();
        }
        if (_first_delay_offset_reading) {
            return;
        }
        if (_count) {
            _timed.elapsed += static_cast<double>(frame_step);
        }
        _timed.gaps |= frame_step > 1;
        _cumulative_delay_offset += alignment;
        _cumulative_sensing_delay_offset -= alignment;
    }

    size_t _window_size;
    size_t _count = 0;
    size_t _err_large_count = 0;
    float _pd = 1e-5;

    std::vector<float> _delay_offsets;
    std::vector<int> _delay_offsets_indices;

    float _cumulative_delay_offset = 0.0f;
    bool _first_delay_offset_reading = true;
    float _sfo_per_frame = 0.0f;
    float _physical_sfo_per_frame = 0.0f;
    TimedFit _timed;
    bool _window_has_gaps = false;
    float _cumulative_sensing_delay_offset = 0.0f;
    bool _has_sfo_estimate = false;
};

#endif // OPENISAC_DSP_OFDM_HPP
