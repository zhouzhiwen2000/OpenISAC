#ifndef OPENISAC_RADIO_RXGAIN_HPP
#define OPENISAC_RADIO_RXGAIN_HPP

#include "runtime/Frames.hpp"
#include <chrono>
#include "config/FrameLayout.hpp"

/**
 * @brief Per-command timestamp gates for demod control actions.
 *
 * Each control action type keeps an independent "last executed" USRP timestamp.
 * A frame is allowed to issue a control action only if its source timestamp is
 * newer than the last execution timestamp of that same action type.
 */
class DemodControlTimeGates {
public:
    bool allow_reset(int64_t source_time_ns) const {
        return allow_for(_last_reset_exec_time_ns, source_time_ns);
    }

    bool allow_alignment(int64_t source_time_ns) const {
        return allow_for(_last_alignment_exec_time_ns, source_time_ns);
    }

    bool allow_freq_adjust(int64_t source_time_ns) const {
        return allow_for(_last_freq_adjust_exec_time_ns, source_time_ns);
    }

    bool allow_rx_gain_adjust(int64_t source_time_ns) const {
        return allow_for(_last_rx_gain_exec_time_ns, source_time_ns);
    }

    void mark_reset(int64_t exec_time_ns) { mark(_last_reset_exec_time_ns, exec_time_ns); }

    void mark_alignment(int64_t exec_time_ns) { mark(_last_alignment_exec_time_ns, exec_time_ns); }

    void mark_freq_adjust(int64_t exec_time_ns) { mark(_last_freq_adjust_exec_time_ns, exec_time_ns); }

    void mark_rx_gain_adjust(int64_t exec_time_ns) { mark(_last_rx_gain_exec_time_ns, exec_time_ns); }

    void mark_reset_now(const radio::TimeSpec& now) { mark_reset(time_spec_to_ns(now)); }

    void mark_alignment_now(const radio::TimeSpec& now) { mark_alignment(time_spec_to_ns(now)); }

    void mark_freq_adjust_now(const radio::TimeSpec& now) { mark_freq_adjust(time_spec_to_ns(now)); }

    void mark_rx_gain_adjust_now(const radio::TimeSpec& now) { mark_rx_gain_adjust(time_spec_to_ns(now)); }

private:
    static bool allow_for(const std::atomic<int64_t>& last_exec_time_ns, int64_t source_time_ns) {
        if (source_time_ns < 0) {
            return true;
        }
        const int64_t last_exec_ns = last_exec_time_ns.load(std::memory_order_acquire);
        return last_exec_ns < 0 || source_time_ns > last_exec_ns;
    }

    static void mark(std::atomic<int64_t>& last_exec_time_ns, int64_t exec_time_ns) {
        last_exec_time_ns.store(exec_time_ns, std::memory_order_release);
    }

    std::atomic<int64_t> _last_reset_exec_time_ns{-1};
    std::atomic<int64_t> _last_alignment_exec_time_ns{-1};
    std::atomic<int64_t> _last_freq_adjust_exec_time_ns{-1};
    std::atomic<int64_t> _last_rx_gain_exec_time_ns{-1};
};

struct RxAgcAdjustment {
    double next_gain_db = 0.0;
    double delta_db = 0.0;
    double observed_peak = 0.0;
    double observed_peak_db = -120.0;
    double filtered_peak_db = -120.0;
    double peak_ratio = 0.0;
    double max_sync_sample_component = 0.0;
    size_t near_full_scale_count = 0;
    size_t hard_full_scale_count = 0;
    bool saturation_detected = false;
};

class HardwareRxAgc {
public:
    explicit HardwareRxAgc(const Config& cfg)
        : _enabled(cfg.rf_sampling.rx_agc_enable), _low_threshold_db(cfg.rf_sampling.rx_agc_low_threshold_db),
          _high_threshold_db(cfg.rf_sampling.rx_agc_high_threshold_db),
          _max_step_db(cfg.rf_sampling.rx_agc_max_step_db),
          _update_frames(std::max<size_t>(1, cfg.rf_sampling.rx_agc_update_frames)) {}

    void initialize(double initial_gain_db, double hw_min_gain_db, double hw_max_gain_db) {
        _min_gain_db = std::min(hw_min_gain_db, hw_max_gain_db);
        _max_gain_db = std::max(hw_min_gain_db, hw_max_gain_db);
        _current_gain_db = std::clamp(initial_gain_db, _min_gain_db, _max_gain_db);
        _frames_since_update = 0;
        _filtered_peak_db = -120.0;
        _has_filtered_peak = false;
        _last_error_direction = 0;
        _stable_error_count = 0;
        _saturation_rise_holdoff = 0;
    }

    bool enabled() const { return _enabled; }

    void sync_to_gain(double gain_db) {
        _current_gain_db = std::clamp(gain_db, _min_gain_db, _max_gain_db);
        _frames_since_update = 0;
        _filtered_peak_db = -120.0;
        _has_filtered_peak = false;
        _last_error_direction = 0;
        _stable_error_count = 0;
        _saturation_rise_holdoff = 0;
    }

    template <typename ApplyGainFn>
    bool maybe_apply_from_delay_peak(float peak_mag, float average_mag,
                                     const std::complex<float>* sync_symbol_samples,
                                     size_t sync_symbol_sample_count, int64_t source_time_ns,
                                     const DemodControlTimeGates& time_gates, ApplyGainFn&& apply_gain,
                                     RxAgcAdjustment* applied_adjustment = nullptr) {
        if (!_enabled || !time_gates.allow_rx_gain_adjust(source_time_ns)) {
            return false;
        }
        if (!std::isfinite(peak_mag) || peak_mag <= 0.0f) {
            return false;
        }

        RxAgcAdjustment adjustment;
        analyze_sync_symbol_saturation(sync_symbol_samples, sync_symbol_sample_count, adjustment);

        if (!adjustment.saturation_detected && (!std::isfinite(average_mag) || average_mag <= 0.0f)) {
            return false;
        }

        if (!adjustment.saturation_detected) {
            const double peak_ratio = static_cast<double>(peak_mag) / static_cast<double>(average_mag);
            constexpr double kMinAgcPeakRatio = 8.0;
            if (peak_ratio < kMinAgcPeakRatio) {
                return false;
            }
            adjustment.peak_ratio = peak_ratio;
        }

        if (!observe_delay_peak(static_cast<double>(peak_mag), adjustment)) {
            return false;
        }
        apply_gain(adjustment.next_gain_db);
        if (applied_adjustment != nullptr) {
            *applied_adjustment = adjustment;
        }
        return true;
    }

private:
    bool observe_delay_peak(double peak_mag, RxAgcAdjustment& adjustment) {
        if (!_enabled || !std::isfinite(peak_mag) || peak_mag <= 0.0) {
            return false;
        }
        if (++_frames_since_update < _update_frames) {
            return false;
        }
        _frames_since_update = 0;

        constexpr double kMinPeak = 1e-12;
        const double peak_clamped = std::max(peak_mag, kMinPeak);
        adjustment.observed_peak = peak_clamped;
        adjustment.observed_peak_db = 20.0 * std::log10(peak_clamped);
        if (!_has_filtered_peak) {
            _filtered_peak_db = adjustment.observed_peak_db;
            _has_filtered_peak = true;
        } else {
            constexpr double kPeakDbEmaAlpha = 0.25;
            _filtered_peak_db =
                (1.0 - kPeakDbEmaAlpha) * _filtered_peak_db + kPeakDbEmaAlpha * adjustment.observed_peak_db;
        }
        adjustment.filtered_peak_db = _filtered_peak_db;

        double delta_db = 0.0;
        if (adjustment.saturation_detected) {
            delta_db = -_max_step_db;
            _saturation_rise_holdoff = kSaturationRiseHoldoffUpdates;
        } else if (adjustment.filtered_peak_db < _low_threshold_db) {
            delta_db = _low_threshold_db - adjustment.filtered_peak_db;
        } else if (adjustment.filtered_peak_db > _high_threshold_db) {
            delta_db = _high_threshold_db - adjustment.filtered_peak_db;
        } else {
            _last_error_direction = 0;
            _stable_error_count = 0;
            if (_saturation_rise_holdoff > 0) {
                --_saturation_rise_holdoff;
            }
            return false;
        }

        if (!adjustment.saturation_detected && delta_db > 0.0 && _saturation_rise_holdoff > 0) {
            --_saturation_rise_holdoff;
            return false;
        }

        constexpr size_t kRequiredStableErrorCount = 2;
        const int error_direction = (delta_db > 0.0) ? 1 : -1;
        if (!adjustment.saturation_detected && error_direction != _last_error_direction) {
            _last_error_direction = error_direction;
            _stable_error_count = 1;
            return false;
        }
        if (!adjustment.saturation_detected) {
            ++_stable_error_count;
        } else {
            _last_error_direction = error_direction;
            _stable_error_count = kRequiredStableErrorCount;
        }
        if (_stable_error_count < kRequiredStableErrorCount) {
            return false;
        }
        _stable_error_count = 0;

        delta_db = std::clamp(delta_db, -_max_step_db, _max_step_db);
        const double next_gain_db = std::clamp(_current_gain_db + delta_db, _min_gain_db, _max_gain_db);
        if (std::abs(next_gain_db - _current_gain_db) < 0.25) {
            return false;
        }

        adjustment.delta_db = next_gain_db - _current_gain_db;
        adjustment.next_gain_db = next_gain_db;
        _current_gain_db = next_gain_db;
        return true;
    }

    static void analyze_sync_symbol_saturation(const std::complex<float>* samples, size_t count,
                                               RxAgcAdjustment& adjustment) {
        if (samples == nullptr || count == 0) {
            return;
        }

        constexpr float kNearFullScaleThreshold = 0.65f;
        constexpr float kHardFullScaleThreshold = 0.7f;
        const size_t near_count_limit = std::max<size_t>(8, count / 100);

        uint64_t near_count = 0;
        uint64_t hard_count = 0;
        float max_component = 0.0f;

#pragma omp simd simdlen(16) reduction(max : max_component) reduction(+ : near_count, hard_count)
        for (size_t i = 0; i < count; ++i) {
            const float i_abs = std::fabs(samples[i].real());
            const float q_abs = std::fabs(samples[i].imag());
            const float component_abs = (i_abs > q_abs) ? i_abs : q_abs;
            max_component = (component_abs > max_component) ? component_abs : max_component;
            near_count += static_cast<uint64_t>(component_abs >= kNearFullScaleThreshold);
            hard_count += static_cast<uint64_t>(component_abs >= kHardFullScaleThreshold);
        }

        adjustment.max_sync_sample_component = static_cast<double>(max_component);
        adjustment.near_full_scale_count = static_cast<size_t>(near_count);
        adjustment.hard_full_scale_count = static_cast<size_t>(hard_count);
        adjustment.saturation_detected = (hard_count > 0) || (near_count >= near_count_limit);
    }

    bool _enabled = false;
    double _low_threshold_db = 11.0;
    double _high_threshold_db = 13.0;
    double _max_step_db = 3.0;
    size_t _update_frames = 1;
    size_t _frames_since_update = 0;
    double _min_gain_db = 0.0;
    double _max_gain_db = 0.0;
    double _current_gain_db = 0.0;
    double _filtered_peak_db = -120.0;
    bool _has_filtered_peak = false;
    int _last_error_direction = 0;
    size_t _stable_error_count = 0;
    static constexpr size_t kSaturationRiseHoldoffUpdates = 4;
    size_t _saturation_rise_holdoff = 0;
};

class SyncSearchRxGainSweep {
public:
    explicit SyncSearchRxGainSweep(const Config& cfg)
        : _enabled(cfg.rf_sampling.rx_agc_enable), _default_gain_db(cfg.rf_sampling.rx_gain) {}

    void initialize(double default_gain_db, double min_gain_db, double max_gain_db) {
        _min_gain_db = std::min(min_gain_db, max_gain_db);
        _max_gain_db = std::max(min_gain_db, max_gain_db);
        _default_gain_db = std::clamp(default_gain_db, _min_gain_db, _max_gain_db);
        _current_gain_db = _default_gain_db;
        _frames_without_sync = 0;
    }

    bool enabled() const { return _enabled; }

    template <typename ApplyGainFn, typename SyncAgcFn>
    bool reset_to_default(ApplyGainFn&& apply_gain, SyncAgcFn&& sync_agc, double* applied_gain_db = nullptr) {
        if (!_enabled) {
            return false;
        }
        _frames_without_sync = 0;
        const double next_gain_db = std::clamp(_default_gain_db, _min_gain_db, _max_gain_db);
        const bool changed = std::abs(next_gain_db - _current_gain_db) >= 0.25;
        _current_gain_db = next_gain_db;
        sync_agc(_current_gain_db);
        if (!changed) {
            return false;
        }
        apply_gain(_current_gain_db);
        if (applied_gain_db != nullptr) {
            *applied_gain_db = _current_gain_db;
        }
        return true;
    }

    void note_sync_found() { _frames_without_sync = 0; }

    template <typename ApplyGainFn, typename SyncAgcFn>
    bool on_search_miss(size_t equivalent_frames, ApplyGainFn&& apply_gain, SyncAgcFn&& sync_agc,
                        double* applied_gain_db = nullptr) {
        if (!_enabled || equivalent_frames == 0) {
            return false;
        }
        _frames_without_sync += equivalent_frames;
        if (_frames_without_sync < kFramesPerStep) {
            return false;
        }
        _frames_without_sync %= kFramesPerStep;

        const double next_gain_db = (_current_gain_db >= _max_gain_db - 1e-6)
                                        ? _min_gain_db
                                        : std::min(_current_gain_db + kGainStepDb, _max_gain_db);
        if (std::abs(next_gain_db - _current_gain_db) < 0.25) {
            return false;
        }

        _current_gain_db = next_gain_db;
        sync_agc(_current_gain_db);
        apply_gain(_current_gain_db);
        if (applied_gain_db != nullptr) {
            *applied_gain_db = _current_gain_db;
        }
        return true;
    }

private:
    static constexpr size_t kFramesPerStep = 10;
    static constexpr double kGainStepDb = 1.0;

    bool _enabled = false;
    double _default_gain_db = 0.0;
    double _current_gain_db = 0.0;
    double _min_gain_db = 0.0;
    double _max_gain_db = 0.0;
    size_t _frames_without_sync = 0;
};

#endif // OPENISAC_RADIO_RXGAIN_HPP
