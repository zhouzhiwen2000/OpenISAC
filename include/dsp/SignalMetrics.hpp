#ifndef OPENISAC_DSP_SIGNALMETRICS_HPP
#define OPENISAC_DSP_SIGNALMETRICS_HPP

#include <iomanip>
#include <sstream>
#include "config/Config.hpp"

inline float corrected_impulse_snr_linear(float raw_impulse_snr_linear, size_t fft_size, size_t cp_length) {
    if (fft_size == 0 || cp_length == 0) {
        return raw_impulse_snr_linear;
    }
    return raw_impulse_snr_linear * static_cast<float>(cp_length) / static_cast<float>(fft_size);
}

inline double noise_variance_from_snr_linear(double snr_linear) {
    return (snr_linear > 1e-12) ? (1.0 / snr_linear) : 1e12;
}

inline double frame_duration_from_cfg(const Config& cfg) {
    if (cfg.rf_sampling.sample_rate <= 0.0)
        return 1.0;
    return static_cast<double>(cfg.samples_per_frame()) / cfg.rf_sampling.sample_rate;
}

inline uint32_t reset_hold_frames_from_cfg(const Config& cfg) {
    const double frame_duration_s = frame_duration_from_cfg(cfg);
    if (frame_duration_s <= 0.0)
        return 1;
    const double hold_frames = std::ceil(cfg.sync_tracking.reset_hold_s / frame_duration_s);
    return static_cast<uint32_t>(std::max(1.0, hold_frames));
}

inline std::string format_freq_hz(double value_hz) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(5) << value_hz;
    return oss.str();
}

#endif // OPENISAC_DSP_SIGNALMETRICS_HPP
