#ifndef OPENISAC_TIMING_DELAYWINDOW_HPP
#define OPENISAC_TIMING_DELAYWINDOW_HPP

#include <cstdlib>
#include "config/Config.hpp"

/** @brief Per-frame delay decision thresholds in sample units. */
struct DelayWindow {
    int magnitude;
    int step;
    int reset_threshold;
    int cp_length;
    bool large;
    bool sync_enabled;
    bool align;
    bool beyond_cp;
};

/** @brief Classify delay before issuing any alignment, reset or gain commands. */
inline DelayWindow classify_delay(const Config& cfg, int error) {
    const int abs_delay_err = std::abs(error);
    const int delay_adjust_step = cfg.sync_tracking.delay_adjust_step;
    const int delay_reset_err_thresh = delay_adjust_step + 5;
    const int cp_length = static_cast<int>(cfg.ofdm.cp_length);
    const bool large_delay_err = abs_delay_err > delay_reset_err_thresh;
    const bool sync_enabled = cfg.sync_tracking.software_sync || cfg.sync_tracking.hardware_sync;
    const bool err_in_align_window = abs_delay_err >= delay_adjust_step && abs_delay_err < cp_length;
    const bool err_beyond_cp = abs_delay_err >= cp_length;

    return {abs_delay_err,   delay_adjust_step, delay_reset_err_thresh, cp_length,
            large_delay_err, sync_enabled,      err_in_align_window,    err_beyond_cp};
}

#endif // OPENISAC_TIMING_DELAYWINDOW_HPP
