#ifndef OPENISAC_UE_FRAME_INTERVALS_HPP
#define OPENISAC_UE_FRAME_INTERVALS_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "AirFrameClock.hpp"

/** @brief Elapsed frames between committed UE boundaries, including skipped processing slots. */
class UeFrameIntervals {
public:
    /** @brief A zero step invalidates the previous window. An unanchored receiver can use RX time. */
    uint64_t step(const AirFrameIdentity& now, uint64_t generation, int alignment, double rate,
                  size_t period_samples, size_t cp_length) {
        const auto last = _previous;
        const bool first = !_initialized;
        const bool same = generation == _generation;
        _previous = now;
        _generation = generation;
        _initialized = true;
        if (first)
            return 1;
        if (!same) {
            return 0;
        }
        uint64_t frames = 0;
        if (now.valid && last.valid) {
            if (now.timeline_epoch != last.timeline_epoch || now.frame_seq <= last.frame_seq) {
                return 0;
            }
            frames = now.frame_seq - last.frame_seq;
        }
        if (last.ue_frame_start_time_ns >= 0 && now.ue_frame_start_time_ns >= 0 && rate > 0 &&
            period_samples) {
            const auto dt = now.ue_frame_start_time_ns - last.ue_frame_start_time_ns;
            // The RX boundary already includes the integer alignment applied to this frame.
            const double elapsed = (double(dt) * 1e-9 * rate - alignment) / double(period_samples);
            if (!(elapsed >= 0.5 && elapsed < double(INT64_MAX))) {
                return 0;
            }
            const auto rounded = static_cast<uint64_t>(std::round(elapsed));
            // Bound the two synchronization refinements plus timestamp rounding.
            const double guard = 2.0 * std::min<size_t>(32, cp_length / 2) * rounded + 1.0 + rate * 1e-9;
            if ((frames && frames != rounded) ||
                std::abs(elapsed - double(rounded)) * period_samples > guard) {
                return 0;
            }
            return rounded;
        }
        // At startup some backends supply neither a timestamp nor an air identity.
        // Preserve the ordinary per-call sample clock until either is available.
        return frames ? frames : 1;
    }

    /** @brief Forget both the previous frame identity and its RX clock. */
    void reset() { _initialized = false; }

private:
    AirFrameIdentity _previous;
    uint64_t _generation = 0;
    bool _initialized = false;
};

#endif // OPENISAC_UE_FRAME_INTERVALS_HPP
