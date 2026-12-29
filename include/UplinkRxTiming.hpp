#ifndef OPENISAC_UPLINK_RX_TIMING_HPP
#define OPENISAC_UPLINK_RX_TIMING_HPP

#include <cstdint>
#include <limits>
#include <stdexcept>

/** @brief Pair BS uplink RX windows with the TX frame anchor.
 *
 * The window of frame n starts at n * period + DUTI. Only the forward
 * discard count wraps to a non-negative phase. Frame IDs and eRTM must
 * use the same signed DUTI, including when timestamps are unavailable.
 */
class UplinkRxTiming {
public:
    /** @brief Set the number of samples in one downlink frame. */
    explicit UplinkRxTiming(int64_t period) : _period(period) {
        if (period <= 0)
            throw std::invalid_argument("Invalid uplink frame period");
    }

    /** @brief Establish a new stream anchor and return the initial discard count. */
    int64_t start(int32_t requested) {
        _duti = 0;
        _next_frame = 0;
        return adjust(requested);
    }

    /** @brief Apply a control change at a frame boundary and return the forward skip. */
    int64_t adjust(int32_t requested) {
        if (requested == _duti)
            return 0;
        // Keep the sign of the configured within-frame offset. For example,
        // -10 and period-10 have identical phase but different frame IDs.
        const auto target = static_cast<int32_t>(requested % _period);
        int64_t skip = static_cast<int64_t>(target) - _duti;
        _duti = target;
        // Each wrap to avoid reading backwards also advances the frame ID.
        while (skip < 0) {
            skip += _period;
            ++_next_frame;
        }
        // A change from a negative offset to a large positive one can cross
        // the same boundary in reverse. Keep the physical skip below one frame.
        if (skip >= _period) {
            skip -= _period;
            --_next_frame;
        }
        return skip;
    }

    /** @brief Signed timing difference to report alongside this measurement. */
    int32_t duti() const { return _duti; }

    /** @brief Resolve a timestamp relative to the stream anchor to the nearest frame.
     * Returns false on missing metadata or a frame preceding the anchor.
     */
    bool frame_offset(int64_t first_sample, uint64_t& frame, int64_t& residual) {
        if (first_sample == std::numeric_limits<int64_t>::min() ||
            first_sample < int64_t(_duti) - (_period - 1) / 2)
            return false;
        // The range check above ensures a non-negative rounded numerator.
        const auto shifted = static_cast<uint64_t>(first_sample) + _period / 2 - _duti;
        frame = shifted / _period;
        residual = static_cast<int64_t>(shifted % _period) - _period / 2;
        _next_frame = frame + 1;
        return true;
    }

    /** @brief Consume one complete frame without a timestamp. */
    uint64_t next_without_timestamp() { return _next_frame++; }

private:
    const int64_t _period;
    int32_t _duti = 0;
    uint64_t _next_frame = 0;
};

#endif // OPENISAC_UPLINK_RX_TIMING_HPP
