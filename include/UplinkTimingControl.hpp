#ifndef OPENISAC_UPLINK_TIMING_CONTROL_HPP
#define OPENISAC_UPLINK_TIMING_CONTROL_HPP

#include <atomic>
#include <chrono>
#include <cstdint>

/**
 * @brief Signed DUTI or TADV target owned by the BS or UE for its entire session.
 *
 * The control thread is the only writer. Workers sample the target at frame
 * boundaries and record the value actually applied in their own frame history.
 */
class UplinkTimingControl {
public:
    using Clock = std::chrono::steady_clock;

    /** @brief Initialize from YAML before accepting control requests. */
    explicit UplinkTimingControl(int32_t initial_samples) : _samples(initial_samples) {}

    /** @brief Read the latest accepted command in samples, even with uplink disabled. */
    int32_t samples() const noexcept { return _samples.load(std::memory_order_relaxed); }

    /** @brief Accept at most one change per 50 ms on the control thread. */
    bool try_set(int32_t samples, Clock::time_point now = Clock::now()) noexcept {
        if (now < _next_update)
            return false;
        _next_update = now + std::chrono::milliseconds(50);
        _samples.store(samples, std::memory_order_relaxed);
        return true;
    }

private:
    std::atomic<int32_t> _samples;
    Clock::time_point _next_update = Clock::time_point::min();
};

#endif // OPENISAC_UPLINK_TIMING_CONTROL_HPP
