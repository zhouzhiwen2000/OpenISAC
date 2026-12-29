#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "UplinkRxTiming.hpp"
#include "UplinkTimingControl.hpp"

namespace {
constexpr int64_t kPeriod = 115200;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void check_frame(UplinkRxTiming& timing, int64_t first, uint64_t expected, int64_t error = 0) {
    uint64_t frame = 0;
    int64_t residual = 0;
    require(timing.frame_offset(first, frame, residual), "valid RX timestamp rejected");
    require(frame == expected, "incorrect absolute frame offset");
    require(residual == error, "incorrect RX boundary residual");
}

void test_startup_control() {
    using namespace std::chrono_literals;
    UplinkTimingControl target(-10);
    const auto start = UplinkTimingControl::Clock::time_point{};
    require(target.samples() == -10, "missing initial DUTI");
    require(target.try_set(10, start), "startup command rejected");
    UplinkRxTiming timing(kPeriod);
    require(timing.start(target.samples()) == 10, "startup command lost during prefill");
    require(!target.try_set(0, start + 49ms) && target.samples() == 10, "rate-limited DUTI changed");
    require(target.try_set(-5, start + 50ms), "DUTI rejected at rate limit");
    require(timing.duti() == 10 && target.samples() == -5, "pending DUTI rewrote the current frame");
    timing.adjust(target.samples());
    require(timing.duti() == -5, "next frame missed DUTI change");
}

void test_sim_ertm() {
    UplinkRxTiming timing(kPeriod);
    require(timing.start(-10) == kPeriod - 10, "negative DUTI must seek forward");
    require(timing.duti() == -10, "eRTM must carry the signed DUTI");
    check_frame(timing, kPeriod - 10, 1);
    check_frame(timing, 882 * kPeriod - 10, 882);
    require(timing.next_without_timestamp() == 883, "missing timestamp after frame 882");
    check_frame(timing, 884 * kPeriod - 9, 884, 1);
    check_frame(timing, 885 * kPeriod - 11, 885, -1);

    // Restart at a new anchor with the same physical phase but a different signed DUTI.
    require(timing.start(kPeriod - 10) == kPeriod - 10, "positive offset changed");
    require(timing.duti() == kPeriod - 10, "large positive DUTI changed sign");
    check_frame(timing, kPeriod - 10, 0);
    require(timing.start(-10) == kPeriod - 10, "restart lost negative offset");
    require(timing.next_without_timestamp() == 1, "fallback lost initial frame carry");
    require(timing.start(0) == 0 && timing.next_without_timestamp() == 0, "restart leaked state");
}

void test_adjustments(int32_t period) {
    UplinkRxTiming stamped(period), fallback(period);
    int64_t first = stamped.start(0);
    fallback.start(0);
    for (int32_t requested :
         {0, 10, -10, -10, 0, -1, period - 1, 1 - period, 10, period, -period, period + 10, -period - 10,
          std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::min()}) {
        const auto skip = stamped.adjust(requested);
        require(skip == fallback.adjust(requested), "timestamp-dependent discard");
        require(skip >= 0 && skip < period, "discard out of range");
        first += skip;
        const int32_t signed_duti = requested % period;
        require(stamped.duti() == signed_duti, "wrong reported DUTI after control change");
        require((first - signed_duti) % period == 0, "wrong RX phase");
        const uint64_t expected = (first - signed_duti) / period;
        check_frame(stamped, first, expected);
        require(fallback.next_without_timestamp() == expected, "fallback drift at runtime DUTI change");
        first += period;
    }
}
} // namespace

int main() {
    try {
        test_startup_control();
        test_sim_ertm();
        test_adjustments(kPeriod);
        test_adjustments(101);
        UplinkRxTiming timing(kPeriod);
        uint64_t frame = 0;
        int64_t residual = 0;
        require(!timing.frame_offset(std::numeric_limits<int64_t>::min(), frame, residual),
                "missing timestamp accepted");
        require(!timing.frame_offset(-kPeriod / 2, frame, residual), "stale timestamp accepted");
        check_frame(timing, -1, 0, -1);
        check_frame(timing, kPeriod / 2, 1, -kPeriod / 2);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
