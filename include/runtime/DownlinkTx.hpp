#ifndef OPENISAC_RUNTIME_DOWNLINKTX_HPP
#define OPENISAC_RUNTIME_DOWNLINKTX_HPP

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
#include "RadioBackend.hpp"
#include "TimedStreamRestart.hpp"
#include "TxBurstRecovery.hpp"

namespace downlink_tx {
/** @brief Hardware submits one complete frame. Only SIM retries a partial ring write. */
template <class Stream, class Device>
size_t send_frame(Stream& stream, Device* device, const std::atomic<bool>& running, bool simulated,
                  const radio::sample_t* data, size_t count, radio::TxMetadata md) {
    if (!count)
        return 0;
    if (!simulated)
        return stream.send(data, count, md, 2.0);
    size_t offset = 0;
    while (offset < count && running.load(std::memory_order_relaxed)) {
        const auto sent = stream.send(data + offset, count - offset, md, 2.0);
        if (!sent) {
            if (device && device->running())
                continue;
            break;
        }
        offset += sent;
        md.start_of_burst = false;
        md.has_time_spec = false;
    }
    return offset;
}

/** @brief One recovery attempt on the original frame grid, in device ticks. */
struct Restart {
    long long start;
    long long arm_deadline;
    uint64_t skipped;
};

struct Timing {
    double tick_rate;
    long long frame_ticks;
    static constexpr double kSubmitLeadSec = 0.25;

    /** @brief Leave one second after the previous burst and retain the original frame phase. */
    Restart restart(long long now, long long next, long long previous) const {
        const auto lead = std::max(frame_ticks, static_cast<long long>(std::ceil(tick_rate)));
        const auto target = serialized_tx_restart_target_ticks(now, lead, previous);
        const auto skipped = next < target ? 1 + (target - next - 1) / frame_ticks : 0;
        const auto start = next + skipped * frame_ticks;
        const auto submit =
            std::max(frame_ticks, static_cast<long long>(std::ceil(kSubmitLeadSec * tick_rate)));
        return {start, start - submit, static_cast<uint64_t>(skipped)};
    }

    /** @brief Hold a timed start until the radio can accept its first packet. */
    void wait_for_submit(radio::IDevice* device, const std::atomic<bool>& running, long long ticks) const {
        if (!device || !device->supports(radio::Capability::TimedTx) ||
            !device->supports(radio::Capability::FreeRunningClock))
            return;
        const auto time = radio::TimeSpec::from_ticks(ticks, tick_rate);
        while (running.load(std::memory_order_relaxed)) {
            const double wait = (time - device->time_now()).get_real_secs() - kSubmitLeadSec;
            if (wait <= 0)
                break;
            std::this_thread::sleep_for(std::chrono::duration<double>(std::min(wait, 0.05)));
        }
    }
};

/** @brief Request the same air frame on every receiver and wait for their individual acknowledgements.
 * @return Pending if the deadline expires or the session stops.
 */
template <class Uplink, class Channels, class Expired>
TimedStreamRestartStatus arm_receivers(Uplink* uplink, Channels& channels, radio::TimeSpec time, uint64_t seq,
                                       const std::atomic<bool>& running, Expired expired) {
    using Status = TimedStreamRestartStatus;
    const auto ul_id = uplink ? uplink->request_reacquire(time, seq) : 0;
    std::vector<uint64_t> ids;
    ids.reserve(channels.size());
    for (auto& ch : channels)
        ids.push_back(ch->request_reacquire(time, seq));
    while (running.load(std::memory_order_relaxed)) {
        auto status = uplink ? uplink->reacquire_status(ul_id) : Status::Armed;
        if (status == Status::Failed)
            return status;
        for (size_t i = 0; i < ids.size(); ++i) {
            auto lane = channels[i]->reacquire_status(ids[i]);
            if (lane == Status::Failed)
                return lane;
            if (lane == Status::Pending)
                status = lane;
        }
        if (status == Status::Armed || expired())
            return status;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return Status::Pending;
}
} // namespace downlink_tx

#endif // OPENISAC_RUNTIME_DOWNLINKTX_HPP
