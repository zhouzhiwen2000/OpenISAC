#include "runtime/DownlinkTx.hpp"
#include "TxBurstRecovery.hpp"
#include "TimedStreamRestart.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_contains(const std::string& value, const std::string& expected, const char* message) {
    require(value.find(expected) != std::string::npos, message);
}

void check_downlink() {
    using namespace downlink_tx;
    const Timing timing{1000, 64};
    const auto plan = timing.restart(120, 3, 200);
    require(plan.start == 1219 && plan.skipped == 19 && plan.arm_deadline == 969,
            "restart drifted off frame grid");
    const auto future = timing.restart(120, 3011, 200);
    require(future.start == 3011 && !future.skipped, "unnecessary skip");
    using Status = TimedStreamRestartStatus;
    struct Receiver {
        Status status;
        uint64_t id;
        uint64_t request_reacquire(radio::TimeSpec time, uint64_t seq) {
            require(seq == 19 && time.to_ticks(1000) == 1219, "wrong shared arm target");
            return ++id;
        }
        Status reacquire_status(uint64_t requested) {
            require(requested == id, "wrong arm request");
            return status;
        }
    } ul{Status::Armed, 5}, lane{Status::Pending, 10};
    std::atomic<bool> running{true};
    std::vector<Receiver*> channels;
    auto arm = [&] {
        return arm_receivers(&ul, channels, radio::TimeSpec::from_ticks(plan.start, 1000), 19, running,
                             [] { return true; });
    };
    require(arm() == Status::Armed, "standalone uplink");
    channels.push_back(&lane);
    require(arm() == Status::Pending, "missing timeout");
    ul.status = Status::Failed;
    require(arm() == Status::Failed, "failure hidden by pending lane");
    ul.status = lane.status = Status::Armed;
    require(arm() == Status::Armed, "joint arm");
    struct Stream {
        size_t calls = 0;
        bool running() { return true; }
        size_t send(const radio::sample_t*, size_t, const radio::TxMetadata& md, double) {
            require(md.start_of_burst == (calls == 0) && md.has_time_spec == (calls == 0),
                    "repeated burst metadata");
            ++calls;
            return 1;
        }
    } stream;
    radio::sample_t samples[2]{};
    radio::TxMetadata md;
    md.start_of_burst = md.has_time_spec = true;
    require(send_frame(stream, &stream, running, false, samples, 2, md) == 1 && stream.calls == 1,
            "hardware short write retried");
    stream.calls = 0;
    require(send_frame(stream, &stream, running, true, samples, 2, md) == 2 && stream.calls == 2,
            "SIM did not finish frame");
}
} // namespace

int main() {
    try {
        check_downlink();
        constexpr int64_t kCooldownNs = 200'000'000;
        TxAsyncRestartGate gate(kCooldownNs);

        require(gate.request_at(TxRestartReason::Underflow, 1'000'000'000),
                "first underflow was not accepted");
        require(!gate.request_at(TxRestartReason::TimeError, 1'500'000'000),
                "pending restart was not coalesced");
        require(gate.consume() == TxRestartReason::Underflow, "pending underflow reason was lost");
        require(gate.consume_coalesced_count() == 1, "pending event coalescing was not counted");

        gate.set_recovery_target_time_ns(3'000'000'000);
        require(!gate.request_at(TxRestartReason::TimeError, 1'199'999'999),
                "event during recovery was accepted");
        require(!gate.request_event_at(TxRestartReason::Underflow, 1'500'000'000, 2'999'999'999),
                "old-burst event during recovery was accepted");
        require(!gate.request_event_at(TxRestartReason::TimeError, 1'600'000'000, 3'000'000'000),
                "new-anchor event bypassed the active recovery");
        gate.finish_recovery(3'000'000'000);
        require(gate.consume() == TxRestartReason::TimeError,
                "new-anchor error was not deferred to the next recovery");
        gate.set_recovery_target_time_ns(4'000'000'000);
        gate.finish_recovery(4'000'000'000);
        require(!gate.request_event_at(TxRestartReason::Underflow, 2'000'000'000, 3'500'000'000),
                "stale event before the accepted restart floor was accepted");
        require(gate.consume_coalesced_count() == 4, "recovery event coalescing count was incorrect");

        gate.reset();
        require(gate.consume() == TxRestartReason::None, "reset left a pending restart");
        require(gate.request_at(TxRestartReason::Underflow, 0), "reset did not clear cooldown state");

        require(serialized_tx_restart_target_ticks(200, 100, 250) == 350,
                "restart target did not stay one lead interval after prior burst");
        require(serialized_tx_restart_target_ticks(500, 100, 250) == 600,
                "restart target did not honor current device time");

        TimedStreamRestartAck restart_ack;
        const uint64_t armed_request = restart_ack.begin_request();
        require(restart_ack.status(armed_request) == TimedStreamRestartStatus::Pending,
                "new timed restart request was not pending");
        restart_ack.mark_armed(armed_request);
        require(restart_ack.status(armed_request) == TimedStreamRestartStatus::Armed,
                "timed restart arm was not published");
        const uint64_t failed_request = restart_ack.begin_request();
        restart_ack.mark_failed(failed_request);
        require(restart_ack.status(failed_request) == TimedStreamRestartStatus::Failed,
                "timed restart failure was not published");

        TxHotPathProfiler profiler(/*frame_duration_ns=*/1'000, /*start_ns=*/10'000);
        profiler.observe_queue(4);
        profiler.note_gate_drop();
        const auto blank_send = profiler.begin_send_at(11'000);
        profiler.complete_send_at(blank_send,
                                  /*modulated=*/false,
                                  /*held_future=*/false,
                                  /*requested_samples=*/100,
                                  /*sent_samples=*/90,
                                  /*air_seq=*/7,
                                  /*end_ns=*/13'000);
        profiler.observe_queue(2);
        const auto data_send = profiler.begin_send_at(13'500);
        profiler.complete_send_at(data_send,
                                  /*modulated=*/true,
                                  /*held_future=*/false,
                                  /*requested_samples=*/100,
                                  /*sent_samples=*/100,
                                  /*air_seq=*/8,
                                  /*end_ns=*/14'500);
        const std::string profile = profiler.report_and_reset_at("test", /*current_queue_depth=*/3,
                                                                 /*next_air_seq=*/9, /*now_ns=*/15'000);
        require_contains(profile, "trigger=test", "profile trigger was omitted");
        require_contains(profile, "frames=2", "profile frame count was incorrect");
        require_contains(profile, "data=1", "profile data frame count was incorrect");
        require_contains(profile, "blank_empty=1", "profile blank count was incorrect");
        require_contains(profile, "gate_drops=1", "profile gate drop count was incorrect");
        require_contains(profile, "short_calls=1", "profile short send count was incorrect");
        require_contains(profile, "short_samples=10", "profile short sample count was incorrect");
        require_contains(profile, "@7:blank-empty(90/100)", "profile slowest-send context was incorrect");
        require_contains(profile, "over_budget=1", "profile deadline miss count was incorrect");
        require_contains(profile, "queue(min/avg/max/current)=2/3.00/4/3",
                         "profile queue watermarks were incorrect");

        std::cout << "TX burst recovery test passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
