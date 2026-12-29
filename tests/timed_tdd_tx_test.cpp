#include <yaml-cpp/yaml.h>
#include <atomic>
#include <iostream>
#include <stdexcept>
#include <thread>

#include "UplinkTxEngine.hpp"

namespace {
constexpr double rate = 200e6;
constexpr long long t0 = 200000000;
constexpr size_t frame = 115200;
constexpr long long period = frame * 4;
constexpr long long advance = 160; // Deliberately longer than the 128-sample CP.
constexpr long long lead = 2 * period + 4 * advance;

void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

struct Write {
    const void* data = nullptr;
    size_t count = 0;
    radio::TxMetadata md;
};

class Probe final : public radio::ITxStream {
public:
    std::atomic<long long> now{t0 - lead};
    mutable std::atomic<int> forced{0};
    long long device = 0;
    std::array<Write, 16> writes{};
    std::atomic<size_t> used{0};
    size_t limit = frame;

    size_t num_channels() const override { return 1; }
    size_t max_num_samps() const override { return 1024; }
    radio::TimeSpec burst_time(bool force) const override {
        if (force)
            ++forced;
        return radio::TimeSpec::from_ticks(force && device ? device : now.load(), rate);
    }
    bool recv_async_msg(radio::AsyncMetadata&, double) override { return false; }
    size_t send(const radio::sample_t* data, size_t n, const radio::TxMetadata& md, double) override {
        return record(data, n, md);
    }
    size_t send(const radio::sc16_t* data, size_t n, const radio::TxMetadata& md, double) override {
        return record(data, n, md);
    }
    size_t record(const void* data, size_t n, const radio::TxMetadata& md) {
        const auto i = used.load();
        if (i < writes.size())
            writes[i] = {data, n, md};
        used.store(i + 1);
        return std::min(n, limit);
    }

    void expect(size_t i, size_t count, long long ticks) const {
        check(used.load() > i, "missing TX");
        const auto& w = writes.at(i);
        check(w.count == count, "wrong window length");
        check(w.md.has_time_spec && w.md.start_of_burst && w.md.end_of_burst, "missing burst flags");
        check(w.md.time_spec.to_ticks(rate) == ticks, "wrong burst timestamp");
    }
};

Config load(const std::string& root, bool bs) {
    Config cfg = bs ? make_default_bs_config() : make_default_ue_config();
    const auto file = root + (bs ? "/config/BS_X310_Duplex.yaml" : "/config/UE_X310_Duplex.yaml");
    check(bs ? load_bs_config_from_yaml(cfg, file) : load_ue_config_from_yaml(cfg, file),
          "cannot load X310 duplex preset");
    check(!cfg.radio.timed_burst && cfg.radio.tx_advance_samples == 0 && cfg.radio.tx_ahead_frames == 2,
          "continuous defaults changed");
    load_simulation_config(
        YAML::Load("radio: {timed_burst: true, tx_ahead_frames: 2, tx_advance_samples: 160}"), cfg);
    check(cfg.radio.timed_burst && cfg.radio.tx_advance_samples == advance, "burst config ignored");
    validate_timed_burst(cfg);
    return cfg;
}

void rejected(Config cfg) {
    try {
        validate_timed_burst(cfg);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("invalid burst settings accepted");
}

void joint_tx(Config cfg) {
    cfg.sensing.joint_rx = true;
    struct Channel {
        uint64_t seq;
        uint64_t joint_rx_boundary() const { return seq; }
    };
    struct Clock {
        long long ticks_from_seq(uint64_t seq) const { return t0 + static_cast<long long>(seq) * period; }
    } clock;
    Channel a{0}, b{0};
    const std::array<Channel*, 2> channels{&a, &b};
    check(TimedTddTx::rx_ticks(channels, clock) == -1, "unstarted RX drove TX");
    a.seq = 7;
    b.seq = 100;
    const auto rx = TimedTddTx::rx_ticks(channels, clock);
    check(rx == t0 + 100 * period, "stalled group held back healthy RX");
    for (bool timed : {false, true}) {
        cfg.radio.timed_burst = timed;
        TimedTddTx tx(cfg, TimedTddTx::Role::Downlink, rate, 50e6);
        check(tx.follow_rx && tx.enabled == timed, "joint pacing requires timed TDD");
        const auto target = rx + 2 * period;
        const auto first = target - (timed ? 4 * advance : 0);
        check(tx.restart_from_rx(rx - period, rx, rx + period / 4) == target, "wrong TX restart");
        check(tx.first_tx_tick(target) == first, "advance applied twice or skipped");
        check(tx.restart_from_rx(target + period, rx, rx) == target + period, "TX rewound");
        const auto late = rx + 20 * period + 1;
        check(tx.restart_from_rx(rx, rx, late) == rx + 23 * period, "stalled RX scheduled a late TX");
        check(tx.restart_from_rx(rx, -1, late) == rx + 23 * period, "missing RX blocked restart");
        int forced = 0;
        auto device_tick = rx + period;
        auto read = [&](bool device) {
            if (device)
                ++forced;
            return device ? device_tick : rx;
        };
        auto running = [] { return false; };
        check(tx.wait_clock(target, running, read) && forced == 0, "healthy RX polled device");
        check(!tx.missed_start(target), "future TX considered stale");
        check(tx.wait_clock(target + period, running, read) && !forced, "short RX pause polled device");
        check(tx.wait_clock(target + 2 * period, running, read) && !forced, "repeated polls during holdover");
        int reads = 0;
        auto catch_up = [&] { return ++reads < 3 ? rx : rx + 10 * period; };
        check(tx.recovery_rx(target + 10 * period, catch_up, running) == rx + 10 * period && reads == 3,
              "TX kept restarting while the shared transport was blocked");
        check(tx.recovery_rx(
                  target + 10 * period, [&] { return rx; }, [] { return true; }) == rx,
              "shutdown blocked during recovery");
        std::this_thread::sleep_for(std::chrono::milliseconds(105));
        reads = 0;
        check(tx.recovery_rx(target + 50 * period, catch_up, running) == rx && reads == 1,
              "stalled RX extended the recovery deadline");
        device_tick = rx + 50 * period;
        check(tx.wait_clock(target + 50 * period, running, read) && forced == 1,
              "long pause did not refresh device time");
        check(tx.wait_clock(target + 51 * period, running,
                            [&](bool device) {
                                check(!device, "healthy RX did not resume pacing");
                                return rx + 51 * period;
                            }),
              "RX failed to take over after a stall");
        check(tx.wait_clock(target, running, [&](bool) { return target; }) && tx.missed_start(target),
              "sent an expired slot after a jump");
        check(!tx.wait_clock(target, [] { return true; }, read), "ignored shutdown");
    }
    TimedTddTx ue(cfg, TimedTddTx::Role::Uplink, rate, 50e6);
    check(!ue.follow_rx, "BS pacing leaked into UE");
    cfg.sensing.joint_rx = false;
    TimedTddTx legacy(cfg, TimedTddTx::Role::Downlink, rate, 50e6);
    check(!legacy.follow_rx, "non-joint BS changed");
}

void downlink(Config cfg) {
    Probe stream;
    std::vector<radio::sc16_t> data(frame);
    TimedTddTx dl(cfg, TimedTddTx::Role::Downlink, rate, 50e6);
    radio::TxMetadata md;
    const auto send = [&](long long grid) {
        check(dl.wait(stream, grid, [] { return false; }), "pacing interrupted");
        return dl.send(stream, data.data(), frame, grid, 0, md, 0.1);
    };
    check(dl.active_samples() == 103680 && send(t0) == 103680, "wrong DL size");
    stream.expect(0, 103680, t0 - advance * 4);
    check(stream.writes[0].data == data.data(), "wrong DL start");
    stream.now += period;
    stream.limit = 1024;
    check(send(t0 + period) == 1024, "short send unreported");
    check(stream.used == 3 && stream.writes[2].count == 0 && stream.writes[2].md.end_of_burst,
          "partial burst left open");
    stream.limit = frame;
    stream.now = t0 + 2 * period;
    check(send(t0 + 2 * period) == 0 && stream.used == 3, "late burst submitted");
    check(send(t0 + 3 * period) == 103680, "recovery failed");
    stream.expect(3, 103680, t0 + 3 * period - advance * 4);
    check(!dl.wait(stream, t0 + 5 * period, [] { return true; }), "stop ignored");
    stream.device = t0 + 5 * period - lead;
    check(send(t0 + 5 * period) == 103680 && stream.forced > 0, "stalled RX fallback missing");

    cfg.uplink.duplex.ul_symbol_start = 40;
    TimedTddTx split(cfg, TimedTddTx::Role::Downlink, rate, 50e6);
    check(split.send(stream, data.data(), frame, t0, 0, md, 0.1) == 103680, "split DL missing");
    stream.expect(5, 46080, t0 - advance * 4);
    stream.expect(6, 57600, t0 + (57600 - advance) * 4);
    check(stream.writes[6].data == data.data() + 57600, "split DL includes UL");

    BurstErrorWindow async(cfg);
    radio::AsyncMetadata event{radio::AsyncEvent::SeqError, 0, true, radio::TimeSpec(17.492535)};
    check(!async.recover_locally(event), "sequence error masked");
    event.event_code = radio::AsyncEvent::Underflow;
    check(async.recover_locally(event), "isolated underflow escalated");
    event.event_code = radio::AsyncEvent::TimeError;
    for (int i = 0; i < 90; ++i) {
        event.time_spec = radio::TimeSpec(17.493268 + i * 0.00004);
        check(async.recover_locally(event), "packet fanout caused a global restart");
    }
    event.time_spec = radio::TimeSpec(17.498);
    check(!async.recover_locally(event), "persistent TX failure never escalated");
    BurstErrorWindow errors;
    const auto start = std::chrono::steady_clock::now();
    check(!errors.restart(start) && !errors.restart(start) && errors.restart(start), "escalation");
    check(!errors.restart(start + std::chrono::milliseconds(101)), "error window failed to reset");
}

template <typename Predicate> void await(Predicate ready) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!ready()) {
        check(std::chrono::steady_clock::now() < deadline, "UE TX thread timeout");
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

void long_run(const Config& cfg) {
    Probe bs, ue;
    TimedTddTx dl(cfg, TimedTddTx::Role::Downlink, rate, 50e6);
    TimedTddTx ul(cfg, TimedTddTx::Role::Uplink, rate, 50e6);
    std::vector<radio::sample_t> data(frame);
    radio::TxMetadata md;
    // About 23 s of air time, with a sign-changing shift and intentional holes.
    for (int n = 0; n < 10000; ++n) {
        const auto grid = t0 + n * period;
        const int shift = (n % 257) - 128;
        bs.now = grid - lead;
        ue.now = grid - lead;
        bs.used = 0;
        ue.used = 0;
        if (n % 47 == 0)
            continue;
        check(dl.wait(bs, grid, [] { return false; }) && ul.wait(ue, grid, [] { return false; }),
              "pacer aborted");
        dl.send(bs, data.data(), frame, grid, 0, md, 0.1);
        ul.send(ue, data.data(), frame, grid, shift, md, 0.1);
        bs.expect(0, 103680, grid - 4 * advance);
        ue.expect(0, 10368, grid + 4 * (104832 - advance - shift));
        check(ue.writes[0].data == data.data() + 104832, "guard sent as uplink data");
        check(ue.used == 1 && bs.used == 1, "idle samples submitted");
        check(ul.send(ue, data.data(), frame, grid, shift, md, 0.1) == 0, "overlap accepted");
    }
}

void uplink(Config cfg) {
    // Keep the test relocatable. The built-in encoder needs no external matrix files.
    cfg.ldpc.profile.nr_bg2 = true;
    cfg.network_output.ul_udp_input_ip = "127.0.0.1";
    cfg.network_output.ul_udp_input_port = 0;
    auto stream = std::make_shared<Probe>();
    UplinkTimingControl tadv(cfg.uplink.ue_timing_advance);
    UplinkTxEngine ue(cfg, tadv);
    ue.set_tx_stream(stream);
    ue.set_timed_tx(radio::TimeSpec(1.0), rate, 50e6);
    AirFrameIdentity id;
    id.timeline_epoch = 17;
    id.frame_seq = 100;
    id.ue_frame_start_time_ns = 1000000000;
    id.valid = true;
    ue.store_air_frame_stamp(id);
    ue.start();
    // Frame 100 is muted. The first claimed period is 101.
    await([&] { return stream->forced.load() > 0; });
    check(stream->used == 0, "muted UE transmitted");
    const auto now = UplinkTimingControl::Clock::now();
    check(tadv.try_set(50, now), "initial TADV rejected");
    ue.store_rx_alignment_shift(-7, 1, 0);
    ue.set_waveform_enabled(true);
    stream->now += period;
    await([&] { return stream->used.load() >= 1; });
    stream->expect(0, 10368, t0 + period + (104832 - advance - 43) * 4);
    check(tadv.try_set(3, now + std::chrono::milliseconds(50)), "TADV change rejected");
    stream->now += period;
    await([&] { return stream->used.load() >= 2; });
    stream->expect(1, 10368, t0 + 2 * period + (104832 - advance + 4) * 4);
    UlTxTimingStateEntry state;
    check(ue.query_ul_tx_timing_state(17, 101, state) && state.tadv_samples == 50, "wrong old eRTM state");
    check(ue.query_ul_tx_timing_state(17, 102, state) && state.effective_from_frame == 102 &&
              state.tadv_samples == 3 && state.rx_alignment_shift_samples == -7,
          "deferred eRTM shift");
    ue.set_waveform_enabled(false);
    ue.reschedule_timed_tx(radio::TimeSpec(2.0), 1);
    check(ue.wait_for_restart_submitted(1), "muted restart blocked on first TX");
    ue.stop();
    check(stream->used == 2, "unexpected idle or shutdown packet");
}
} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 2, "missing source directory");
        auto bs = load(argv[1], true);
        joint_tx(bs);
        downlink(bs);
        long_run(bs);
        auto bad = bs;
        bad.radio.tx_ahead_frames = 0;
        rejected(bad);
        bad = bs;
        bad.uplink.duplex.mode = DuplexMode::FDD;
        rejected(bad);
        bad = bs;
        bad.radio.radio_backend = "sim";
        rejected(bad);
        bad = bs;
        bad.uplink.enabled = false;
        rejected(bad);
        uplink(load(argv[1], false));
        std::cout << "Timed TDD DL/UL passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
