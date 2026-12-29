#include "JointSensingRx.hpp"
#include "BufferPool.hpp"
#include "transport/SensingSenders.hpp"
#include <iostream>
#include <stdexcept>

namespace {
constexpr int64_t n = 16;
constexpr double rate = 50e6;
const radio::TimeSpec origin(5.0);

void check(bool ok, const char* what) {
    if (!ok)
        throw std::runtime_error(what);
}

// A delayed second device must not exhaust the three external GPU result slots.
void aggregate_slot_recovery() {
    AggregatedSensingDataSender sender("127.0.0.1", 0, {0, 1});
    sender.start();
    std::array<std::weak_ptr<AlignedVector>, 3> slots;
    for (size_t i = 0; i < slots.size(); ++i) {
        auto row = std::make_shared<AlignedVector>(8);
        slots[i] = row;
        sender.push_external(0, row, row->data(), row->size(), i * 2000);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!slots.front().expired() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    check(slots.front().expired(), "incomplete groups pinned all GPU result slots");
    sender.push_data(1, AlignedVector(8), 4000);
    sender.stop();
    for (auto& slot : slots)
        check(slot.expired(), "stopped aggregate sender retained external data");
}

class Probe final : public radio::IRxStream {
public:
    size_t num_channels() const override { return 2; }
    size_t max_num_samps() const override { return n; }
    std::vector<radio::StreamCmd> commands;
    std::function<void()> before_read;
    void issue_stream_cmd(const radio::StreamCmd& cmd) override { commands.push_back(cmd); }
    size_t recv(radio::sample_t*, size_t, radio::RxMetadata&, double, bool) override {
        throw std::logic_error("single-channel call on joint stream");
    }
    size_t recv(radio::sample_t* const* dst, size_t count, radio::RxMetadata& md, double, bool) override {
        if (before_read)
            before_read();
        check(count == n && dst[0] != dst[1], "wrong buffer geometry");
        md.has_time_spec = timestamp;
        md.time_spec = origin + radio::TimeSpec::from_ticks(first * 4 + phase, rate * 4);
        md.error_code = error;
        md.out_of_sequence = discontinuity;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < n; ++j)
                dst[i][j] = radio::sample_t(static_cast<float>(first + j), static_cast<float>(i));
        return length;
    }
    int64_t first = 0;
    int phase = 0;
    radio::RxError error = radio::RxError::None;
    size_t length = n;
    bool timestamp = true, discontinuity = false;
};

void windows() {
    JointRxFrames frames(2, n, rate);
    Probe probe;
    frames.anchor(origin, 100);
    const auto read = [&](int64_t first) {
        probe.first = first;
        radio::RxMetadata md;
        return frames.read(probe, md, 0.1);
    };
    uint64_t seq;
    const auto take = [&](int64_t index, int a, int b) {
        check(frames.next(seq) && seq == static_cast<uint64_t>(100 + index), "frame identity changed");
        for (int i = 0; i < 2; ++i) {
            radio::sample_t out[n];
            frames.copy(i, out);
            for (int j = 0; j < n; ++j)
                check(out[j] == radio::sample_t(static_cast<float>(index * n + (i ? b : a) + j),
                                                static_cast<float>(i)),
                      "crossed a gap, swapped channels or applied ALGN twice");
        }
    };
    frames.alignment(0, -3);
    frames.alignment(1, 4);
    check(read(0) && !frames.next(seq), "negative history fabricated");
    check(read(n) && !frames.next(seq), "future samples fabricated");
    for (int i = 2; i < 1000; ++i) {
        check(read(i * n), "normal receive");
        take(i - 1, -3, 4);
        check(!frames.next(seq), "duplicate");
    }
    probe.error = radio::RxError::Overflow;
    check(!read(1000 * n) && !frames.next(seq), "overflow accepted");
    probe.error = radio::RxError::None;
    check(read(1002 * n + 5) && !frames.next(seq), "bad recovery");
    check(read(1003 * n + 5), "resumption");
    take(1003, -3, 4);
    probe.length = n - 1;
    check(!read(1004 * n + 5) && !frames.next(seq), "short read accepted");
    probe.length = n;
    probe.timestamp = false;
    check(!read(1005 * n), "untimed read accepted");
    probe.timestamp = true;
    probe.discontinuity = true;
    check(!read(1006 * n), "sequence loss accepted");
    probe.discontinuity = false;
    probe.error = radio::RxError::Alignment;
    check(!read(1007 * n), "unaligned read accepted");
    probe.error = radio::RxError::None;
    frames.alignment(0, 0);
    frames.alignment(1, 0);
    check(read(1008 * n), "fresh block");
    take(1008, 0, 0);
    check(!read(1007 * n), "old timestamp accepted");
    check(read(1011 * n + 7) && !frames.next(seq), "unreported gap bridged");
    check(read(1012 * n + 7), "fresh block after jump");
    take(1012, 0, 0);
    frames.anchor(origin, 100);
    check(read(0), "explicit restart");
    take(0, 0, 0);
}

// X310 can resume on a half-sample offset after an overrun. Rounding each
// timestamp against the pre-overrun grid must not create extra holes.
void fractional_restart() {
    for (int phase = 0; phase < 4; ++phase) {
        JointRxFrames frames(2, n, rate);
        frames.anchor(origin, 0);
        Probe probe;
        radio::RxMetadata md;
        uint64_t seq = 0;
        check(frames.read(probe, md, 0.1) && frames.next(seq), "missing initial frame");
        probe.error = radio::RxError::Overflow;
        check(!frames.read(probe, md, 0.1) && frames.boundary() == 1, "bad RX advanced TX");
        probe.error = radio::RxError::None;
        probe.phase = phase;
        for (int i = 50; i < 2050; ++i) {
            probe.first = i * n + 3;
            check(frames.read(probe, md, 0.1), "rejected continuous hardware time");
            check(frames.boundary() == static_cast<uint64_t>(i + 1), "incorrect RX boundary");
            if (i == 50)
                check(!frames.next(seq), "straddled overflow");
            else
                check(frames.next(seq) && seq == static_cast<uint64_t>(i), "false fractional gap");
        }
        probe.first += n + 1;
        check(frames.read(probe, md, 0.1) && !frames.next(seq), "bridged actual one-sample gap");
    }
}

struct Device final : radio::IDevice {
    std::shared_ptr<Probe> stream = std::make_shared<Probe>();
    bool supports(radio::Capability) const override { return false; }
    radio::TimeSpec time_now() const override { return origin; }
    double master_clock_rate() const override { return 4 * rate; }
    double get_tx_rate(size_t) const override { return rate; }
    radio::TuneResult set_tx_freq(const radio::TuneRequest&, size_t) override { return {}; }
    radio::TuneResult set_rx_freq(const radio::TuneRequest&, size_t) override { return {}; }
    radio::ITxStreamPtr get_tx_stream(const radio::StreamArgs&) override { return {}; }
    radio::IRxStreamPtr get_rx_stream(const radio::StreamArgs& args) override {
        check(args.channels.size() == 2 && args.channels[0] == 1 && args.channels[1] == 0,
              "changed configured port order");
        return stream;
    }
};

using Samples = std::vector<radio::sample_t>;
struct Frame {
    Samples samples;
    uint64_t frame_seq, generation;
};

struct Queue {
    bool full = false;
    std::vector<Frame> received;
    bool can_push_rx() const { return !full; }
    bool push_rx(Frame&& item) {
        received.push_back(std::move(item));
        return true;
    }
};

struct Lane {
    SensingRxChannelConfig channel_cfg;
    unsigned logical_id = 0;
    double rx_sample_rate = rate;
    radio::IDevicePtr rx_device;
    radio::IRxStreamPtr rx_stream;
    std::shared_ptr<JointSensingRx<Lane, Frame>> joint_rx;
    std::atomic<uint64_t> pairing_generation{1};
    std::atomic<int32_t> target_alignment{0};
    std::atomic<bool> compute_reset_requested{false};
    ObjectPool<Samples> rx_frame_pool{4, [] { return Samples(n); }};
    std::unique_ptr<Queue> paired_queue = std::make_unique<Queue>();
};

void worker() {
    auto cfg = make_default_bs_config();
    cfg.ofdm.fft_size = n;
    cfg.ofdm.cp_length = 0;
    cfg.ofdm.num_symbols = 1;
    Lane a, b;
    auto device = std::make_shared<Device>();
    a.rx_device = b.rx_device = device;
    a.channel_cfg.usrp_channel = 1;
    b.channel_cfg.usrp_channel = 0;
    JointRxWorkers workers;
    JointSensingRx<Lane, Frame>::connect(cfg, {&a, &b}, workers);
    check(a.joint_rx && a.joint_rx == b.joint_rx, "missing shared worker");
    auto& probe = *device->stream;
    std::atomic<bool> running{true};
    int call = 0;
    uint64_t req_a = 0, req_b = 0;
    bool armed = false;
    // Drive the real worker deterministically. The callback runs inside recv(),
    // so a BS restart arriving while the worker is reading must discard that read.
    bool queue_full_progress = false;
    probe.before_read = [&] {
        ++call;
        if (call == 3)
            queue_full_progress = a.joint_rx->rx_boundary() == 2;
        b.paired_queue->full = call == 2;
        probe.first = (call - 1) * n;
        probe.error = call >= 4 && call <= 6 ? radio::RxError::Overflow : radio::RxError::None;
        if (call == 7)
            probe.first = 2500000;
        if (call == 8) {
            req_a = a.joint_rx->request(origin + radio::TimeSpec(1.0), 800000);
            req_b = b.joint_rx->request(origin + radio::TimeSpec(1.0), 800000);
        }
        if (call == 9) {
            armed = a.joint_rx->status(req_a) == TimedStreamRestartStatus::Armed;
            probe.first = 50000000;
        }
        if (call >= 10)
            running.store(false);
    };
    check(probe.commands.empty(), "joint RX started during preparation");
    workers.start(origin, running);
    workers.join();
    workers.stop();
    workers.join();
    check(queue_full_progress, "consumer backpressure stalled TX clock");
    check(a.joint_rx->rx_boundary() == 800001, "restarted boundary lost its frame base");
    check(req_a && req_a == req_b && armed, "restart not coalesced and acknowledged");
    check(probe.commands.size() == 6, "wrong number of start and stop commands");
    for (int i = 0; i < 3; ++i) {
        const auto& start = probe.commands[2 * i];
        check(start.mode == radio::StreamMode::StartContinuous && !start.stream_now &&
                  probe.commands[2 * i + 1].mode == radio::StreamMode::StopContinuous,
              "invalid timed restart");
    }
    check((probe.commands[2].time_spec - origin).to_ticks(rate) == 2500000,
          "local restart missed frame grid");
    for (auto* lane : {&a, &b}) {
        auto& got = lane->paired_queue->received;
        check(got.size() == 4 && got[0].frame_seq == 0 && got[1].frame_seq == 2 &&
                  got[2].frame_seq == 156250 && got[3].frame_seq == 800000,
              "partial queue publish or wrong recovery frame");
        check(got[2].generation == 1 && got[3].generation == 2 && lane->compute_reset_requested,
              "wrong generation after local or global restart");
    }
}

void grid_recovery() {
    for (int phase = 0; phase < 4; ++phase) {
        Lane a, b;
        auto device = std::make_shared<Device>();
        a.rx_device = b.rx_device = device;
        auto& probe = *device->stream;
        JointSensingRx<Lane, Frame> group({&a, &b}, device->stream, n);
        std::atomic<bool> running{true};
        int calls = 0;
        bool held = false;
        probe.before_read = [&] {
            probe.error = radio::RxError::None;
            probe.phase = 0;
            switch (++calls) {
            case 1:
                probe.first = 0;
                break;
            case 2:
                probe.error = radio::RxError::Overflow;
                break;
            case 3:
                probe.first = 10 * n;
                probe.phase = phase;
                break;
            case 4:
                held = group.rx_boundary() == (phase ? 1 : 11);
                probe.first = 11 * n; // queued before timed restart
                probe.phase = phase;
                break;
            case 5:
                probe.first = phase ? 2500000 : 12 * n;
                break;
            default:
                running.store(false);
            }
        };
        group.start(origin, running);
        group.join();
        check(held, "published off-grid time to TX");
        check(probe.commands.size() == (phase ? 4u : 2u), "redundant or missed RX restart");
        if (phase) {
            const auto& cmd = probe.commands[2];
            check(probe.commands[1].mode == radio::StreamMode::StopContinuous &&
                      cmd.mode == radio::StreamMode::StartContinuous && !cmd.stream_now &&
                      (cmd.time_spec - origin).to_ticks(4 * rate) == 10000000,
                  "wrong timed grid recovery");
        }
        for (const auto* lane : {&a, &b}) {
            const auto& got = lane->paired_queue->received;
            check(got.size() == (phase ? 2u : 4u) && got.front().frame_seq == 0 &&
                      got.back().frame_seq == (phase ? 156250u : 12u) && got.back().generation == 1,
                  "lost frame identity or emitted rejected samples");
        }
    }

    JointRxFrames frames(2, n, rate, 4 * rate);
    // Neither the original timed start nor the RX start after a gap has to be tick zero.
    frames.anchor(origin + radio::TimeSpec::from_ticks(3, 4 * rate), 5);
    Probe probe;
    radio::RxMetadata md;
    probe.phase = 3;
    check(frames.read(probe, md, 0.1), "ignored original grid residue");
    probe.first = n;
    probe.phase = 4;
    uint64_t seq;
    check(!frames.read(probe, md, 0.1) && frames.phase_ticks() == 1 && !frames.next(seq),
          "missed unreported one-tick jump");
    frames.anchor(origin, 0);
    probe.phase = 1;
    check(!frames.read(probe, md, 0.1) && frames.phase_ticks() == 1, "trusted failed re-arm");
}

void config(const std::string& root) {
    auto cfg = make_default_bs_config();
    check(load_bs_config_from_yaml(cfg, root + "/config/BS_X310RTxRx.yaml"), "cannot load dual preset");
    check(!cfg.sensing.joint_rx, "legacy defaults changed");
    cfg.sensing.joint_rx = true;
    normalize_bs_sensing_channels(cfg);
    const auto reject = [](Config bad) {
        try {
            normalize_bs_sensing_channels(bad);
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("conflicting joint stream config accepted");
    };
    auto bad = cfg;
    bad.sensing.rx_channels.back().usrp_channel = 0;
    reject(bad);
    bad = cfg;
    bad.sensing.rx_channels.back().wire_format = "sc8";
    reject(bad);
    bad = cfg;
    bad.radio.tx_ahead_frames = 0;
    reject(bad);
    bad = cfg;
    bad.radio.radio_backend = "sim";
    reject(bad);
    bad = cfg;
    bad.sensing.rx_channels.back().device_args = "other";
    reject(bad);
    bad = cfg;
    bad.uplink.enabled = true;
    reject(bad);
    bad.uplink.rx_device_args = "dedicated";
    normalize_bs_sensing_channels(bad);
}
} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 2, "missing repository root");
        windows();
        fractional_restart();
        worker();
        grid_recovery();
        aggregate_slot_recovery();
        config(argv[1]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
