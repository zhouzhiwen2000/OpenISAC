#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "runtime/ModuleProfile.hpp"
#include "Common.hpp"
#include "sensing/JointRxWorkers.hpp"
#include "RadioBackend.hpp"
#include "TimedStreamRestart.hpp"

/**
 * @brief Extract complete per-antenna windows from one timestamped, multi-channel stream.
 *
 * Keep the device timeline through packet gaps. Four frames cover signed offsets
 * of up to one frame in either direction plus one block of receive granularity.
 * Receive directly into the circular history; never join samples across a gap.
 */
class JointRxFrames {
public:
    JointRxFrames(size_t channels, size_t frame_samples, double rate, double tick_rate = 0)
        : _n(frame_samples), _rate(rate), _tick_rate(tick_rate), _data(channels), _ptrs(channels),
          _offset(channels) {
        if (channels < 2 || !frame_samples || !(rate > 0))
            throw std::invalid_argument("Invalid joint sensing RX geometry");
        // Only an integer DDC ratio gives every sample the same hardware tick residue.
        if (tick_rate > rate && std::isfinite(tick_rate)) {
            const auto ratio = std::llround(tick_rate / rate);
            if (ratio > 1 && std::abs(tick_rate - ratio * rate) < 0.01)
                _period = ratio;
        }
        for (auto& lane : _data)
            lane.resize(4 * frame_samples);
    }

    /** @brief Set the common hardware origin and corresponding absolute TX frame number. */
    void anchor(radio::TimeSpec origin, uint64_t base) {
        _origin = origin;
        if (_period)
            _origin_tick = origin.to_ticks(_tick_rate);
        _phase = 0;
        _base = base;
        _next = _end = _valid = _write = 0;
    }

    /** @brief Consume a complete block or invalidate all channels together. */
    bool read(radio::IRxStream& stream, radio::RxMetadata& md, double timeout) {
        _phase = 0;
        for (size_t i = 0; i < _data.size(); ++i)
            _ptrs[i] = _data[i].data() + _write;
        studio_profile::Scope profile_sensing_rx(studio_profile::Module::SensingRx);
        const auto got = stream.recv(_ptrs.data(), _n, md, timeout, false);
        profile_sensing_rx.finish(got > 0);
        if (md.error_code != radio::RxError::None || md.out_of_sequence || !md.has_time_spec ||
            got != static_cast<size_t>(_n)) {
            _valid = 0;
            return false;
        }
        int64_t first;
        if (_period) {
            // Check before rounding to samples. A one-tick change can otherwise
            // look continuous, even when no overflow metadata was delivered.
            const int64_t ticks = md.time_spec.to_ticks(_tick_rate) - _origin_tick;
            if (ticks < 0 || (_phase = ticks % _period) != 0) {
                _valid = 0;
                return false;
            }
            first = ticks / _period;
        } else {
            // Without an integral tick grid, round only once per continuous run.
            first = _segment_first + (md.time_spec - _segment_time).to_ticks(_rate);
            if (!_valid || first != _end) {
                first = (md.time_spec - _origin).to_ticks(_rate);
                _segment_time = md.time_spec;
                _segment_first = first;
            }
        }
        if (first != _end)
            _valid = 0;
        if (first < _end)
            return false;
        _end = first + _n;
        _valid = std::min(_valid + _n, 4 * _n);
        _write = (_write + _n) % (4 * _n);
        return true;
    }

    /** @brief Last complete hardware frame boundary, unaffected by per-lane window offsets. */
    uint64_t boundary() const noexcept { return _base + static_cast<uint64_t>(_end / _n); }

    /** @brief Rejected block's offset from the armed sample grid, in master clock ticks. */
    int64_t phase_ticks() const noexcept { return _phase; }

    /** @brief Snapshot one lane's ALGN, in samples relative to its TX frame boundary. */
    void alignment(size_t lane, int32_t samples) { _offset[lane] = samples; }

    /** @brief Select the next frame covered by every lane. Missing frame numbers stay missing. */
    bool next(uint64_t& seq) {
        if (!_valid)
            return false;
        const auto bounds = std::minmax_element(_offset.begin(), _offset.end());
        const int64_t earliest = _end - _valid - *bounds.first;
        if (earliest > _next * _n)
            _next = (earliest + _n - 1) / _n;
        if ((_next + 1) * _n + *bounds.second > _end)
            return false;
        _selected = _next++;
        seq = _base + _selected;
        return true;
    }

    /** @brief Copy one selected lane, including any wrap at the ring boundary. */
    void copy(size_t lane, radio::sample_t* dst) const {
        const int64_t start = _selected * _n + _offset[lane];
        const int64_t index = (_write + 4 * _n - (_end - start)) % (4 * _n);
        const int64_t head = std::min(_n, 4 * _n - index);
        const auto* src = _data[lane].data();
        std::copy_n(src + index, head, dst);
        if (head < _n)
            std::copy_n(src, _n - head, dst + head);
    }

private:
    const int64_t _n;
    const double _rate, _tick_rate;
    int64_t _period = 0, _origin_tick = 0, _phase = 0;
    std::vector<std::vector<radio::sample_t>> _data;
    std::vector<radio::sample_t*> _ptrs;
    std::vector<int32_t> _offset;
    radio::TimeSpec _origin{}, _segment_time{};
    int64_t _segment_first = 0;
    uint64_t _base = 0;
    int64_t _next = 0, _end = 0, _valid = 0, _write = 0, _selected = 0;
};

/**
 * @brief Single producer for the sensing queues of one physical device.
 * The BS stops and joins workers before destroying channel I/O contexts.
 */
template <class Io, class Frame> class JointSensingRx final : public JointRxWorker {
public:
    /** @brief Build one streamer for each device in configuration order. */
    static void connect(const Config& cfg, const std::vector<Io*>& channels, JointRxWorkers& workers) {
        std::map<radio::IDevice*, std::vector<Io*>> groups;
        for (auto* io : channels)
            groups[io->rx_device.get()].push_back(io);
        for (auto& [device, members] : groups) {
            auto* first = members.front();
            const auto& wire = first->channel_cfg.wire_format;
            radio::StreamArgs args("fc32", wire.empty() ? cfg.sensing.rx_wire_format : wire);
            args.args["block_id"] = "radio";
            args.channels.clear();
            for (auto* io : members) {
                if (std::abs(io->rx_sample_rate - first->rx_sample_rate) > 0.01)
                    throw std::runtime_error("Joint sensing RX requires identical actual sample rates");
                args.channels.push_back(io->channel_cfg.usrp_channel);
            }
            auto stream = device->get_rx_stream(args);
            if (stream->num_channels() != members.size())
                throw std::runtime_error("Joint sensing RX streamer channel count mismatch");
            if (members.size() == 1) {
                first->rx_stream = stream;
                continue;
            }
            auto group = std::make_shared<JointSensingRx>(members, stream, cfg.samples_per_frame());
            for (auto* io : members) {
                const auto available = io->rx_frame_pool.available();
                const size_t needed = cfg.sensing.paired_frame_queue_size + 3;
                if (available < needed)
                    io->rx_frame_pool.prefill(needed - available);
                io->joint_rx = group;
            }
            workers.add(group);
            LOG_G_INFO_M(Sensing) << "[Joint RX] first_ch=" << first->logical_id
                                  << " channels=" << members.size() << " rate=" << first->rx_sample_rate
                                  << " core=" << first->channel_cfg.rx_cpu_core;
        }
    }

    JointSensingRx(const std::vector<Io*>& members, radio::IRxStreamPtr stream, size_t n)
        : _members(members), _stream(std::move(stream)),
          _frames(members.size(), n, members.front()->rx_sample_rate,
                  members.front()->rx_device->master_clock_rate()),
          _n(n), _rate(members.front()->rx_sample_rate) {}

    /** @brief Start after all channels in this group have initialized their queues. */
    void start(const radio::TimeSpec& origin, std::atomic<bool>& running) override {
        if (_thread.joinable())
            throw std::logic_error("Joint RX worker already started");
        _stop.store(false);
        _thread = std::thread([this, origin, &running] { run(origin, running); });
    }

    /** @brief Last hardware boundary reached by a complete read, shared with the TX worker. */
    uint64_t rx_boundary() const noexcept { return _boundary.load(std::memory_order_relaxed); }

    void stop() override { _stop.store(true); }
    void join() override {
        if (_thread.joinable())
            _thread.join();
    }

    /** @brief Coalesce the BS's per-channel restart requests into one timed group command. */
    uint64_t request(radio::TimeSpec start, uint64_t seq) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (_request.id && _request.seq == seq && (_request.start - start).to_ticks(_rate) == 0)
            return _request.id;
        _request = {start, seq, _ack.begin_request()};
        for (auto* io : _members) {
            io->pairing_generation.fetch_add(1, std::memory_order_acq_rel);
            io->compute_reset_requested.store(true, std::memory_order_release);
        }
        _pending.store(true, std::memory_order_release);
        return _request.id;
    }

    TimedStreamRestartStatus status(uint64_t id) const noexcept {
        const auto state = _ack.status(id);
        return _stop.load() && state == TimedStreamRestartStatus::Pending ? TimedStreamRestartStatus::Failed
                                                                          : state;
    }

private:
    struct Restart {
        radio::TimeSpec start{};
        uint64_t seq = 0, id = 0;
    };

    void arm(const radio::TimeSpec& start) {
        radio::StreamCmd cmd(radio::StreamMode::StartContinuous);
        cmd.stream_now = false;
        cmd.time_spec = start;
        _stream->issue_stream_cmd(cmd);
        _armed = start;
    }

    void halt() { _stream->issue_stream_cmd(radio::StreamCmd(radio::StreamMode::StopContinuous)); }

    void publish(uint64_t seq, uint64_t generation) {
        // Only this thread produces RX queue entries. Preflight the entire group
        // so a slow consumer cannot split an array frame across channels.
        for (auto* io : _members) {
            if (!io->paired_queue->can_push_rx()) {
                ++_dropped;
                LOG_RT_WARN_HZ_M(Sensing, 2) << "[Joint RX] queue full, dropped group frame " << seq;
                return;
            }
        }
        for (size_t i = 0; i < _members.size(); ++i) {
            auto* io = _members[i];
            Frame item;
            item.samples = io->rx_frame_pool.acquire();
            _frames.copy(i, item.samples.data());
            item.frame_seq = seq;
            item.generation = generation;
            if (!io->paired_queue->push_rx(std::move(item)))
                io->rx_frame_pool.release(std::move(item.samples));
        }
        ++_published;
    }

    void run(radio::TimeSpec origin, std::atomic<bool>& running) {
        async_logger::LoggerThreadModeGuard logging(async_logger::LoggerThreadMode::Realtime);
        radio::set_thread_priority(1.0f, true);
        name_runtime_thread("rx", _members.front()->logical_id);
        bind_current_thread_to_core(configured_core_to_optional(_members.front()->channel_cfg.rx_cpu_core));
        prefault_thread_stack();
        auto& device = *_members.front()->rx_device;
        uint64_t expected = 0;
        uint64_t origin_seq = 0;
        uint64_t generation = 1;
        unsigned failures = 0;
        bool verify_grid = false;
        try {
            _frames.anchor(origin, 0);
            arm(origin);
            while (running.load(std::memory_order_relaxed) && !_stop.load()) {
                if (_pending.load(std::memory_order_acquire)) {
                    Restart restart;
                    {
                        std::lock_guard<std::mutex> lock(_mutex);
                        restart = _request;
                        generation = _members.front()->pairing_generation.load();
                        _pending.store(false);
                    }
                    try {
                        halt();
                        arm(restart.start);
                        origin = restart.start;
                        origin_seq = expected = restart.seq;
                        _frames.anchor(origin, expected);
                        failures = 0;
                        verify_grid = false;
                        _ack.mark_armed(restart.id);
                    } catch (const std::exception& e) {
                        _ack.mark_failed(restart.id);
                        LOG_RT_WARN_M(Sensing) << "[Joint RX] timed restart failed: " << e.what();
                    }
                    continue;
                }
                radio::RxMetadata md;
                const bool ok = _frames.read(*_stream, md, 0.1);
                if (_pending.load() || _stop.load() || !running.load())
                    continue;
                if (!ok) {
                    // Discard queued data from the previous stream until the timed start.
                    if (device.time_now() < _armed)
                        continue;
                    ++_errors;
                    const auto phase = _frames.phase_ticks();
                    if (!phase) {
                        LOG_RT_WARN_HZ_M(Sensing, 5) << "[Joint RX] discarded block, error=" << md.strerror()
                                                     << " sequence_error=" << md.out_of_sequence;
                    }
                    if (phase || ++failures >= 3) {
                        // Local recovery preserves TX time, pairing generation and all other devices.
                        // Let UHD finish auto-recovery first. Only stop an off-grid
                        // stream once we have actually seen its new hardware time.
                        halt();
                        const int64_t elapsed = (device.time_now() - origin).to_ticks(_rate);
                        const auto lead = static_cast<int64_t>(std::ceil(0.05 * _rate));
                        const auto k = std::max<int64_t>(0, (elapsed + lead + _n - 1) / _n);
                        arm(origin + radio::TimeSpec::from_ticks(k * _n, _rate));
                        _frames.anchor(_armed, origin_seq + k);
                        LOG_RT_WARN_M(Sensing) << "[Joint RX] timed RX restart, phase_ticks=" << phase
                                               << " target_seq=" << origin_seq + k;
                        verify_grid = true;
                        failures = 0;
                        ++_restarts;
                    }
                    continue;
                }
                failures = 0;
                if (verify_grid) {
                    LOG_RT_INFO_M(Sensing)
                        << "[Joint RX] verified sample grid, first_seq=" << _frames.boundary() - 1;
                    verify_grid = false;
                }
                // Sample time drives TX even when a sensing consumer falls behind.
                _boundary.store(_frames.boundary(), std::memory_order_relaxed);
                for (size_t i = 0; i < _members.size(); ++i)
                    _frames.alignment(i, _members[i]->target_alignment.load(std::memory_order_relaxed));
                uint64_t seq;
                while (_frames.next(seq)) {
                    if (seq != expected) {
                        _skipped += seq - expected;
                        LOG_RT_WARN_HZ_M(Sensing, 5)
                            << "[Joint RX] gap: expected=" << expected << " got=" << seq;
                    }
                    expected = seq + 1;
                    publish(seq, generation);
                }
            }
        } catch (const std::exception& e) {
            LOG_RT_WARN_M(Sensing) << "[Joint RX] stream stopped: " << e.what();
        }
        _stop.store(true);
        try {
            halt();
        } catch (const std::exception& e) {
            LOG_RT_WARN_M(Sensing) << "[Joint RX] stop failed: " << e.what();
        }
        LOG_G_INFO_M(Sensing) << "[Joint RX] groups=" << _published << " skipped=" << _skipped
                              << " dropped=" << _dropped << " errors=" << _errors
                              << " restarts=" << _restarts;
    }

    std::vector<Io*> _members;
    radio::IRxStreamPtr _stream;
    JointRxFrames _frames;
    const int64_t _n;
    const double _rate;
    radio::TimeSpec _armed{};
    std::thread _thread;
    std::atomic<bool> _stop{false}, _pending{false};
    std::atomic<uint64_t> _boundary{0};
    std::mutex _mutex;
    Restart _request;
    TimedStreamRestartAck _ack;
    uint64_t _published = 0, _skipped = 0, _dropped = 0, _errors = 0, _restarts = 0;
};
