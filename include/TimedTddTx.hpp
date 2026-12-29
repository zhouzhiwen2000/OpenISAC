#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <thread>

#include "Common.hpp"
#include "RadioBackend.hpp"

/**
 * @brief Schedule TDD intervals on the existing integer air-frame grid.
 *
 * RX progress only gates submission. The timestamp comes from the unshifted
 * frame anchor, never from a software RX window or the previous send length.
 * All state belongs to one TX worker. No per-frame scratch buffers are needed.
 */
class TimedTddTx {
public:
    /** @brief Select the valid portion of the shared TDD grid. */
    enum class Role { Downlink, Uplink };

    TimedTddTx(const Config& cfg, Role role, double tick_rate, double sample_rate)
        : enabled(cfg.radio.timed_burst), follow_rx(role == Role::Downlink && cfg.sensing.joint_rx),
          _rate(tick_rate), _samples(cfg.samples_per_frame()),
          _advance(enabled ? cfg.radio.tx_advance_samples : 0) {
        if (!enabled && !follow_rx)
            return;
        _ticks_per_sample = tick_rate / sample_rate;
        _period = ticks(_samples);
        _lead = cfg.radio.tx_ahead_frames * _period + ticks(_advance);
        if (!enabled)
            return;
        const auto layout = build_duplex_frame_layout(cfg);
        const size_t start = layout.ul_sample_offset(cfg);
        const size_t count = layout.ul_sample_count(cfg);
        if (role == Role::Uplink) {
            add(start, count);
        } else {
            add(0, layout.ul_start * (cfg.ofdm.fft_size + cfg.ofdm.cp_length));
            add(start + count, _samples - start - count);
        }
    }

    const bool enabled;
    const bool follow_rx;

    /** @brief Latest complete RX boundary in TX ticks. Ignore non-joint and stalled groups. */
    template <class Channels, class Clock>
    static long long rx_ticks(const Channels& channels, const Clock& clock) {
        uint64_t boundary = 0;
        for (const auto& ch : channels)
            boundary = std::max(boundary, ch->joint_rx_boundary());
        return boundary ? clock.ticks_from_seq(boundary) : -1;
    }

    /** @brief If TX failed during RX holdover, allow a blocked transport to drain first. */
    template <class ReadRx, class Cancel>
    long long recovery_rx(long long next, ReadRx read_rx, Cancel cancelled) const {
        auto rx = read_rx();
        // Only a simultaneous RX stall and TX failure needs this wait.
        // A healthy RX supplies the restart point immediately. A dead RX
        // cannot extend the holdover deadline or block device-time recovery.
        while (_holdover && rx >= 0 && rx + _lead + _period < next &&
               std::chrono::steady_clock::now() - _anchor_host < kRefresh && !cancelled()) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            rx = read_rx();
        }
        return rx;
    }

    /** @brief Resume on the existing grid without rewinding TX or disturbing the RX stream. */
    long long restart_from_rx(long long next, long long rx, long long device_now) const {
        // RX reports the last complete frame. Allow a partial frame of read latency.
        // A stale/missing RX watermark must not schedule a late SOB after an overflow.
        const auto advance = ticks(_advance);
        const auto lead = _lead - advance;
        const auto target = rx < 0 || rx + _period < device_now
                                ? device_now + _lead
                                : std::max(rx + lead, device_now + advance + _period);
        if (target <= next)
            return next;
        return next + ((target - next + _period - 1) / _period) * _period;
    }

    /** @brief Earliest TX event belonging to the resumed frame, including fixed RF advance. */
    long long first_tx_tick(long long grid) const { return grid - ticks(_advance); }

    /** @brief True when the clock observed while pacing has already passed the TX deadline. */
    bool missed_start(long long grid) const { return _now >= first_tx_tick(grid); }

    /** @brief Expected TX count for a complete frame, excluding guard and peer slots. */
    size_t active_samples() const { return _active; }

    /** @brief Wait up to the configured lead. Fall back to device time if RX stalls or uses another radio. */
    template <typename Cancel> bool wait(radio::ITxStream& stream, long long grid, Cancel cancelled) {
        return wait_clock(grid, cancelled,
                          [&](bool force) { return stream.burst_time(force).to_ticks(_rate); });
    }

    /** @brief Pace continuous or burst BS submissions from the joint hardware RX clock. */
    template <class Cancel, class ReadClock>
    bool wait_clock(long long grid, Cancel cancelled, ReadClock read_clock) {
        const auto target = grid - _lead;
        using Clock = std::chrono::steady_clock;
        const auto period = std::chrono::duration<double>(_period / _rate);
        const auto deadline = Clock::now() + period;
        while (!cancelled()) {
            const auto rx = read_clock(false);
            const auto now = Clock::now();
            // UHD send() itself can consume a frame. Charge that time to
            // the same RX deadline instead of waiting another frame here.
            const bool stalled =
                rx < target && (follow_rx ? (_holdover || (_anchor_tick >= 0 && now - _anchor_host >= period))
                                          : (now >= deadline || rx <= _fallback_rx));
            if (follow_rx) {
                // During a short RX pause, a synchronous time read per poll can
                // block X310 submissions for longer than a frame. Extrapolate
                // from one hardware boundary until RX catches up, and refresh
                // from the device periodically if the pause persists.
                _holdover = stalled;
                if (!stalled) {
                    if (rx > _anchor_tick) {
                        _anchor_tick = rx;
                        _anchor_host = now;
                    }
                    _now = rx;
                } else {
                    if (_anchor_tick < 0 || now - _anchor_host >= kRefresh) {
                        _anchor_tick = read_clock(true);
                        _anchor_host = Clock::now();
                    }
                    const auto elapsed = std::chrono::duration<double>(Clock::now() - _anchor_host);
                    _now = _anchor_tick + std::llround(elapsed.count() * _rate);
                }
            } else {
                _now = stalled ? read_clock(true) : rx;
                _fallback_rx = stalled ? rx : -1;
            }
            if (_now >= target)
                return true;
            const auto seconds = (target - _now) / _rate;
            // Poll the RX watermark in steady state. Bound cancellation latency at startup.
            std::this_thread::sleep_for(std::chrono::duration<double>(
                std::min(seconds, (stalled || target - _now > 2 * _period) ? 0.005 : 0.0001)));
        }
        return false;
    }

    /** @brief Send only active samples. A stale or overlapping burst is dropped, never spliced into the next. */
    template <typename Sample>
    size_t send(radio::ITxStream& stream, const Sample* frame, size_t size, long long grid, int64_t shift,
                radio::TxMetadata& md, double timeout) {
        if (!frame || size != _samples)
            return 0;
        size_t sent = 0;
        for (size_t i = 0; i < _count; ++i) {
            const auto& span = _spans[i];
            const auto first = grid + ticks(static_cast<int64_t>(span.start) - _advance - shift);
            if (first <= _now || first < _end)
                break;
            md = {true, true, true, radio::TimeSpec::from_ticks(first, _rate)};
            const size_t n = stream.send(frame + span.start, span.count, md, timeout);
            sent += n;
            if (n > 0)
                _end = first + ticks(n);
            if (n != span.count) {
                // UHD may have accepted only interior packets without the final EOB.
                if (n > 0) {
                    radio::TxMetadata eob;
                    eob.end_of_burst = true;
                    stream.send(frame, 0, eob, timeout);
                }
                break;
            }
        }
        return sent;
    }

private:
    struct Span {
        size_t start, count;
    };
    void add(size_t start, size_t count) {
        if (count) {
            _spans[_count++] = {start, count};
            _active += count;
        }
    }
    long long ticks(int64_t samples) const { return std::llround(samples * _ticks_per_sample); }

    double _rate, _ticks_per_sample = 0;
    size_t _samples, _active = 0, _count = 0;
    int _advance;
    std::array<Span, 2> _spans{};
    static constexpr std::chrono::milliseconds kRefresh{100};
    bool _holdover = false;
    long long _anchor_tick = -1;
    std::chrono::steady_clock::time_point _anchor_host{};
    long long _period = 0, _lead = 0, _now = 0, _end = 0, _fallback_rx = -1;
};

/** @brief Permit isolated losses on timestamped bursts. Repeated errors retain normal stream recovery. */
class BurstErrorWindow {
public:
    BurstErrorWindow() = default;
    explicit BurstErrorWindow(const Config& cfg)
        : _period_ns(std::llround(1e9 * cfg.samples_per_frame() / cfg.rf_sampling.sample_rate)) {}

    /** @brief Count a run of late packet reports at most once per air-frame duration. */
    bool recover_locally(const radio::AsyncMetadata& md) {
        if (md.event_code != radio::AsyncEvent::Underflow &&
            md.event_code != radio::AsyncEvent::UnderflowInPacket &&
            md.event_code != radio::AsyncEvent::TimeError)
            return false;
        // X310 can emit dozens of TIME_ERRORs after one underrun. Use the
        // device timestamps even if the async consumer drains them in a batch.
        const auto now = std::chrono::steady_clock::now();
        const auto elapsed =
            md.has_time_spec && _timed
                ? (md.time_spec - _last_device).to_ticks(1e9)
                : std::chrono::duration_cast<std::chrono::nanoseconds>(now - _last_host).count();
        if (_count && elapsed >= 0 && elapsed < _period_ns &&
            now - _last_host < std::chrono::milliseconds(100))
            return true;
        _last_device = md.time_spec;
        _last_host = now;
        _timed = md.has_time_spec;
        return !restart(now);
    }

    /** @brief Escalate once per error window, including short sends without async metadata. */
    bool restart(std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) {
        if (_count == 0 || now - _start >= std::chrono::milliseconds(100)) {
            _start = now;
            _count = 0;
        }
        return ++_count == 3;
    }

private:
    long long _period_ns = 0;
    radio::TimeSpec _last_device{};
    bool _timed = false;
    std::chrono::steady_clock::time_point _start{}, _last_host{};
    unsigned _count = 0;
};
