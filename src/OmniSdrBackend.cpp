#include "OmniSdrBackend.hpp"

#ifdef OPENISAC_HAS_OCH
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>
#include <type_traits>
#include <utility>

#include <omnicore/och.h>

namespace radio {
namespace {

using Clock = std::chrono::steady_clock;
using Handle = std::unique_ptr<och_device, decltype(&och_close)>;

void check(int result, const char* operation) {
    if (result != OCH_OK)
        throw std::runtime_error(std::string("OmniCore SDR ") + operation + ": " + och_last_error());
}

template <typename T> T och_struct() {
    T value{};
    value.struct_size = sizeof(T);
    return value;
}

Clock::time_point deadline_after(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0 || seconds * 1000 > UINT32_MAX)
        throw std::invalid_argument("OmniCore SDR: invalid timeout");
    return Clock::now() + std::chrono::ceil<Clock::duration>(std::chrono::duration<double>(seconds));
}

uint32_t remaining_ms(Clock::time_point deadline) {
    const auto ms = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
    return static_cast<uint32_t>(std::max<int64_t>(0, ms));
}

std::string trim(const std::string& value) {
    const auto first = value.find_first_not_of(" \t");
    return first == std::string::npos ? "" : value.substr(first, value.find_last_not_of(" \t") - first + 1);
}

struct Board {
    Handle handle{nullptr, och_close};
    och_device_info info = och_struct<och_device_info>();
    std::mutex control;
    och_config config{};
    std::array<std::atomic<double>, 2> rx_hz{{0., 0.}};
    std::array<std::atomic<double>, 2> tx_hz{{0., 0.}};
    std::atomic<unsigned> rx_width{1};
    std::array<unsigned, 2> reserved{};
    bool reserve_both_rx = false;
    bool grouped_rx = false;
    std::optional<uint32_t> sync_mode;
    bool mcs = true;
    bool external_clock = false;

    explicit Board(const DeviceConfig& cfg) {
        och_default_config(&config);
        std::string serial, item;
        bool specified_mcs = false;
        std::istringstream args(cfg.device_args);
        while (std::getline(args, item, ',')) {
            const auto sep = item.find('=');
            if (sep == std::string::npos)
                throw std::invalid_argument("OmniCore SDR device_args expects key=value");
            const auto key = trim(item.substr(0, sep));
            const auto value = trim(item.substr(sep + 1));
            if (key == "serial")
                serial = value;
            else if (key == "rx_mask" || key == "tx_mask") {
                if (value.size() != 1 || value[0] < '0' || value[0] > '3')
                    throw std::invalid_argument("OmniCore SDR channel mask must be 0..3");
                (key == "rx_mask" ? config.rx_mask : config.tx_mask) = value[0] - '0';
                if (key == "rx_mask")
                    reserve_both_rx = config.rx_mask == 3;
            } else if (key == "sync_mode" && (value == "chain" || value == "common"))
                sync_mode = value == "chain" ? OCH_SYNC_CHAIN : OCH_SYNC_COMMON;
            else if (key == "mcs" && (value == "0" || value == "1")) {
                mcs = value == "1";
                specified_mcs = true;
            } else
                throw std::invalid_argument("Invalid OmniCore SDR device argument: " + item);
        }
        if (specified_mcs && !sync_mode)
            throw std::invalid_argument("OmniCore SDR mcs requires sync_mode");
        och_device* opened = nullptr;
        check(och_open(serial.empty() ? nullptr : serial.c_str(), &opened), "open");
        handle.reset(opened);
        check(och_get_info(opened, &info), "get device info");
        if (!info.hardware_timestamps)
            throw std::runtime_error("OmniCore SDR requires hardware timestamps");
        check(och_configure(opened, &config), "configure");
        check(och_get_config(opened, &config), "read configuration");
    }

    // Serialize read-modify-write so a live gain change cannot revert the other direction.
    template <typename Change> void update(Change change) {
        std::lock_guard<std::mutex> lock(control);
        auto next = config;
        change(next);
        check(och_configure(handle.get(), &next), "configure");
        check(och_get_config(handle.get(), &config), "read applied configuration");
    }

    och_config snapshot() {
        std::lock_guard<std::mutex> lock(control);
        return config;
    }
    och_time_status time() const {
        auto t = och_struct<och_time_status>();
        check(och_get_time(handle.get(), &t), "read hardware time");
        if (!t.tick_rate)
            throw std::runtime_error("OmniCore SDR reported zero hardware tick rate");
        return t;
    }
    void channel(och_direction dir, size_t ch) const {
        if (ch >= (dir == OCH_RX ? info.rx_channels : info.tx_channels) || ch >= 2)
            throw std::invalid_argument("OmniCore SDR channel out of range");
    }
};

using Device = std::shared_ptr<Board>;
class Mixer {
public:
    void tune(double hz, double rate) {
        const double step = 2.0 * std::acos(-1.0) * hz / rate;
        if (step == _step)
            return;
        _step = step;
        for (size_t i = 0; i < _table.size(); ++i)
            _table[i] = std::polar(1.0f, static_cast<float>(step * i));
    }

    bool active() const { return _step != 0.0 || _phase != 0.0; }
    void advance(int64_t n) { _phase = std::remainder(_phase + n * _step, 2.0 * std::acos(-1.0)); }
    template <size_t Stride = 1, typename T> void mix(const T* in, T* out, size_t n) const {
        for (size_t base = 0; base < n; base += _table.size()) {
            const auto phase = std::polar(
                1.0f, static_cast<float>(std::remainder(_phase + base * _step, 2.0 * std::acos(-1.0))));
            const size_t count = std::min(n - base, _table.size());
            for (size_t i = 0; i < count; ++i) {
                const sample_t sample(in[base + i].real(), in[base + i].imag());
                const sample_t value = sample * (_table[i] * phase);
                if constexpr (std::is_same_v<T, sc16_t>) {
                    const auto quantize = [](float v) {
                        return static_cast<int16_t>(std::lrint(std::clamp(v, -32768.f, 32767.f)));
                    };
                    out[Stride * (base + i)] = {quantize(value.real()), quantize(value.imag())};
                } else {
                    out[Stride * (base + i)] = value;
                }
            }
        }
    }

private:
    std::array<sample_t, 256> _table{};
    double _step = 0, _phase = 0;
};

class Stream {
public:
    Stream(Device board, och_direction dir, const StreamArgs& requested)
        : dev(std::move(board)), direction(dir), channels(requested.channels),
          sc16(requested.cpu_format == "sc16") {
        if (channels.empty())
            throw std::invalid_argument("OmniCore SDR requires at least one stream channel");
        for (const auto ch : channels) {
            dev->channel(dir, ch);
            if (mask & (1U << ch))
                throw std::invalid_argument("Duplicate OmniCore SDR stream channel");
            mask |= 1U << ch;
        }
        if (requested.cpu_format != "fc32" && !(dir == OCH_TX && sc16))
            throw std::invalid_argument("OmniCore SDR requires fc32 host samples (or sc16 TX)");
        if (!requested.wire_format.empty() && requested.wire_format != "sc16" &&
            requested.wire_format != "sc8")
            throw std::invalid_argument("OmniCore SDR wire format must be sc16 or sc8");
        och_default_stream_args(&args, dir);
        args.format = sc16 ? OCH_SC16 : OCH_FC32;
        args.host_buffer_bytes = 16U << 20;
        if (dir == OCH_TX) {
            args.transfer_bytes = 65536;
            args.usb_queue_depth = 8;
            args.host_buffer_bytes = 1U << 20;
        }
        std::lock_guard<std::mutex> lock(dev->control);
        if (dev->reserved[dir] & mask)
            throw std::runtime_error("OmniCore SDR port already in use");
        if (dir == OCH_TX && dev->reserved[dir])
            throw std::runtime_error("Request both OmniCore SDR TX ports in the same stream");
        auto next = dev->config;
        const bool in_use = dev->reserved[OCH_TX] || dev->reserved[OCH_RX];
        const bool eight =
            requested.wire_format.empty() ? in_use && next.usb_iq_bits == 8 : requested.wire_format == "sc8";
        if (in_use && eight != (next.usb_iq_bits == 8))
            throw std::invalid_argument("OmniCore SDR TX and RX must use the same USB wire precision");
        next.usb_iq_bits = eight ? 8 : 12;
        if (eight && dir == OCH_TX)
            args.format = OCH_SC8;
        if (eight) {
            next.rx_mask = next.tx_mask = 3;
        } else if (dir == OCH_RX) {
            next.rx_mask = dev->reserve_both_rx ? 3U : mask | dev->reserved[OCH_RX];
        } else {
            next.tx_mask = mask;
        }
        if (next.rx_mask != dev->config.rx_mask || next.tx_mask != dev->config.tx_mask ||
            eight != (dev->config.usb_iq_bits == 8)) {
            const int rc = och_configure(dev->handle.get(), &next);
            // OCH freezes both native layouts after either stream opens. A
            // subset of an existing layout can still be read or zero-filled.
            const auto available = dir == OCH_RX ? dev->config.rx_mask : dev->config.tx_mask;
            const bool fits_existing = eight == (dev->config.usb_iq_bits == 8) && (available & mask) == mask;
            if (rc != OCH_BUSY || !fits_existing) {
                check(rc, "set channel layout; open all required ports before starting transfers");
                check(och_get_config(dev->handle.get(), &dev->config), "read channel layout");
            }
        }
        dev->rx_width.store(dev->config.rx_mask == 3 ? 2 : 1);
        tx_width = dev->config.tx_mask == 3 ? 2 : 1;
        if (dir == OCH_RX && mask == 3)
            dev->grouped_rx = true;
        transfer_samples = args.transfer_bytes / 16384 * (16368 / (eight ? 2 : 3));
        rate = dev->config.sample_rate;
        dev->reserved[dir] |= mask;
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() {
        std::lock_guard<std::mutex> lock(dev->control);
        if (handle)
            och_destroy_stream(handle);
        dev->reserved[direction] &= ~mask;
        if (direction == OCH_RX && mask == 3)
            dev->grouped_rx = false;
    }
    void create() { check(och_create_stream(dev->handle.get(), &args, &handle), "create stream"); }
    void close() {
        if (handle) {
            check(och_destroy_stream(std::exchange(handle, nullptr)), "close stream");
        }
    }
    size_t mtu() const {
        return transfer_samples /
               (direction == OCH_RX ? dev->rx_width.load(std::memory_order_relaxed) : tx_width);
    }
    Device dev;
    och_direction direction;
    std::vector<size_t> channels;
    unsigned mask = 0;
    size_t transfer_samples = 0, tx_width = 1;
    bool sc16;
    double rate;
    och_stream_args args{};
    och_stream* handle = nullptr;
};

// OCH has one time-interleaved RX endpoint. Each OpenISAC reader independently
// consumes its port from a bounded history of the same timestamped transfers.
class DualRx {
public:
    struct Cursor {
        uint64_t block = 0;
        size_t offset = 0;
    };

    explicit DualRx(Device dev) : _dev(std::move(dev)) {}
    ~DualRx() {
        std::lock_guard<std::mutex> lock(_dev->control);
        close();
    }
    // Board::control serializes native stream startup, shutdown and port claims.
    void start(const Stream& stream, Cursor& cursor) {
        std::lock_guard<std::mutex> lock(_mutex);
        cursor = {_next, 0};
        if (_worker.joinable()) {
            _active |= stream.mask;
            return;
        }
        _stop = false;
        _error = OCH_OK;
        for (auto& slot : _slots)
            slot.iq.resize(2 * stream.mtu());
        _scratch.resize(2 * stream.mtu());
        check(och_create_stream(_dev->handle.get(), &stream.args, &_native), "create dual RX stream");
        try {
            check(och_start(_native), "start dual RX");
            _worker = std::thread(&DualRx::run, this);
            _active |= stream.mask;
        } catch (...) {
            och_destroy_stream(std::exchange(_native, nullptr));
            throw;
        }
    }
    void stop(unsigned mask, bool keep_for_tx) {
        _active &= ~mask;
        if (!_active && !keep_for_tx)
            close();
    }
    int read(Cursor& pos, const std::vector<size_t>& channels, sample_t* const* out, size_t capacity,
             size_t& n, och_metadata& meta, Clock::time_point deadline) {
        std::unique_lock<std::mutex> lock(_mutex);
        if (!_ready.wait_until(lock, deadline, [&] { return pos.block < _next || _error != OCH_OK; }))
            return OCH_TIMEOUT;
        if (pos.block == _next)
            return _error;
        const bool overrun = _next - pos.block > _slots.size();
        if (overrun)
            pos = {_next - _slots.size(), 0};
        const auto& slot = _slots[pos.block % _slots.size()];
        n = std::min(capacity, slot.samples - pos.offset);
        meta = slot.meta;
        meta.time_ticks += pos.offset;
        if (pos.offset) {
            meta.flags &= ~(OCH_META_HOST_OVERFLOW | OCH_META_DEVICE_OVERFLOW | OCH_META_LATE);
            meta.host_dropped_samples = 0;
        }
        if (overrun)
            meta.flags |= OCH_META_HOST_OVERFLOW;
        for (size_t lane = 0; lane < channels.size(); ++lane) {
            const auto* p = slot.iq.data() + 2 * pos.offset + channels[lane];
            for (size_t i = 0; i < n; ++i)
                out[lane][i] = p[2 * i];
        }
        pos.offset += n;
        if (pos.offset == slot.samples)
            pos = {pos.block + 1, 0};
        else
            meta.flags &= ~OCH_META_END_OF_BURST;
        return OCH_OK;
    }

private:
    void close() {
        _stop = true;
        if (_worker.joinable())
            _worker.join();
        if (_native)
            och_destroy_stream(std::exchange(_native, nullptr));
    }
    void run() {
        while (!_stop.load(std::memory_order_relaxed)) {
            auto meta = och_struct<och_metadata>();
            size_t n = 0;
            const int rc = och_recv(_native, _scratch.data(), _scratch.size() / 2, &n, &meta, 20);
            if (rc == OCH_TIMEOUT || (rc == OCH_OK && !n))
                continue;
            {
                std::lock_guard<std::mutex> lock(_mutex);
                if (rc == OCH_OK) {
                    auto& slot = _slots[_next++ % _slots.size()];
                    slot.iq.swap(_scratch);
                    slot.meta = meta;
                    slot.samples = n;
                } else {
                    _error = rc;
                }
            }
            _ready.notify_all();
            if (rc != OCH_OK)
                return;
        }
    }
    struct Block {
        std::vector<sample_t> iq;
        size_t samples = 0;
        och_metadata meta{};
    };
    Device _dev;
    och_stream* _native = nullptr;
    std::array<Block, 32> _slots;
    std::vector<sample_t> _scratch;
    std::mutex _mutex;
    unsigned _active = 0;
    std::condition_variable _ready;
    uint64_t _next = 0;
    int _error = OCH_OK;
    std::atomic<bool> _stop{false};
    std::thread _worker;
};

class OmniRx final : public IRxStream {
public:
    OmniRx(Device dev, const StreamArgs& args, std::shared_ptr<DualRx> dual)
        : _stream(std::move(dev), OCH_RX, args), _dual(std::move(dual)) {
        for (size_t i = 0; i < num_channels(); ++i)
            _saved[i].resize(_stream.transfer_samples / num_channels());
    }
    ~OmniRx() override {
        if (_using_dual)
            stop_rx();
    }
    size_t num_channels() const override { return _stream.channels.size(); }
    size_t max_num_samps() const override { return _stream.mtu(); }

    void issue_stream_cmd(const StreamCmd& cmd) override {
        std::lock_guard<std::mutex> lock(_io);
        if (cmd.mode == StreamMode::StopContinuous) {
            stop_rx();
            return;
        }
        if (_receiving || cmd.mode == StreamMode::NumSampsAndMore ||
            (cmd.mode == StreamMode::NumSampsAndDone && !cmd.num_samps))
            throw std::invalid_argument("OmniCore SDR invalid or overlapping RX command");
        _remaining =
            cmd.mode == StreamMode::NumSampsAndDone ? std::optional<size_t>(cmd.num_samps) : std::nullopt;
        const int64_t start = cmd.time_spec.to_ticks(_stream.rate);
        if (!cmd.stream_now && start < 0)
            throw std::invalid_argument("Negative OmniCore SDR RX time");
        // Freeze the layout decision through native stream creation. OCH fixes
        // both masks once either native direction has been opened.
        std::lock_guard<std::mutex> control(_stream.dev->control);
        _using_dual = _stream.dev->config.rx_mask == 3;
        if (_using_dual || _stream.handle) {
            // Opening RX again would interrupt active TX. Seek within the existing timestamped IQ.
            const auto now = static_cast<int64_t>(_stream.dev->time().now);
            _late = !cmd.stream_now && start < now;
            if (_using_dual && !_late) {
                _dual->start(_stream, _cursor);
                _expected.reset();
            }
            _seek = cmd.stream_now ? now : start;
            _exact = !cmd.stream_now;
        } else {
            _stream.args.start_flags = cmd.stream_now ? 0 : OCH_RX_TIMED;
            _stream.args.start_time_lo = static_cast<uint32_t>(start);
            _stream.args.start_time_hi = static_cast<uint32_t>(static_cast<uint64_t>(start) >> 32);
            _stream.create();
            const int rc = och_start(_stream.handle);
            if (rc != OCH_OK) {
                const std::string error = och_last_error();
                _stream.close();
                throw std::runtime_error("OmniCore SDR start RX: " + error);
            }
            _expected.reset();
        }
        _first = _receiving = true;
    }

    size_t recv(sample_t* out, size_t count, RxMetadata& md, double timeout, bool one_packet) override {
        if (num_channels() != 1)
            throw std::invalid_argument("A multi-channel RX stream requires one buffer per channel");
        return recv(&out, count, md, timeout, one_packet);
    }
    size_t recv(sample_t* const* out, size_t count, RxMetadata& md, double timeout,
                bool one_packet) override {
        std::lock_guard<std::mutex> lock(_io);
        for (size_t lane = 0; count && lane < num_channels(); ++lane)
            if (!out || !out[lane])
                throw std::invalid_argument("Missing OmniCore SDR RX channel buffer");
        md.reset();
        if (!_receiving || _late) {
            md.error_code = _late ? RxError::LateCommand : RxError::Timeout;
            if (_late)
                stop_rx();
            return 0;
        }
        const auto deadline = deadline_after(timeout);
        if (_remaining)
            count = std::min(count, *_remaining);
        size_t done = 0;
        while (done < count) {
            const auto capacity = std::min(count - done, _stream.mtu());
            size_t n = 0;
            auto meta = och_struct<och_metadata>();
            if (_offset < _held) {
                n = std::min(capacity, _held - _offset);
                for (size_t lane = 0; lane < num_channels(); ++lane)
                    std::copy_n(_saved[lane].data() + _offset, n, out[lane] + done);
                meta = _saved_meta;
                meta.time_ticks += _offset;
                _offset += n;
                if (_offset < _held)
                    meta.flags &= ~OCH_META_END_OF_BURST;
            } else {
                std::array<sample_t*, 2> dest{};
                for (size_t lane = 0; lane < num_channels(); ++lane)
                    dest[lane] = _seek ? _saved[lane].data() : out[lane] + done;
                const size_t room = _seek ? _saved[0].size() : capacity;
                const int rc =
                    _using_dual ? _dual->read(_cursor, _stream.channels, dest.data(), room, n, meta, deadline)
                                : och_recv(_stream.handle, dest[0], room, &n, &meta, remaining_ms(deadline));
                if (rc != OCH_OK || !n) {
                    md.error_code =
                        rc == OCH_TIMEOUT || rc == OCH_OK ? RxError::Timeout : RxError::BrokenChain;
                    break;
                }
                const bool timed = meta.flags & OCH_META_HAS_TIME;
                const bool gap = (meta.flags & (OCH_META_HOST_OVERFLOW | OCH_META_DEVICE_OVERFLOW)) ||
                                 meta.host_dropped_samples ||
                                 (timed && _expected && meta.time_ticks != *_expected);
                if (timed)
                    _expected = meta.time_ticks + n;
                else
                    _expected.reset();
                if (_seek) {
                    if (!timed) {
                        md.error_code = RxError::BadPacket;
                        break;
                    }
                    const auto first = static_cast<int64_t>(meta.time_ticks);
                    if (first + static_cast<int64_t>(n) <= *_seek) {
                        if (Clock::now() >= deadline) {
                            md.error_code = RxError::Timeout;
                            break;
                        }
                        continue;
                    }
                    _offset = static_cast<size_t>(std::max<int64_t>(0, *_seek - first));
                    const bool missed = _exact && first > *_seek;
                    _seek.reset();
                    _held = n;
                    _saved_meta = meta;
                    if (missed) {
                        md.error_code = RxError::Overflow;
                        md.out_of_sequence = true;
                        break;
                    }
                    continue;
                }
                if (gap || (meta.flags & OCH_META_LATE)) {
                    for (size_t lane = 0; lane < num_channels(); ++lane)
                        std::copy_n(dest[lane], n, _saved[lane].data());
                    _saved_meta = meta;
                    _held = n;
                    _offset = 0;
                    md.error_code = (meta.flags & OCH_META_LATE) ? RxError::LateCommand : RxError::Overflow;
                    md.out_of_sequence = gap;
                    break;
                }
            }
            const bool timed = meta.flags & OCH_META_HAS_TIME;
            const auto ticks = timed ? static_cast<int64_t>(meta.time_ticks) : _next_tick;
            if (!done) {
                md.has_time_spec = timed;
                md.time_spec = TimeSpec::from_ticks(ticks, _stream.rate);
                md.start_of_burst = _first;
            }
            for (size_t lane = 0; lane < num_channels(); ++lane) {
                auto& mixer = _mixers[lane];
                if (!_first && timed)
                    mixer.advance(ticks - _next_tick);
                mixer.tune(_stream.dev->rx_hz[_stream.channels[lane]].load(std::memory_order_relaxed),
                           _stream.rate);
                if (mixer.active()) {
                    mixer.mix(out[lane] + done, out[lane] + done, n);
                    mixer.advance(n);
                }
            }
            _first = false;
            _next_tick = ticks + n;
            done += n;
            md.end_of_burst = meta.flags & OCH_META_END_OF_BURST;
            if (one_packet || md.end_of_burst)
                break;
        }
        if (_remaining && (*_remaining -= done) == 0) {
            md.end_of_burst = true;
            stop_rx();
        }
        return done;
    }

private:
    void stop_rx() {
        std::lock_guard<std::mutex> lock(_stream.dev->control);
        const bool tx = _stream.dev->reserved[OCH_TX] != 0;
        if (_using_dual)
            _dual->stop(_stream.mask, tx);
        else if (!tx)
            _stream.close();
        _receiving = _late = false;
        _seek.reset();
        _held = _offset = 0;
    }
    Stream _stream;
    std::shared_ptr<DualRx> _dual;
    DualRx::Cursor _cursor;
    std::mutex _io;
    std::array<Mixer, 2> _mixers;
    bool _using_dual = false;
    bool _first = true, _receiving = false, _late = false, _exact = false;
    int64_t _next_tick = 0;
    std::optional<size_t> _remaining;
    std::optional<int64_t> _seek;
    std::optional<uint64_t> _expected;
    std::array<std::vector<sample_t>, 2> _saved;
    size_t _offset = 0, _held = 0;
    och_metadata _saved_meta{};
};

class OmniTx final : public ITxStream {
public:
    OmniTx(Device dev, const StreamArgs& args)
        : _stream(std::move(dev), OCH_TX, args), _fc32(_stream.sc16 ? 0 : _stream.transfer_samples),
          _sc16(_stream.sc16 ? _stream.transfer_samples : 0),
          _wire8(_stream.args.format == OCH_SC8 ? _stream.transfer_samples : 0) {
        // Drop events left by a previous TX stream on this device before accepting new bursts.
        auto e = och_struct<och_event>();
        while (och_poll_event(_stream.dev->handle.get(), &e, 0) == OCH_OK) {
        }
    }
    ~OmniTx() override {
        if (_started)
            och_flush(_stream.handle, 1000);
    }
    size_t num_channels() const override { return _stream.channels.size(); }
    size_t max_num_samps() const override { return _stream.mtu(); }
    size_t send(const sample_t* in, size_t n, const TxMetadata& md, double timeout) override {
        return single(in, n, md, timeout, _fc32);
    }
    size_t send(const sc16_t* in, size_t n, const TxMetadata& md, double timeout) override {
        return single(in, n, md, timeout, _sc16);
    }
    size_t send(const sample_t* const* in, size_t n, const TxMetadata& md, double timeout) override {
        return write(in, n, md, timeout, _fc32);
    }
    size_t send(const sc16_t* const* in, size_t n, const TxMetadata& md, double timeout) override {
        return write(in, n, md, timeout, _sc16);
    }
    bool recv_async_msg(AsyncMetadata& md, double timeout) override {
        auto deadline = deadline_after(timeout);
        for (;;) {
            auto e = och_struct<och_event>();
            const int rc = och_poll_event(_stream.dev->handle.get(), &e, remaining_ms(deadline));
            if (rc == OCH_TIMEOUT)
                return false;
            check(rc, "poll TX event");
            md = {};
            switch (e.type) {
            case OCH_EVENT_TX_BURST_ACK:
                md.event_code = AsyncEvent::BurstAck;
                break;
            case OCH_EVENT_TX_LATE:
                md.event_code = AsyncEvent::TimeError;
                break;
            case OCH_EVENT_TX_UNDERFLOW:
                md.event_code = AsyncEvent::Underflow;
                break;
            case OCH_EVENT_TX_ERROR:
                md.event_code = AsyncEvent::SeqError;
                break;
            default:
                // An idle host queue is normal between timed bursts. Only report FPGA TX events.
                if (timeout > 0 && Clock::now() >= deadline)
                    return false;
                continue;
            }
            md.channel = static_cast<uint32_t>(_stream.channels.front());
            md.has_time_spec = true;
            md.time_spec = TimeSpec::from_ticks(e.hw_time, _stream.rate);
            return true;
        }
    }

private:
    struct Iq8 {
        int8_t i = 0, q = 0;
    };
    static_assert(sizeof(Iq8) == 2);
    template <typename Scalar> static int8_t to_i8(Scalar value) {
        constexpr float scale = std::is_integral_v<Scalar> ? 1.f / 256.f : 128.f;
        const float scaled = value * scale;
        return static_cast<int8_t>(
            std::nearbyint(std::isnan(scaled) ? 0.f : std::clamp(scaled, -128.f, 127.f)));
    }
    // Pack each requested lane straight into its wire position. A single
    // logical TX never writes its sibling's zero-initialized lane.
    template <typename T> void pack8(const T* const* in, size_t offset, size_t n, std::vector<T>& scratch) {
        for (size_t lane = 0; lane < num_channels(); ++lane) {
            const T* src = in[lane] + offset;
            if (_mixers[lane].active()) {
                _mixers[lane].mix(src, scratch.data(), n);
                src = scratch.data();
            }
            Iq8* dst = _wire8.data() + _stream.channels[lane];
            for (size_t j = 0; j < n; ++j)
                dst[2 * j] = {to_i8(src[j].real()), to_i8(src[j].imag())};
        }
    }
    template <typename T>
    size_t single(const T* in, size_t n, const TxMetadata& md, double timeout, std::vector<T>& scratch) {
        if (n && num_channels() != 1)
            throw std::invalid_argument("A multi-channel TX stream requires one buffer per channel");
        return write(&in, n, md, timeout, scratch);
    }
    template <typename T>
    size_t write(const T* const* in, size_t n, const TxMetadata& md, double timeout,
                 std::vector<T>& scratch) {
        if (scratch.empty())
            throw std::invalid_argument("Wrong OmniCore SDR TX host format");
        for (size_t lane = 0; n && lane < num_channels(); ++lane)
            if (!in || !in[lane])
                throw std::invalid_argument("Missing OmniCore SDR TX channel buffer");
        if (!n && (!md.end_of_burst || !_stream.handle))
            return 0;
        const auto deadline = deadline_after(timeout);
        const int64_t ticks = md.has_time_spec ? md.time_spec.to_ticks(_stream.rate) : 0;
        if (ticks < 0)
            throw std::invalid_argument("Negative OmniCore SDR TX time");
        if (!_stream.handle) {
            std::lock_guard<std::mutex> control(_stream.dev->control);
            _stream.create();
        }
        if (md.has_time_spec) {
            for (size_t lane = 0; lane < num_channels(); ++lane)
                _mixers[lane].advance(ticks - _next_tick);
            _next_tick = ticks;
        }
        for (size_t lane = 0; lane < num_channels(); ++lane)
            _mixers[lane].tune(_stream.dev->tx_hz[_stream.channels[lane]].load(std::memory_order_relaxed),
                               _stream.rate);
        size_t done = 0;
        // OCH needs a sample to carry a standalone EOB marker.
        const std::array<T, 2> zeros{};
        do {
            const size_t count = n ? std::min(_stream.mtu(), n - done) : 1;
            const void* src = zeros.data();
            if (n && !_wire8.empty()) {
                pack8(in, done, count, scratch);
                src = _wire8.data();
            } else if (n && _stream.tx_width == 1) {
                src = in[0] + done;
                if (_mixers[0].active()) {
                    _mixers[0].mix(in[0] + done, scratch.data(), count);
                    src = scratch.data();
                }
            } else if (n) {
                // OCH always puts physical port 0 first. Callers supply planar
                // buffers in the order requested, including {1, 0}.
                for (size_t lane = 0; lane < num_channels(); ++lane) {
                    T* dst = scratch.data() + _stream.channels[lane];
                    const T* input = in[lane] + done;
                    if (_mixers[lane].active())
                        _mixers[lane].mix<2>(input, dst, count);
                    else
                        for (size_t j = 0; j < count; ++j)
                            dst[2 * j] = input[j];
                }
                src = scratch.data();
            }
            auto meta = och_struct<och_tx_metadata>();
            if (!_burst_open || (!done && md.start_of_burst))
                meta.flags |= OCH_TX_START_OF_BURST;
            if (!done && md.has_time_spec) {
                meta.flags |= OCH_TX_HAS_TIME | OCH_TX_START_OF_BURST;
                meta.time_ticks = _next_tick;
            }
            const bool end = md.end_of_burst && (!n || done + count == n);
            if (end)
                meta.flags |= OCH_TX_END_OF_BURST;
            size_t accepted = 0;
            const int rc =
                och_send_burst(_stream.handle, src, count, &meta, &accepted, remaining_ms(deadline));
            if (rc != OCH_TIMEOUT)
                check(rc, "send IQ");
            if (accepted) {
                _burst_open = !(end && accepted == count);
                if (!_started) {
                    _queued += accepted;
                    if (_queued >= _stream.mtu() || !_burst_open) {
                        check(och_start(_stream.handle), "start TX");
                        _started = true;
                    }
                }
                for (size_t lane = 0; lane < num_channels(); ++lane)
                    _mixers[lane].advance(accepted);
                _next_tick += accepted;
                if (!n)
                    break;
                done += accepted;
            } else if (rc == OCH_TIMEOUT && Clock::now() < deadline) {
                // OCH can return immediately while a live RF reconfiguration is in progress.
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            } else
                break;
        } while ((done < n || !n) && Clock::now() < deadline);
        return done;
    }
    Stream _stream;
    std::array<Mixer, 2> _mixers;
    std::vector<sample_t> _fc32;
    std::vector<sc16_t> _sc16;
    std::vector<Iq8> _wire8;
    bool _started = false, _burst_open = false;
    size_t _queued = 0;
    int64_t _next_tick = 0;
};

double rx_gain_max(uint64_t hz) {
    return hz <= 1300000000 ? 73 : hz <= 4000000000 ? 71 : 62;
}

class OmniDevice final : public IDevice {
public:
    explicit OmniDevice(const DeviceConfig& cfg) : _dev(std::make_shared<Board>(cfg)) {
        if (!cfg.clock_source.empty())
            set_clock_source(cfg.clock_source);
        if (!cfg.time_source.empty())
            set_time_source(cfg.time_source);
    }
    bool supports(Capability cap) const override {
        switch (cap) {
        case Capability::TimedTx:
        case Capability::FreeRunningClock:
        case Capability::AsyncTxEvents:
        case Capability::StreamRestart:
        case Capability::HardwareGain:
        case Capability::RfDspTune:
        case Capability::PpsTimeSync:
            return true;
        }
        return false;
    }
    void set_clock_source(const std::string& src) override {
        if (src != "external" && src != "internal")
            throw std::invalid_argument("Unsupported OmniCore SDR clock source: " + src);
        check(och_set_reference_source(_dev->handle.get(),
                                       src == "external" ? OCH_SOURCE_EXTERNAL : OCH_SOURCE_INTERNAL),
              "set frequency reference");
        _dev->external_clock = src == "external";
    }
    void set_time_source(const std::string& src) override {
        uint32_t value;
        if (src == "internal")
            value = OCH_TIME_SOURCE_INTERNAL;
        else if (src == "external")
            value = OCH_TIME_SOURCE_EXTERNAL;
        else if (src == "sync")
            value = OCH_TIME_SOURCE_SYNC;
        else if (src == "none")
            value = OCH_TIME_SOURCE_NONE;
        else
            throw std::invalid_argument("Unsupported OmniCore SDR time source: " + src);
        check(och_set_time_source(_dev->handle.get(), value), "set time source");
    }
    TimeSpec time_now() const override {
        const auto t = _dev->time();
        return TimeSpec::from_ticks(t.now, t.tick_rate);
    }
    TimeSpec time_last_pps() const override {
        const auto t = _dev->time();
        return TimeSpec::from_ticks(t.last_pps, t.tick_rate);
    }
    void set_time_now(const TimeSpec& t) override { set_time(t, false); }
    void set_time_next_pps(const TimeSpec& t) override { set_time(t, true); }
    double master_clock_rate() const override { return _dev->snapshot().sample_rate; }
    double get_rx_rate(size_t) const override { return master_clock_rate(); }
    double get_tx_rate(size_t) const override { return master_clock_rate(); }
    size_t get_rx_num_channels() const override { return _dev->info.rx_channels; }
    size_t get_tx_num_channels() const override { return _dev->info.tx_channels; }
    void set_rx_rate(double rate) override { set_rate(rate); }
    void set_tx_rate(double rate) override { set_rate(rate); }
    void set_rx_bandwidth(double bw, size_t ch) override { set_bandwidth(OCH_RX, bw, ch); }
    void set_tx_bandwidth(double bw, size_t ch) override { set_bandwidth(OCH_TX, bw, ch); }
    void set_tx_gain(double db, size_t ch) override {
        _dev->channel(OCH_TX, ch);
        if (!std::isfinite(db))
            throw std::invalid_argument("Invalid OmniCore SDR TX gain");
        _dev->update(
            [&](auto& c) { c.tx_attenuation[ch] = 89.75 - std::round(std::clamp(db, 0., 89.75) * 4) / 4; });
    }
    void set_rx_gain(double db, size_t ch) override {
        _dev->channel(OCH_RX, ch);
        if (!std::isfinite(db))
            throw std::invalid_argument("Invalid OmniCore SDR RX gain");
        _dev->update([&](auto& c) {
            c.rx_agc = 0; // OCH applies rx_gain only in manual mode.
            c.rx_gain[ch] = std::round(std::clamp(db, -3., rx_gain_max(c.rx_frequency)));
        });
    }
    GainRange get_tx_gain_range(size_t ch) const override {
        _dev->channel(OCH_TX, ch);
        return {0, 89.75, 0.25};
    }
    GainRange get_rx_gain_range(size_t ch) const override {
        _dev->channel(OCH_RX, ch);
        return {-3, rx_gain_max(_dev->snapshot().rx_frequency), 1};
    }
    void set_rx_antenna(const std::string& ant, size_t ch) override {
        _dev->channel(OCH_RX, ch);
        if (ant != "RX")
            throw std::invalid_argument("OmniCore SDR RX antenna must be RX");
    }
    TuneResult set_rx_freq(const TuneRequest& req, size_t ch) override { return tune(OCH_RX, req, ch); }
    TuneResult set_tx_freq(const TuneRequest& req, size_t ch) override { return tune(OCH_TX, req, ch); }
    IRxStreamPtr get_rx_stream(const StreamArgs& args) override {
        std::lock_guard<std::mutex> lock(_rx_factory);
        auto dual = _dual.lock();
        if (!dual) {
            dual = std::make_shared<DualRx>(_dev);
            _dual = dual;
        }
        return std::make_shared<OmniRx>(_dev, args, dual);
    }
    ITxStreamPtr get_tx_stream(const StreamArgs& args) override {
        return std::make_shared<OmniTx>(_dev, args);
    }

    Board& board() const { return *_dev; }

private:
    void set_time(const TimeSpec& t, bool pps) {
        const auto ticks = t.to_ticks(master_clock_rate());
        if (ticks < 0)
            throw std::invalid_argument("Negative OmniCore SDR hardware time");
        check(och_set_time(_dev->handle.get(), ticks, pps), "set hardware time");
    }
    void set_rate(double rate) {
        if (!(rate >= 2500000 && rate <= 61440000))
            throw std::invalid_argument("OmniCore SDR sample rate must be 2.5..61.44 MS/s");
        if (rate != master_clock_rate()) {
            _dev->update([&](auto& c) { c.sample_rate = static_cast<uint32_t>(std::llround(rate)); });
            if (rate != master_clock_rate())
                throw std::runtime_error("OmniCore SDR rounded sample rate to " +
                                         std::to_string(master_clock_rate()));
        }
        if (!_dev->time().valid)
            set_time_now(TimeSpec{});
    }
    void set_bandwidth(och_direction dir, double bw, size_t ch) {
        _dev->channel(dir, ch);
        if (bw == 0)
            return;
        if (!std::isfinite(bw))
            throw std::invalid_argument("Invalid OmniCore SDR bandwidth");
        _dev->update([&](auto& c) {
            (dir == OCH_RX ? c.rx_bandwidth : c.tx_bandwidth) =
                std::llround(std::clamp(bw, 200000., 56000000.));
        });
    }
    TuneResult tune(och_direction dir, const TuneRequest& req, size_t ch) {
        _dev->channel(dir, ch);
        const auto config = _dev->snapshot();
        const double freq = dir == OCH_RX ? config.rx_frequency : config.tx_frequency;
        const double rf = req.rf_freq_policy == TunePolicy::None     ? freq
                          : req.rf_freq_policy == TunePolicy::Manual ? req.rf_freq
                                                                     : req.target_freq;
        auto& shift = dir == OCH_RX ? _dev->rx_hz[ch] : _dev->tx_hz[ch];
        const double dsp = req.dsp_freq_policy == TunePolicy::Manual ? req.dsp_freq
                           : req.dsp_freq_policy == TunePolicy::None ? shift.load()
                                                                     : 0;
        if (!(rf >= 70e6 && rf <= 6e9) || !std::isfinite(dsp) || std::abs(dsp) >= config.sample_rate / 2.)
            throw std::invalid_argument("Invalid OmniCore SDR RF frequency or baseband offset");
        const uint64_t hz = std::llround(rf);
        if (hz != freq) {
            _dev->update([&](auto& c) {
                if (dir == OCH_RX && !_dev->grouped_rx && (_dev->reserved[dir] & ~(1U << ch)))
                    throw std::invalid_argument(
                        "OmniCore SDR channels in the same direction share the RF LO");
                if (dir == OCH_TX)
                    c.tx_frequency = hz;
                else {
                    c.rx_frequency = hz;
                    for (auto& db : c.rx_gain)
                        db = std::min(db, rx_gain_max(hz));
                }
            });
        }
        shift.store(dsp, std::memory_order_relaxed);
        return {rf, static_cast<double>(hz), dsp, dsp};
    }
    Device _dev;
    std::mutex _rx_factory;
    std::weak_ptr<DualRx> _dual;
};

} // namespace

IDevicePtr make_omnisdr_device(const DeviceConfig& cfg) {
    return std::make_shared<OmniDevice>(cfg);
}

bool synchronize_omnisdr_group(const std::vector<PpsTimeAlignmentTarget>& targets) {
    if (targets.empty())
        return false;
    auto& master = dynamic_cast<OmniDevice&>(*targets.front().device).board();
    std::vector<och_device*> handles;
    for (const auto& entry : targets) {
        auto& board = dynamic_cast<OmniDevice&>(*entry.device).board();
        if (&board != &master && board.sync_mode)
            throw std::invalid_argument("Specify OmniCore SDR sync_mode only on the BS TX board");
        handles.push_back(board.handle.get());
    }
    if (!master.sync_mode)
        return false;
    if (handles.size() < 2)
        throw std::invalid_argument("OmniCore SDR sync_mode requires at least two boards in the BS");
    och_multi_sync_args args;
    och_default_multi_sync_args(&args);
    args.mode = *master.sync_mode;
    args.mcs = master.mcs;
    args.master_external_ref = master.external_clock;
    check(och_multi_sync(handles.data(), handles.size(), &args, nullptr), "multi-board synchronization");
    return true;
}
} // namespace radio
#else
radio::IDevicePtr radio::make_omnisdr_device(const DeviceConfig&) {
    throw std::runtime_error("OmniCore SDR backend unavailable: install OmniCore Host and rebuild OpenISAC");
}
bool radio::synchronize_omnisdr_group(const std::vector<PpsTimeAlignmentTarget>&) {
    throw std::runtime_error("OmniCore SDR backend unavailable");
}
#endif
