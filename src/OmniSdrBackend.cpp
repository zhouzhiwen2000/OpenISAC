#include "OmniSdrBackend.hpp"

#ifdef OPENISAC_HAS_SOAPYSDR
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <limits>
#include <optional>
#include <type_traits>

#include <SoapySDR/Device.hpp>
#include <SoapySDR/Errors.hpp>
#include <SoapySDR/Formats.hpp>

namespace radio {
namespace {

using Device = std::shared_ptr<SoapySDR::Device>;
using Clock = std::chrono::steady_clock;

long timeout_us(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0 || seconds * 1e6 >= std::numeric_limits<long>::max())
        throw std::invalid_argument("OmniCore SDR: invalid stream timeout");
    return static_cast<long>(std::ceil(seconds * 1e6));
}

long remaining_us(Clock::time_point deadline) {
    return std::max<long>(
        0, std::chrono::duration_cast<std::chrono::microseconds>(deadline - Clock::now()).count());
}

void check(int result, const char* operation) {
    if (result < 0)
        throw std::runtime_error(std::string("OmniCore SDR ") + operation + ": " +
                                 SoapySDR::errToStr(result));
}

// The AD9361 has a shared RF LO per direction. Implement the independent DSP tune
// in baseband so tracking updates do not restart the radio or interrupt USB.
struct OmniState {
    std::atomic<double> rx_hz{0}, tx_hz{0};
    std::atomic<bool> tx_present{false};
};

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
    template <typename T> void mix(const T* in, T* out, size_t n) const {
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
                    out[base + i] = {quantize(value.real()), quantize(value.imag())};
                } else {
                    out[base + i] = value;
                }
            }
        }
    }

private:
    std::array<sample_t, 256> _table{};
    double _step = 0, _phase = 0;
};

// setupStream reserves an OCH direction. Activation is deferred until all masks
// and shared-clock settings are known, including when TX is constructed first.
class Stream {
public:
    Stream(Device device, int direction, const StreamArgs& args)
        : dev(std::move(device)), channel(args.channels.at(0)), sc16(args.cpu_format == "sc16"),
          rate(dev->getSampleRate(direction, channel)) {
        if (args.channels.size() != 1 || args.wire_format != "sc16" ||
            (args.cpu_format != "fc32" && !(direction == SOAPY_SDR_TX && sc16)))
            throw std::invalid_argument(
                "OmniCore SDR requires one channel, sc16 wire and fc32 host (or sc16 TX)");
        SoapySDR::Kwargs stream_args;
        if (direction == SOAPY_SDR_TX) {
            // Keep host/USB prefetch bounded so the BS producer sees radio backpressure.
            stream_args = {
                {"transfer_bytes", "65536"}, {"usb_queue_depth", "8"}, {"host_buffer_bytes", "1048576"}};
        }
        handle =
            dev->setupStream(direction, sc16 ? SOAPY_SDR_CS16 : SOAPY_SDR_CF32, args.channels, stream_args);
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() {
        try {
            dev->closeStream(handle);
        } catch (...) {
            // The plugin logs USB teardown errors; destructors cannot propagate them.
        }
    }
    size_t mtu() const { return dev->getStreamMTU(handle); }

    Device dev;
    size_t channel;
    bool sc16;
    double rate;
    SoapySDR::Stream* handle;
};

class OmniRx final : public IRxStream {
public:
    OmniRx(Device dev, const StreamArgs& args, std::shared_ptr<OmniState> tuning)
        : _stream(std::move(dev), SOAPY_SDR_RX, args), _state(std::move(tuning)), _preroll(_stream.mtu()) {}
    size_t num_channels() const override { return 1; }
    size_t max_num_samps() const override { return _stream.mtu(); }

    void issue_stream_cmd(const StreamCmd& cmd) override {
        if (cmd.mode == StreamMode::StopContinuous) {
            stop_rx();
            return;
        }
        if (cmd.mode == StreamMode::NumSampsAndMore)
            throw std::invalid_argument("OmniCore SDR does not queue chained finite RX commands");
        if (cmd.mode == StreamMode::NumSampsAndDone && !cmd.num_samps)
            throw std::invalid_argument("OmniCore SDR finite RX requires a positive sample count");
        if (_receiving)
            throw std::logic_error("OmniCore SDR RX is already active");
        _remaining =
            cmd.mode == StreamMode::NumSampsAndDone ? std::optional<size_t>(cmd.num_samps) : std::nullopt;
        const auto start_ns = cmd.time_spec.to_ticks(1e9);
        if (_active) {
            // OCH cannot reopen RX while TX is running. Keep the USB endpoint
            // active and locate the new command boundary in hardware-tagged IQ.
            const auto now_ns = _stream.dev->getHardwareTime();
            _late = !cmd.stream_now && start_ns < now_ns;
            _seek_tick = TimeSpec::from_ticks(cmd.stream_now ? now_ns : start_ns, 1e9).to_ticks(_stream.rate);
            _strict_seek = !cmd.stream_now;
        } else {
            check(_stream.dev->activateStream(_stream.handle, cmd.stream_now ? 0 : SOAPY_SDR_HAS_TIME,
                                              start_ns),
                  "start RX");
            _active = true;
        }
        _receiving = true;
        _first = true;
    }

    size_t recv(sample_t* out, size_t count, RxMetadata& md, double timeout, bool one_packet) override {
        md.reset();
        const auto deadline = Clock::now() + std::chrono::microseconds(timeout_us(timeout));
        if (!_receiving || _late) {
            md.error_code = _late ? RxError::LateCommand : RxError::Timeout;
            if (_late)
                stop_rx();
            return 0;
        }
        if (_remaining)
            count = std::min(count, *_remaining);
        size_t done = 0;
        while (done < count) {
            long long ns = 0;
            int flags = 0;
            const auto got = read_packet(out + done, count - done, flags, ns, deadline);
            if (got <= 0) {
                if (got == SOAPY_SDR_TIMEOUT || got == 0)
                    md.error_code = RxError::Timeout;
                else if (got == SOAPY_SDR_TIME_ERROR)
                    md.error_code = RxError::LateCommand;
                else if (got == SOAPY_SDR_OVERFLOW) {
                    md.error_code = RxError::Overflow;
                    md.out_of_sequence = true;
                } else {
                    md.error_code = got == SOAPY_SDR_CORRUPTION ? RxError::BadPacket : RxError::BrokenChain;
                }
                break;
            }
            const bool timed = flags & SOAPY_SDR_HAS_TIME;
            const auto stamp = TimeSpec::from_ticks(ns, 1e9);
            const auto ticks = timed ? stamp.to_ticks(_stream.rate) : _next_tick;
            if (!done) {
                md.has_time_spec = timed;
                md.time_spec = stamp;
                md.start_of_burst = _first;
            }
            if (!_first && timed)
                _mixer.advance(ticks - _next_tick);
            _first = false;
            _mixer.tune(_state->rx_hz.load(std::memory_order_relaxed), _stream.rate);
            if (_mixer.active()) {
                _mixer.mix(out + done, out + done, got);
                _mixer.advance(got);
            }
            done += got;
            _next_tick = ticks + got;
            md.end_of_burst = flags & SOAPY_SDR_END_BURST;
            if (one_packet || md.end_of_burst)
                break;
        }
        if (_remaining) {
            *_remaining -= done;
            if (!*_remaining) {
                md.end_of_burst = true;
                stop_rx();
            }
        }
        return done;
    }

private:
    void stop_rx() {
        if (_active && !_state->tx_present) {
            check(_stream.dev->deactivateStream(_stream.handle), "stop RX");
            _active = false;
        }
        _receiving = false;
        _seek_tick.reset();
        _held = _offset = 0;
        _late = false;
    }

    int read_packet(sample_t* out, size_t count, int& flags, long long& ns, Clock::time_point deadline) {
        while (_seek_tick) {
            void* buffers[] = {_preroll.data()};
            const auto n = _stream.dev->readStream(_stream.handle, buffers, _preroll.size(), flags, ns,
                                                   remaining_us(deadline));
            if (n > 0) {
                if (!(flags & SOAPY_SDR_HAS_TIME))
                    return SOAPY_SDR_CORRUPTION;
                _held_tick = TimeSpec::from_ticks(ns, 1e9).to_ticks(_stream.rate);
                if (_held_tick + n > *_seek_tick) {
                    _offset = static_cast<size_t>(std::max<int64_t>(0, *_seek_tick - _held_tick));
                    _held = n;
                    const bool missed = _strict_seek && _held_tick > *_seek_tick;
                    _seek_tick.reset();
                    if (missed)
                        return SOAPY_SDR_OVERFLOW;
                    break;
                }
            } else if (n != SOAPY_SDR_OVERFLOW) {
                return n;
            }
            if (Clock::now() >= deadline)
                return SOAPY_SDR_TIMEOUT;
        }
        if (_offset != _held) {
            const auto n = std::min(count, _held - _offset);
            std::copy_n(_preroll.data() + _offset, n, out);
            ns = TimeSpec::from_ticks(_held_tick + static_cast<int64_t>(_offset), _stream.rate).to_ticks(1e9);
            flags = SOAPY_SDR_HAS_TIME;
            _offset += n;
            return static_cast<int>(n);
        }
        void* buffers[] = {out};
        return _stream.dev->readStream(_stream.handle, buffers, count, flags, ns, remaining_us(deadline));
    }

    Stream _stream;
    std::shared_ptr<OmniState> _state;
    Mixer _mixer;
    bool _first = true;
    int64_t _next_tick = 0;
    bool _active = false, _receiving = false, _strict_seek = false, _late = false;
    std::optional<size_t> _remaining;
    std::optional<int64_t> _seek_tick;
    std::vector<sample_t> _preroll;
    size_t _offset = 0, _held = 0;
    int64_t _held_tick = 0;
};

class OmniTx final : public ITxStream {
public:
    OmniTx(Device dev, const StreamArgs& args, std::shared_ptr<OmniState> tuning)
        : _stream(std::move(dev), SOAPY_SDR_TX, args), _state(std::move(tuning)),
          _fc32(_stream.sc16 ? 0 : _stream.mtu()), _sc16(_stream.sc16 ? _stream.mtu() : 0) {
        _state->tx_present = true;
    }
    ~OmniTx() override { _state->tx_present = false; }

    size_t num_channels() const override { return 1; }
    size_t max_num_samps() const override { return _stream.mtu(); }
    size_t send(const sample_t* in, size_t n, const TxMetadata& md, double timeout) override {
        return write(in, n, md, timeout, _fc32);
    }
    size_t send(const sc16_t* in, size_t n, const TxMetadata& md, double timeout) override {
        return write(in, n, md, timeout, _sc16);
    }
    bool recv_async_msg(AsyncMetadata& md, double timeout) override {
        size_t mask = 0;
        int flags = 0;
        long long ns = 0;
        const int rc = _stream.dev->readStreamStatus(_stream.handle, mask, flags, ns, timeout_us(timeout));
        if (rc == SOAPY_SDR_TIMEOUT)
            return false;
        md = {};
        md.channel = static_cast<uint32_t>(_stream.channel);
        md.has_time_spec = flags & SOAPY_SDR_HAS_TIME;
        md.time_spec = TimeSpec::from_ticks(ns, 1e9);
        if (rc == 0 && (flags & SOAPY_SDR_END_BURST))
            md.event_code = AsyncEvent::BurstAck;
        else if (rc == SOAPY_SDR_UNDERFLOW)
            md.event_code = AsyncEvent::Underflow;
        else if (rc == SOAPY_SDR_TIME_ERROR)
            md.event_code = AsyncEvent::TimeError;
        else
            md.event_code = AsyncEvent::SeqError;
        return true;
    }

private:
    template <typename T>
    size_t write(const T* in, size_t n, const TxMetadata& md, double timeout, std::vector<T>& scratch) {
        if (scratch.empty())
            throw std::invalid_argument(
                "OmniCore SDR TX sample type differs from the configured host format");
        if (!_started) {
            if (!n)
                return 0;
            check(_stream.dev->activateStream(_stream.handle), "activate TX");
            _started = true;
        }
        const auto deadline = Clock::now() + std::chrono::microseconds(timeout_us(timeout));
        if (md.has_time_spec) {
            const auto ticks = md.time_spec.to_ticks(_stream.rate);
            _mixer.advance(ticks - _next_tick);
            _next_tick = ticks;
        }
        _mixer.tune(_state->tx_hz.load(std::memory_order_relaxed), _stream.rate);
        size_t done = 0;
        do {
            const size_t count = std::min(scratch.size(), n - done);
            const T* src = in ? in + done : nullptr;
            if (_mixer.active() && count) {
                _mixer.mix(src, scratch.data(), count);
                src = scratch.data();
            }
            const void* buffers[] = {src};
            int flags = !done && md.has_time_spec ? SOAPY_SDR_HAS_TIME : 0;
            if (md.end_of_burst && done + count == n)
                flags |= SOAPY_SDR_END_BURST;
            const int sent = _stream.dev->writeStream(_stream.handle, buffers, count, flags,
                                                      md.time_spec.to_ticks(1e9), remaining_us(deadline));
            if (sent == SOAPY_SDR_TIMEOUT || !sent)
                break;
            check(sent, "write TX");
            _mixer.advance(sent);
            _next_tick += sent;
            done += sent;
        } while (done < n && Clock::now() < deadline);
        return done;
    }

    Stream _stream;
    std::shared_ptr<OmniState> _state;
    Mixer _mixer;
    std::vector<sample_t> _fc32;
    std::vector<sc16_t> _sc16;
    bool _started = false;
    int64_t _next_tick = 0;
};

Device open_device(const DeviceConfig& cfg) {
    auto args = SoapySDR::KwargsFromString(cfg.device_args);
    for (const auto& [key, value] : args) {
        if (key != "serial" && key != "rx_mask" && key != "tx_mask")
            throw std::invalid_argument(
                "OmniCore SDR device_args accepts serial, rx_mask and tx_mask; unknown key: " + key);
    }
    args["driver"] = "omnicore";
    if (!cfg.clock_source.empty())
        args["clock_source"] = cfg.clock_source;
    if (!cfg.time_source.empty())
        args["time_source"] = cfg.time_source;
    const auto matches = SoapySDR::Device::enumerate(args);
    if (matches.size() != 1)
        throw std::runtime_error("OmniCore SDR requires one matching USB device; check SoapySDRUtil "
                                 "--find=driver=omnicore and select serial=... if needed");
    args["serial"] = matches.front().at("serial");
    Device device(SoapySDR::Device::make(args), [](auto* d) { SoapySDR::Device::unmake(d); });
    if (!device || !device->hasHardwareTime())
        throw std::runtime_error("OmniCore SDR requires firmware with hardware timestamps");
    return device;
}

class OmniDevice final : public IDevice {
public:
    explicit OmniDevice(const DeviceConfig& cfg) : _dev(open_device(cfg)) {}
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
    void set_clock_source(const std::string& src) override { _dev->setClockSource(src); }
    void set_time_source(const std::string& src) override { _dev->setTimeSource(src); }
    TimeSpec time_now() const override { return TimeSpec::from_ticks(_dev->getHardwareTime(), 1e9); }
    TimeSpec time_last_pps() const override {
        return TimeSpec::from_ticks(_dev->getHardwareTime("pps"), 1e9);
    }
    void set_time_now(const TimeSpec& t) override { _dev->setHardwareTime(t.to_ticks(1e9)); }
    void set_time_next_pps(const TimeSpec& t) override { _dev->setHardwareTime(t.to_ticks(1e9), "pps"); }
    double master_clock_rate() const override { return get_rx_rate(0); }
    double get_rx_rate(size_t ch) const override { return _dev->getSampleRate(SOAPY_SDR_RX, ch); }
    double get_tx_rate(size_t ch) const override { return _dev->getSampleRate(SOAPY_SDR_TX, ch); }
    size_t get_tx_num_channels() const override { return _dev->getNumChannels(SOAPY_SDR_TX); }
    size_t get_rx_num_channels() const override { return _dev->getNumChannels(SOAPY_SDR_RX); }
    void set_rx_rate(double rate) override { set_rate(rate); }
    void set_tx_rate(double rate) override { set_rate(rate); }
    void set_tx_bandwidth(double bw, size_t ch) override { _dev->setBandwidth(SOAPY_SDR_TX, ch, bw); }
    void set_rx_bandwidth(double bw, size_t ch) override { _dev->setBandwidth(SOAPY_SDR_RX, ch, bw); }
    void set_tx_gain(double db, size_t ch) override { _dev->setGain(SOAPY_SDR_TX, ch, db); }
    void set_rx_gain(double db, size_t ch) override { _dev->setGain(SOAPY_SDR_RX, ch, db); }
    GainRange get_tx_gain_range(size_t ch) const override { return gain_range(SOAPY_SDR_TX, ch); }
    GainRange get_rx_gain_range(size_t ch) const override { return gain_range(SOAPY_SDR_RX, ch); }
    void set_rx_antenna(const std::string& ant, size_t ch) override {
        _dev->setAntenna(SOAPY_SDR_RX, ch, ant);
    }
    TuneResult set_tx_freq(const TuneRequest& req, size_t ch) override { return tune(SOAPY_SDR_TX, req, ch); }
    TuneResult set_rx_freq(const TuneRequest& req, size_t ch) override { return tune(SOAPY_SDR_RX, req, ch); }
    ITxStreamPtr get_tx_stream(const StreamArgs& args) override {
        return std::make_shared<OmniTx>(_dev, args, _state);
    }
    IRxStreamPtr get_rx_stream(const StreamArgs& args) override {
        return std::make_shared<OmniRx>(_dev, args, _state);
    }

private:
    GainRange gain_range(int direction, size_t ch) const {
        const auto r = _dev->getGainRange(direction, ch);
        return {r.minimum(), r.maximum(), r.step()};
    }
    void set_rate(double rate) {
        if (get_rx_rate(0) != rate)
            _dev->setSampleRate(SOAPY_SDR_RX, 0, rate);
        if (get_rx_rate(0) != rate)
            throw std::runtime_error("OmniCore SDR clock rounded sample_rate to " +
                                     std::to_string(get_rx_rate(0)) +
                                     " Hz; use the applied rate on both peers");
        if (_dev->readSensor("time_valid") == "false")
            set_time_now(TimeSpec{});
    }
    TuneResult tune(int dir, const TuneRequest& req, size_t ch) {
        const auto freq = _dev->getFrequency(dir, ch);
        const double rf = req.rf_freq_policy == TunePolicy::None     ? freq
                          : req.rf_freq_policy == TunePolicy::Manual ? req.rf_freq
                                                                     : req.target_freq;
        auto& shift = dir == SOAPY_SDR_RX ? _state->rx_hz : _state->tx_hz;
        // The UE supplies opposite RX and TX DSP corrections for a common
        // carrier offset. Apply each correction directly to its complex IQ.
        const double dsp = req.dsp_freq_policy == TunePolicy::Manual ? req.dsp_freq
                           : req.dsp_freq_policy == TunePolicy::None ? shift.load()
                                                                     : 0;
        if (!std::isfinite(dsp) || std::abs(dsp) >= master_clock_rate() / 2)
            throw std::invalid_argument("OmniCore SDR DSP offset exceeds the baseband Nyquist range");
        if (rf != freq)
            _dev->setFrequency(dir, ch, rf);
        shift.store(dsp, std::memory_order_relaxed);
        return {rf, _dev->getFrequency(dir, ch), dsp, dsp};
    }
    Device _dev;
    std::shared_ptr<OmniState> _state = std::make_shared<OmniState>();
};

} // namespace

IDevicePtr make_omnisdr_device(const DeviceConfig& cfg) {
    return std::make_shared<OmniDevice>(cfg);
}
} // namespace radio
#else
radio::IDevicePtr radio::make_omnisdr_device(const DeviceConfig&) {
    throw std::runtime_error(
        "OmniCore SDR backend unavailable: install SoapySDR 0.8 development files and rebuild OpenISAC");
}
#endif
