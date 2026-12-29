#include "UhdBackend.hpp"
#include <atomic>
#include <uhd/usrp/multi_usrp.hpp>
#include <uhd/stream.hpp>
#include <uhd/types/metadata.hpp>
#include <uhd/types/stream_cmd.hpp>
#include <uhd/types/time_spec.hpp>
#include <uhd/types/tune_request.hpp>
#include <uhd/types/tune_result.hpp>

namespace radio {

namespace {

// ---- radio:: <-> uhd:: value-type translation -----------------------------

inline uhd::time_spec_t to_uhd(const TimeSpec& t) {
    return uhd::time_spec_t(static_cast<time_t>(t.get_full_secs()), t.get_frac_secs());
}
inline TimeSpec from_uhd(const uhd::time_spec_t& t) {
    return TimeSpec(static_cast<int64_t>(t.get_full_secs()), t.get_frac_secs());
}

inline uhd::tx_metadata_t to_uhd(const TxMetadata& m) {
    uhd::tx_metadata_t um;
    um.start_of_burst = m.start_of_burst;
    um.end_of_burst = m.end_of_burst;
    um.has_time_spec = m.has_time_spec;
    um.time_spec = to_uhd(m.time_spec);
    return um;
}

inline RxError rx_error_from_uhd(uhd::rx_metadata_t::error_code_t code) {
    switch (code) {
    case uhd::rx_metadata_t::ERROR_CODE_NONE:
        return RxError::None;
    case uhd::rx_metadata_t::ERROR_CODE_TIMEOUT:
        return RxError::Timeout;
    case uhd::rx_metadata_t::ERROR_CODE_LATE_COMMAND:
        return RxError::LateCommand;
    case uhd::rx_metadata_t::ERROR_CODE_BROKEN_CHAIN:
        return RxError::BrokenChain;
    case uhd::rx_metadata_t::ERROR_CODE_OVERFLOW:
        return RxError::Overflow;
    case uhd::rx_metadata_t::ERROR_CODE_ALIGNMENT:
        return RxError::Alignment;
    case uhd::rx_metadata_t::ERROR_CODE_BAD_PACKET:
        return RxError::BadPacket;
    default:
        return RxError::BadPacket;
    }
}

inline void fill_rx_metadata(const uhd::rx_metadata_t& um, RxMetadata& m) {
    m.has_time_spec = um.has_time_spec;
    m.time_spec = from_uhd(um.time_spec);
    m.start_of_burst = um.start_of_burst;
    m.end_of_burst = um.end_of_burst;
    m.more_fragments = um.more_fragments;
    m.fragment_offset = um.fragment_offset;
    m.out_of_sequence = um.out_of_sequence;
    m.error_code = rx_error_from_uhd(um.error_code);
}

inline AsyncEvent async_event_from_uhd(uhd::async_metadata_t::event_code_t code) {
    switch (code) {
    case uhd::async_metadata_t::EVENT_CODE_BURST_ACK:
        return AsyncEvent::BurstAck;
    case uhd::async_metadata_t::EVENT_CODE_UNDERFLOW:
        return AsyncEvent::Underflow;
    case uhd::async_metadata_t::EVENT_CODE_UNDERFLOW_IN_PACKET:
        return AsyncEvent::UnderflowInPacket;
    case uhd::async_metadata_t::EVENT_CODE_SEQ_ERROR:
        return AsyncEvent::SeqError;
    case uhd::async_metadata_t::EVENT_CODE_SEQ_ERROR_IN_BURST:
        return AsyncEvent::SeqErrorInBurst;
    case uhd::async_metadata_t::EVENT_CODE_TIME_ERROR:
        return AsyncEvent::TimeError;
    case uhd::async_metadata_t::EVENT_CODE_USER_PAYLOAD:
        return AsyncEvent::UserPayload;
    default:
        return AsyncEvent::Unknown;
    }
}

inline uhd::stream_cmd_t::stream_mode_t to_uhd(StreamMode mode) {
    switch (mode) {
    case StreamMode::StartContinuous:
        return uhd::stream_cmd_t::STREAM_MODE_START_CONTINUOUS;
    case StreamMode::StopContinuous:
        return uhd::stream_cmd_t::STREAM_MODE_STOP_CONTINUOUS;
    case StreamMode::NumSampsAndDone:
        return uhd::stream_cmd_t::STREAM_MODE_NUM_SAMPS_AND_DONE;
    case StreamMode::NumSampsAndMore:
        return uhd::stream_cmd_t::STREAM_MODE_NUM_SAMPS_AND_MORE;
    }
    return uhd::stream_cmd_t::STREAM_MODE_START_CONTINUOUS;
}

inline uhd::tune_request_t::policy_t to_uhd(TunePolicy p) {
    switch (p) {
    case TunePolicy::None:
        return uhd::tune_request_t::POLICY_NONE;
    case TunePolicy::Auto:
        return uhd::tune_request_t::POLICY_AUTO;
    case TunePolicy::Manual:
        return uhd::tune_request_t::POLICY_MANUAL;
    }
    return uhd::tune_request_t::POLICY_AUTO;
}

inline uhd::tune_request_t to_uhd(const TuneRequest& req) {
    uhd::tune_request_t ur(req.target_freq);
    ur.rf_freq = req.rf_freq;
    ur.dsp_freq = req.dsp_freq;
    ur.rf_freq_policy = to_uhd(req.rf_freq_policy);
    ur.dsp_freq_policy = to_uhd(req.dsp_freq_policy);
    return ur;
}

inline TuneResult from_uhd(const uhd::tune_result_t& ur) {
    TuneResult r;
    r.target_rf_freq = ur.target_rf_freq;
    r.actual_rf_freq = ur.actual_rf_freq;
    r.target_dsp_freq = ur.target_dsp_freq;
    r.actual_dsp_freq = ur.actual_dsp_freq;
    return r;
}

inline uhd::stream_args_t to_uhd(const StreamArgs& args) {
    uhd::stream_args_t ua(args.cpu_format, args.wire_format);
    ua.channels = args.channels;
    for (const auto& kv : args.args) {
        if (kv.first == "sim_suffix")
            continue; // sim-only hint; not a UHD arg
        ua.args[kv.first] = kv.second;
    }
    return ua;
}

// ---- Stream wrappers ------------------------------------------------------

// -1 disables timestamp tracking on the continuous path. Independent RX
// streamers on one USRP may finish in either order. Keep the latest end.
using RxProgress = std::atomic<long long>;

class UhdTxStream : public ITxStream {
public:
    UhdTxStream(uhd::tx_streamer::sptr s, uhd::usrp::multi_usrp::sptr usrp, std::shared_ptr<RxProgress> rx)
        : _s(std::move(s)), _usrp(std::move(usrp)), _rx(std::move(rx)) {}

    TimeSpec burst_time(bool force_device) const override {
        auto ns = _rx->load(std::memory_order_relaxed);
        if (ns < 0)
            _rx->compare_exchange_strong(ns, 0, std::memory_order_relaxed);
        if (!force_device && ns > 0)
            return TimeSpec::from_ticks(ns, 1e9);
        return from_uhd(_usrp->get_time_now());
    }

    size_t num_channels() const override { return _s->get_num_channels(); }
    size_t max_num_samps() const override { return _s->get_max_num_samps(); }

    size_t send(const sample_t* buff, size_t nsamps, const TxMetadata& md, double timeout) override {
        static const sample_t dummy{0.0f, 0.0f};
        const void* b = buff ? static_cast<const void*>(buff) : static_cast<const void*>(&dummy);
        return _s->send(b, nsamps, to_uhd(md), timeout);
    }

    size_t send(const sc16_t* buff, size_t nsamps, const TxMetadata& md, double timeout) override {
        static const sc16_t dummy{0, 0};
        const void* b = buff ? static_cast<const void*>(buff) : static_cast<const void*>(&dummy);
        return _s->send(b, nsamps, to_uhd(md), timeout);
    }

    bool recv_async_msg(AsyncMetadata& md, double timeout) override {
        uhd::async_metadata_t um;
        if (!_s->recv_async_msg(um, timeout))
            return false;
        md.event_code = async_event_from_uhd(um.event_code);
        md.channel = um.channel;
        md.has_time_spec = um.has_time_spec;
        md.time_spec = from_uhd(um.time_spec);
        return true;
    }

private:
    uhd::tx_streamer::sptr _s;
    uhd::usrp::multi_usrp::sptr _usrp;
    std::shared_ptr<RxProgress> _rx;
};

class UhdRxStream : public IRxStream {
public:
    UhdRxStream(uhd::rx_streamer::sptr s, double rate, std::shared_ptr<RxProgress> rx)
        : _s(std::move(s)), _rate(rate), _rx(std::move(rx)), _buffers(_s->get_num_channels()) {}

    size_t num_channels() const override { return _s->get_num_channels(); }
    size_t max_num_samps() const override { return _s->get_max_num_samps(); }

    size_t recv(sample_t* buff, size_t nsamps, RxMetadata& md, double timeout, bool one_packet) override {
        if (_buffers.size() != 1)
            throw std::logic_error("A multi-channel UHD stream needs one buffer per channel");
        return recv(&buff, nsamps, md, timeout, one_packet);
    }

    size_t recv(sample_t* const* buffs, size_t nsamps, RxMetadata& md, double timeout,
                bool one_packet) override {
        for (size_t i = 0; i < _buffers.size(); ++i)
            _buffers[i] = buffs[i];
        uhd::rx_metadata_t um;
        const size_t got = _s->recv(_buffers, nsamps, um, timeout, one_packet);
        fill_rx_metadata(um, md);
        auto last = _rx->load(std::memory_order_relaxed);
        if (last >= 0 && got && um.has_time_spec && um.error_code == uhd::rx_metadata_t::ERROR_CODE_NONE) {
            const auto end = (um.time_spec + uhd::time_spec_t::from_ticks(got, _rate)).to_ticks(1e9);
            while (end > last && !_rx->compare_exchange_weak(last, end, std::memory_order_relaxed)) {
            }
        }
        return got;
    }

    void issue_stream_cmd(const StreamCmd& cmd) override {
        uhd::stream_cmd_t uc(to_uhd(cmd.mode));
        uc.stream_now = cmd.stream_now;
        uc.time_spec = to_uhd(cmd.time_spec);
        uc.num_samps = cmd.num_samps;
        _s->issue_stream_cmd(uc);
    }

private:
    uhd::rx_streamer::sptr _s;
    double _rate;
    std::shared_ptr<RxProgress> _rx;
    std::vector<void*> _buffers;
};

// ---- Device wrapper -------------------------------------------------------

class UhdDevice : public IDevice {
public:
    explicit UhdDevice(const DeviceConfig& cfg) {
        _usrp = uhd::usrp::multi_usrp::make(cfg.device_args);
        if (!cfg.clock_source.empty())
            _usrp->set_clock_source(cfg.clock_source);
        if (!cfg.time_source.empty())
            _usrp->set_time_source(cfg.time_source);
    }

    bool supports(Capability cap) const override {
        (void)cap;
        return true; // a real USRP supports every modeled capability
    }

    void set_clock_source(const std::string& s) override { _usrp->set_clock_source(s); }
    void set_time_source(const std::string& s) override { _usrp->set_time_source(s); }
    TimeSpec time_now() const override { return from_uhd(_usrp->get_time_now()); }
    void set_time_now(const TimeSpec& t) override { _usrp->set_time_now(to_uhd(t)); }
    void set_time_next_pps(const TimeSpec& t) override { _usrp->set_time_next_pps(to_uhd(t)); }
    TimeSpec time_last_pps() const override { return from_uhd(_usrp->get_time_last_pps()); }
    double master_clock_rate() const override { return _usrp->get_master_clock_rate(); }

    void set_tx_rate(double rate) override { _usrp->set_tx_rate(rate); }
    void set_rx_rate(double rate) override { _usrp->set_rx_rate(rate); }
    double get_tx_rate(size_t chan) const override { return _usrp->get_tx_rate(chan); }
    double get_rx_rate(size_t chan) const override { return _usrp->get_rx_rate(chan); }
    void set_tx_bandwidth(double bw, size_t chan) override { _usrp->set_tx_bandwidth(bw, chan); }
    void set_rx_bandwidth(double bw, size_t chan) override { _usrp->set_rx_bandwidth(bw, chan); }
    size_t get_tx_num_channels() const override { return _usrp->get_tx_num_channels(); }
    size_t get_rx_num_channels() const override { return _usrp->get_rx_num_channels(); }

    void set_tx_gain(double gain, size_t chan) override { _usrp->set_tx_gain(gain, chan); }
    void set_rx_gain(double gain, size_t chan) override { _usrp->set_rx_gain(gain, chan); }
    GainRange get_tx_gain_range(size_t chan) const override {
        const auto r = _usrp->get_tx_gain_range(chan);
        return GainRange{r.start(), r.stop(), r.step()};
    }
    GainRange get_rx_gain_range(size_t chan) const override {
        const auto r = _usrp->get_rx_gain_range(chan);
        return GainRange{r.start(), r.stop(), r.step()};
    }
    void set_rx_antenna(const std::string& ant, size_t chan) override { _usrp->set_rx_antenna(ant, chan); }

    TuneResult set_tx_freq(const TuneRequest& req, size_t chan) override {
        return from_uhd(_usrp->set_tx_freq(to_uhd(req), chan));
    }
    TuneResult set_rx_freq(const TuneRequest& req, size_t chan) override {
        return from_uhd(_usrp->set_rx_freq(to_uhd(req), chan));
    }

    ITxStreamPtr get_tx_stream(const StreamArgs& args) override {
        return std::make_shared<UhdTxStream>(_usrp->get_tx_stream(to_uhd(args)), _usrp, _rx);
    }
    IRxStreamPtr get_rx_stream(const StreamArgs& args) override {
        const auto rate = _usrp->get_rx_rate(args.channels.empty() ? 0 : args.channels.front());
        return std::make_shared<UhdRxStream>(_usrp->get_rx_stream(to_uhd(args)), rate, _rx);
    }

private:
    uhd::usrp::multi_usrp::sptr _usrp;
    std::shared_ptr<RxProgress> _rx = std::make_shared<RxProgress>(-1);
};

} // namespace

IDevicePtr make_uhd_device(const DeviceConfig& cfg) {
    return std::make_shared<UhdDevice>(cfg);
}

} // namespace radio
