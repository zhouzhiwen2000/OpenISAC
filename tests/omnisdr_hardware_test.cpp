#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "OmniSdrBackend.hpp"

using namespace radio;

namespace {
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
} // namespace

// Explicit invocation only. The serial selects the board and the RF frequency
// selects the two antenna ports' carrier. Automated test discovery never transmits.
int main(int argc, char** argv) {
    if (argc != 3) {
        std::cout << "Usage: OmniSdrHardwareTest SERIAL FREQUENCY_HZ\n";
        return 77;
    }
    try {
        constexpr double rate = 5000000;
        const double rf = std::stod(argv[2]);
        DeviceConfig cfg;
        cfg.backend = "omnisdr";
        cfg.device_args = "serial=" + std::string(argv[1]) + ",rx_mask=1,tx_mask=1";
        cfg.clock_source = cfg.time_source = "internal";
        auto dev = make_omnisdr_device(cfg);
        dev->set_rx_rate(rate);
        dev->set_tx_rate(rate);
        dev->set_rx_freq(TuneRequest(rf));
        dev->set_tx_freq(TuneRequest(rf));
        dev->set_rx_gain(48);
        dev->set_tx_gain(25);
        dev->set_rx_bandwidth(rate);
        dev->set_tx_bandwidth(rate);
        dev->set_time_now(TimeSpec(0.0));
        auto rx = dev->get_rx_stream(StreamArgs("fc32", "sc16"));
        auto tx = dev->get_tx_stream(StreamArgs("sc16", "sc16"));
        const size_t samples = 65536;
        std::vector<sc16_t> burst(8192);
        std::vector<sample_t> received(samples);
        for (size_t i = 0; i < burst.size(); ++i) {
            auto tone = std::polar(6000.0, 2 * std::acos(-1.0) * (i % 16) / 16);
            burst[i] = {static_cast<int16_t>(tone.real()), static_cast<int16_t>(tone.imag())};
        }
        for (int pass = 0; pass < 2; ++pass) {
            const auto first_tick = dev->time_now().to_ticks(rate) + static_cast<int64_t>(rate);
            StreamCmd cmd(StreamMode::NumSampsAndDone);
            cmd.stream_now = false;
            cmd.time_spec = TimeSpec::from_ticks(first_tick, rate);
            cmd.num_samps = samples;
            rx->issue_stream_cmd(cmd);
            TxMetadata out;
            out.start_of_burst = out.end_of_burst = out.has_time_spec = true;
            out.time_spec = TimeSpec::from_ticks(first_tick + 16384, rate);
            require(tx->send(burst.data(), burst.size(), out, 2) == burst.size(), "short TX burst");

            RxMetadata in;
            const auto got = rx->recv(received.data(), samples, in, 3);
            std::cout << "pass=" << pass << " requested_tick=" << first_tick
                      << " received_tick=" << in.time_spec.to_ticks(rate) << " samples=" << got
                      << " eob=" << in.end_of_burst << " rx_error=" << in.strerror() << std::endl;
            require(in.error_code == RxError::None && got == samples && in.end_of_burst, "finite RX burst");
            require(in.has_time_spec && in.time_spec.to_ticks(rate) == first_tick, "first hardware tick");
            rx->issue_stream_cmd(StreamCmd(StreamMode::StopContinuous));
            AsyncMetadata event;
            require(tx->recv_async_msg(event, 2) && event.event_code == AsyncEvent::BurstAck &&
                        event.has_time_spec,
                    "missing timed TX acknowledgement");
            std::cout << "tx_ack_tick=" << event.time_spec.to_ticks(rate) << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
