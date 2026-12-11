#include <array>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "OmniSdrBackend.hpp"

using namespace radio;

namespace {
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

void test_dual_rx(const std::string& serial, double rf, double rate) {
    DeviceConfig cfg;
    cfg.backend = "omnisdr";
    cfg.device_args = "serial=" + serial;
    cfg.clock_source = cfg.time_source = "internal";
    auto dev = make_omnisdr_device(cfg);
    dev->set_rx_rate(rate);
    dev->set_tx_rate(rate);
    dev->set_tx_freq(TuneRequest(rf));
    dev->set_tx_gain(50);
    dev->set_tx_bandwidth(rate);
    for (size_t ch = 0; ch < 2; ++ch) {
        dev->set_rx_freq(TuneRequest(rf), ch);
        dev->set_rx_gain(ch == 0 ? 40 : 50, ch);
        dev->set_rx_bandwidth(rate, ch);
    }
    dev->set_time_now(TimeSpec(0.0));
    StreamArgs args("fc32", "sc16");
    auto rx1 = dev->get_rx_stream(args);
    args.channels = {1};
    auto rx2 = dev->get_rx_stream(args);
    auto tx = dev->get_tx_stream(StreamArgs("sc16", "sc16"));

    // Alternate +Fs/32 and -Fs/32 without interrupting TX. The changing sign
    // distinguishes our over-the-air signal from a stationary spur on either RX.
    constexpr size_t block = 16384;
    constexpr size_t blocks_per_tone = 16;
    const size_t blocks = static_cast<size_t>(rate / block) / blocks_per_tone * blocks_per_tone;
    std::array<std::vector<sc16_t>, 2> tones;
    std::array<sample_t, 32> reference;
    for (size_t i = 0; i < reference.size(); ++i)
        reference[i] = std::polar(1.f, static_cast<float>(2 * std::acos(-1.) * i / reference.size()));
    for (size_t sign = 0; sign < 2; ++sign) {
        for (size_t i = 0; i < block; ++i) {
            auto v = 6000.f * reference[i % reference.size()];
            tones[sign].emplace_back(std::lrint(v.real()), std::lrint(sign ? -v.imag() : v.imag()));
        }
    }
    const int64_t start = dev->time_now().to_ticks(rate) + std::llround(0.5 * rate);
    StreamCmd cmd(StreamMode::NumSampsAndDone);
    cmd.stream_now = false;
    cmd.time_spec = TimeSpec::from_ticks(start, rate);
    cmd.num_samps = blocks * block;
    rx1->issue_stream_cmd(cmd);
    rx2->issue_stream_cmd(cmd);
    auto sending = std::async(std::launch::async, [&] {
        for (size_t i = 0; i < blocks; ++i) {
            TxMetadata md;
            md.start_of_burst = md.has_time_spec = i == 0;
            md.end_of_burst = i + 1 == blocks;
            md.time_spec = cmd.time_spec;
            const auto& tone = tones[i / blocks_per_tone % 2];
            require(tx->send(tone.data(), block, md, 2) == block, "short continuous TX");
        }
    });

    std::array<std::array<size_t, 2>, 2> detected{};
    std::array<size_t, 2> windows{};
    std::vector<sample_t> buffer(block);
    for (size_t i = 0; i < blocks; ++i) {
        const size_t sign = i / blocks_per_tone % 2;
        ++windows[sign];
        for (size_t ch = 0; ch < 2; ++ch) {
            auto& rx = ch == 0 ? rx1 : rx2;
            RxMetadata md;
            const size_t n = rx->recv(buffer.data(), block, md, 2);
            if (md.error_code != RxError::None || n != block)
                throw std::runtime_error("RX" + std::to_string(ch + 1) + " block " + std::to_string(i) +
                                         " samples=" + std::to_string(n) + " " + md.strerror());
            require(md.has_time_spec &&
                        md.time_spec.to_ticks(rate) == start + static_cast<int64_t>(i * block),
                    "discontinuous RX timestamp");
            require(md.end_of_burst == (i + 1 == blocks), "unexpected RX end-of-burst");
            sample_t positive{}, negative{};
            for (size_t j = 0; j < 2048; ++j) {
                auto v = buffer[block / 2 + j];
                positive += v * std::conj(reference[j % reference.size()]);
                negative += v * reference[j % reference.size()];
            }
            const auto wanted = std::norm(sign ? negative : positive);
            const auto other = std::norm(sign ? positive : negative);
            detected[ch][sign] += wanted > 4 * other;
        }
    }
    sending.get();
    AsyncMetadata ack;
    require(tx->recv_async_msg(ack, 2) && ack.event_code == AsyncEvent::BurstAck,
            "missing TX burst acknowledgement or TX error");
    for (size_t ch = 0; ch < 2; ++ch) {
        std::cout << "RX" << ch + 1 << " rate=" << rate << " samples=" << blocks * block
                  << " first_tick=" << start << " last_tick=" << start + cmd.num_samps - 1
                  << " positive=" << detected[ch][0] << "/" << windows[0] << " negative=" << detected[ch][1]
                  << "/" << windows[1] << std::endl;
        for (size_t sign = 0; sign < 2; ++sign)
            require(detected[ch][sign] >= 0.95 * windows[sign], "alternating TX tone missing on RX");
    }
    tx.reset();
    // Ending one finite command must leave its sibling's capture intact.
    cmd.time_spec = dev->time_now() + TimeSpec(0.1);
    cmd.num_samps = block;
    rx1->issue_stream_cmd(cmd);
    cmd.num_samps = 2 * block;
    rx2->issue_stream_cmd(cmd);
    RxMetadata md;
    require(rx1->recv(buffer.data(), block, md, 1) == block && md.end_of_burst &&
                md.error_code == RxError::None,
            "RX1 finite stop");
    for (size_t i = 0; i < 2; ++i) {
        require(rx2->recv(buffer.data(), block, md, 1) == block && md.error_code == RxError::None &&
                    md.has_time_spec &&
                    md.time_spec.to_ticks(rate) ==
                        cmd.time_spec.to_ticks(rate) + static_cast<int64_t>(i * block) &&
                    md.end_of_burst == (i == 1),
                "RX2 interrupted by RX1 stop");
    }
    // Both RX streams are stopped and no TX is reserved. Reopen the native stream.
    cmd.time_spec = dev->time_now() + TimeSpec(0.1);
    cmd.num_samps = block;
    rx2->issue_stream_cmd(cmd);
    require(rx2->recv(buffer.data(), block, md, 1) == block && md.error_code == RxError::None &&
                md.has_time_spec && md.time_spec.to_ticks(rate) == cmd.time_spec.to_ticks(rate) &&
                md.end_of_burst,
            "RX2 timed restart");
}
// The two physical TX ports carry different tones. A gain step on TX1 and a
// second one on RX1 identify physical ports independently of vector order.
template <typename T>
void test_mimo(const std::string& serial, double rf, double rate, const std::string& wire) {
    constexpr size_t block = 8192;
    const size_t blocks = std::max<size_t>(32, static_cast<size_t>(rate / (4 * block)));
    DeviceConfig cfg;
    cfg.backend = "omnisdr";
    cfg.device_args = "serial=" + serial;
    cfg.clock_source = cfg.time_source = "internal";
    auto dev = make_omnisdr_device(cfg);
    dev->set_tx_rate(rate);
    // The low-rate checks also exercise per-port digital mixers. Use units
    // of Fs/32 so the references repeat exactly within each analysis window.
    const bool mix = rate <= 5000000;
    const std::array<int, 2> tx_shift = {mix ? 2 : 0, mix ? -2 : 0};
    const std::array<int, 2> rx_shift = {mix ? -3 : 0, mix ? 3 : 0};
    for (size_t ch = 0; ch < 2; ++ch) {
        TuneRequest tune(rf);
        tune.dsp_freq_policy = TunePolicy::Manual;
        tune.dsp_freq = tx_shift[ch] * rate / 32;
        dev->set_tx_freq(tune, ch);
        tune.dsp_freq = rx_shift[ch] * rate / 32;
        dev->set_rx_freq(tune, ch);
        dev->set_tx_bandwidth(rate, ch);
        dev->set_rx_bandwidth(rate, ch);
        dev->set_tx_gain(55, ch);
        dev->set_rx_gain(48, ch);
    }
    dev->set_time_now(TimeSpec(0.0));
    StreamArgs rx_args("fc32", wire);
    rx_args.channels = wire == "sc8" ? std::vector<size_t>{0, 1} : std::vector<size_t>{1, 0};
    StreamArgs tx_args(std::is_same_v<T, sc16_t> ? "sc16" : "fc32", wire);
    tx_args.channels = std::is_same_v<T, sc16_t> ? std::vector<size_t>{1, 0} : std::vector<size_t>{0, 1};
    auto rx = dev->get_rx_stream(rx_args);
    auto tx = dev->get_tx_stream(tx_args);
    require(tx->num_channels() == 2 && rx->num_channels() == 2, "invalid group width");
    const size_t samples_per_frame = 16368 / ((wire == "sc8" ? 2 : 3) * 2);
    require(tx->max_num_samps() == 4 * samples_per_frame, "TX per-channel MTU");
    std::array<std::vector<T>, 2> tones;
    std::array<std::vector<sample_t>, 2> capture;
    std::array<std::array<std::array<sample_t, 32>, 2>, 2> ref;
    auto tone = [](size_t j, int bin) {
        return std::polar(1.f, static_cast<float>(2 * std::acos(-1.) * (j % 32) / 32 * bin));
    };
    for (size_t lane = 0; lane < 2; ++lane) {
        capture[lane].resize(block);
        const auto ch = tx_args.channels[lane];
        const int bin = ch == 0 ? 1 : -1;
        for (size_t r = 0; r < 2; ++r)
            for (size_t j = 0; j < 32; ++j)
                ref[r][lane][j] = tone(j, bin + rx_shift[rx_args.channels[r]]);
        for (size_t j = 0; j < block; ++j) {
            const auto t = tone(j, bin - tx_shift[ch]);
            if constexpr (std::is_same_v<T, sc16_t>)
                tones[lane].emplace_back(std::lrint(t.real() * 6000), std::lrint(t.imag() * 6000));
            else
                tones[lane].push_back(t * (6000.f / 32768.f));
        }
    }
    const T* inputs[]{tones[0].data(), tones[1].data()};
    sample_t* outputs[]{capture[0].data(), capture[1].data()};
    double power[3][2][2]{};
    for (size_t pass = 0; pass < 3; ++pass) {
        if (pass == 1)
            dev->set_tx_gain(30, 0);
        if (pass == 2) {
            dev->set_tx_gain(55, 0);
            dev->set_rx_gain(28, 0);
        }
        StreamCmd cmd(StreamMode::NumSampsAndDone);
        cmd.num_samps = block * blocks;
        cmd.time_spec = dev->time_now() + TimeSpec(0.15);
        cmd.stream_now = false;
        rx->issue_stream_cmd(cmd);
        auto sending = std::async(std::launch::async, [&] {
            for (size_t i = 0; i < blocks; ++i) {
                TxMetadata md;
                md.start_of_burst = md.has_time_spec = i == 0;
                md.end_of_burst = i + 1 == blocks && pass != 2;
                md.time_spec = cmd.time_spec;
                require(tx->send(inputs, block, md, 2) == block, "short two-port TX");
            }
            if (pass == 2) {
                TxMetadata end;
                end.end_of_burst = true;
                require(tx->send(static_cast<const T* const*>(nullptr), 0, end, 2) == 0,
                        "standalone group EOB");
            }
        });
        for (size_t i = 0; i < blocks; ++i) {
            RxMetadata md;
            const auto n = rx->recv(outputs, block, md, 2);
            if (n != block || md.error_code != RxError::None)
                throw std::runtime_error("group RX block " + std::to_string(i) +
                                         " samples=" + std::to_string(n) + " " + md.strerror());
            require(md.has_time_spec && md.time_spec.to_ticks(rate) ==
                                            cmd.time_spec.to_ticks(rate) + static_cast<int64_t>(i * block),
                    "group RX timestamp");
            require(md.end_of_burst == (i + 1 == blocks), "group RX EOB");
            for (size_t r = 0; r < 2; ++r) {
                for (size_t t = 0; t < 2; ++t) {
                    sample_t sum{};
                    for (size_t j = 0; j < 1024; ++j)
                        sum += capture[r][block / 2 + j] * std::conj(ref[r][t][j % 32]);
                    power[pass][r][t] += std::norm(sum / 1024.f);
                }
            }
        }
        sending.get();
        AsyncMetadata event;
        require(tx->recv_async_msg(event, 2) && event.event_code == AsyncEvent::BurstAck,
                "missing group TX ACK");
        std::cout << "pass=" << pass << " samples_per_port=" << cmd.num_samps
                  << " first_tick=" << cmd.time_spec.to_ticks(rate);
        for (size_t r = 0; r < 2; ++r)
            for (size_t t = 0; t < 2; ++t)
                std::cout << " rx" << rx_args.channels[r] + 1 << "_tx" << tx_args.channels[t] + 1
                          << "_dBFS=" << 10 * std::log10(power[pass][r][t] / blocks);
        std::cout << std::endl;
    }
    // Use the strongest TX1 path for the gain-step check. A weak cross-port
    // path can reach the 8-bit noise floor before the full attenuation step.
    const size_t tx1 = tx_args.channels.front() == 0 ? 0 : 1;
    const size_t rx1 = rx_args.channels.front() == 0 ? 0 : 1;
    const size_t r = power[0][0][tx1] > power[0][1][tx1] ? 0 : 1;
    const double tx1_drop = power[0][r][tx1] / power[1][r][tx1];
    const double tx2_drop = power[0][r][1 - tx1] / power[1][r][1 - tx1];
    require(tx1_drop > 10. && tx1_drop > 6. * tx2_drop, "TX1 gain step on wrong TX buffer");
    for (size_t t = 0; t < 2; ++t) {
        const double attenuated = power[0][rx1][t] / power[2][rx1][t];
        const double unchanged = power[0][1 - rx1][t] / power[2][1 - rx1][t];
        require(attenuated > 6. && attenuated > 4. * unchanged, "RX1 gain step on wrong RX buffer");
    }
}
} // namespace

// Explicit invocation only. The serial selects the board and the RF frequency
// selects the two antenna ports' carrier. Automated test discovery never transmits.
int main(int argc, char** argv) {
    const bool dual = argc == 5 && std::string(argv[3]) == "--dual-rx";
    const bool mimo = argc == 7 && std::string(argv[3]) == "--mimo";
    if (argc != 3 && !dual && !mimo) {
        std::cout << "Usage: OmniSdrHardwareTest SERIAL FREQUENCY_HZ [--dual-rx RATE | --mimo RATE sc16|sc8 "
                     "fc32|sc16]\n";
        return 77;
    }
    try {
        if (mimo) {
            const std::string cpu = argv[6];
            if (cpu == "sc16")
                test_mimo<sc16_t>(argv[1], std::stod(argv[2]), std::stod(argv[4]), argv[5]);
            else if (cpu == "fc32")
                test_mimo<sample_t>(argv[1], std::stod(argv[2]), std::stod(argv[4]), argv[5]);
            else
                throw std::invalid_argument("TX host format must be sc16 or fc32");
            return 0;
        }
        if (dual) {
            test_dual_rx(argv[1], std::stod(argv[2]), std::stod(argv[4]));
            return 0;
        }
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
