#include <algorithm>
#include <array>
#include <stdexcept>

#include "config/Config.hpp"
#include "radio/CommunicationRx.hpp"

namespace {
void check(bool ok) {
    if (!ok)
        throw std::runtime_error("communication RX contract failed");
}

class Probe final : public radio::IRxStream {
public:
    size_t num_channels() const override { return channels; }
    size_t max_num_samps() const override { return 2048; }
    void issue_stream_cmd(const radio::StreamCmd& cmd) override { requested = cmd.num_samps; }
    size_t recv(radio::sample_t* data, size_t count, radio::RxMetadata& md, double timeout,
                bool one_packet) override {
        check(count == requested && timeout == 0.75 && one_packet);
        md.has_time_spec = true;
        md.time_spec = radio::TimeSpec(3.25);
        md.more_fragments = true;
        std::copy_n(input.begin(), received, data);
        return received;
    }
    std::array<radio::sample_t, 2048> input{};
    size_t channels = 1;
    size_t requested = 0;
    size_t received = 0;
};
} // namespace

int main() {
    Config cfg;
    auto probe = std::make_shared<Probe>();
    cfg.uplink.enabled = false;
    check(radio::communication_rx(cfg, probe) == probe);
    cfg.uplink.enabled = true;
    cfg.uplink.duplex.mode = DuplexMode::FDD;
    check(radio::communication_rx(cfg, probe) == probe);
    cfg.uplink.duplex.mode = DuplexMode::TDD;
    cfg.radio.radio_backend = "sim";
    check(radio::communication_rx(cfg, probe) == probe);
    cfg.radio.radio_backend = "uhd";
    probe->channels = 2;
    check(radio::communication_rx(cfg, probe) == probe);
    probe->channels = 1;
    for (bool burst : {false, true}) {
        cfg.radio.timed_burst = burst;
        auto stream = radio::communication_rx(cfg, probe);
        check(stream != probe && stream->max_num_samps() == 2048 && stream->num_channels() == 1);
        radio::RxMetadata md;
        radio::StreamCmd cmd;
        cmd.num_samps = 2048;
        stream->issue_stream_cmd(cmd);
        std::array<radio::sample_t, 2048> data{};
        probe->received = 0;
        check(stream->recv(data.data(), data.size(), md, 0.75, true) == 0);
        const radio::sample_t signal(0.001f, -0.002f);
        // Different offsets before and after a slot transition. Weak DC in the
        // middle block is deliberately retained. The final block is partial.
        probe->received = 1152;
        for (size_t i = 0; i < probe->received; ++i) {
            const auto bias = i < 512    ? radio::sample_t(0.014f, -0.009f)
                              : i < 1024 ? radio::sample_t(0.00004f, 0)
                                         : radio::sample_t(-0.019f, 0.011f);
            probe->input[i] = bias + (i % 2 ? signal : -signal);
        }
        const radio::sample_t sentinel(1, 1);
        data.fill(sentinel);
        check(stream->recv(data.data(), data.size(), md, 0.75, true) == probe->received);
        check(md.has_time_spec && md.time_spec.to_ticks(100) == 325 && md.more_fragments);
        for (size_t i = 0; i < data.size(); ++i) {
            if (i >= probe->received)
                check(data[i] == sentinel);
            else if (i >= 512 && i < 1024)
                check(data[i] == probe->input[i]);
            else
                check(std::abs(data[i] - (i % 2 ? signal : -signal)) < 1e-6f);
        }
    }
}
