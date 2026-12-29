#include <algorithm>
#include <utility>

#include "config/Config.hpp"
#include "radio/CommunicationRx.hpp"

namespace radio {
namespace {
// A TX/RX switch can leave a slowly decaying complex bias much larger than
// the peer signal. Estimate it locally, without carrying state across bursts
// or changing the sample count, time reference or position of the FFT window.
void reject_switching_offset(sample_t* data, size_t count) {
    constexpr size_t kBlock = 512;
    for (size_t offset = 0; offset < count; offset += kBlock) {
        const size_t n = std::min(kBlock, count - offset);
        if (n <= 32)
            break;
        auto* block = data + offset;
        float i = 0, q = 0, energy = 0;
#pragma omp simd reduction(+ : i, q, energy)
        for (size_t j = 0; j < n; ++j) {
            i += block[j].real();
            q += block[j].imag();
            energy += std::norm(block[j]);
        }
        // For zero-mean uncorrelated IQ, E[|sum(x)|^2] = E[sum(|x|^2)].
        // Leave normal OFDM content untouched unless DC exceeds that by 13 dB.
        if (i * i + q * q <= 20.0f * energy)
            continue;
        const sample_t bias(i / n, q / n);
#pragma omp simd
        for (size_t j = 0; j < n; ++j)
            block[j] -= bias;
    }
}

class TddCommunicationRx final : public IRxStream {
public:
    explicit TddCommunicationRx(IRxStreamPtr stream) : _stream(std::move(stream)) {}

    size_t num_channels() const override { return _stream->num_channels(); }
    size_t max_num_samps() const override { return _stream->max_num_samps(); }
    void issue_stream_cmd(const StreamCmd& cmd) override { _stream->issue_stream_cmd(cmd); }

    size_t recv(sample_t* data, size_t count, RxMetadata& md, double timeout, bool one_packet) override {
        const size_t received = _stream->recv(data, count, md, timeout, one_packet);
        reject_switching_offset(data, received);
        return received;
    }

private:
    IRxStreamPtr _stream;
};
} // namespace

IRxStreamPtr communication_rx(const Config& cfg, IRxStreamPtr stream) {
    if (cfg.radio.radio_backend == "uhd" && cfg.uplink.enabled && cfg.uplink.duplex.mode == DuplexMode::TDD &&
        stream && stream->num_channels() == 1)
        return std::make_shared<TddCommunicationRx>(std::move(stream));
    return stream;
}
} // namespace radio
