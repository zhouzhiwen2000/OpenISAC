#ifndef OPENISAC_IQ_RECORDER_HPP
#define OPENISAC_IQ_RECORDER_HPP
#include <atomic>
#include <complex>
#include <memory>
#include <vector>
#include "config/IqRecordingConfig.hpp"
struct Config;
struct DdConfig;

/** @brief Optional per-channel IQ sink. The RD producer and DD worker own independent queues. */
class IqRecorder {
public:
    using IQ = std::complex<float>;
    explicit IqRecorder(const Config&, uint32_t channel);
    ~IqRecorder();
    /** @brief Update the recording plan independently of DSP or trigger a new interval. */
    void configure(const IqRecordingConfig&, const DdConfig&, bool trigger = false);
    /** @brief Restart preconfigured channels in this BS on one absolute frame boundary.
     * Zero selects a future boundary automatically. Throws before activation on invalid requests.
     */
    uint64_t start_group(const std::vector<uint32_t>& channels, uint64_t symbol = 0);
    /** @brief Anchor new trigger intervals to the next paired absolute frame timestamp. */
    void tick(uint64_t first);
    /** @brief Frequency-domain rows in transmit order, borrowed for receive_frame. */
    struct TxSource {
        const void* context = nullptr;
        const IQ* (*row)(const void*, size_t) = nullptr;
    };
    /** @brief Advance the paired frame clock and tap every CP-free symbol before any DSP scheduling. */
    void receive_frame(uint64_t first, const IQ* data, size_t samples, size_t symbols,
                       const TxSource* tx = nullptr);
    /** @brief Test selection before preparing any optional data. */
    bool selected(IqPoint point) const noexcept {
        return (_mask.load(std::memory_order_relaxed) & iq_bit(point)) != 0;
    }
    /** @brief Selected points whose recording windows intersect [first,end) in symbol time. */
    uint32_t points_in(uint64_t first, uint64_t end) const;
    /** @brief Copy a selected complex matrix into a bounded writer slot. Strides are in OFDM symbols. */
    void submit(IqPoint point, uint64_t first, size_t stride, const void* data, size_t rows, size_t width,
                size_t pitch = 0, size_t span = 0, size_t gate = 0, uint64_t capture = 0, bool mti = false,
                const TxSource* tx = nullptr);
    /** @brief Append recording status to a control reply. */
    void status(YAML::Node& result) const;

    struct Snapshot {
        const char* state = nullptr;
        std::string mode;
        uint32_t points = 0;
    };
    /** @brief Read a channel's recording state without touching its data or writer queues. */
    static Snapshot snapshot(const Config& cfg, uint32_t channel);

private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
    std::atomic<uint32_t> _mask{0};
};
// Evaluate them only for a selected tap.
#define OPENISAC_IQ_TAP(recorder, point, ...)                                                                \
    do {                                                                                                     \
        auto* const iq_sink_ = (recorder);                                                                   \
        const auto iq_point_ = (point);                                                                      \
        if (iq_sink_ && iq_sink_->selected(iq_point_))                                                       \
            iq_sink_->submit(iq_point_, __VA_ARGS__);                                                        \
    } while (false)
#endif
