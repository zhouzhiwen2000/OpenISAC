#ifndef OPENISAC_DD_CAPTURE_HPP
#define OPENISAC_DD_CAPTURE_HPP
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include "AlignedVector.hpp"
struct Config;
class IqRecorder;

/** @brief Monostatic capture tap. One sensing producer, one independent worker per RX channel. */
class DdCapture {
public:
    /** @brief Bound outstanding paired frames by both count and host memory. */
    static size_t queue_depth(size_t frame_samples) {
        constexpr size_t samples = (64u << 20) / (2 * sizeof(std::complex<float>));
        return std::clamp<size_t>(samples / std::max<size_t>(1, frame_samples), 2, 32);
    }
    using Response = std::shared_ptr<const AlignedVector>;
    DdCapture(const Config& cfg, uint32_t channel, IqRecorder& recorder, const Response& response);
    ~DdCapture();
    /** @brief Reserve the scheduled CPU rows before RD consumes the paired frame. */
    bool stage(uint64_t first, size_t count, const AlignedVector& rx);
    /** @brief Reuse uncalibrated RD CSI only at an exact absolute symbol match. */
    void share(uint64_t symbol, const std::complex<float>* row);
    /** @brief Supply the missing TX references and publish the reserved frame. */
    void finish(const SymbolVector& tx);

private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
    size_t _fft;
    std::complex<float>* begin(uint64_t, size_t, const AlignedVector&, size_t&, size_t&);
    void commit();
};
#endif
