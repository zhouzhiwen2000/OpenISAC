#ifndef OPENISAC_IQ_RECORDING_CONFIG_HPP
#define OPENISAC_IQ_RECORDING_CONFIG_HPP

#include <array>
#include <cstdint>
#include <string>

namespace YAML {
class Node;
}
// One registry drives selection bits, YAML keys and capture file prefixes.
#define OPENISAC_IQ_POINTS(X)                                                                                \
    X(RdRx, "rd_rx")                                                                                         \
    X(RdCsi, "rd_csi")                                                                                       \
    X(RdMti, "rd_mti")                                                                                       \
    X(RdRange, "rd_range")                                                                                   \
    X(RdMap, "rd_map")                                                                                       \
    X(DdRx, "dd_rx")                                                                                         \
    X(DdTx, "dd_tx")                                                                                         \
    X(DdCsi, "dd_csi")                                                                                       \
    X(DdRange, "dd_range")                                                                                   \
    X(DdGate, "dd_gate")                                                                                     \
    X(DdMti, "dd_mti")
#define OPENISAC_IQ_ENUM(id, key) id,
enum class IqPoint : uint8_t { OPENISAC_IQ_POINTS(OPENISAC_IQ_ENUM) Count };
#undef OPENISAC_IQ_ENUM
#define OPENISAC_IQ_NAME(id, key) key,
constexpr std::array<const char*, static_cast<unsigned>(IqPoint::Count)> kIqNames{
    OPENISAC_IQ_POINTS(OPENISAC_IQ_NAME)};
#undef OPENISAC_IQ_NAME
#undef OPENISAC_IQ_POINTS
static_assert(kIqNames.size() <= 32);
constexpr uint32_t iq_bit(IqPoint point) {
    return 1u << static_cast<unsigned>(point);
}

struct IqRecordingConfig {
    bool enabled = false;
    std::string mode = "continuous";
    int duration_ms = 500, period_ms = 2000;
    uint32_t points = 0;
    /** @brief Validate and overlay selected points, keeping omitted choices unchanged. */
    void update(const YAML::Node& node);
    /** @brief Return all effective point flags and trigger settings. */
    YAML::Node settings() const;
};
#endif
