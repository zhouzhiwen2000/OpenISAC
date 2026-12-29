#ifndef OPENISAC_DD_CONFIG_HPP
#define OPENISAC_DD_CONFIG_HPP
#include <string>
#include <stdexcept>

namespace YAML {
class Node;
}

/** @brief Window order matches the two-bit WIND fields. */
inline unsigned sensing_window_id(const std::string& name) {
    if (name == "hamming")
        return 0;
    if (name == "hann" || name == "hanning")
        return 1;
    if (name == "blackman")
        return 2;
    if (name == "rectangular")
        return 3;
    throw std::invalid_argument("Expected hamming, hann, blackman or rectangular");
}

struct DdProfile {
    int stride, span_ms, window, hop, fft;
};

struct DdConfig {
    bool enabled = false, mti = true;
    bool track_strongest = false, cancel_center = false;
    std::string range_window = "hamming", stft_window = "hamming";
    std::string mode = "burst", trigger = "auto", domain = "range_gate";
    std::string accelerator = "auto", frontend_output = "range_gate";
    int bin = 0, gates = 3, period_ms = 2000, refresh_ms = 50;
    double cutoff_hz = 30;
    DdProfile burst{2, 500, 256, 8, 1024}, rolling{4, 3000, 128, 8, 512};
    const DdProfile& profile() const { return mode == "burst" ? burst : rolling; }
    /** @brief Apply a partial sensing configuration to a candidate before validation. */
    void update(const YAML::Node& sensing);
    /** @brief Serialize effective settings for the control reply and recording sidecar. */
    YAML::Node settings() const;
    /** @brief Reject unsafe geometry before changing the live session. */
    void validate(int range_bins, double symbol_rate) const;
};
#endif
