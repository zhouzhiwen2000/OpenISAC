#include <stdexcept>
#include <yaml-cpp/yaml.h>
#include "config/IqRecordingConfig.hpp"

void IqRecordingConfig::update(const YAML::Node& node) {
    if (!node || node.IsNull())
        return;
    if (!node.IsMap())
        throw std::invalid_argument("iq_recording must be a mapping");
    for (const auto& pair : node) {
        auto key = pair.first.as<std::string>();
        auto value = pair.second;
        if (key == "enabled")
            enabled = value.as<bool>();
        else if (key == "mode")
            mode = value.as<std::string>();
        else if (key == "duration_ms")
            duration_ms = value.as<int>();
        else if (key == "period_ms")
            period_ms = value.as<int>();
        else {
            unsigned i = 0;
            while (i < kIqNames.size() && key != kIqNames[i])
                ++i;
            if (i == kIqNames.size())
                throw std::invalid_argument("Unknown IQ point: " + key);
            if (value.as<bool>())
                points |= 1u << i;
            else
                points &= ~(1u << i);
        }
    }
    if (mode != "continuous" && mode != "triggered" && mode != "periodic" && mode != "single")
        throw std::invalid_argument("Invalid IQ recording mode");
    if (duration_ms < 1 || duration_ms > 3600000 || period_ms < 1 || period_ms > 86400000 ||
        (mode == "periodic" && period_ms < duration_ms))
        throw std::invalid_argument("Invalid IQ duration or period");
}
YAML::Node IqRecordingConfig::settings() const {
    YAML::Node node;
    node["enabled"] = enabled;
    node["mode"] = mode;
    node["duration_ms"] = duration_ms;
    node["period_ms"] = period_ms;
    for (unsigned i = 0; i < kIqNames.size(); ++i)
        node[kIqNames[i]] = bool(points & (1u << i));
    return node;
}
