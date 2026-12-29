#include <cmath>
#include <stdexcept>
#include <yaml-cpp/yaml.h>
#include "config/DdConfig.hpp"

namespace {
// Keep the live protocol, recording metadata and startup YAML on the same schema.
template <class C, class Visit> void fields(C& c, Visit visit) {
    visit("dd.enabled", c.enabled);
    visit("dd.track_strongest", c.track_strongest);
    visit("dd.range_window", c.range_window);
    visit("dd.stft_window", c.stft_window);
    visit("dd.cancel_center", c.cancel_center);
    visit("dd.accelerator", c.accelerator);
    visit("dd.frontend_output", c.frontend_output);
    visit("dd.mode", c.mode);
    visit("dd.burst.trigger", c.trigger);
    visit("dd.burst.period_ms", c.period_ms);
    visit("dd.rolling.refresh_interval_ms", c.refresh_ms);
    visit("dd.range_gate.bin", c.bin);
    visit("dd.range_gate.bin_count", c.gates);
    visit("dd.mti.enabled", c.mti);
    visit("dd.mti.domain", c.domain);
    visit("dd.mti.cutoff_hz", c.cutoff_hz);
    for (bool burst : {true, false}) {
        auto& p = burst ? c.burst : c.rolling;
        const std::string key = burst ? "dd.burst." : "dd.rolling.";
        visit(key + "symbol_stride", p.stride);
        visit(key + (burst ? "capture_duration_ms" : "history_duration_ms"), p.span_ms);
        visit(key + "stft.window_length", p.window);
        visit(key + "stft.hop_length", p.hop);
        visit(key + "stft.fft_size", p.fft);
    }
}
} // namespace
void DdConfig::update(const YAML::Node& sensing) {
    fields(*this, [&](const std::string& path, auto& value) {
        YAML::Node n = sensing;
        size_t start = 0;
        for (;;) {
            const auto pos = path.find('.', start);
            if (!n || n.IsNull())
                return;
            if (!n.IsMap())
                throw std::invalid_argument("Expected a mapping for " + path);
            auto child = static_cast<const YAML::Node&>(n)[path.substr(start, pos - start)];
            if (!child)
                return;
            if (pos == std::string::npos) {
                value = child.as<std::decay_t<decltype(value)>>();
                return;
            }
            n.reset(child);
            start = pos + 1;
        }
    });
}
YAML::Node DdConfig::settings() const {
    YAML::Node out(YAML::NodeType::Map);
    fields(*this, [&](const std::string& path, const auto& value) {
        YAML::Node n = out;
        size_t start = 0;
        for (;;) {
            const auto pos = path.find('.', start);
            if (pos == std::string::npos) {
                n[path.substr(start)] = value;
                return;
            }
            auto child = n[path.substr(start, pos - start)];
            if (!child)
                child = YAML::Node(YAML::NodeType::Map);
            n.reset(child);
            start = pos + 1;
        }
    });
    return out;
}
void DdConfig::validate(int bins, double rate) const {
    sensing_window_id(range_window);
    sensing_window_id(stft_window);
    if ((accelerator != "auto" && accelerator != "cpu" && accelerator != "gpu") ||
        (frontend_output != "csi" && frontend_output != "range_gate"))
        throw std::invalid_argument("Invalid DD accelerator or frontend output");
    if ((mode != "burst" && mode != "rolling") ||
        (trigger != "auto" && trigger != "single" && trigger != "external") ||
        (domain != "range_gate" && domain != "csi"))
        throw std::invalid_argument("Invalid DD mode, trigger or MTI domain");
    if (bin < 0 || bin >= bins || gates < 1 || gates > std::min(65, bins) || gates % 2 == 0)
        throw std::invalid_argument("Select an existing range bin and an odd gate count (1..65)");
    if (period_ms < 1 || period_ms > 3600000 || refresh_ms < 10 || refresh_ms > 5000)
        throw std::invalid_argument("Invalid burst period or refresh interval");
    for (const auto& p : {burst, rolling}) {
        if (p.stride < 1 || p.stride > 4096 || p.window < 4 || p.fft < p.window || p.fft > 8192 ||
            p.hop < 1 || p.hop > p.window || p.span_ms < 1 || p.span_ms > 60000)
            throw std::invalid_argument("Check stride, span and STFT sizes");
    }
    if (!std::isfinite(cutoff_hz) || cutoff_hz < 0.01)
        throw std::invalid_argument("Invalid MTI cutoff");
    if (!enabled)
        return;
    const auto& p = profile();
    const double fs = rate / p.stride;
    const double count = std::ceil(fs * p.span_ms / 1000);
    if (mti && cutoff_hz >= fs / 2)
        throw std::invalid_argument("MTI cutoff must be below slow-time Nyquist");
    if (count < p.window || count > 2000000 || count * p.fft / p.hop > 16000000)
        throw std::invalid_argument("Span must fit a window and at most 16M spectrum cells");
}
