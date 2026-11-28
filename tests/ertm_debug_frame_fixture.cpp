#include <cstdio>
#include "ErtmDebugFrame.hpp"

int main() {
    const ertm_debug::FrameMetadata metadata{4, 2, 41, 6, -2, -7, 9, 1.25e6, 0.75, -0.5, 1.5, 2.5, 3.5, 4.5};
    ErtmDebugFrameData frame;
    AlignedVector up, down, corrected_up, corrected_down;
    std::vector<float> correlation;
    for (int i = 0; i < 8; ++i) {
        const float bin = static_cast<float>(i);
        up.emplace_back(bin, -bin);
        down.emplace_back(bin + 10, -bin);
        corrected_up.emplace_back(bin + 20, -bin);
        corrected_down.emplace_back(bin + 30, -bin);
        correlation.push_back(bin + 40);
    }
    if (ertm_debug::build_frame(frame, metadata, 1, up, down, {}, corrected_up, corrected_down) ||
        !ertm_debug::build_frame(frame, metadata, 1, up, down, correlation, corrected_up, corrected_down)) {
        return 1;
    }
    auto write_part = [](const auto& part) {
        return std::fwrite(part.data(), sizeof(part[0]), part.size(), stdout) == part.size();
    };
    return write_part(frame.header) && write_part(frame.uplink_delay) && write_part(frame.downlink_delay) &&
                   write_part(frame.correlation) && write_part(frame.corrected_uplink_delay) &&
                   write_part(frame.corrected_downlink_delay)
               ? 0
               : 1;
}
