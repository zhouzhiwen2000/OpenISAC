#ifndef ERTM_DEBUG_FRAME_HPP
#define ERTM_DEBUG_FRAME_HPP

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include "AlignedVector.hpp"

/**
 * @brief Owned eRTM debug frame handed from DSP to the asynchronous sender.
 *
 * Keeping the multipart buffers alive in one movable object lets the producer
 * enqueue without calling the ZeroMQ socket.  The sender thread only builds
 * byte views after it owns the frame.
 */
struct ErtmDebugFrameData {
    std::vector<uint8_t> header;
    AlignedVector uplink_delay;
    AlignedVector downlink_delay;
    std::vector<float> correlation;
    AlignedVector corrected_uplink_delay;
    AlignedVector corrected_downlink_delay;
};

namespace ertm_debug {

inline void append_u32_le(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFu));
}

inline void append_i32_le(std::vector<uint8_t>& out, int32_t value) {
    append_u32_le(out, static_cast<uint32_t>(value));
}

inline void append_u64_le(std::vector<uint8_t>& out, uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((value >> (i * 8)) & 0xFFu));
    }
}

inline void append_i64_le(std::vector<uint8_t>& out, int64_t value) {
    append_u64_le(out, static_cast<uint64_t>(value));
}

inline void append_double_le(std::vector<uint8_t>& out, double value) {
    uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value), "Unexpected double size");
    std::memcpy(&bits, &value, sizeof(bits));
    append_u64_le(out, bits);
}

inline size_t debug_window_bins(size_t full_bins, size_t fft_size, size_t cp_length,
                                size_t oversample_factor) {
    if (full_bins == 0) {
        return 0;
    }
    size_t window = std::max(fft_size, 2 * cp_length * oversample_factor);
    window = std::min(window, full_bins);
    if ((window & 1u) != 0u && window > 1) {
        --window;
    }
    return std::max<size_t>(window, 1);
}

template <typename Vector>
void copy_center_delay_window(const Vector& input, size_t window_bins, Vector& output) {
    const size_t n = input.size();
    if (window_bins == 0 || window_bins >= n) {
        output = input;
        return;
    }
    const size_t positive_bins = window_bins / 2;
    const size_t negative_bins = window_bins - positive_bins;
    output.resize(window_bins);
    std::copy(input.begin(), input.begin() + positive_bins, output.begin());
    std::copy(input.end() - negative_bins, input.end(), output.begin() + positive_bins);
}

/** @brief Measurement fields in version 3 wire order. */
struct FrameMetadata {
    size_t fft_size;
    size_t oversample_factor;
    uint32_t seq;
    size_t peak_index;
    int64_t signed_shift_bins;
    int32_t duti_samples;
    int32_t tadv_samples;
    double sample_rate;
    double metric;
    double rf_delay_samples;
    double tau_c_samples;
    double to_bs_ue_samples;
    double to_ue_samples;
    double to_bs_samples;
};

/** @brief Populate a version 3 delay-debug frame from equally sized correlation and delay spectra. */
inline bool build_frame(ErtmDebugFrameData& frame, const FrameMetadata& metadata, size_t cp_length,
                        const AlignedVector& bs_uplink_delay, const AlignedVector& ue_downlink_delay,
                        const std::vector<float>& correlation, const AlignedVector& corrected_uplink_delay,
                        const AlignedVector& corrected_downlink_delay) {
    const size_t n = bs_uplink_delay.size();
    if (n == 0 || ue_downlink_delay.size() != n || correlation.size() != n ||
        corrected_uplink_delay.size() != n || corrected_downlink_delay.size() != n) {
        return false;
    }

    const size_t wire_bins = debug_window_bins(n, metadata.fft_size, cp_length, metadata.oversample_factor);
    copy_center_delay_window(bs_uplink_delay, wire_bins, frame.uplink_delay);
    copy_center_delay_window(ue_downlink_delay, wire_bins, frame.downlink_delay);
    copy_center_delay_window(corrected_uplink_delay, wire_bins, frame.corrected_uplink_delay);
    copy_center_delay_window(corrected_downlink_delay, wire_bins, frame.corrected_downlink_delay);
    copy_center_delay_window(correlation, wire_bins, frame.correlation);

    frame.header.clear();
    frame.header.reserve(112);
    static constexpr uint8_t kMagic[8] = {'E', 'R', 'T', 'M', 'D', 'B', 'G', '1'};
    frame.header.insert(frame.header.end(), kMagic, kMagic + sizeof(kMagic));
    append_u32_le(frame.header, 3); // format version
    append_u32_le(frame.header, static_cast<uint32_t>(wire_bins));
    append_u32_le(frame.header, static_cast<uint32_t>(metadata.fft_size));
    append_u32_le(frame.header, static_cast<uint32_t>(metadata.oversample_factor));
    append_u32_le(frame.header, metadata.seq);
    append_u32_le(frame.header, static_cast<uint32_t>(metadata.peak_index));
    append_i64_le(frame.header, metadata.signed_shift_bins);
    append_i32_le(frame.header, metadata.duti_samples);
    append_i32_le(frame.header, metadata.tadv_samples);
    append_double_le(frame.header, metadata.sample_rate);
    append_double_le(frame.header, metadata.metric);
    append_double_le(frame.header, metadata.rf_delay_samples);
    append_double_le(frame.header, metadata.tau_c_samples);
    append_double_le(frame.header, metadata.to_bs_ue_samples);
    append_double_le(frame.header, metadata.to_ue_samples);
    append_double_le(frame.header, metadata.to_bs_samples);

    return true;
}
} // namespace ertm_debug

#endif // ERTM_DEBUG_FRAME_HPP
