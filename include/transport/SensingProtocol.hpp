#ifndef OPENISAC_TRANSPORT_SENSINGPROTOCOL_HPP
#define OPENISAC_TRANSPORT_SENSINGPROTOCOL_HPP

#include <arpa/inet.h>
#include <cstring>
#include "config/FrameLayout.hpp"
#include "sensing/SensingPayload.hpp"

#pragma pack(push, 1)
struct SensingMetadataWireHeader {
    char magic[4];
    uint32_t total_bytes = 0;
    uint32_t flags = 0;
    uint32_t cfar_point_count = 0;
    uint32_t cluster_count = 0;
    uint32_t md_rows = 0;
    uint32_t md_cols = 0;
    uint32_t cfar_hits = 0;
    uint32_t cfar_shown_hits = 0;
    uint32_t invalid_cells = 0;
    uint32_t nonfinite_cells = 0;
    uint32_t nonpositive_cells = 0;
    float noise_min = 0.0f;
    float noise_max = 0.0f;
    float thresh_min = 0.0f;
    float thresh_max = 0.0f;
    float power_min_db = 0.0f;
    float md_t0 = 0.0f;
    float md_t1 = 0.0f;
    float md_f0 = 0.0f;
    float md_f1 = 0.0f;
    uint64_t frame_start_symbol_index = 0;
};
#pragma pack(pop)

static_assert(sizeof(SensingMetadataWireHeader) == 92, "SensingMetadataWireHeader size mismatch");

#pragma pack(push, 1)
struct SensingClusterWire {
    int32_t peak_doppler_idx = 0;
    int32_t peak_range_idx = 0;
    float peak_strength_db = 0.0f;
    uint32_t cluster_size = 0;
    float centroid_doppler_idx = 0.0f;
    float centroid_range_idx = 0.0f;
};
#pragma pack(pop)

static_assert(sizeof(SensingClusterWire) == 24, "SensingClusterWire size mismatch");

inline constexpr char kSensingMetadataMagic[4] = {'S', 'M', 'D', '1'};

enum class SensingViewerFrameFormat : uint32_t {
    DenseChannelBuffer = 0,
    CompactRaw = 1,
    DenseRangeDoppler = 2,
    CompactSparse = 3
};

enum class SensingViewerWireDataFormat : uint32_t {
    ComplexFloat32 = 0,
    ComplexFloat16 = 1,
};

inline constexpr uint32_t kSensingMetadataFlagCfarEnabled = 1u << 0;
inline constexpr uint32_t kSensingMetadataFlagMicroDopplerEnabled = 1u << 1;

inline constexpr uint32_t kSensingViewerParamsVersion = 10u;
inline constexpr uint32_t kSensingViewerFlagCompactMask = 1u << 0;
inline constexpr uint32_t kSensingViewerFlagCompactLocalDelayDoppler = 1u << 1;
inline constexpr uint32_t kSensingViewerFlagSkipSensingFft = 1u << 2;
inline constexpr uint32_t kSensingViewerFlagEnableMti = 1u << 3;
inline constexpr uint32_t kSensingViewerFlagBistatic = 1u << 4;
inline constexpr uint32_t kSensingViewerFlagAggregatedStream = 1u << 5;
inline constexpr uint32_t kSensingViewerFlagBackendProcessing = 1u << 6;
inline constexpr uint32_t kSensingViewerFlagMetadataSidecar = 1u << 7;

#pragma pack(push, 1)
struct SensingViewerParamsPacket {
    char header[4];
    char command[4];
    uint32_t version = 0;
    uint32_t flags = 0;
    uint32_t frame_format = 0;
    uint32_t wire_rows = 0;
    uint32_t wire_cols = 0;
    uint32_t active_rows = 0;
    uint32_t active_cols = 0;
    uint32_t frame_symbol_period = 0;
    uint32_t range_fft_size = 0;
    uint32_t doppler_fft_size = 0;
    uint32_t compact_mask_hash = 0;
    uint32_t wire_data_format = 0;
    uint32_t stream_channel_count = 0;
    uint32_t stream_channel_mask = 0;
    uint32_t os_cfar_rank_percent_x100 = 0;
    uint32_t os_cfar_suppress_doppler = 0;
    uint32_t os_cfar_suppress_range = 0;
    // Physical radio parameters; all viewers require the exact V10 packet layout.
    uint32_t center_freq_hz_div100 = 0; // center_freq / 100 (units: 100 Hz; uint32 covers up to ~429 GHz)
    uint32_t sample_rate_hz_div100 = 0; // sample_rate / 100 (units: 100 Hz; uint32 covers up to ~429 GHz)
    uint32_t antenna_spacing_um = 0;    // physical ULA element spacing in micrometres (0 = not provided)
    uint32_t ofdm_fft_size = 0;
    uint32_t cp_length = 0;
    uint32_t sensing_symbol_stride = 0;
    uint32_t sensing_subcarrier_stride = 0; // 0: no uniform frequency grid
    uint32_t frame_decimation = 1;
};
#pragma pack(pop)

static_assert(sizeof(SensingViewerParamsPacket) == 108, "SensingViewerParamsPacket size mismatch");

inline std::vector<uint8_t> serialize_sensing_metadata(const SensingMetadata& metadata,
                                                       uint64_t frame_start_symbol_index) {
    const size_t cfar_point_bytes = metadata.cfar_points.size() * sizeof(SensingDetectionPoint);
    const size_t cluster_bytes = metadata.target_clusters.size() * sizeof(SensingClusterWire);
    const size_t md_bytes = metadata.micro_doppler_spectrum.size() * sizeof(float);
    const size_t total_bytes =
        sizeof(SensingMetadataWireHeader) + cfar_point_bytes + cluster_bytes + md_bytes;

    std::vector<uint8_t> bytes(total_bytes, 0);
    SensingMetadataWireHeader header{};
    std::memcpy(header.magic, kSensingMetadataMagic, sizeof(header.magic));
    header.total_bytes = static_cast<uint32_t>(total_bytes);
    if (metadata.cfar_enabled) {
        header.flags |= kSensingMetadataFlagCfarEnabled;
    }
    if (metadata.micro_doppler_enabled) {
        header.flags |= kSensingMetadataFlagMicroDopplerEnabled;
    }
    header.cfar_point_count = static_cast<uint32_t>(metadata.cfar_points.size());
    header.cluster_count = static_cast<uint32_t>(metadata.target_clusters.size());
    header.md_rows = metadata.micro_doppler_rows;
    header.md_cols = metadata.micro_doppler_cols;
    header.cfar_hits = metadata.cfar_hits;
    header.cfar_shown_hits = metadata.cfar_shown_hits;
    header.invalid_cells = metadata.cfar_stats.invalid_cells;
    header.nonfinite_cells = metadata.cfar_stats.nonfinite_cells;
    header.nonpositive_cells = metadata.cfar_stats.nonpositive_cells;
    header.noise_min = metadata.cfar_stats.noise_min;
    header.noise_max = metadata.cfar_stats.noise_max;
    header.thresh_min = metadata.cfar_stats.thresh_min;
    header.thresh_max = metadata.cfar_stats.thresh_max;
    header.power_min_db = metadata.cfar_stats.power_min_db;
    header.md_t0 = metadata.micro_doppler_extent[0];
    header.md_t1 = metadata.micro_doppler_extent[1];
    header.md_f0 = metadata.micro_doppler_extent[2];
    header.md_f1 = metadata.micro_doppler_extent[3];
    header.frame_start_symbol_index = frame_start_symbol_index;

    std::memcpy(bytes.data(), &header, sizeof(header));

    size_t offset = sizeof(header);
    if (!metadata.cfar_points.empty()) {
        std::memcpy(bytes.data() + static_cast<std::ptrdiff_t>(offset), metadata.cfar_points.data(),
                    cfar_point_bytes);
        offset += cfar_point_bytes;
    }
    if (!metadata.target_clusters.empty()) {
        for (size_t i = 0; i < metadata.target_clusters.size(); ++i) {
            SensingClusterWire cluster_wire{};
            cluster_wire.peak_doppler_idx = metadata.target_clusters[i].peak_doppler_idx;
            cluster_wire.peak_range_idx = metadata.target_clusters[i].peak_range_idx;
            cluster_wire.peak_strength_db = metadata.target_clusters[i].peak_strength_db;
            cluster_wire.cluster_size = metadata.target_clusters[i].cluster_size;
            cluster_wire.centroid_doppler_idx = metadata.target_clusters[i].centroid_doppler_idx;
            cluster_wire.centroid_range_idx = metadata.target_clusters[i].centroid_range_idx;
            std::memcpy(bytes.data() + static_cast<std::ptrdiff_t>(offset + i * sizeof(SensingClusterWire)),
                        &cluster_wire, sizeof(SensingClusterWire));
        }
        offset += cluster_bytes;
    }
    if (!metadata.micro_doppler_spectrum.empty()) {
        std::memcpy(bytes.data() + static_cast<std::ptrdiff_t>(offset),
                    metadata.micro_doppler_spectrum.data(), md_bytes);
    }
    return bytes;
}

inline uint32_t sensing_viewer_active_flags(const Config& cfg, bool skip_sensing_fft, bool enable_mti,
                                            bool bistatic = false) {
    uint32_t flags = 0;
    const CompactSensingMaskAnalysis analysis = analyze_compact_sensing_mask(cfg);
    const bool backend_processing = backend_sensing_processing_supported(cfg);
    if (sensing_output_mode_is_compact_mask(cfg)) {
        flags |= kSensingViewerFlagCompactMask;
    }
    if (analysis.local_delay_doppler_supported) {
        flags |= kSensingViewerFlagCompactLocalDelayDoppler;
    }
    if (skip_sensing_fft && !backend_processing) {
        flags |= kSensingViewerFlagSkipSensingFft;
    }
    if (enable_mti) {
        flags |= kSensingViewerFlagEnableMti;
    }
    if (bistatic) {
        flags |= kSensingViewerFlagBistatic;
    }
    if (backend_processing) {
        flags |= kSensingViewerFlagBackendProcessing;
        flags |= kSensingViewerFlagMetadataSidecar;
    }
    return flags;
}

inline SensingViewerFrameFormat sensing_viewer_frame_format(const Config& cfg, bool skip_sensing_fft) {
    if (backend_sensing_processing_supported(cfg)) {
        return SensingViewerFrameFormat::DenseRangeDoppler;
    }
    if (!sensing_output_mode_is_compact_mask(cfg)) {
        return skip_sensing_fft ? SensingViewerFrameFormat::DenseChannelBuffer
                                : SensingViewerFrameFormat::DenseRangeDoppler;
    }

    const CompactSensingMaskAnalysis analysis = analyze_compact_sensing_mask(cfg);
    if (!analysis.local_delay_doppler_supported) {
        return SensingViewerFrameFormat::CompactSparse;
    }
    return skip_sensing_fft ? SensingViewerFrameFormat::CompactRaw
                            : SensingViewerFrameFormat::DenseRangeDoppler;
}

inline size_t sensing_viewer_wire_rows(const Config& cfg, bool skip_sensing_fft) {
    if (backend_sensing_processing_supported(cfg)) {
        return resolved_sensing_view_doppler_bins(cfg);
    }
    const CompactSensingMaskAnalysis analysis = analyze_compact_sensing_mask(cfg);
    switch (sensing_viewer_frame_format(cfg, skip_sensing_fft)) {
    case SensingViewerFrameFormat::DenseChannelBuffer:
    case SensingViewerFrameFormat::DenseRangeDoppler:
        return cfg.sensing.doppler_fft_size;
    case SensingViewerFrameFormat::CompactRaw:
        return cfg.ofdm.sensing_symbol_num;
    case SensingViewerFrameFormat::CompactSparse:
    default:
        return 0;
    }
}

inline size_t sensing_viewer_wire_cols(const Config& cfg, bool skip_sensing_fft) {
    if (backend_sensing_processing_supported(cfg)) {
        return resolved_sensing_view_range_bins(cfg);
    }
    const CompactSensingMaskAnalysis analysis = analyze_compact_sensing_mask(cfg);
    switch (sensing_viewer_frame_format(cfg, skip_sensing_fft)) {
    case SensingViewerFrameFormat::DenseChannelBuffer:
    case SensingViewerFrameFormat::DenseRangeDoppler:
        return cfg.sensing.range_fft_size;
    case SensingViewerFrameFormat::CompactRaw:
        return analysis.common_subcarrier_count;
    case SensingViewerFrameFormat::CompactSparse:
    default:
        return 0;
    }
}

inline size_t sensing_viewer_active_rows(const Config& cfg, bool skip_sensing_fft) {
    if (backend_sensing_processing_supported(cfg)) {
        return resolved_sensing_view_doppler_bins(cfg);
    }
    const CompactSensingMaskAnalysis analysis = analyze_compact_sensing_mask(cfg);
    switch (sensing_viewer_frame_format(cfg, skip_sensing_fft)) {
    case SensingViewerFrameFormat::DenseChannelBuffer:
        return std::min(cfg.ofdm.sensing_symbol_num, cfg.sensing.doppler_fft_size);
    case SensingViewerFrameFormat::CompactRaw:
        return cfg.ofdm.sensing_symbol_num;
    case SensingViewerFrameFormat::DenseRangeDoppler:
        return cfg.sensing.doppler_fft_size;
    case SensingViewerFrameFormat::CompactSparse:
    default:
        return 0;
    }
}

inline size_t sensing_viewer_active_cols(const Config& cfg, bool skip_sensing_fft) {
    if (backend_sensing_processing_supported(cfg)) {
        return resolved_sensing_view_range_bins(cfg);
    }
    const CompactSensingMaskAnalysis analysis = analyze_compact_sensing_mask(cfg);
    switch (sensing_viewer_frame_format(cfg, skip_sensing_fft)) {
    case SensingViewerFrameFormat::DenseChannelBuffer:
        return std::min(cfg.ofdm.fft_size, cfg.sensing.range_fft_size);
    case SensingViewerFrameFormat::CompactRaw:
        return analysis.common_subcarrier_count;
    case SensingViewerFrameFormat::DenseRangeDoppler:
        return cfg.sensing.range_fft_size;
    case SensingViewerFrameFormat::CompactSparse:
    default:
        return 0;
    }
}

inline uint32_t sensing_viewer_mask_hash(const Config& cfg) {
    if (!sensing_output_mode_is_compact_mask(cfg)) {
        return 0;
    }
    return build_sensing_mask_layout(cfg).mask_hash;
}

inline SensingViewerWireDataFormat sensing_viewer_wire_data_format(const Config& cfg) {
    switch (cfg.sensing.on_wire_format) {
    case SensingOnWireFormat::ComplexFloat16:
        return SensingViewerWireDataFormat::ComplexFloat16;
    case SensingOnWireFormat::ComplexFloat32:
    default:
        return SensingViewerWireDataFormat::ComplexFloat32;
    }
}

inline SensingViewerParamsPacket make_sensing_viewer_params_packet(
    const Config& cfg, bool skip_sensing_fft, bool enable_mti, float os_cfar_rank_percent = 75.0f,
    int os_cfar_suppress_doppler = 2, int os_cfar_suppress_range = 2, bool bistatic = false,
    uint32_t stream_channel_count = 1, uint32_t stream_channel_mask = 0x1u, bool aggregated_stream = false,
    double antenna_spacing_m = 0.0, size_t sensing_symbol_stride = 0, uint32_t frame_decimation = 0,
    uint32_t windows = 0, uint32_t mti_cutoff_decihz = 0) {
    SensingViewerParamsPacket packet{};
    std::memcpy(packet.header, "CTRL", 4);
    std::memcpy(packet.command, "PARM", 4);
    packet.version = htonl(kSensingViewerParamsVersion);
    uint32_t flags = sensing_viewer_active_flags(cfg, skip_sensing_fft, enable_mti, bistatic);
    if (!sensing_output_mode_is_compact_mask(cfg) || compact_mask_runtime_fft_controls_supported(cfg))
        flags |= (cfg.sensing.rd_mti.custom ? RdMti::custom_code : mti_cutoff_decihz + 1u) << 13;
    if (!bistatic)
        flags |= (1u << 12) | ((windows & 15u) << 8); // WIND capability and active pair
    if (aggregated_stream) {
        flags |= kSensingViewerFlagAggregatedStream;
    }
    packet.flags = htonl(flags);
    packet.frame_format = htonl(static_cast<uint32_t>(sensing_viewer_frame_format(cfg, skip_sensing_fft)));
    packet.wire_rows = htonl(static_cast<uint32_t>(sensing_viewer_wire_rows(cfg, skip_sensing_fft)));
    packet.wire_cols = htonl(static_cast<uint32_t>(sensing_viewer_wire_cols(cfg, skip_sensing_fft)));
    packet.active_rows = htonl(static_cast<uint32_t>(sensing_viewer_active_rows(cfg, skip_sensing_fft)));
    packet.active_cols = htonl(static_cast<uint32_t>(sensing_viewer_active_cols(cfg, skip_sensing_fft)));
    packet.frame_symbol_period = htonl(static_cast<uint32_t>(cfg.ofdm.num_symbols));
    packet.range_fft_size = htonl(static_cast<uint32_t>(cfg.sensing.range_fft_size));
    packet.doppler_fft_size = htonl(static_cast<uint32_t>(cfg.sensing.doppler_fft_size));
    packet.compact_mask_hash = htonl(sensing_viewer_mask_hash(cfg));
    packet.wire_data_format = htonl(static_cast<uint32_t>(sensing_viewer_wire_data_format(cfg)));
    packet.stream_channel_count = htonl(stream_channel_count);
    packet.stream_channel_mask = htonl(stream_channel_mask);
    const uint32_t rank_percent_x100 = static_cast<uint32_t>(
        std::llround(std::clamp(static_cast<double>(os_cfar_rank_percent), 0.0, 100.0) * 100.0));
    packet.os_cfar_rank_percent_x100 = htonl(rank_percent_x100);
    packet.os_cfar_suppress_doppler = htonl(static_cast<uint32_t>(std::max(0, os_cfar_suppress_doppler)));
    packet.os_cfar_suppress_range = htonl(static_cast<uint32_t>(std::max(0, os_cfar_suppress_range)));
    // Physical radio parameters for axes and AoA.
    if (cfg.downlink.center_freq > 0.0) {
        packet.center_freq_hz_div100 = htonl(static_cast<uint32_t>(
            std::llround(std::clamp(cfg.downlink.center_freq / 100.0, 0.0, 4294967295.0))));
    }
    if (cfg.rf_sampling.sample_rate > 0.0) {
        packet.sample_rate_hz_div100 = htonl(static_cast<uint32_t>(
            std::llround(std::clamp(cfg.rf_sampling.sample_rate / 100.0, 0.0, 4294967295.0))));
    }
    if (antenna_spacing_m > 0.0) {
        packet.antenna_spacing_um = htonl(
            static_cast<uint32_t>(std::llround(std::clamp(antenna_spacing_m * 1e6, 0.0, 4294967295.0))));
    }
    packet.ofdm_fft_size = htonl(static_cast<uint32_t>(cfg.ofdm.fft_size));
    packet.cp_length = htonl(static_cast<uint32_t>(cfg.ofdm.cp_length));
    size_t symbol_stride = sensing_symbol_stride > 0 ? sensing_symbol_stride : cfg.sensing.symbol_stride;
    size_t subcarrier_stride = 1;
    if (sensing_output_mode_is_compact_mask(cfg)) {
        const auto analysis = analyze_compact_sensing_mask(cfg);
        symbol_stride = analysis.implicit_symbol_stride;
        const auto& indices = analysis.common_subcarrier_indices;
        subcarrier_stride = 0;
        if (analysis.regular_subsampling_compatible && indices.size() > 1) {
            const int gap = indices[1] - indices[0];
            if (gap > 0) {
                subcarrier_stride = static_cast<size_t>(gap);
                for (size_t i = 2; i < indices.size(); ++i) {
                    if (indices[i] - indices[i - 1] != gap) {
                        subcarrier_stride = 0;
                        break;
                    }
                }
            }
        }
    }
    packet.sensing_symbol_stride = htonl(static_cast<uint32_t>(symbol_stride));
    packet.frame_decimation = htonl(frame_decimation > 0 ? frame_decimation : cfg.sensing.frame_decimation);
    packet.sensing_subcarrier_stride = htonl(static_cast<uint32_t>(subcarrier_stride));
    return packet;
}

#endif // OPENISAC_TRANSPORT_SENSINGPROTOCOL_HPP
