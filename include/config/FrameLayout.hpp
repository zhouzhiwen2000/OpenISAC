#ifndef OPENISAC_CONFIG_FRAMELAYOUT_HPP
#define OPENISAC_CONFIG_FRAMELAYOUT_HPP

#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>
#include <unordered_map>
#include "AsyncLogger.hpp"
#include "config/Config.hpp"

inline bool uplink_self_channel_debug_enabled(const Config& cfg) {
    return cfg.uplink.debug_self_channel && cfg.uplink.duplex.mode != DuplexMode::FDD;
}

// The full-frame self-ZC scan spectrum is an add-on to self-channel debug: it
// reuses the same RX frames but runs a whole-frame matched filter to locate the
// UE's own uplink ZC, so it requires self-channel debug to be enabled too.
inline bool uplink_self_scan_spectrum_enabled(const Config& cfg) {
    return cfg.uplink.debug_self_scan_spectrum && uplink_self_channel_debug_enabled(cfg);
}

inline bool sec_sync_symbol_enabled(const Config& cfg) {
    return cfg.ofdm.enable_sec_sync_symbol;
}

inline bool cfo_training_sequence_enabled(const Config& cfg) {
    return cfg.ofdm.enable_cfo_training_sequence;
}

inline size_t cfo_training_symbol_index(const Config& cfg) {
    return cfg.ofdm.pilot_symbol_pos + 1;
}

inline bool is_sec_sync_symbol(const Config& cfg, size_t symbol_idx) {
    return sec_sync_symbol_enabled(cfg) && cfg.ofdm.pilot_symbol_pos > 0 &&
           symbol_idx + 1 == cfg.ofdm.pilot_symbol_pos;
}

inline bool is_main_sync_symbol(const Config& cfg, size_t symbol_idx) {
    return symbol_idx == cfg.ofdm.pilot_symbol_pos;
}

inline bool is_zc_sync_symbol(const Config& cfg, size_t symbol_idx) {
    return is_main_sync_symbol(cfg, symbol_idx) || is_sec_sync_symbol(cfg, symbol_idx);
}

inline bool is_cfo_training_symbol(const Config& cfg, size_t symbol_idx) {
    return cfo_training_sequence_enabled(cfg) &&
           cfg.ofdm.pilot_symbol_pos < std::numeric_limits<size_t>::max() &&
           symbol_idx == cfo_training_symbol_index(cfg);
}

inline bool is_reserved_sync_symbol(const Config& cfg, size_t symbol_idx) {
    return is_zc_sync_symbol(cfg, symbol_idx) || is_cfo_training_symbol(cfg, symbol_idx);
}

inline const char* reserved_sync_symbol_label(const Config& cfg, size_t symbol_idx) {
    if (is_main_sync_symbol(cfg, symbol_idx)) {
        return "main ZC sync symbol";
    }
    if (is_sec_sync_symbol(cfg, symbol_idx)) {
        return "second sync symbol";
    }
    if (is_cfo_training_symbol(cfg, symbol_idx)) {
        return "CFO training field";
    }
    return "reserved sync/training symbol";
}

/**
 * @brief Per-frame partition of OFDM symbols into downlink / uplink / guard.
 *
 * Built identically on the BS and UE from the shared DuplexConfig so both ends
 * agree on which symbols carry uplink. In TDD the uplink occupies a contiguous
 * symbol range whose leading `ul_guard` symbols are a blanked DL->UL guard. In
 * FDD every symbol is simultaneously downlink (on the DL carrier) and uplink
 * (on the UL carrier), with no guard.
 */
struct DuplexFrameLayout {
    DuplexMode mode = DuplexMode::TDD;
    size_t num_symbols = 0;
    size_t ul_start = 0; // TDD: first symbol of the uplink range
    size_t ul_count = 0; // TDD: uplink range length (includes guard)
    size_t ul_guard = 0; // TDD: leading guard symbols within the uplink range
    bool uplink_enabled = false;
    std::vector<uint8_t> symbol_is_uplink; // TDD per-symbol UL-data mask (size num_symbols)
    std::vector<uint8_t> symbol_is_guard;  // TDD per-symbol guard mask (size num_symbols)
    std::string warning;                   // non-empty if the configured range was clamped/invalid

    bool is_uplink(size_t s) const {
        if (mode == DuplexMode::FDD)
            return uplink_enabled;
        return s < symbol_is_uplink.size() && symbol_is_uplink[s] != 0;
    }
    bool is_guard(size_t s) const {
        if (mode == DuplexMode::FDD)
            return false;
        return s < symbol_is_guard.size() && symbol_is_guard[s] != 0;
    }
    bool is_downlink(size_t s) const {
        if (mode == DuplexMode::FDD)
            return true; // DL carrier always active
        return !is_uplink(s) && !is_guard(s);
    }
    // Start sample (within a frame) of the contiguous uplink data block (TDD).
    size_t ul_sample_offset(const Config& cfg) const {
        if (mode == DuplexMode::FDD)
            return 0;
        return (ul_start + ul_guard) * (cfg.ofdm.fft_size + cfg.ofdm.cp_length);
    }
    // Number of samples in the uplink data block.
    size_t ul_sample_count(const Config& cfg) const {
        if (mode == DuplexMode::FDD)
            return cfg.samples_per_frame();
        const size_t ul_data_syms = (ul_count > ul_guard) ? (ul_count - ul_guard) : 0;
        return ul_data_syms * (cfg.ofdm.fft_size + cfg.ofdm.cp_length);
    }
};

inline DuplexFrameLayout build_duplex_frame_layout(const Config& cfg) {
    DuplexFrameLayout layout;
    layout.mode = cfg.uplink.duplex.mode;
    layout.num_symbols = cfg.ofdm.num_symbols;
    if (!cfg.uplink.enabled) {
        layout.uplink_enabled = false;
        layout.symbol_is_uplink.assign(cfg.ofdm.num_symbols, 0);
        layout.symbol_is_guard.assign(cfg.ofdm.num_symbols, 0);
        return layout;
    }

    if (cfg.uplink.duplex.mode == DuplexMode::FDD) {
        // FDD: continuous uplink on a separate carrier; no symbol gating/guard.
        layout.uplink_enabled = true;
        layout.ul_start = 0;
        layout.ul_count = cfg.ofdm.num_symbols;
        layout.ul_guard = 0;
        return layout;
    }

    // TDD: validate and clamp the configured uplink symbol range.
    size_t ul_start = cfg.uplink.duplex.ul_symbol_start;
    size_t ul_count = cfg.uplink.duplex.ul_symbol_count;
    size_t ul_guard = cfg.uplink.duplex.ul_guard_symbols;

    if (ul_count == 0) {
        layout.uplink_enabled = false; // uplink disabled
        layout.symbol_is_uplink.assign(cfg.ofdm.num_symbols, 0);
        layout.symbol_is_guard.assign(cfg.ofdm.num_symbols, 0);
        return layout;
    }

    if (ul_start >= cfg.ofdm.num_symbols) {
        layout.warning = "uplink symbol_start beyond frame; uplink disabled";
        layout.uplink_enabled = false;
        layout.symbol_is_uplink.assign(cfg.ofdm.num_symbols, 0);
        layout.symbol_is_guard.assign(cfg.ofdm.num_symbols, 0);
        return layout;
    }
    if (ul_count > cfg.ofdm.num_symbols - ul_start) {
        layout.warning = "uplink range exceeds frame; clamped to num_symbols";
        ul_count = cfg.ofdm.num_symbols - ul_start;
    }
    if (ul_guard > ul_count) {
        layout.warning = "uplink guard exceeds uplink range; clamped";
        ul_guard = ul_count;
    }

    layout.ul_start = ul_start;
    layout.ul_count = ul_count;
    layout.ul_guard = ul_guard;
    layout.uplink_enabled = (ul_count > ul_guard);

    layout.symbol_is_uplink.assign(cfg.ofdm.num_symbols, 0);
    layout.symbol_is_guard.assign(cfg.ofdm.num_symbols, 0);
    for (size_t s = ul_start; s < ul_start + ul_count; ++s) {
        if (s < ul_start + ul_guard) {
            layout.symbol_is_guard[s] = 1; // leading guard symbols
        } else {
            if (is_reserved_sync_symbol(cfg, s)) {
                throw std::runtime_error("TDD uplink data range overlaps reserved DL " +
                                         std::string(reserved_sync_symbol_label(cfg, s)) + " at symbol " +
                                         std::to_string(s) + '.');
            }
            layout.symbol_is_uplink[s] = 1; // uplink data symbols
        }
    }
    return layout;
}

inline std::vector<uint8_t> build_cfo_tracking_skip_mask(const Config& cfg,
                                                         const DuplexFrameLayout& duplex_layout) {
    std::vector<uint8_t> skip_mask(cfg.ofdm.num_symbols, 0);
    if (duplex_layout.mode != DuplexMode::TDD || !duplex_layout.uplink_enabled || cfg.ofdm.num_symbols == 0) {
        return skip_mask;
    }

    for (size_t sym = 0; sym < cfg.ofdm.num_symbols; ++sym) {
        if (duplex_layout.is_uplink(sym) || duplex_layout.is_guard(sym)) {
            skip_mask[sym] = 1;
        }
    }
    for (size_t sym = 0; sym < cfg.ofdm.num_symbols; ++sym) {
        if (duplex_layout.is_uplink(sym) || duplex_layout.is_guard(sym)) {
            continue;
        }
        const size_t prev = (sym == 0) ? (cfg.ofdm.num_symbols - 1) : (sym - 1);
        const size_t next = (sym + 1 == cfg.ofdm.num_symbols) ? 0 : (sym + 1);
        if (duplex_layout.is_uplink(prev) || duplex_layout.is_guard(prev) || duplex_layout.is_uplink(next) ||
            duplex_layout.is_guard(next)) {
            skip_mask[sym] = 1;
        }
    }
    return skip_mask;
}

inline int normalize_config_zc_root(int zc_root, size_t fft_size) {
    if (fft_size == 0) {
        return zc_root;
    }
    const int n = static_cast<int>(fft_size);
    int normalized = zc_root % n;
    if (normalized < 0) {
        normalized += n;
    }
    return normalized;
}

inline int select_distinct_zc_root(size_t fft_size, int base_root,
                                   const std::vector<int>& additional_avoid_roots = {}) {
    if (fft_size <= 1) {
        return base_root + 1;
    }

    const int n = static_cast<int>(fft_size);
    std::vector<int> avoid_roots;
    avoid_roots.reserve(additional_avoid_roots.size() + 1);
    avoid_roots.push_back(normalize_config_zc_root(base_root, fft_size));
    for (const int root : additional_avoid_roots) {
        avoid_roots.push_back(normalize_config_zc_root(root, fft_size));
    }

    auto is_avoided = [&](int candidate) {
        const int normalized = normalize_config_zc_root(candidate, fft_size);
        return std::find(avoid_roots.begin(), avoid_roots.end(), normalized) != avoid_roots.end();
    };

    const int normalized_base_root = normalize_config_zc_root(base_root, fft_size);
    for (int step = 1; step < n; ++step) {
        const int candidate = (normalized_base_root + step) % n;
        if (candidate == 0 || is_avoided(candidate)) {
            continue;
        }
        if (std::gcd(candidate, n) == 1) {
            return candidate;
        }
    }

    for (int candidate = 1; candidate < n; ++candidate) {
        if (!is_avoided(candidate)) {
            return candidate;
        }
    }

    return base_root + 1;
}

/** @brief Local symbol geometry. All timing anchors refer to the full link frame. */
struct UplinkFrameLayout {
    size_t fft_size;
    size_t cp_length;
    size_t num_symbols;
    int zc_root;
    std::vector<size_t> pilot_positions;
    static constexpr size_t pilot_symbol_pos = 0;
    size_t samples_per_frame() const { return num_symbols * (fft_size + cp_length); }
};

/** @brief Only the first uplink symbol carries a ZC reference. */
inline bool is_zc_sync_symbol(const UplinkFrameLayout& frame, size_t symbol) {
    return symbol == frame.pilot_symbol_pos && symbol < frame.num_symbols;
}

/** @brief Derive uplink geometry without inheriting downlink control or sensing resources. */
inline UplinkFrameLayout make_uplink_frame_layout(const Config& cfg) {
    const DuplexFrameLayout dl = build_duplex_frame_layout(cfg);
    const size_t ul_syms = !cfg.uplink.enabled
                               ? 0
                               : ((cfg.uplink.duplex.mode == DuplexMode::FDD)
                                      ? cfg.ofdm.num_symbols
                                      : ((dl.ul_count > dl.ul_guard) ? (dl.ul_count - dl.ul_guard) : 0));
    const int sensing_root = select_distinct_zc_root(cfg.ofdm.fft_size, cfg.ofdm.zc_root);
    const int root = select_distinct_zc_root(cfg.ofdm.fft_size, cfg.ofdm.zc_root, {sensing_root});
    return {cfg.ofdm.fft_size, cfg.ofdm.cp_length, ul_syms, root, cfg.ofdm.pilot_positions};
}

// True when the uplink carries at least one data-bearing symbol (a ZC sync plus
// at least one data symbol). Uses make_uplink_frame_layout()'s derived num_symbols.
inline bool uplink_enabled(const Config& cfg) {
    return make_uplink_frame_layout(cfg).num_symbols >= 2;
}

// One-line startup summary of the duplex frame partition. `role` is "BS" or "UE".
inline void log_duplex_summary(const Config& cfg, const char* role) {
    const DuplexFrameLayout dl = build_duplex_frame_layout(cfg);
    if (!uplink_enabled(cfg)) {
        LOG_G_INFO_M(Radio) << "[" << role << "] duplex: uplink DISABLED (downlink-only); "
                            << "num_symbols=" << cfg.ofdm.num_symbols;
        return;
    }
    const auto ul = make_uplink_frame_layout(cfg);
    std::ostringstream oss;
    oss << "[" << role << "] duplex partition: mode=" << duplex_mode_to_string(cfg.uplink.duplex.mode)
        << ", frame_symbols=" << cfg.ofdm.num_symbols;
    if (cfg.uplink.duplex.mode == DuplexMode::TDD) {
        const size_t dl_syms = cfg.ofdm.num_symbols - dl.ul_count;
        oss << ", DL=" << dl_syms << ", guard=" << dl.ul_guard << ", UL=" << ul.num_symbols
            << " (UL symbols [" << (dl.ul_start + dl.ul_guard) << "," << (dl.ul_start + dl.ul_count) << "))";
    } else {
        oss << ", UL=" << ul.num_symbols
            << " (continuous), ul_center_freq=" << cfg.uplink.duplex.ul_center_freq << " Hz";
    }
    LOG_G_INFO_M(Config) << oss.str();
}

inline bool validate_cfo_training_period(const Config& cfg, std::string* error = nullptr) {
    if (!cfo_training_sequence_enabled(cfg)) {
        return true;
    }
    if (cfg.ofdm.cfo_training_period_samples == 0) {
        if (error)
            *error = "cfo_training_period_samples must be greater than 0.";
        return false;
    }
    if (cfg.ofdm.cfo_training_period_samples >= cfg.ofdm.fft_size) {
        if (error) {
            *error = "cfo_training_period_samples must be smaller than fft_size.";
        }
        return false;
    }
    if ((cfg.ofdm.fft_size % cfg.ofdm.cfo_training_period_samples) != 0) {
        if (error) {
            *error = "cfo_training_period_samples must divide fft_size so the CFO field repeats exactly.";
        }
        return false;
    }
    return true;
}

inline bool has_reserved_sync_symbol_overlap(const Config& cfg) {
    if (!cfo_training_sequence_enabled(cfg)) {
        return false;
    }
    const size_t cfo_sym = cfo_training_symbol_index(cfg);
    return cfo_sym == cfg.ofdm.pilot_symbol_pos || is_sec_sync_symbol(cfg, cfo_sym);
}

inline bool dense_sensing_stride_hits_symbol(const Config& cfg, size_t stride, size_t symbol_idx) {
    if (cfg.ofdm.num_symbols == 0 || stride == 0 || symbol_idx >= cfg.ofdm.num_symbols) {
        return false;
    }
    return (symbol_idx % std::gcd(stride, cfg.ofdm.num_symbols)) == 0;
}

inline std::string dense_sensing_stride_cfo_training_error(const Config& cfg, size_t stride,
                                                           const std::string& context) {
    if (cfg.ofdm.num_symbols == 0 || stride == 0 || !cfo_training_sequence_enabled(cfg)) {
        return {};
    }
    const size_t sym = cfo_training_symbol_index(cfg);
    if (sym < cfg.ofdm.num_symbols && dense_sensing_stride_hits_symbol(cfg, stride, sym)) {
        return context + " selects symbol " + std::to_string(sym) +
               ", which is the CFO training field. "
               "CFO training fields are not valid sensing symbols; choose a sensing_symbol_stride "
               "that does not sample pilot_symbol_pos+1.";
    }
    return {};
}

inline void validate_dense_sensing_stride(const Config& cfg, size_t stride, const std::string& context) {
    const std::string error = dense_sensing_stride_cfo_training_error(cfg, stride, context);
    if (!error.empty()) {
        throw std::runtime_error(error);
    }
}

inline std::string normalize_sensing_output_mode_string(std::string mode) {
    std::transform(mode.begin(), mode.end(), mode.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (mode.empty()) {
        return kSensingOutputModeDense;
    }
    if (mode == kSensingOutputModeDense || mode == kSensingOutputModeCompactMask) {
        return mode;
    }
    throw std::runtime_error("Invalid sensing.output_mode='" + mode +
                             "'. Supported values: dense, compact_mask.");
}

inline bool sensing_output_mode_is_compact_mask(const Config& cfg) {
    return cfg.sensing.output_mode == kSensingOutputModeCompactMask;
}

inline const char* sensing_on_wire_format_to_string(SensingOnWireFormat format) {
    switch (format) {
    case SensingOnWireFormat::ComplexFloat16:
        return kSensingOnWireFormatCf16;
    case SensingOnWireFormat::ComplexFloat32:
    default:
        return kSensingOnWireFormatCf32;
    }
}

inline std::string normalize_sensing_on_wire_format_string(std::string format) {
    std::transform(format.begin(), format.end(), format.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (format.empty()) {
        return kSensingOnWireFormatCf32;
    }
    if (format == kSensingOnWireFormatCf32 || format == kSensingOnWireFormatCf16) {
        return format;
    }
    throw std::runtime_error("Invalid sensing_on_wire_format='" + format +
                             "'. Supported values: cf32, cf16.");
}

inline SensingOnWireFormat parse_sensing_on_wire_format_string(const std::string& raw_format) {
    const std::string format = normalize_sensing_on_wire_format_string(raw_format);
    if (format == kSensingOnWireFormatCf16) {
        return SensingOnWireFormat::ComplexFloat16;
    }
    return SensingOnWireFormat::ComplexFloat32;
}

inline std::string normalize_cuda_ldpc_decoder_backend_string(std::string backend) {
    std::transform(backend.begin(), backend.end(), backend.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (backend.empty()) {
        return kCudaLdpcDecoderBackendGpu;
    }
    if (backend == kCudaLdpcDecoderBackendGpu || backend == kCudaLdpcDecoderBackendCpu) {
        return backend;
    }
    throw std::runtime_error("Invalid cuda_ldpc_decoder_backend='" + backend +
                             "'. Supported values: gpu, cpu.");
}

inline std::string normalize_cuda_precision_profile_string(std::string profile) {
    std::transform(profile.begin(), profile.end(), profile.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (profile.empty()) {
        return kCudaPrecisionProfileFp32;
    }
    if (profile == kCudaPrecisionProfileFp32 || profile == kCudaPrecisionProfileMixedFp16) {
        return profile;
    }
    throw std::runtime_error("Invalid cuda_precision_profile='" + profile +
                             "'. Supported values: fp32, mixed_fp16.");
}

inline bool cuda_precision_profile_is_mixed_fp16(const Config& cfg) {
    return cfg.cuda.cuda_precision_profile == kCudaPrecisionProfileMixedFp16;
}

inline bool cuda_ldpc_decoder_backend_is_cpu(const Config& cfg) {
    return cfg.cuda.cuda_ldpc_decoder_backend == kCudaLdpcDecoderBackendCpu;
}

inline bool cuda_ldpc_decoder_backend_is_gpu(const Config& cfg) {
    return cfg.cuda.cuda_ldpc_decoder_backend == kCudaLdpcDecoderBackendGpu;
}

inline size_t raw_fft_bin_to_shifted_index(size_t subcarrier_index, size_t fft_size) {
    const size_t half_fft = fft_size / 2;
    const size_t split = fft_size - half_fft;
    return subcarrier_index < split ? subcarrier_index + half_fft : subcarrier_index - split;
}

inline uint32_t sensing_mask_hash_from_layout(size_t num_symbols, size_t fft_size,
                                              const std::vector<int>& selected_symbols,
                                              const std::vector<size_t>& selected_symbol_offsets,
                                              const std::vector<int>& flat_subcarrier_indices) {
    uint32_t hash = 2166136261u; // FNV-1a
    auto mix_u32 = [&hash](uint32_t value) {
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= static_cast<uint8_t>((value >> shift) & 0xFFu);
            hash *= 16777619u;
        }
    };

    mix_u32(static_cast<uint32_t>(num_symbols));
    mix_u32(static_cast<uint32_t>(fft_size));
    for (size_t row = 0; row < selected_symbols.size(); ++row) {
        mix_u32(static_cast<uint32_t>(selected_symbols[row]));
        const size_t begin = selected_symbol_offsets[row];
        const size_t end = selected_symbol_offsets[row + 1];
        for (size_t idx = begin; idx < end; ++idx) {
            mix_u32(static_cast<uint32_t>(flat_subcarrier_indices[idx]));
        }
    }
    return hash;
}

inline SensingMaskLayout build_sensing_mask_layout(const Config& cfg) {
    if (cfg.ofdm.num_symbols == 0) {
        throw std::runtime_error("num_symbols=0 is invalid for sensing mask layout.");
    }
    if (cfg.ofdm.fft_size == 0) {
        throw std::runtime_error("fft_size=0 is invalid for sensing mask layout.");
    }

    SensingMaskLayout layout;
    layout.num_symbols = cfg.ofdm.num_symbols;
    layout.fft_size = cfg.ofdm.fft_size;
    layout.symbol_to_selected_rank.assign(cfg.ofdm.num_symbols, -1);

    std::vector<uint8_t> mask(cfg.ofdm.num_symbols * cfg.ofdm.fft_size, 0);
    auto flat_index = [&cfg](size_t symbol_index, size_t subcarrier_index) {
        return symbol_index * cfg.ofdm.fft_size + subcarrier_index;
    };

    for (size_t block_idx = 0; block_idx < cfg.sensing.mask_blocks.size(); ++block_idx) {
        const auto& block = cfg.sensing.mask_blocks[block_idx];
        if (block.symbol_count == 0) {
            throw std::runtime_error("mask_blocks[" + std::to_string(block_idx) +
                                     "].symbol_count must be greater than 0.");
        }
        if (block.subcarrier_count == 0) {
            throw std::runtime_error("mask_blocks[" + std::to_string(block_idx) +
                                     "].subcarrier_count must be greater than 0.");
        }
        if (block.symbol_start >= cfg.ofdm.num_symbols ||
            block.symbol_start + block.symbol_count > cfg.ofdm.num_symbols) {
            throw std::runtime_error("mask_blocks[" + std::to_string(block_idx) +
                                     "] exceeds the configured symbol range.");
        }
        if (block.subcarrier_start >= cfg.ofdm.fft_size ||
            block.subcarrier_start + block.subcarrier_count > cfg.ofdm.fft_size) {
            throw std::runtime_error("mask_blocks[" + std::to_string(block_idx) +
                                     "] exceeds the configured subcarrier range.");
        }

        for (size_t sym = block.symbol_start; sym < block.symbol_start + block.symbol_count; ++sym) {
            if (is_cfo_training_symbol(cfg, sym)) {
                throw std::runtime_error(
                    "mask_blocks[" + std::to_string(block_idx) + "] selects symbol " + std::to_string(sym) +
                    ", which is the CFO training field. CFO training fields are not valid sensing symbols.");
            }
            for (size_t sc = block.subcarrier_start; sc < block.subcarrier_start + block.subcarrier_count;
                 ++sc) {
                mask[flat_index(sym, sc)] = 1;
            }
        }
    }

    layout.selected_symbol_offsets.push_back(0);
    for (size_t sym = 0; sym < cfg.ofdm.num_symbols; ++sym) {
        size_t row_count = 0;
        for (size_t sc = 0; sc < cfg.ofdm.fft_size; ++sc) {
            if (mask[flat_index(sym, sc)] == 0) {
                continue;
            }
            if (layout.symbol_to_selected_rank[sym] < 0) {
                layout.symbol_to_selected_rank[sym] = static_cast<int>(layout.selected_symbols.size());
                layout.selected_symbols.push_back(static_cast<int>(sym));
            }
            layout.flat_subcarrier_indices.push_back(static_cast<int>(sc));
            ++row_count;
        }
        if (row_count > 0) {
            layout.selected_symbol_offsets.push_back(layout.flat_subcarrier_indices.size());
        }
    }

    layout.total_re_count = layout.flat_subcarrier_indices.size();
    if (layout.total_re_count == 0) {
        throw std::runtime_error("compact_mask mode requires sensing.mask_blocks to select at least one RE.");
    }
    layout.mask_hash =
        sensing_mask_hash_from_layout(layout.num_symbols, layout.fft_size, layout.selected_symbols,
                                      layout.selected_symbol_offsets, layout.flat_subcarrier_indices);
    return layout;
}

inline CompactSensingMaskAnalysis analyze_compact_sensing_mask(const Config& cfg) {
    CompactSensingMaskAnalysis analysis;
    if (!sensing_output_mode_is_compact_mask(cfg)) {
        return analysis;
    }

    const SensingMaskLayout layout = build_sensing_mask_layout(cfg);
    analysis.selected_symbols = layout.selected_symbols;
    analysis.selected_symbol_count = layout.selected_symbols.size();
    if (layout.empty() || layout.selected_symbols.empty()) {
        analysis.incompatibility_reason = "compact_mask does not select any sensing RE.";
        return analysis;
    }
    if (cfg.ofdm.num_symbols == 0) {
        analysis.incompatibility_reason = "num_symbols=0 is invalid for compact_mask analysis.";
        return analysis;
    }

    const size_t first_begin = layout.selected_symbol_offsets[0];
    const size_t first_end = layout.selected_symbol_offsets[1];
    analysis.common_subcarrier_indices.assign(
        layout.flat_subcarrier_indices.begin() + static_cast<std::ptrdiff_t>(first_begin),
        layout.flat_subcarrier_indices.begin() + static_cast<std::ptrdiff_t>(first_end));
    analysis.common_subcarrier_count = analysis.common_subcarrier_indices.size();
    if (analysis.common_subcarrier_count == 0) {
        analysis.incompatibility_reason =
            "compact_mask selected symbols must include at least one subcarrier.";
        return analysis;
    }

    for (size_t row = 1; row < layout.selected_symbols.size(); ++row) {
        const size_t begin = layout.selected_symbol_offsets[row];
        const size_t end = layout.selected_symbol_offsets[row + 1];
        const size_t count = end - begin;
        if (count != analysis.common_subcarrier_count) {
            analysis.incompatibility_reason =
                "Selected subcarrier count is not identical across compact_mask symbols.";
            return analysis;
        }
        for (size_t idx = 0; idx < count; ++idx) {
            if (layout.flat_subcarrier_indices[begin + idx] != analysis.common_subcarrier_indices[idx]) {
                analysis.incompatibility_reason =
                    "Selected subcarrier set is not identical across compact_mask symbols.";
                return analysis;
            }
        }
    }

    size_t expected_gap = cfg.ofdm.num_symbols;
    if (analysis.selected_symbol_count > 1) {
        const int first_gap = layout.selected_symbols[1] - layout.selected_symbols[0];
        if (first_gap <= 0) {
            analysis.incompatibility_reason = "compact_mask selected symbols must be strictly increasing.";
            return analysis;
        }
        expected_gap = static_cast<size_t>(first_gap);
    }
    if (expected_gap == 0) {
        analysis.incompatibility_reason =
            "compact_mask selected symbols must have a positive wrap-around stride.";
        return analysis;
    }

    for (size_t row = 1; row < layout.selected_symbols.size(); ++row) {
        const size_t gap =
            static_cast<size_t>(layout.selected_symbols[row] - layout.selected_symbols[row - 1]);
        if (gap != expected_gap) {
            analysis.incompatibility_reason =
                "compact_mask selected symbols are not equally spaced across the frame.";
            return analysis;
        }
    }

    const size_t wrap_gap =
        static_cast<size_t>(static_cast<int>(cfg.ofdm.num_symbols) + layout.selected_symbols.front() -
                            layout.selected_symbols.back());
    if (wrap_gap != expected_gap) {
        analysis.incompatibility_reason =
            "compact_mask selected symbols are not equally spaced when wrap-around is included.";
        return analysis;
    }

    analysis.regular_subsampling_compatible = true;
    analysis.implicit_symbol_stride = expected_gap;

    if (cfg.sensing.range_fft_size < analysis.common_subcarrier_count) {
        analysis.runtime_restriction_reason =
            "compact_mask regular sampling selects " + std::to_string(analysis.common_subcarrier_count) +
            " subcarriers, which exceeds range_fft_size=" + std::to_string(cfg.sensing.range_fft_size) + '.';
        return analysis;
    }
    if (analysis.selected_symbol_count > cfg.sensing.doppler_fft_size) {
        analysis.runtime_restriction_reason =
            "compact_mask regular sampling selects " + std::to_string(analysis.selected_symbol_count) +
            " symbols, which exceeds doppler_fft_size=" + std::to_string(cfg.sensing.doppler_fft_size) + '.';
        return analysis;
    }

    analysis.local_delay_doppler_supported = true;
    return analysis;
}

inline bool compact_mask_runtime_fft_controls_supported(const Config& cfg) {
    return analyze_compact_sensing_mask(cfg).local_delay_doppler_supported;
}

inline std::string compact_mask_runtime_fft_controls_reason(const Config& cfg) {
    return analyze_compact_sensing_mask(cfg).effective_reason();
}

inline bool backend_sensing_processing_supported(const Config& cfg) {
    if (!cfg.sensing.backend_processing_enabled) {
        return false;
    }
    if (!sensing_output_mode_is_compact_mask(cfg)) {
        return true;
    }
    return analyze_compact_sensing_mask(cfg).local_delay_doppler_supported;
}

inline std::string backend_sensing_processing_reason(const Config& cfg) {
    if (!cfg.sensing.backend_processing_enabled) {
        return "backend sensing processing disabled";
    }
    if (!sensing_output_mode_is_compact_mask(cfg)) {
        return {};
    }
    return analyze_compact_sensing_mask(cfg).effective_reason();
}

inline size_t required_sensing_range_bin_count(const Config& cfg) {
    if (!sensing_output_mode_is_compact_mask(cfg)) {
        return std::max<size_t>(cfg.ofdm.fft_size, 1);
    }
    const CompactSensingMaskAnalysis analysis = analyze_compact_sensing_mask(cfg);
    if (analysis.regular_subsampling_compatible) {
        return std::max<size_t>(analysis.common_subcarrier_count, 1);
    }
    return 0;
}

inline size_t required_sensing_doppler_symbol_count(const Config& cfg) {
    size_t required = std::max<size_t>(cfg.ofdm.sensing_symbol_num, 1);
    if (!sensing_output_mode_is_compact_mask(cfg)) {
        return required;
    }
    const CompactSensingMaskAnalysis analysis = analyze_compact_sensing_mask(cfg);
    if (analysis.regular_subsampling_compatible) {
        required = std::max(required, analysis.selected_symbol_count);
    }
    return required;
}

inline size_t resolved_sensing_view_range_bins(const Config& cfg) {
    const size_t full_range_bins = std::max<size_t>(cfg.sensing.range_fft_size, 1);
    if (cfg.sensing.view_range_bins == 0) {
        return full_range_bins;
    }
    return std::clamp(cfg.sensing.view_range_bins, size_t{1}, full_range_bins);
}

inline size_t resolved_sensing_view_doppler_bins(const Config& cfg) {
    const size_t full_doppler_bins = std::max<size_t>(cfg.sensing.doppler_fft_size, 1);
    const size_t min_doppler_bins = std::max<size_t>(required_sensing_doppler_symbol_count(cfg), 1);
    if (cfg.sensing.view_doppler_bins == 0) {
        return full_doppler_bins;
    }
    return std::clamp(cfg.sensing.view_doppler_bins, min_doppler_bins, full_doppler_bins);
}

inline void normalize_sensing_fft_sizes(Config& cfg, const char* context_name) {
    const size_t required_range = required_sensing_range_bin_count(cfg);
    if (cfg.sensing.range_fft_size == 0) {
        const size_t fallback_range =
            (required_range > 0) ? required_range : std::max<size_t>(cfg.ofdm.fft_size, 1);
        LOG_G_WARN_M(Sensing) << "range_fft_size is unset or 0. Defaulting to " << fallback_range << '.';
        cfg.sensing.range_fft_size = fallback_range;
    }
    if (required_range > 0 && cfg.sensing.range_fft_size < required_range) {
        LOG_G_WARN_M(Sensing) << "range_fft_size=" << cfg.sensing.range_fft_size
                              << " is smaller than the required sensing subcarrier count=" << required_range
                              << " for " << context_name
                              << ". Expanding range_fft_size to keep delay FFT buffers consistent.";
        cfg.sensing.range_fft_size = required_range;
    }
    if (cfg.sensing.doppler_fft_size == 0) {
        LOG_G_WARN_M(Sensing) << "doppler_fft_size=0 is invalid. Clamping to 1.";
        cfg.sensing.doppler_fft_size = 1;
    }
    if (cfg.ofdm.sensing_symbol_num == 0) {
        LOG_G_WARN_M(Sensing) << "sensing_symbol_num=0 is invalid. Clamping to 1.";
        cfg.ofdm.sensing_symbol_num = 1;
    }

    const size_t required_doppler = required_sensing_doppler_symbol_count(cfg);
    if (cfg.sensing.doppler_fft_size < required_doppler) {
        LOG_G_WARN_M(Sensing) << "doppler_fft_size=" << cfg.sensing.doppler_fft_size
                              << " is smaller than the required sensing symbol count=" << required_doppler
                              << " for " << context_name
                              << ". Expanding doppler_fft_size to keep sensing buffers consistent.";
        cfg.sensing.doppler_fft_size = required_doppler;
    }
}

inline void normalize_sensing_view_bins(Config& cfg, const char* context_name) {
    if (cfg.sensing.view_range_bins != 0 && cfg.sensing.view_range_bins > cfg.sensing.range_fft_size) {
        LOG_G_WARN_M(Sensing) << context_name << " sensing_view_range_bins=" << cfg.sensing.view_range_bins
                              << " exceeds range_fft_size=" << cfg.sensing.range_fft_size
                              << ". Clamping backend view width to the configured range FFT size.";
        cfg.sensing.view_range_bins = cfg.sensing.range_fft_size;
    }

    if (cfg.sensing.view_doppler_bins != 0) {
        const size_t min_doppler_bins = std::max<size_t>(required_sensing_doppler_symbol_count(cfg), 1);
        if (cfg.sensing.view_doppler_bins < min_doppler_bins) {
            LOG_G_WARN_M(Sensing) << context_name
                                  << " sensing_view_doppler_bins=" << cfg.sensing.view_doppler_bins
                                  << " is smaller than the required slow-time symbol count="
                                  << min_doppler_bins
                                  << ". Clamping backend view height to preserve the full sensing aperture.";
            cfg.sensing.view_doppler_bins = min_doppler_bins;
        }
        if (cfg.sensing.view_doppler_bins > cfg.sensing.doppler_fft_size) {
            LOG_G_WARN_M(Sensing) << context_name
                                  << " sensing_view_doppler_bins=" << cfg.sensing.view_doppler_bins
                                  << " exceeds doppler_fft_size=" << cfg.sensing.doppler_fft_size
                                  << ". Clamping backend view height to the configured Doppler FFT size.";
            cfg.sensing.view_doppler_bins = cfg.sensing.doppler_fft_size;
        }
    }
}

/** @brief Map occupied comb pilots and number the remaining bins in FFT order. */
inline void map_comb_pilots(DataResourceGridLayout& layout, size_t fft_size,
                            const std::vector<size_t>& pilot_positions) {
    layout.pilot_mask.assign(fft_size, 0);
    for (auto pos : pilot_positions) {
        if (pos < fft_size) {
            layout.pilot_mask[pos] = 1;
        }
    }

    layout.subcarrier_to_non_pilot_index.assign(fft_size, -1);
    layout.non_pilot_subcarrier_indices.reserve(fft_size);
    for (size_t k = 0; k < fft_size; ++k) {
        if (layout.pilot_mask[k] != 0) {
            continue;
        }
        layout.subcarrier_to_non_pilot_index[k] =
            static_cast<int>(layout.non_pilot_subcarrier_indices.size());
        layout.non_pilot_subcarrier_indices.push_back(static_cast<int>(k));
    }
    layout.num_non_pilot_subcarriers = layout.non_pilot_subcarrier_indices.size();
}

/** @brief Dense uplink payload after the ZC symbol, excluding the comb pilots. */
inline DataResourceGridLayout build_data_resource_grid_layout(const UplinkFrameLayout& frame) {
    if (frame.num_symbols < 2)
        throw std::invalid_argument("Uplink requires a reference and a data symbol");
    DataResourceGridLayout layout;
    layout.num_symbols = frame.num_symbols;
    layout.fft_size = frame.fft_size;
    layout.pilot_symbol_pos = frame.pilot_symbol_pos;
    map_comb_pilots(layout, frame.fft_size, frame.pilot_positions);
    layout.data_symbol_count = frame.num_symbols - 1;
    layout.actual_symbol_to_data_symbol.resize(frame.num_symbols);
    layout.data_symbol_to_actual_symbol.resize(layout.data_symbol_count);
    std::iota(layout.actual_symbol_to_data_symbol.begin(), layout.actual_symbol_to_data_symbol.end(), -1);
    std::iota(layout.data_symbol_to_actual_symbol.begin(), layout.data_symbol_to_actual_symbol.end(), 1);
    layout.midframe_pilot_symbol_mask.assign(frame.num_symbols, 0);
    layout.midframe_pilot_symbol_to_rank.assign(frame.num_symbols, -1);
    layout.non_pilot_re_count = layout.payload_re_count =
        layout.num_non_pilot_subcarriers * layout.data_symbol_count;
    layout.payload_rank.resize(layout.payload_re_count);
    std::iota(layout.payload_rank.begin(), layout.payload_rank.end(), 0);
    layout.payload_mask.assign(layout.payload_re_count, 1);
    layout.sensing_pilot_mask.assign(layout.payload_re_count, 0);
    for (size_t i = 0; i <= layout.data_symbol_count; ++i)
        layout.non_pilot_offsets.push_back(i * layout.num_non_pilot_subcarriers);
    layout.payload_offsets = layout.non_pilot_offsets;
    return layout;
}

inline DataResourceGridLayout build_data_resource_grid_layout(const Config& cfg, bool log_warnings = false) {
    if (cfg.ofdm.num_symbols == 0) {
        throw std::runtime_error("num_symbols=0 is invalid for data-resource layout.");
    }
    if (cfg.ofdm.pilot_symbol_pos >= cfg.ofdm.num_symbols) {
        throw std::runtime_error("pilot_symbol_pos=" + std::to_string(cfg.ofdm.pilot_symbol_pos) +
                                 " is out of range for num_symbols=" + std::to_string(cfg.ofdm.num_symbols) +
                                 '.');
    }
    if (sec_sync_symbol_enabled(cfg)) {
        if (cfg.ofdm.num_symbols < 2) {
            throw std::runtime_error("enable_sec_sync_symbol requires num_symbols >= 2.");
        }
        if (cfg.ofdm.pilot_symbol_pos == 0) {
            throw std::runtime_error(
                "enable_sec_sync_symbol requires pilot_symbol_pos >= 1 so pilot_symbol_pos-1 can hold "
                "the second sync symbol.");
        }
    }
    if (cfo_training_sequence_enabled(cfg)) {
        if (cfg.ofdm.pilot_symbol_pos + 1 >= cfg.ofdm.num_symbols) {
            throw std::runtime_error(
                "enable_cfo_training_sequence requires pilot_symbol_pos+1 to be inside the frame.");
        }
        std::string cfo_period_error;
        if (!validate_cfo_training_period(cfg, &cfo_period_error)) {
            throw std::runtime_error(cfo_period_error);
        }
        if (has_reserved_sync_symbol_overlap(cfg)) {
            throw std::runtime_error("enable_cfo_training_sequence overlaps another reserved sync symbol.");
        }
    }

    DataResourceGridLayout layout;
    layout.num_symbols = cfg.ofdm.num_symbols;
    layout.fft_size = cfg.ofdm.fft_size;
    layout.pilot_symbol_pos = cfg.ofdm.pilot_symbol_pos;
    const DuplexFrameLayout duplex_layout = build_duplex_frame_layout(cfg);
    layout.midframe_pilot_symbol_mask.assign(cfg.ofdm.num_symbols, 0);
    layout.midframe_pilot_symbol_to_rank.assign(cfg.ofdm.num_symbols, -1);
    for (auto sym : cfg.ofdm.midframe_pilot_symbols) {
        if (sym >= cfg.ofdm.num_symbols) {
            if (log_warnings) {
                LOG_G_WARN_M(Config) << "Ignoring midframe_pilot_symbols entry " << sym
                                     << " outside num_symbols=" << cfg.ofdm.num_symbols << '.';
            }
            continue;
        }
        if (!duplex_layout.is_downlink(sym)) {
            if (log_warnings) {
                LOG_G_WARN_M(Config) << "Ignoring midframe_pilot_symbols entry " << sym
                                     << " because it falls inside a TDD uplink/guard symbol.";
            }
            continue;
        }
        if (is_reserved_sync_symbol(cfg, sym)) {
            if (log_warnings) {
                LOG_G_WARN_M(Config) << "Ignoring midframe_pilot_symbols entry " << sym
                                     << " because it overlaps a reserved sync symbol.";
            }
            continue;
        }
        if (layout.midframe_pilot_symbol_mask[sym] != 0) {
            continue;
        }
        layout.midframe_pilot_symbol_to_rank[sym] = static_cast<int>(layout.midframe_pilot_symbols.size());
        layout.midframe_pilot_symbols.push_back(static_cast<int>(sym));
        layout.midframe_pilot_symbol_mask[sym] = 1;
    }
    layout.midframe_pilot_symbol_count = layout.midframe_pilot_symbols.size();
    size_t downlink_symbol_count = 0;
    size_t reserved_downlink_symbol_count = 0;
    for (size_t sym = 0; sym < cfg.ofdm.num_symbols; ++sym) {
        if (!duplex_layout.is_downlink(sym)) {
            continue;
        }
        ++downlink_symbol_count;
        if (is_reserved_sync_symbol(cfg, sym)) {
            ++reserved_downlink_symbol_count;
        }
    }
    if (reserved_downlink_symbol_count + layout.midframe_pilot_symbol_count > downlink_symbol_count) {
        throw std::runtime_error(
            "Reserved sync/training symbols plus midframe_pilot_symbols exceed downlink symbols.");
    }

    map_comb_pilots(layout, cfg.ofdm.fft_size, cfg.ofdm.pilot_positions);
    layout.data_symbol_to_actual_symbol.reserve(downlink_symbol_count);
    layout.actual_symbol_to_data_symbol.assign(cfg.ofdm.num_symbols, -1);
    for (size_t sym = 0; sym < cfg.ofdm.num_symbols; ++sym) {
        if (!duplex_layout.is_downlink(sym) || is_reserved_sync_symbol(cfg, sym) ||
            layout.midframe_pilot_symbol_mask[sym] != 0) {
            continue;
        }
        layout.actual_symbol_to_data_symbol[sym] =
            static_cast<int>(layout.data_symbol_to_actual_symbol.size());
        layout.data_symbol_to_actual_symbol.push_back(static_cast<int>(sym));
    }
    layout.data_symbol_count = layout.data_symbol_to_actual_symbol.size();
    layout.non_pilot_re_count = layout.data_symbol_count * layout.num_non_pilot_subcarriers;

    layout.payload_mask.assign(layout.non_pilot_re_count,
                               cfg.resource_preview.data_resource_blocks_configured ? 0 : 1);
    layout.sensing_pilot_mask.assign(layout.non_pilot_re_count, 0);
    layout.payload_rank.assign(layout.non_pilot_re_count, -1);
    layout.non_pilot_offsets.resize(layout.data_symbol_count + 1, 0);
    layout.payload_offsets.resize(layout.data_symbol_count + 1, 0);
    for (size_t data_sym = 0; data_sym <= layout.data_symbol_count; ++data_sym) {
        layout.non_pilot_offsets[data_sym] = data_sym * layout.num_non_pilot_subcarriers;
    }

    size_t stripped_reserved_symbol_re = 0;
    size_t stripped_non_downlink_symbol_re = 0;
    size_t stripped_pilot_re = 0;
    size_t payload_sensing_pilot_overlap_re = 0;
    if (cfg.resource_preview.data_resource_blocks_configured) {
        for (size_t block_idx = 0; block_idx < cfg.resource_preview.data_resource_blocks.size();
             ++block_idx) {
            const auto& block = cfg.resource_preview.data_resource_blocks[block_idx];
            if (block.symbol_count == 0) {
                throw std::runtime_error("data_resource_blocks[" + std::to_string(block_idx) +
                                         "].symbol_count must be greater than 0.");
            }
            if (block.subcarrier_count == 0) {
                throw std::runtime_error("data_resource_blocks[" + std::to_string(block_idx) +
                                         "].subcarrier_count must be greater than 0.");
            }
            if (block.symbol_start >= cfg.ofdm.num_symbols ||
                block.symbol_start + block.symbol_count > cfg.ofdm.num_symbols) {
                throw std::runtime_error("data_resource_blocks[" + std::to_string(block_idx) +
                                         "] exceeds the configured symbol range.");
            }
            if (block.subcarrier_start >= cfg.ofdm.fft_size ||
                block.subcarrier_start + block.subcarrier_count > cfg.ofdm.fft_size) {
                throw std::runtime_error("data_resource_blocks[" + std::to_string(block_idx) +
                                         "] exceeds the configured subcarrier range.");
            }

            for (size_t sym = block.symbol_start; sym < block.symbol_start + block.symbol_count; ++sym) {
                if (!duplex_layout.is_downlink(sym)) {
                    stripped_non_downlink_symbol_re += block.subcarrier_count;
                    continue;
                }
                // Reserved sync and mid-frame pilot symbols keep their dedicated
                // content, so resource blocks never claim RE from those symbols.
                if (is_reserved_sync_symbol(cfg, sym) || layout.midframe_pilot_symbol_mask[sym] != 0) {
                    if (block.kind == DataResourceBlockKind::SensingPilot &&
                        is_cfo_training_symbol(cfg, sym)) {
                        throw std::runtime_error(
                            "data_resource_blocks[" + std::to_string(block_idx) + "] selects symbol " +
                            std::to_string(sym) +
                            " as sensing_pilot, but that symbol is the CFO training field. "
                            "CFO training fields are not valid sensing symbols.");
                    }
                    if (block.kind == DataResourceBlockKind::Payload) {
                        stripped_reserved_symbol_re += block.subcarrier_count;
                    }
                    continue;
                }
                const int data_sym = layout.actual_symbol_to_data_symbol[sym];
                if (data_sym < 0) {
                    throw std::runtime_error("Invalid internal data-symbol mapping while building layout.");
                }
                const size_t base = layout.non_pilot_offsets[static_cast<size_t>(data_sym)];
                for (size_t sc = block.subcarrier_start; sc < block.subcarrier_start + block.subcarrier_count;
                     ++sc) {
                    // Pilot RE always keep the known pilot sequence, regardless of block kind.
                    if (layout.pilot_mask[sc] != 0) {
                        ++stripped_pilot_re;
                        continue;
                    }
                    const int non_pilot_idx = layout.subcarrier_to_non_pilot_index[sc];
                    if (non_pilot_idx < 0) {
                        continue;
                    }
                    const size_t flat_idx = base + static_cast<size_t>(non_pilot_idx);
                    if (block.kind == DataResourceBlockKind::SensingPilot) {
                        layout.sensing_pilot_mask[flat_idx] = 1;
                    } else {
                        layout.payload_mask[flat_idx] = 1;
                    }
                }
            }
        }
    }

    for (size_t flat_idx = 0; flat_idx < layout.non_pilot_re_count; ++flat_idx) {
        if (layout.sensing_pilot_mask[flat_idx] == 0) {
            continue;
        }
        if (layout.payload_mask[flat_idx] != 0) {
            ++payload_sensing_pilot_overlap_re;
            layout.payload_mask[flat_idx] = 0;
        }
        ++layout.sensing_pilot_re_count;
    }

    size_t payload_rank = 0;
    for (size_t data_sym = 0; data_sym < layout.data_symbol_count; ++data_sym) {
        const size_t base = layout.non_pilot_offsets[data_sym];
        for (size_t sc_idx = 0; sc_idx < layout.num_non_pilot_subcarriers; ++sc_idx) {
            const size_t flat_idx = base + sc_idx;
            if (layout.payload_mask[flat_idx] == 0) {
                continue;
            }
            layout.payload_rank[flat_idx] = static_cast<int>(payload_rank++);
        }
        layout.payload_offsets[data_sym + 1] = payload_rank;
    }
    layout.payload_re_count = payload_rank;

    if (log_warnings && cfg.resource_preview.data_resource_blocks_configured &&
        (stripped_reserved_symbol_re > 0 || stripped_non_downlink_symbol_re > 0 || stripped_pilot_re > 0)) {
        LOG_G_WARN_M(Config) << "data_resource_blocks overlap stripped " << stripped_reserved_symbol_re
                             << " sync/mid-frame-pilot symbol RE, " << stripped_non_downlink_symbol_re
                             << " TDD uplink/guard symbol RE, and " << stripped_pilot_re
                             << " pilot RE. reserved sync symbols, pilot_positions, and "
                                "midframe_pilot_symbols take precedence.";
    }
    if (log_warnings && payload_sensing_pilot_overlap_re > 0) {
        LOG_G_WARN_M(Sensing)
            << "data_resource_blocks contain " << payload_sensing_pilot_overlap_re
            << " RE selected as both payload and sensing_pilot. sensing_pilot takes precedence.";
    }

    return layout;
}

inline void finalize_data_resource_grid_config(Config& cfg, const char* role_name) {
    const DataResourceGridLayout layout = build_data_resource_grid_layout(cfg, true);
    cfg.resource_preview.payload_re_count = layout.payload_re_count;
    cfg.resource_preview.non_pilot_re_count = layout.non_pilot_re_count;
    if (cfg.measurement.measurement_enable && cfg.resource_preview.payload_re_count == 0) {
        throw std::runtime_error(
            std::string(role_name) +
            " measurement_enable requires at least one payload RE. "
            "Omit data_resource_blocks for full payload coverage or configure a non-empty payload grid.");
    }
}

inline void finalize_sensing_mask_config(Config& cfg, const char* role_name) {
    cfg.sensing.output_mode = normalize_sensing_output_mode_string(cfg.sensing.output_mode);
    if (!sensing_output_mode_is_compact_mask(cfg)) {
        validate_dense_sensing_stride(cfg, cfg.sensing.symbol_stride,
                                      std::string(role_name) + " dense sensing stride");
        if (cfg.sensing.backend_processing_enabled && !backend_sensing_processing_supported(cfg)) {
            LOG_G_WARN_M(Sensing)
                << role_name
                << " requested sensing.backend_processing_enabled=1, but the current sensing mode "
                << "cannot provide dense backend RD output. Falling back to viewer-local processing.";
            cfg.sensing.backend_processing_enabled = false;
        }
        return;
    }
    const SensingMaskLayout layout = build_sensing_mask_layout(cfg);
    if (layout.empty()) {
        throw std::runtime_error(std::string(role_name) +
                                 " compact_mask mode requires a non-empty sensing.mask_blocks selection.");
    }
    if (cfg.sensing.backend_processing_enabled && !backend_sensing_processing_supported(cfg)) {
        LOG_G_WARN_M(Sensing)
            << role_name
            << " requested sensing.backend_processing_enabled=1 in compact_mask mode, but the mask "
            << "is not regular local-DD compatible: " << backend_sensing_processing_reason(cfg)
            << ". Falling back to viewer-local processing.";
        cfg.sensing.backend_processing_enabled = false;
    }
}

/**
 * @brief True when the radio I/O backend is the channel simulator (no USRP).
 */
inline bool radio_is_sim(const Config& cfg) {
    return cfg.radio.radio_backend == "sim";
}

#endif // OPENISAC_CONFIG_FRAMELAYOUT_HPP
