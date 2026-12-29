#ifndef OPENISAC_LINK_MEASUREMENTPAYLOAD_HPP
#define OPENISAC_LINK_MEASUREMENTPAYLOAD_HPP

#include <cstring>
#include "config/Config.hpp"

struct MeasurementPayloadMetadata {
    uint32_t epoch_id = 0;
    uint32_t seq_in_epoch = 0;
    uint32_t packets_per_point = 0;
    uint32_t payload_bytes = 0;
    uint32_t prbs_seed = 0;
    int32_t tx_gain_x10 = 0;
};

struct MeasurementCompareResult {
    uint64_t compared_bits = 0;
    uint64_t bit_errors = 0;
    bool exact_match = false;
};

inline constexpr size_t measurement_payload_header_size() {
    return 32;
}

inline bool measurement_mode_enabled(const Config& cfg) {
    return cfg.measurement.measurement_enable && cfg.measurement.measurement_mode == "internal_prbs";
}

inline uint32_t measurement_effective_prbs_seed(uint32_t base_seed, uint32_t epoch_id,
                                                uint32_t seq_in_epoch) {
    uint32_t state = base_seed ^ 0x9E3779B9u;
    state ^= epoch_id * 0x85EBCA6Bu;
    state ^= seq_in_epoch * 0xC2B2AE35u;
    if (state == 0) {
        state = 0xA341316Cu;
    }
    return state;
}

inline uint32_t measurement_prbs_next(uint32_t state) {
    if (state == 0) {
        state = 0xA341316Cu;
    }
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state ? state : 0xA341316Cu;
}

inline void measurement_store_u32_le(uint8_t* dst, uint32_t value) {
    dst[0] = static_cast<uint8_t>(value & 0xFFu);
    dst[1] = static_cast<uint8_t>((value >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((value >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((value >> 24) & 0xFFu);
}

inline uint32_t measurement_load_u32_le(const uint8_t* src) {
    return static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) | (static_cast<uint32_t>(src[3]) << 24);
}

inline bool build_measurement_payload(std::vector<uint8_t>& payload, const MeasurementPayloadMetadata& meta) {
    constexpr size_t kHeaderSize = measurement_payload_header_size();
    constexpr uint8_t kVersion = 1;
    if (meta.payload_bytes < kHeaderSize) {
        return false;
    }

    payload.resize(meta.payload_bytes, 0);
    payload[0] = 'M';
    payload[1] = 'S';
    payload[2] = 'M';
    payload[3] = 'T';
    payload[4] = kVersion;
    payload[5] = 0;
    payload[6] = 0;
    payload[7] = 0;
    measurement_store_u32_le(payload.data() + 8, meta.epoch_id);
    measurement_store_u32_le(payload.data() + 12, meta.seq_in_epoch);
    measurement_store_u32_le(payload.data() + 16, meta.packets_per_point);
    measurement_store_u32_le(payload.data() + 20, meta.payload_bytes);
    measurement_store_u32_le(payload.data() + 24, meta.prbs_seed);
    measurement_store_u32_le(payload.data() + 28, static_cast<uint32_t>(meta.tx_gain_x10));

    uint32_t prbs_state = measurement_effective_prbs_seed(meta.prbs_seed, meta.epoch_id, meta.seq_in_epoch);
    for (size_t i = kHeaderSize; i < payload.size(); ++i) {
        prbs_state = measurement_prbs_next(prbs_state);
        payload[i] = static_cast<uint8_t>(prbs_state & 0xFFu);
    }
    return true;
}

inline bool parse_measurement_payload(const uint8_t* payload, size_t payload_size,
                                      MeasurementPayloadMetadata& meta) {
    constexpr size_t kHeaderSize = measurement_payload_header_size();
    constexpr uint8_t kVersion = 1;
    if (payload == nullptr || payload_size < kHeaderSize) {
        return false;
    }
    if (payload[0] != 'M' || payload[1] != 'S' || payload[2] != 'M' || payload[3] != 'T') {
        return false;
    }
    if (payload[4] != kVersion) {
        return false;
    }

    meta.epoch_id = measurement_load_u32_le(payload + 8);
    meta.seq_in_epoch = measurement_load_u32_le(payload + 12);
    meta.packets_per_point = measurement_load_u32_le(payload + 16);
    meta.payload_bytes = measurement_load_u32_le(payload + 20);
    meta.prbs_seed = measurement_load_u32_le(payload + 24);
    meta.tx_gain_x10 = static_cast<int32_t>(measurement_load_u32_le(payload + 28));
    if (meta.payload_bytes != payload_size || meta.payload_bytes < kHeaderSize) {
        return false;
    }
    return true;
}

inline MeasurementCompareResult compare_measurement_payload(const std::vector<uint8_t>& expected,
                                                            const uint8_t* actual, size_t payload_size) {
    MeasurementCompareResult result;
    if (actual == nullptr || expected.size() != payload_size) {
        return result;
    }
    result.compared_bits = static_cast<uint64_t>(payload_size) * 8u;
    uint64_t bit_errors = 0;
    for (size_t i = 0; i < payload_size; ++i) {
        const uint8_t diff = static_cast<uint8_t>(expected[i] ^ actual[i]);
        bit_errors += static_cast<uint64_t>(__builtin_popcount(static_cast<unsigned int>(diff)));
    }
    result.bit_errors = bit_errors;
    result.exact_match = (bit_errors == 0);
    return result;
}

#endif // OPENISAC_LINK_MEASUREMENTPAYLOAD_HPP
