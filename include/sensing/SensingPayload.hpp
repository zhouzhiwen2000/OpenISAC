#ifndef OPENISAC_SENSING_SENSINGPAYLOAD_HPP
#define OPENISAC_SENSING_SENSINGPAYLOAD_HPP

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#include <arpa/inet.h>
#include "AlignedVector.hpp"
#include "SensingWireFormat.hpp"

inline size_t sensing_on_wire_complex_bytes(SensingOnWireFormat format) {
    switch (format) {
    case SensingOnWireFormat::ComplexFloat16:
        return sizeof(uint16_t) * 2u;
    case SensingOnWireFormat::ComplexFloat32:
    default:
        return sizeof(std::complex<float>);
    }
}

inline uint16_t float32_to_half_ieee_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exponent = (bits >> 23) & 0xFFu;
    uint32_t mantissa = bits & 0x7FFFFFu;

    if (exponent == 0xFFu) {
        if (mantissa != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    if (exponent == 0) {
        return static_cast<uint16_t>(sign);
    }

    int32_t half_exponent = static_cast<int32_t>(exponent) - 127 + 15;
    if (half_exponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (half_exponent <= 0) {
        if (half_exponent < -10) {
            return static_cast<uint16_t>(sign);
        }
        mantissa |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - half_exponent);
        uint32_t rounded = mantissa >> shift;
        const uint32_t round_bit = 1u << (shift - 1);
        if ((mantissa & round_bit) && (((mantissa & (round_bit - 1u)) != 0u) || (rounded & 0x1u))) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }

    mantissa += 0x1000u;
    if (mantissa & 0x800000u) {
        mantissa = 0;
        ++half_exponent;
        if (half_exponent >= 31) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }

    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(half_exponent) << 10) | (mantissa >> 13));
}

inline uint64_t host_to_network_u64(uint64_t value) {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    return __builtin_bswap64(value);
#else
    return value;
#endif
}

#pragma pack(push, 1)
struct CompactSensingFrameHeader {
    uint32_t magic_version = 0;
    uint32_t mask_hash = 0;
    uint32_t re_count = 0;
    uint64_t frame_start_symbol_index = 0;
};
#pragma pack(pop)

static_assert(sizeof(CompactSensingFrameHeader) == 20, "CompactSensingFrameHeader size mismatch");
inline constexpr uint32_t kCompactSensingMagicVersion = 0x43534D31u; // "CSM1"

#pragma pack(push, 1)
struct AggregatedSensingFrameHeader {
    uint32_t magic_version = 0;
    uint32_t channel_count = 0;
    uint32_t channel_payload_bytes = 0;
    uint32_t channel_mask = 0;
    uint64_t frame_start_symbol_index = 0;
};
#pragma pack(pop)

static_assert(sizeof(AggregatedSensingFrameHeader) == 24, "AggregatedSensingFrameHeader size mismatch");
inline constexpr uint32_t kAggregatedSensingMagicVersion = 0x41534731u; // "ASG1"

#pragma pack(push, 1)
struct AggregatedSensingMetadataHeader {
    char magic[4];
    uint32_t channel_count = 0;
    uint32_t channel_mask = 0;
    uint32_t reserved = 0;
    uint64_t frame_start_symbol_index = 0;
};
#pragma pack(pop)

static_assert(sizeof(AggregatedSensingMetadataHeader) == 24, "AggregatedSensingMetadataHeader size mismatch");
inline constexpr char kAggregatedSensingMetadataMagic[4] = {'A', 'S', 'M', '1'};

/** @brief Payload representation before transport framing. */
enum class SensingPayloadFormat { Dense, CompactMask };

/** @brief Owned or externally backed samples with an optional metadata sidecar. */
struct SensingOutputFrame {
    AlignedVector data;
    std::shared_ptr<const void> owner;
    const std::complex<float>* external_data = nullptr;
    size_t external_size = 0;
    uint64_t first_symbol_index = 0; // OFDM symbol index before sparse sampling
    SensingPayloadFormat format = SensingPayloadFormat::Dense;
    uint32_t mask_hash = 0;
    std::vector<uint8_t> metadata;

    /** @brief Preserve a delayed payload without pinning its producer's reusable slot. */
    void detach_external() {
        if (!owner)
            return;
        if (external_data && external_size)
            data.assign(external_data, external_data + external_size);
        external_data = nullptr;
        external_size = 0;
        owner.reset();
    }
};

namespace sensing_wire {
inline size_t sample_count(const SensingOutputFrame& frame_data) {
    if (frame_data.external_data != nullptr && frame_data.external_size > 0) {
        return frame_data.external_size;
    }
    return frame_data.data.size();
}

inline const std::complex<float>* sample_data(const SensingOutputFrame& frame_data) {
    if (frame_data.external_data != nullptr && frame_data.external_size > 0) {
        return frame_data.external_data;
    }
    return frame_data.data.data();
}

/** @brief Size of one channel including the optional mask header. */
inline size_t payload_bytes(const SensingOutputFrame& frame_data, SensingOnWireFormat format) {
    const size_t complex_bytes = sample_count(frame_data) * sensing_on_wire_complex_bytes(format);
    if (frame_data.format == SensingPayloadFormat::CompactMask) {
        return sizeof(CompactSensingFrameHeader) + complex_bytes;
    }
    return complex_bytes;
}

/** @brief Append one channel without changing byte order of complex components. */
inline void append_payload(std::vector<uint8_t>& packet, const SensingOutputFrame& frame_data,
                           SensingOnWireFormat format) {
    const auto* payload_data = sample_data(frame_data);
    const size_t payload_complex_count = sample_count(frame_data);
    if (frame_data.format == SensingPayloadFormat::CompactMask) {
        CompactSensingFrameHeader compact_header{};
        compact_header.magic_version = htonl(kCompactSensingMagicVersion);
        compact_header.mask_hash = htonl(frame_data.mask_hash);
        compact_header.re_count = htonl(static_cast<uint32_t>(payload_complex_count));
        compact_header.frame_start_symbol_index = host_to_network_u64(frame_data.first_symbol_index);
        const auto* header_bytes = reinterpret_cast<const uint8_t*>(&compact_header);
        packet.insert(packet.end(), header_bytes, header_bytes + sizeof(compact_header));
    }
    if (!payload_complex_count)
        return;
    if (format == SensingOnWireFormat::ComplexFloat16) {
        const size_t start = packet.size();
        packet.resize(start + payload_complex_count * sensing_on_wire_complex_bytes(format));
        auto* dst = packet.data() + static_cast<std::ptrdiff_t>(start);
        for (size_t i = 0; i < payload_complex_count; ++i) {
            const uint16_t re_bits = float32_to_half_ieee_bits(payload_data[i].real());
            const uint16_t im_bits = float32_to_half_ieee_bits(payload_data[i].imag());
            std::memcpy(dst + i * 4, &re_bits, sizeof(re_bits));
            std::memcpy(dst + i * 4 + sizeof(re_bits), &im_bits, sizeof(im_bits));
        }
        return;
    }
    const auto* raw_bytes = reinterpret_cast<const uint8_t*>(payload_data);
    packet.insert(packet.end(), raw_bytes, raw_bytes + payload_complex_count * sizeof(std::complex<float>));
}

/** @brief Append an ASG1 header in network byte order. */
inline void append_aggregate_header(std::vector<uint8_t>& payload, size_t channel_count,
                                    size_t channel_payload_bytes, uint32_t mask,
                                    uint64_t frame_start_symbol_index) {
    AggregatedSensingFrameHeader aggregate_header{};
    aggregate_header.magic_version = htonl(kAggregatedSensingMagicVersion);
    aggregate_header.channel_count = htonl(static_cast<uint32_t>(channel_count));
    aggregate_header.channel_payload_bytes = htonl(static_cast<uint32_t>(channel_payload_bytes));
    aggregate_header.channel_mask = htonl(mask);
    aggregate_header.frame_start_symbol_index = host_to_network_u64(frame_start_symbol_index);
    const auto* header_bytes = reinterpret_cast<const uint8_t*>(&aggregate_header);
    payload.insert(payload.end(), header_bytes, header_bytes + sizeof(aggregate_header));
}
/** @brief Build an ASM1 sidecar in native byte order when every channel has metadata. */
inline std::vector<uint8_t> aggregate_metadata(const std::vector<SensingOutputFrame>& frames, uint32_t mask,
                                               uint64_t frame_start_symbol_index) {
    std::vector<uint8_t> metadata_payload;
    const size_t channel_count = frames.size();
    if (frames.empty())
        return {};
    size_t total = sizeof(AggregatedSensingMetadataHeader);
    for (const auto& frame : frames) {
        if (frame.metadata.empty())
            return {};
        total += frame.metadata.size();
    }
    metadata_payload.reserve(total);
    AggregatedSensingMetadataHeader metadata_header{};
    std::memcpy(metadata_header.magic, kAggregatedSensingMetadataMagic, sizeof(metadata_header.magic));
    metadata_header.channel_count = static_cast<uint32_t>(channel_count);
    metadata_header.channel_mask = mask;
    metadata_header.reserved = 0;
    metadata_header.frame_start_symbol_index = frame_start_symbol_index;
    const auto* metadata_header_bytes = reinterpret_cast<const uint8_t*>(&metadata_header);
    metadata_payload.insert(metadata_payload.end(), metadata_header_bytes,
                            metadata_header_bytes + sizeof(metadata_header));

    for (size_t i = 0; i < channel_count; ++i) {
        metadata_payload.insert(metadata_payload.end(), frames[i].metadata.begin(), frames[i].metadata.end());
    }

    return metadata_payload;
}
} // namespace sensing_wire

#endif // OPENISAC_SENSING_SENSINGPAYLOAD_HPP
