#ifndef OPENISAC_LINK_DOWNLINKENCODER_HPP
#define OPENISAC_LINK_DOWNLINKENCODER_HPP

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include "AirFrameClock.hpp"
#include "AsyncLogger.hpp"
#include "CpuPayloadMapping.hpp"

struct EncodePacketProfile {
    double header_encode_us{0.0};
    double payload_encode_us{0.0};
    double enqueue_us{0.0};
};

/** @brief Check a payload before consuming a sequence number or taking a pooled packet. */
inline size_t downlink_packet_symbols(const CpuPayloadMapping& mapping, size_t payload_len,
                                      size_t raw_capacity) {
    if (!LdpcPacketFraming::payload_len_fits(payload_len)) {
        static std::atomic<uint64_t> dropped_oversize_count{0};
        const uint64_t dropped = dropped_oversize_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (dropped <= 20 || (dropped % 100) == 0) {
            LOG_G_WARN_M(Mod) << "Dropping UDP payload because mini-header supports at most "
                              << LdpcPacketFraming::max_payload_bytes()
                              << " bytes per packet: payload_bytes=" << payload_len
                              << ", dropped_packets=" << dropped;
        }
        return 0;
    }

    const size_t packet_qpsk_symbols = mapping.packet_symbols(payload_len);
    // Capacity is after per-frame Identity SIB reservation.
    const size_t effective_re =
        AirFrameClock::effective_payload_re_count(raw_capacity, LdpcPacketFraming::kIdentityControlSymbols);
    if (packet_qpsk_symbols > effective_re) {
        static std::atomic<uint64_t> dropped_capacity_count{0};
        const uint64_t dropped = dropped_capacity_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (dropped <= 20 || (dropped % 100) == 0) {
            LOG_G_WARN_M(Mod) << "Dropping UDP payload because one unified LDPC packet exceeds effective "
                                 "payload RE capacity: "
                              << "payload_bytes=" << payload_len << ", qpsk_syms=" << packet_qpsk_symbols
                              << ", effective_capacity=" << effective_re
                              << " (raw_payload_re=" << raw_capacity
                              << ", identity_sib=" << LdpcPacketFraming::kIdentityControlSymbols << ")"
                              << ", dropped_packets=" << dropped;
        }
        return 0;
    }
    return packet_qpsk_symbols;
}

/** @brief Write a checked mini-header and payload into the caller's reusable symbol buffer. */
inline void encode_downlink_packet(CpuPayloadEncoder& encoder, const uint8_t* payload_data,
                                   size_t payload_len, uint16_t frame_seq, uint8_t header_flags,
                                   size_t packet_qpsk_symbols, AlignedIntVector& packet,
                                   EncodePacketProfile& profile,
                                   std::chrono::high_resolution_clock::time_point prof_step_start) {
    using ProfileClock = std::chrono::high_resolution_clock;
    packet.clear();
    packet.resize(LdpcPacketFraming::kControlSymbols);
    const LdpcMiniHeader mini_header{
        encoder.mapping.profile.version(),
        header_flags,
        static_cast<uint16_t>(payload_len),
        encoder.mapping.profile.block_field(payload_len),
        frame_seq,
    };
    LdpcPacketFraming::write_control_qpsk(mini_header, packet.data());
    auto prof_step_end = ProfileClock::now();
    profile.header_encode_us =
        std::chrono::duration<double, std::micro>(prof_step_end - prof_step_start).count();

    prof_step_start = ProfileClock::now();
    packet.reserve(packet_qpsk_symbols);
    encoder.append(payload_data, payload_len, packet);
    prof_step_end = ProfileClock::now();
    profile.payload_encode_us =
        std::chrono::duration<double, std::micro>(prof_step_end - prof_step_start).count();
}

#endif // OPENISAC_LINK_DOWNLINKENCODER_HPP
