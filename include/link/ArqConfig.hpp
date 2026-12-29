#ifndef OPENISAC_LINK_ARQCONFIG_HPP
#define OPENISAC_LINK_ARQCONFIG_HPP

#include <cstdint>
#include <limits>

// ARQ sequence comparisons use signed 16-bit distance. The active window must
// remain below half of the uint16_t sequence space to keep ordering unambiguous.
inline constexpr int kMaxArqWindowPackets = std::numeric_limits<int16_t>::max();

/** @brief Parameters for one direction of a selective-repeat link. */
struct ArqConfig {
    bool arq_enabled = false;
    bool arq_ordered_delivery = false;
    int arq_window_packets = 256;        // Default 256; protocol range [1, 32767]
    int arq_ack_bitmap_bits = 64;        // fixed 64 for first pass
    int arq_retransmit_timeout_ms = 100; // RTO in ms; 0 => default RTO
    int arq_max_retries = 5;             // 0 = unlimited within window
    int arq_feedback_interval_ms = 10;   // min interval between ACK feedback packets
};

#endif // OPENISAC_LINK_ARQCONFIG_HPP
