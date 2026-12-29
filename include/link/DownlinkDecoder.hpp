#ifndef OPENISAC_LINK_DOWNLINKDECODER_HPP
#define OPENISAC_LINK_DOWNLINKDECODER_HPP

#include <cstddef>
#include <cstdint>
#include <vector>
#include "AirFrameClock.hpp"
#include "AsyncLogger.hpp"
#include "CpuPayloadMapping.hpp"
#include "LdpcPacketBatch.hpp"

struct CpuLdpcPacketRef {
    LdpcMiniHeader mini_header{};
    size_t payload_offset = 0; // into CpuLdpcResult::payload_bytes
    size_t payload_len = 0;
};

struct CpuLdpcResult {
    uint64_t generation = 0;
    bool dropped = false;
    int64_t rx_enqueue_time_ns = 0;
    int64_t process_dequeue_time_ns = 0;
    int64_t demod_done_time_ns = 0;
    AirFrameIdentity identity;
    std::vector<CpuLdpcPacketRef> packets;
    std::vector<uint8_t> payload_bytes; // flat decoded-payload storage
};

struct CpuLdpcWorkerContext {
    LDPCCodec decoder; // stateful aff3ct instance: strictly one per worker
    LDPCCodec::AlignedFloatVector deint_scratch;
    LDPCCodec::AlignedShortVector deint_scratch_i16;
    AlignedFloatVector payload_llr;
    LDPCCodec::AlignedShortVector payload_llr_i16;
    LDPCCodec::AlignedByteVector decoded_payload;
    LdpcPacketBatch<AlignedFloatVector> float_batch;
    LdpcPacketBatch<LDPCCodec::AlignedShortVector> short_batch;

    explicit CpuLdpcWorkerContext(const LdpcDecodeConfig& cfg)
        : decoder(make_payload_ldpc_cfg(cfg)), float_batch(cfg.profile), short_batch(cfg.profile) {}

    CpuLdpcWorkerContext(const CpuLdpcWorkerContext&) = delete;
    CpuLdpcWorkerContext& operator=(const CpuLdpcWorkerContext&) = delete;
};

/** @brief Decode one float or Q16 frame on a worker. The collector consumes results in frame order. */
template <typename LlrVec, typename ScratchVec>
void decode_downlink_frame(const CpuPayloadMapping& mapping, const LlrVec& llr, ScratchVec& deint_scratch,
                           LlrVec& payload_scratch, LdpcPacketBatch<LlrVec>& batch, CpuLdpcWorkerContext& ctx,
                           CpuLdpcResult& result, float iq_scale) {
    auto flush = [&]() {
        try {
            batch.flush(
                ctx.decoder, ctx.decoded_payload, [&](const LdpcMiniHeader& header, const uint8_t* data) {
                    CpuLdpcPacketRef ref;
                    ref.mini_header = header;
                    ref.payload_offset = result.payload_bytes.size();
                    ref.payload_len = header.payload_len;
                    result.payload_bytes.insert(result.payload_bytes.end(), data, data + header.payload_len);
                    result.packets.push_back(ref);
                });
        } catch (const std::exception& e) {
            LOG_G_WARN_M(Demod) << "[Demod] Payload LDPC decode failed: " << e.what();
        }
    };
    size_t symbol_offset = 0;
    while ((symbol_offset + LdpcPacketFraming::kControlSymbols) * 2 <= llr.size()) {
        const size_t control_llr_offset = symbol_offset * 2;
        float marker_metric = 0.0f;
        if (!LdpcPacketFraming::detect_marker_llrs(llr.data() + control_llr_offset, &marker_metric)) {
            break;
        }

        // Expanded Identity SIB: marker + 2 BCH words (may exceed one
        // standard control header). Prefer identity decode when enough LLRs.
        if ((symbol_offset + LdpcPacketFraming::kIdentityControlSymbols) * 2 <= llr.size()) {
            LdpcMiniHeader identity_hdr{};
            if (LdpcPacketFraming::decode_identity_control_llrs(
                    llr.data() + control_llr_offset + LdpcPacketFraming::kMarkerBits, identity_hdr)) {
                flush();
                CpuLdpcPacketRef ref;
                ref.mini_header = identity_hdr;
                ref.payload_offset = 0;
                ref.payload_len = 0;
                result.packets.push_back(ref);
                symbol_offset += LdpcPacketFraming::kIdentityControlSymbols;
                continue;
            }
        }

        LdpcMiniHeader mini_header;
        if (!LdpcPacketFraming::decode_mini_header_llrs(llr.data() + control_llr_offset +
                                                            LdpcPacketFraming::kMarkerBits,
                                                        mini_header, mapping.profile.version())) {
            LOG_G_WARN_M(Demod)
                << "[Demod] Mini-header CRC/version check failed; dropping remainder of frame.";
            break;
        }
        // Standalone IdentityHi without Identity word0 is invalid.
        if (LdpcPacketFraming::is_air_frame_identity_hi_flags(mini_header.flags)) {
            LOG_G_WARN_M(Demod) << "[Demod] orphan IdentityHi mini-header; dropping remainder.";
            break;
        }

        const size_t payload_llr_offset = control_llr_offset + LdpcPacketFraming::kControlBits;
        const size_t next_symbol_offset = symbol_offset + mapping.packet_symbols(mini_header.payload_len);

        if (next_symbol_offset > llr.size() / 2) {
            LOG_G_WARN_M(Demod) << "[Demod] Mini-header requested payload beyond frame: payload_bytes="
                                << mini_header.payload_len << ", seq=" << mini_header.seq;
            break;
        }

        if (mini_header.payload_len == 0) {
            // Non-identity control-only packets (if any).
            symbol_offset = next_symbol_offset;
            continue;
        }

        mapping.demap(mini_header.payload_len, llr.data() + payload_llr_offset, iq_scale, payload_scratch,
                      deint_scratch);
        batch.append(mini_header, payload_scratch);
        if (batch.ready(ctx.decoder)) {
            flush();
        }
        symbol_offset = next_symbol_offset;
    }
    flush();
}

#endif // OPENISAC_LINK_DOWNLINKDECODER_HPP
