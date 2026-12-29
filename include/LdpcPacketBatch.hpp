#ifndef LDPC_PACKET_BATCH_HPP
#define LDPC_PACKET_BATCH_HPP

#include <array>
#include <type_traits>
#include <utility>

#include "LDPCCodec.hpp"
#include "link/PacketFraming.hpp"
#include "PayloadOuterCode.hpp"

/** @brief Group already-demapped packets within one RX frame, preserving packet order and padding. */
template <typename LlrVector> class LdpcPacketBatch {
public:
    explicit LdpcPacketBatch(LdpcProfile profile = {}) : _profile(profile), _outer(profile) {}

    /** @brief Take a packet after its individual rate recovery, deinterleaving and descrambling. */
    void append(const LdpcMiniHeader& header, LlrVector& packet) {
        if (_count == _headers.size() ||
            packet.size() != _profile.blocks(header.payload_len) * _profile.mother_bits()) {
            throw std::logic_error("Invalid LDPC packet batch or codeword count");
        }
        if (_count == 0) {
            _llrs.swap(packet);
        } else {
            _llrs.insert(_llrs.end(), packet.begin(), packet.end());
        }
        _headers[_count++] = header;
    }

    /** @brief Flush complete SIMD waves, allowing tiny packets to share one wave. */
    bool ready(const LDPCCodec& codec) const {
        const size_t blocks = _llrs.size() / _profile.mother_bits();
        const size_t wave = codec.decode_batch_size(std::is_same_v<typename LlrVector::value_type, int16_t>);
        return blocks % wave == 0 || (_count >= 4 && blocks >= wave) || _count == _headers.size();
    }

    /** @brief Decode queued codewords and deliver unpadded payloads in arrival order. */
    template <typename Deliver>
    void flush(LDPCCodec& codec, LDPCCodec::AlignedByteVector& decoded, Deliver&& deliver) {
        const size_t count = std::exchange(_count, 0);
        if (count == 0) {
            return;
        }
        codec.decode_frame(_llrs, decoded);
        size_t offset = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto& header = _headers[i];
            auto* payload = reinterpret_cast<uint8_t*>(decoded.data() + offset);
            if (codec.words_valid(offset / _profile.info_bytes(), _profile.blocks(header.payload_len)) &&
                _outer.recover(payload, header.payload_len))
                deliver(header, payload);
            offset += _profile.blocks(header.payload_len) * _profile.info_bytes();
        }
    }

private:
    LdpcProfile _profile;
    PayloadOuterCodec _outer;
    std::array<LdpcMiniHeader, 32> _headers;
    size_t _count = 0;
    LlrVector _llrs;
};

#endif // LDPC_PACKET_BATCH_HPP
