#ifndef CPU_PAYLOAD_MAPPING_HPP
#define CPU_PAYLOAD_MAPPING_HPP

#include "LDPCCodec.hpp"
#include "LdpcRateMatching.hpp"
#include "fec/LdpcDecodeConfig.hpp"
#include "NrBg2.hpp"
#include "link/PacketFraming.hpp"
#include "PayloadOuterCode.hpp"

/** @brief CPU payload rate matching, bit mapping and packet sizing for the selected wire format. */
class CpuPayloadMapping {
public:
    CpuPayloadMapping(const LdpcDecodeConfig& config, const DigitalModulation& modulation)
        : profile(config.profile), rate(config.code_rate), mod(modulation),
          _scrambler(profile.version() == 1 ? LdpcPacketFraming::scrambler_bits(mod)
                                            : profile.wire_bits(LdpcPacketFraming::max_payload_bytes(), 1008),
                     0x5a) {
        if (profile.nr_bg2 && !mod.is_qpsk())
            throw std::invalid_argument("NR BG2 requires QPSK");
        if (!profile.packet_mapping())
            _short_interleaver = std::make_unique<BitBlockInterleaver>(1008, 21);
    }
    const LdpcProfile profile;
    const LdpcRateMatching rate;
    const DigitalModulation mod;

    size_t packet_symbols(size_t len) const {
        return LdpcPacketFraming::profile_symbols(len, mod, rate.code_bits(), profile);
    }
    /** @brief Map a complete set of padded LDPC words to the packet's modulation symbols. */
    void map(size_t len, LDPCCodec::AlignedIntVector& bits, LDPCCodec::AlignedIntVector& work,
             LDPCCodec::AlignedIntVector& symbols) const {
        if (profile.nr_bg2) {
            const size_t count = profile.blocks(len);
            if (bits.size() != count * profile.mother_bits())
                throw std::invalid_argument("Incomplete NR BG2 word");
            work.resize(count * LdpcProfile::kNrBits);
            for (size_t w = 0; w < count; ++w) {
#pragma omp simd
                for (size_t j = 0; j < LdpcProfile::kNrBits; ++j)
                    work[w * LdpcProfile::kNrBits + j] =
                        bits[w * LdpcProfile::kNrRetainedBits + nr_bg2::index(j)];
            }
            _scrambler.scramble(work);
            LDPCCodec::pack_bits_qpsk(work, symbols);
            return;
        }
        if (!profile.long_code) {
            _scrambler.scramble(bits);
            _short_interleaver->interleave_inplace(bits, work);
            rate.match_inplace(bits, work);
            mod.pack_bits(bits, symbols, rate.code_bits());
            return;
        }
        const size_t wire = profile.wire_bits(len, 0);
        const size_t omitted = bits.size() - wire;
        if (omitted) {
            const size_t parity = profile.mother_bits() - 8 * profile.info_bytes();
            std::move(bits.end() - parity, bits.end(), bits.begin() + wire - parity);
            bits.resize(wire);
        }
        _scrambler.scramble(bits);
        work.resize(wire);
        size_t src = 0;
        for (unsigned col = 0; col < mod.bits_per_symbol(); ++col)
            for (size_t i = col; i < wire; i += mod.bits_per_symbol())
                work[i] = bits[src++];
        mod.pack_bits(work, symbols);
    }
    /** @brief Restore mother-code LLRs, including the known-zero tail of a shortened long word. */
    template <class Soft>
    void demap(size_t len, const typename Soft::value_type* iq, float scale, Soft& output, Soft& work) const {
        const size_t wire = profile.wire_bits(len, rate.code_bits());
        if (profile.nr_bg2) {
            work.assign(iq, iq + wire);
            _scrambler.soft_descramble(work);
            const size_t count = profile.blocks(len);
            output.assign(count * LdpcProfile::kNrRetainedBits, 0);
            for (size_t w = 0; w < count; ++w) {
                auto* word = output.data() + w * LdpcProfile::kNrRetainedBits;
                std::fill_n(word + 512, 128, 1000);
#pragma omp simd
                for (size_t j = 0; j < LdpcProfile::kNrBits; ++j)
                    word[nr_bg2::index(j)] = work[w * LdpcProfile::kNrBits + j];
            }
            return;
        }
        if (!profile.long_code) {
            output.resize(wire);
            mod.demap_scaled_pairs(iq, wire, scale, output.data(), rate.code_bits());
            rate.recover_inplace(output, work);
            _short_interleaver->deinterleave_inplace(output, work);
            _scrambler.soft_descramble(output);
            return;
        }
        work.resize(wire);
        mod.demap_scaled_pairs(iq, wire, scale, work.data());
        output.resize(wire);
        size_t dst = 0;
        for (unsigned col = 0; col < mod.bits_per_symbol(); ++col)
            for (size_t i = col; i < wire; i += mod.bits_per_symbol())
                output[dst++] = work[i];
        _scrambler.soft_descramble(output);
        const size_t omitted = profile.blocks(len) * profile.mother_bits() - wire;
        if (omitted) {
            const size_t parity = profile.mother_bits() - 8 * profile.info_bytes();
            output.insert(output.end() - parity, omitted, typename Soft::value_type(1000));
        }
    }

private:
    Scrambler _scrambler;
    std::unique_ptr<BitBlockInterleaver> _short_interleaver;
};

/** @brief Single-threaded CPU transmitter with reusable payload buffers. */
class CpuPayloadEncoder {
public:
    CpuPayloadEncoder(const LdpcDecodeConfig& config, const DigitalModulation& mod)
        : mapping(config, mod), _outer(config.profile),
          _codec(make_payload_ldpc_cfg(config), LDPCCodec::Usage::EncodeOnly) {}
    CpuPayloadMapping mapping;

    /** @brief Append payload symbols after the packet control header. */
    void append(const uint8_t* data, size_t len, LDPCCodec::AlignedIntVector& packet) {
        if (!len)
            return;
        _outer.prepare(data, len, _input);
        _codec.encode_frame(_input, _bits);
        mapping.map(len, _bits, _work, _symbols);
        packet.insert(packet.end(), _symbols.begin(), _symbols.end());
    }

private:
    PayloadOuterCodec _outer;
    LDPCCodec _codec;
    LDPCCodec::AlignedByteVector _input;
    LDPCCodec::AlignedIntVector _bits, _work, _symbols;
};
#endif // CPU_PAYLOAD_MAPPING_HPP
