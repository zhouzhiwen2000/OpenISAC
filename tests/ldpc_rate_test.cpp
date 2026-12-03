#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <Module/Encoder/LDPC/DVBS2/Encoder_LDPC_DVBS2.hpp>
#include <Tools/Code/LDPC/Standard/DVBS2/DVBS2_constants.hpp>
#include "CpuPayloadMapping.hpp"
#include "LDPCCodec.hpp"
#include "LdpcPacketBatch.hpp"
#include "OFDMCore.hpp"

namespace {
void require(bool ok, const char* text) {
    if (!ok)
        throw std::runtime_error(text);
}
constexpr const char* rates[] = {"1/2", "2/3", "3/4"};
constexpr size_t lengths[] = {1008, 756, 672};
constexpr const char* modes[] = {"BPSK", "QPSK", "8PSK", "16QAM", "32QAM", "64QAM"};
void bch_header_correction() {
    using Frame = LdpcPacketFraming;
    const LdpcMiniHeader header{Frame::kVersion, 0, 1316, Frame::payload_blocks_field_for_len(1316), 123};
    std::array<int, Frame::kMiniHeaderSymbols> symbols{};
    Frame::write_mini_header_qpsk(header, symbols.data());
    std::array<int16_t, Frame::kMiniHeaderBchBits> clean{};
    for (size_t bit = 0; bit < clean.size(); ++bit)
        clean[bit] = (symbols[bit / 2] >> (1 - bit % 2)) & 1 ? -100 : 100;
    for (size_t start = 0; start < clean.size(); ++start) {
        auto llrs = clean;
        for (size_t errors = 0; errors <= Frame::kMiniHeaderBchT; ++errors) {
            LdpcMiniHeader decoded{};
            require(Frame::decode_mini_header_llrs(llrs.data(), decoded) &&
                        Frame::pack_header(decoded) == Frame::pack_header(header),
                    "BCH mini-header correction mismatch");
            const size_t pos = (start + errors * 17) % llrs.size();
            llrs[pos] = -llrs[pos];
        }
    }
}
void yaml_config() {
    const auto path =
        std::filesystem::temp_directory_path() / ("openisac-rate-" + std::to_string(getpid()) + ".yaml");
    struct Remove {
        std::filesystem::path p;
        ~Remove() { std::filesystem::remove(p); }
    } remove{path};
    for (auto loader : {load_bs_config_from_yaml, load_ue_config_from_yaml}) {
        std::ofstream(path) << "{}\n";
        Config legacy;
        require(loader(legacy, path.string()) && legacy.ldpc.code_rate == LdpcCodeRate::R12,
                "default code rate changed");
        for (size_t i = 0; i < std::size(rates); ++i) {
            std::ofstream(path) << "ldpc:\n  code_rate: '" << rates[i] << "'\n";
            Config cfg;
            require(loader(cfg, path.string()), "code rate YAML failed");
            require(LdpcRateMatching(cfg.ldpc.code_rate).code_bits() == lengths[i], "rate length mismatch");
        }
        for (const char* invalid : {"0", "1", "0.75", "1/3", "4/3", "bogus"}) {
            std::ofstream(path) << "ldpc:\n  code_rate: '" << invalid << "'\n";
            Config cfg;
            require(!loader(cfg, path.string()), "unsupported rate accepted");
        }
    }
}
template <typename LlrVector>
void test_packet_batch(LDPCCodec& codec) {
    LdpcPacketBatch<LlrVector> batch;
    LlrVector llrs;
    LDPCCodec::AlignedByteVector decoded;
    LDPCCodec::AlignedIntVector bits;
    std::vector<LDPCCodec::AlignedByteVector> expected;
    size_t delivered = 0;
    auto deliver = [&](const LdpcMiniHeader& header, const uint8_t* data) {
        require(header.seq == delivered && header.payload_len == expected.at(delivered).size(),
                "batched packet order or length changed");
        const auto& original = expected.at(delivered++);
        require(std::memcmp(original.data(), data, original.size()) == 0, "batched payload mismatch");
    };
    std::vector<uint16_t> lengths(32, 1);
    lengths.insert(lengths.end(), {63, 64, 512, 2016, 1316, 65, 4096, 17});
    for (const uint16_t length : lengths) {
        LDPCCodec::AlignedByteVector packet(length);
        for (size_t i = 0; i < length; ++i) {
            packet[i] = static_cast<int8_t>(expected.size() * 13 + i * 71);
        }
        LdpcMiniHeader header{};
        header.seq = static_cast<uint16_t>(expected.size());
        header.payload_len = length;
        expected.push_back(packet);
        packet.resize(LdpcPacketFraming::payload_blocks_for_len(length) * 63, 0);
        codec.encode_frame(packet, bits);
        llrs.resize(bits.size());
        for (size_t i = 0; i < bits.size(); ++i) {
            llrs[i] = bits[i] ? -16 : 16;
        }
        batch.append(header, llrs);
        if (batch.ready(codec)) {
            batch.flush(codec, decoded, deliver);
        }
    }
    batch.flush(codec, decoded, deliver);
    batch.flush(codec, decoded, deliver);
    require(delivered == expected.size(), "frame tail lost or duplicated");
}

void outer_code_vectors() {
    const std::array<uint8_t, 9> msg{'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    const std::array<uint8_t, 7> t2{0x21, 0xcf, 0x02, 0x8d, 0x2b, 0x1b, 0xc0};
    const std::array<uint8_t, 10> t4{0x21, 0xcf, 0x02, 0x38, 0x72, 0xa5, 0x6a, 0x49, 0xb0, 0xf3};
    for (auto outer : {PayloadOuterCode::Bch2Crc24, PayloadOuterCode::Bch4Crc24}) {
        const LdpcProfile profile{false, 14400, outer};
        PayloadOuterCodec codec(profile);
        std::vector<uint8_t> word;
        codec.prepare(msg.data(), msg.size(), word);
        const bool four = outer == PayloadOuterCode::Bch4Crc24;
        require(
            std::equal(word.begin() + 9, word.begin() + 9 + profile.overhead(), four ? t4.data() : t2.data()),
            "CRC/BCH wire vector disagrees with reference");
        const size_t protected_bits = 8 * (msg.size() + 3) + (four ? 56 : 28);
        for (size_t bit = 0; bit < protected_bits; ++bit) {
            auto damaged = word;
            for (int i = 0; i < (four ? 4 : 2); ++i) {
                const size_t pos = (bit + 29 * i) % protected_bits;
                damaged[pos / 8] ^= 0x80u >> (pos % 8);
            }
            require(codec.recover(damaged.data(), msg.size()) &&
                        std::equal(msg.begin(), msg.end(), damaged.begin()),
                    "bounded BCH correction failed");
        }
        auto corrupted = word;
        corrupted[0] ^= 0xff;
        require(!codec.recover(corrupted.data(), msg.size()), "uncorrectable payload was delivered");
        for (size_t len : {size_t(2000), size_t(2001), size_t(4000), size_t(65535)}) {
            std::vector<uint8_t> payload(len);
            for (size_t i = 0; i < len; ++i)
                payload[i] = uint8_t(i * 23);
            codec.prepare(payload.data(), len, word);
            word[0] ^= 0x20;
            word[profile.protected_bytes(len) - 2] ^= 2;
            require(codec.recover(word.data(), len) &&
                        std::equal(payload.begin(), payload.end(), word.begin()),
                    "segmented outer code changed payload");
        }
    }
}

void payload_profiles() {
    using Bytes = LDPCCodec::AlignedByteVector;
    using Bits = LDPCCodec::AlignedIntVector;
    using Frame = LdpcPacketFraming;
    for (unsigned v = 1; v <= 9; ++v) {
        const auto profile = LdpcProfile::from_version(v);
        require(profile.version() == v, "payload version mapping");
        for (const size_t len : {0, 1, 62, 63, 64, 1316, 1665, 1800, 2001, 64000}) {
            LdpcMiniHeader h{uint8_t(v), 0, uint16_t(len), profile.block_field(len), 0}, decoded{};
            const uint64_t word = Frame::pack_header(h);
            require(Frame::unpack_header(word, decoded, v), "profile header failed");
            require(!Frame::unpack_header(word, decoded, v % 9 + 1), "mismatched FEC header accepted");
        }
        const DigitalModulation mod(ModulationScheme::Qam64);
        std::vector<int> symbols;
        std::vector<uint8_t> expected_mask;
        for (uint16_t len : {1316, 63}) {
            const size_t offset = symbols.size();
            const size_t count = Frame::profile_symbols(len, mod, 672, profile);
            symbols.resize(offset + count, 4);
            expected_mask.resize(offset + count, 1);
            std::fill_n(expected_mask.begin() + offset, Frame::kControlSymbols, 0);
            Frame::write_control_qpsk({uint8_t(v), 0, len, profile.block_field(len), 0},
                                      symbols.data() + offset);
        }
        std::vector<uint8_t> mask(symbols.size());
        classify_payload_modulation(
            symbols.size(), [&](size_t i) { return mod.modulate_token(symbols[i]); }, mod, mask.data(), 672,
            profile);
        require(mask == expected_mask, "sensing mask lost the following packet control header");
    }
    for (int k : {13320, 14400}) {
        LdpcDecodeConfig cfg;
        cfg.profile = {true, k, PayloadOuterCode::Bch4Crc24};
        cfg.fixed_point = true;
        LDPCCodec codec(make_payload_ldpc_cfg(cfg));
        auto graph = aff3ct::tools::build_dvbs2(k, 16200);
        aff3ct::module::Encoder_LDPC_DVBS2<int> reference(*graph);
        Bytes packed(k / 8);
        Bits info(k), expected(16200), actual;
        for (size_t i = 0; i < packed.size(); ++i)
            packed[i] = static_cast<int8_t>(i * 109 + 41);
        for (int i = 0; i < k; ++i)
            info[i] = (uint8_t(packed[i / 8]) >> (7 - i % 8)) & 1;
        reference.encode(info.data(), expected.data(), 0, false);
        codec.encode_frame(packed, actual);
        require(actual == expected, "long LDPC parity disagrees with AFF3CT");
        PayloadOuterCodec outer(cfg.profile);
        // The middle packet has valid inner LDPC words and a corrupted second BCH segment.
        // It must never reach the consumer or shift the following packet's byte offset.
        LdpcPacketBatch<LDPCCodec::AlignedShortVector> batch(cfg.profile);
        std::vector<uint8_t> payload(2100, 0x95);
        for (uint16_t seq = 0; seq < 3; ++seq) {
            payload.front() = uint8_t(seq);
            outer.prepare(payload.data(), payload.size(), packed);
            if (seq == 1)
                packed[2022] ^= 0x7f;
            codec.encode_frame(packed, actual);
            LDPCCodec::AlignedShortVector llrs(actual.size());
            std::transform(actual.begin(), actual.end(), llrs.begin(),
                           [](int bit) { return bit ? -32 : 32; });
            batch.append({cfg.profile.version(), 0, uint16_t(payload.size()),
                          cfg.profile.block_field(payload.size()), seq},
                         llrs);
        }
        std::vector<uint16_t> accepted;
        batch.flush(codec, packed, [&](const LdpcMiniHeader& header, const uint8_t* data) {
            require(data[0] == uint8_t(header.seq), "batch offset after BCH failure");
            accepted.push_back(header.seq);
        });
        require(accepted == std::vector<uint16_t>({0, 2}), "failed CRC reached packet consumer");
        for (const char* name : modes) {
            DigitalModulation mod(parse_modulation_scheme(name));
            CpuPayloadMapping mapping(cfg, mod);
            for (size_t len : {1, 1316, 1799, 2001, 4100}) {
                std::vector<uint8_t> payload(len);
                for (size_t i = 0; i < len; ++i)
                    payload[i] = uint8_t(71 * i + 3);
                Bytes input, decoded;
                Bits bits, work, symbols;
                outer.prepare(payload.data(), len, input);
                codec.encode_frame(input, bits);
                mapping.map(len, bits, work, symbols);
                require(mapping.packet_symbols(len) == Frame::kControlSymbols + symbols.size(),
                        "long packet geometry");
                LDPCCodec::AlignedShortVector iq, mother, scratch;
                for (auto token : symbols) {
                    const auto x = mod.modulate_token(token);
                    iq.push_back(int16_t(std::lround(x.real() * 256)));
                    iq.push_back(int16_t(std::lround(x.imag() * 256)));
                }
                mapping.demap(len, iq.data(), 256.0f, mother, scratch);
                // Force one block through soft BP while neighbouring valid blocks use parity verification.
                mother[0] = mother[0] < 0 ? 1 : -1;
                codec.decode_frame(mother, decoded);
                if (decoded != input)
                    throw std::runtime_error("long Q16 decode K=" + std::to_string(k) +
                                             " modulation=" + name + " length=" + std::to_string(len));
                LDPCCodec::AlignedFloatVector soft(mother.begin(), mother.end());
                codec.decode_frame(soft, decoded);
                require(decoded == input, "long float decode, mixed verified/iterative words");
                require(outer.recover(reinterpret_cast<uint8_t*>(decoded.data()), len) &&
                            !std::memcmp(decoded.data(), payload.data(), len),
                        "long datagram recovery");
            }
        }
    }
}

void round_trips(const std::string& root) {
    auto cfg = make_ldpc_5041008_cfg();
    cfg.fixed_point = true;
    cfg.h_matrix_path = root + "/LDPC_504_1008.alist";
    cfg.g_matrix_path = root + "/LDPC_504_1008G.alist";
    LDPCCodec codec(cfg);
    test_packet_batch<LDPCCodec::AlignedShortVector>(codec);
    test_packet_batch<LDPCCodec::AlignedFloatVector>(codec);
    std::mt19937 random(5941);
    std::normal_distribution<float> noise(0.0f, 0.004f);
    // Cross a full float and Q16 SIMD batch and exercise a partial final batch.
    constexpr size_t blocks = 65;
    LDPCCodec::AlignedByteVector input(63 * blocks);
    for (auto& value : input)
        value = static_cast<int8_t>(random());
    LDPCCodec::AlignedIntVector encoded, interleave_scratch;
    codec.encode_frame(input, encoded);
    BitBlockInterleaver interleaver(1008, 21);
    for (size_t r = 0; r < std::size(rates); ++r) {
        const LdpcRateMatching rate(parse_ldpc_code_rate(rates[r]));
        for (const auto* name : modes) {
            const DigitalModulation modem(parse_modulation_scheme(name));
            Scrambler scrambler(LdpcPacketFraming::scrambler_bits(modem), 0x5A);
            auto transmitted = encoded;
            scrambler.scramble(transmitted);
            interleaver.interleave_inplace(transmitted, interleave_scratch);
            const auto before = transmitted;
            rate.match_inplace(transmitted, interleave_scratch);
            require(transmitted.size() == blocks * lengths[r], "wrong transmitted length");
            if (r == 0)
                require(transmitted == before, "legacy rate bitstream changed");
            LDPCCodec::AlignedIntVector symbols;
            modem.pack_bits(transmitted, symbols, rate.code_bits());
            require(symbols.size() == blocks * modem.symbol_count(lengths[r]), "block RE padding mismatch");
            const LdpcMiniHeader header{LdpcPacketFraming::kVersion, 0, static_cast<uint16_t>(input.size()),
                                        LdpcPacketFraming::payload_blocks_field_for_len(input.size()), 123};
            LDPCCodec::AlignedIntVector frame(LdpcPacketFraming::kControlSymbols);
            LdpcPacketFraming::write_control_qpsk(header, frame.data());
            frame.insert(frame.end(), symbols.begin(), symbols.end());
            std::vector<uint8_t> mask(frame.size());
            classify_payload_modulation(
                frame.size(), [&](size_t i) { return modem.modulate_token(frame[i]); }, modem, mask.data(),
                rate.code_bits());
            for (size_t i = 0; i < mask.size(); ++i)
                require(mask[i] == (i < LdpcPacketFraming::kControlSymbols ? 0 : 1),
                        "sensing payload classification mismatch");
            LDPCCodec::AlignedFloatVector pairs(symbols.size() * 2), llrs(transmitted.size()), scratch;
            constexpr float scale = 96.0f;
            for (size_t i = 0; i < symbols.size(); ++i) {
                const auto point = modem.modulate_token(symbols[i]);
                pairs[2 * i] = (point.real() + noise(random)) * scale;
                pairs[2 * i + 1] = (point.imag() + noise(random)) * scale;
            }
            modem.demap_scaled_pairs(pairs.data(), llrs.size(), scale, llrs.data(), rate.code_bits());
            LDPCCodec::AlignedShortVector q16(llrs.size()), q_scratch;
            for (size_t i = 0; i < llrs.size(); ++i)
                q16[i] = static_cast<int16_t>(std::clamp(std::lround(llrs[i] * 16.0f), -32767L, 32767L));
            rate.recover_inplace(llrs, scratch);
            rate.recover_inplace(q16, q_scratch);
            interleaver.deinterleave_inplace(llrs, scratch);
            interleaver.deinterleave_inplace(q16, q_scratch);
            scrambler.soft_descramble(llrs);
            scrambler.soft_descramble(q16);
            LDPCCodec::AlignedByteVector decoded;
            codec.decode_frame(llrs, decoded);
            require(decoded == input, "float payload mismatch");
            codec.decode_frame(q16, decoded);
            if (decoded != input)
                throw std::runtime_error(std::string(rates[r]) + " " + name + ": Q16 payload mismatch");
            require(LdpcPacketFraming::packet_symbols(blocks, modem, rate.code_bits()) ==
                        LdpcPacketFraming::kControlSymbols + symbols.size(),
                    "packet extent mismatch");
        }
        std::cout << rates[r] << ": six constellations, float/Q16 and partial SIMD batches passed\n";
    }
}
} // namespace
int main(int argc, char** argv) {
    try {
        require(argc == 2, "usage: LDPCRateTest SOURCE_ROOT");
        yaml_config();
        outer_code_vectors();
        payload_profiles();
        bch_header_correction();
        round_trips(argv[1]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
