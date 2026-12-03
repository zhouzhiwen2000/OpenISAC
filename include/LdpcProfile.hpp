#ifndef LDPC_PROFILE_HPP
#define LDPC_PROFILE_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

enum class PayloadOuterCode { None, Bch2Crc24, Bch4Crc24 };

/** @brief CPU payload wire format, shared by both link directions. */
struct LdpcProfile {
    bool long_code = false;
    int long_info_bits = 14400;
    PayloadOuterCode outer = PayloadOuterCode::None;

    static constexpr size_t kOuterChunkBytes = 2000; // Fits a shortened GF(2^14) BCH word including CRC.
    size_t info_bytes() const { return long_code ? size_t(long_info_bits) / 8 : 63; }
    size_t mother_bits() const { return long_code ? 16200 : 1008; }
    size_t overhead() const {
        if (outer == PayloadOuterCode::None)
            return 0;
        return outer == PayloadOuterCode::Bch2Crc24 ? 7 : 10;
    }
    size_t protected_bytes(size_t len) const {
        return len + ((len + kOuterChunkBytes - 1) / kOuterChunkBytes) * overhead();
    }
    size_t blocks(size_t len) const { return (protected_bytes(len) + info_bytes() - 1) / info_bytes(); }
    size_t wire_bits(size_t len, size_t short_bits) const {
        return long_code ? protected_bytes(len) * 8 + blocks(len) * (mother_bits() - info_bytes() * 8)
                         : blocks(len) * short_bits;
    }
    /** @brief BCH-protected mini-header version. Version 1 is the original short format. */
    uint8_t version() const {
        const int base = long_code ? (long_info_bits == 13320 ? 4 : 7) : 1;
        return uint8_t(base + static_cast<int>(outer));
    }
    static LdpcProfile from_version(unsigned v) {
        if (v < 1 || v > 9)
            throw std::invalid_argument("Unknown LDPC payload version");
        return {v >= 4, v < 7 ? 13320 : 14400, static_cast<PayloadOuterCode>((v - 1) % 3)};
    }
    uint8_t block_field(size_t len) const { return uint8_t(std::min<size_t>(255, blocks(len))); }
};

#endif // LDPC_PROFILE_HPP
