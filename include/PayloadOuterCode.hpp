#ifndef PAYLOAD_OUTER_CODE_HPP
#define PAYLOAD_OUTER_CODE_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

#include "LdpcProfile.hpp"

namespace payload_fec_detail {
// MSB-first polynomial division with a left-aligned remainder. Each table
// advances a byte by a different multiple of eight bit clocks.
class RemainderTable {
public:
    RemainderTable(unsigned degree, uint64_t polynomial) {
        const uint64_t feedback = polynomial << (64 - degree);
        for (unsigned i = 0; i < 256; ++i) {
            uint64_t r = uint64_t(i) << 56;
            for (auto& table : _slices) {
                for (int bit = 0; bit < 8; ++bit)
                    r = (r << 1) ^ ((r >> 63) ? feedback : 0);
                table[i] = r;
            }
        }
    }

    uint64_t compute(const uint8_t* p, size_t len, uint64_t r = 0) const {
        while (len >= 8) {
            uint64_t word;
            std::memcpy(&word, p, sizeof(word));
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            word = __builtin_bswap64(word);
#endif
            word ^= r;
            r = _slices[7][word >> 56] ^ _slices[6][uint8_t(word >> 48)] ^ _slices[5][uint8_t(word >> 40)] ^
                _slices[4][uint8_t(word >> 32)] ^ _slices[3][uint8_t(word >> 24)] ^
                _slices[2][uint8_t(word >> 16)] ^ _slices[1][uint8_t(word >> 8)] ^ _slices[0][uint8_t(word)];
            p += 8;
            len -= 8;
        }
        while (len--)
            r = (r << 8) ^ _slices[0][(r >> 56) ^ *p++];
        return r;
    }

private:
    std::array<std::array<uint64_t, 256>, 8> _slices{};
};

struct Galois14 {
    static constexpr int order = 16383;
    std::array<uint16_t, order> exp{};
    std::array<int, order + 1> log{};
    Galois14() {
        unsigned v = 1;
        for (int i = 0; i < order; ++i) {
            exp[i] = v;
            log[v] = i;
            v <<= 1;
            if (v & 0x4000)
                v ^= 0x402b;
        }
    }
    int multiply(int a, int b) const { return a && b ? exp[(log[a] + log[b]) % order] : 0; }
};

class OuterChecks {
public:
    explicit OuterChecks(int t)
        : _t(t), _degree(14 * t), _bch(_degree, t == 2 ? 0x25bf9ebULL : 0x653b2211ae15c1ULL) {}

    void append(uint8_t* data, size_t len) const {
        const uint64_t crc = checksum(data, len);
        for (int i = 0; i < 3; ++i)
            data[len + i] = uint8_t(crc >> (56 - 8 * i));
        const uint64_t parity = _bch.compute(data, len + 3);
        for (int i = 0; i < (_degree + 7) / 8; ++i)
            data[len + 3 + i] = uint8_t(parity >> (56 - 8 * i));
    }

    bool correct(uint8_t* data, size_t len) const {
        const auto* parity = data + len + 3;
        uint64_t delta = _bch.compute(data, len + 3);
        for (int i = 0; i < (_degree + 7) / 8; ++i)
            delta ^= uint64_t(parity[i]) << (56 - 8 * i);
        delta >>= 64 - _degree; // Ignore the four unused low bits of the t=2 parity field.
        if (delta && !correct_remainder(data, (len + 3) * 8 + _degree, delta))
            return false;
        const uint32_t crc = uint32_t(checksum(data, len) >> 40);
        return crc == ((uint32_t(data[len]) << 16) | (uint32_t(data[len + 1]) << 8) | data[len + 2]);
    }

private:
    int _t, _degree;
    RemainderTable _bch;
    const RemainderTable _crc{24, 0x864cfb};
    Galois14 _gf;
    uint64_t checksum(const uint8_t* data, size_t len) const {
        return _crc.compute(data, len, uint64_t(0xb704ce) << 40);
    }

    bool correct_remainder(uint8_t* data, size_t bits, uint64_t remainder) const {
        // The syndrome of the received word equals that of its short remainder.
        std::array<int, 8> syndrome{};
        for (int j = 0; j < _degree; ++j) {
            if ((remainder >> j) & 1)
                for (int i = 0; i < 2 * _t; ++i)
                    syndrome[i] ^= _gf.exp[(i + 1) * j];
        }
        // Berlekamp–Massey over GF(2^14).
        std::array<int, 9> locator{1}, previous{1};
        int degree = 0, shift = 1, last = 1;
        for (int i = 0; i < 2 * _t; ++i) {
            int discrepancy = syndrome[i];
            for (int j = 1; j <= degree; ++j)
                discrepancy ^= _gf.multiply(locator[j], syndrome[i - j]);
            if (!discrepancy) {
                ++shift;
                continue;
            }
            const auto saved = locator;
            const int factor =
                _gf.exp[(_gf.log[discrepancy] - _gf.log[last] + Galois14::order) % Galois14::order];
            for (int j = shift; j <= 2 * _t; ++j)
                locator[j] ^= _gf.multiply(factor, previous[j - shift]);
            if (2 * degree <= i) {
                degree = i + 1 - degree;
                previous = saved;
                last = discrepancy;
                shift = 1;
            } else
                ++shift;
        }
        if (!degree || degree > _t)
            return false;
        int roots = 0;
        // Search only the transmitted positions of the shortened BCH word.
        for (size_t pos = 0; pos < bits && roots < degree; ++pos) {
            const int x = _gf.exp[(Galois14::order - pos) % Galois14::order];
            int value = locator[degree];
            for (int j = degree - 1; j >= 0; --j)
                value = _gf.multiply(value, x) ^ locator[j];
            if (!value) {
                const size_t index = bits - 1 - pos;
                data[index / 8] ^= uint8_t(0x80u >> (index % 8));
                ++roots;
            }
        }
        return roots == degree;
    }
};
} // namespace payload_fec_detail

/** @brief Append or verify CRC-24/OPENPGP and shortened BCH per payload chunk. */
class PayloadOuterCodec {
public:
    explicit PayloadOuterCodec(LdpcProfile profile) : _profile(profile) {
        if (profile.outer == PayloadOuterCode::Bch2Crc24) {
            static const payload_fec_detail::OuterChecks checks(2);
            _checks = &checks;
        } else if (profile.outer == PayloadOuterCode::Bch4Crc24) {
            static const payload_fec_detail::OuterChecks checks(4);
            _checks = &checks;
        }
    }
    /** @brief Copy a datagram into a zero-padded LDPC information buffer. */
    template <class Bytes> void prepare(const uint8_t* src, size_t len, Bytes& output) const {
        output.resize(_profile.blocks(len) * _profile.info_bytes());
        if (!len)
            return;
        uint8_t* dst = reinterpret_cast<uint8_t*>(output.data());
        const size_t encoded = _profile.protected_bytes(len);
        std::fill(output.begin() + encoded, output.end(), 0);
        if (!_checks) {
            std::memcpy(dst, src, len);
            return;
        }
        while (len) {
            const size_t take = std::min(len, LdpcProfile::kOuterChunkBytes);
            std::memcpy(dst, src, take);
            _checks->append(dst, take);
            dst += take + _profile.overhead();
            src += take;
            len -= take;
        }
    }
    /** @brief Validate all chunks, compacting the recovered application bytes in place. */
    bool recover(uint8_t* data, size_t len) const {
        if (!_checks)
            return true;
        auto* dst = data;
        while (len) {
            const size_t take = std::min(len, LdpcProfile::kOuterChunkBytes);
            if (!_checks->correct(data, take))
                return false;
            if (dst != data)
                std::memmove(dst, data, take);
            dst += take;
            data += take + _profile.overhead();
            len -= take;
        }
        return true;
    }

private:
    LdpcProfile _profile;
    const payload_fec_detail::OuterChecks* _checks = nullptr;
};

#endif // PAYLOAD_OUTER_CODE_HPP
