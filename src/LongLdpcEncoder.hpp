#ifndef LONG_LDPC_ENCODER_HPP
#define LONG_LDPC_ENCODER_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>
#include <Tools/Code/LDPC/Standard/DVBS2/DVBS2_constants.hpp>

/** @brief Apply DVB-S2 parity-address rotations to 360 information bits at a time. */
class LongLdpcEncoder {
public:
    explicit LongLdpcEncoder(int info_bits) : _k(info_bits) {
        const auto graph = aff3ct::tools::build_dvbs2(info_bits, 16200);
        _parity.resize(graph->Q);
        const auto* address = graph->EncValues.data();
        for (int row = 0; row < graph->N_LINES; ++row) {
            const int degree = *address++;
            auto& edges = _groups.emplace_back();
            for (int i = 0; i < degree; ++i) {
                const unsigned pos = *address++;
                const unsigned start = (360 - pos / graph->Q) % 360;
                edges.push_back({pos % unsigned(graph->Q), start / 8, start % 8});
            }
        }
        for (unsigned i = 0; i < 256; ++i)
            for (unsigned bit = 0; bit < 8; ++bit)
                _reverse[i] |= ((i >> bit) & 1u) << (7 - bit);
    }

    void parity(const uint8_t* info, int32_t* output) {
        std::fill(_parity.begin(), _parity.end(), Column{});
        for (size_t group = 0; group < _groups.size(); ++group) {
            std::array<uint8_t, 96> rotated{};
            for (unsigned j = 0; j < 45; ++j)
                rotated[j] = rotated[j + 45] = _reverse[info[group * 45 + j]];
            for (const auto& edge : _groups[group]) {
                auto& column = _parity[edge.column];
                for (unsigned w = 0; w < column.size(); ++w) {
                    const uint8_t* src = rotated.data() + edge.byte + 8 * w;
                    uint64_t bits;
                    std::memcpy(&bits, src, 8);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
                    bits = __builtin_bswap64(bits);
#endif
                    bits >>= edge.shift;
                    if (edge.shift)
                        bits |= uint64_t(src[8]) << (64 - edge.shift);
                    column[w] ^= bits;
                }
            }
        }
        int accumulator = 0;
        for (unsigned bit = 0; bit < 360; ++bit) {
            for (const auto& column : _parity) {
                accumulator ^= (column[bit / 64] >> (bit % 64)) & 1u;
                *output++ = accumulator;
            }
        }
    }

    void encode(const uint8_t* info, int32_t* output) {
#pragma omp simd
        for (int i = 0; i < _k; ++i)
            output[i] = (info[i / 8] >> (7 - i % 8)) & 1;
        parity(info, output + _k);
    }

private:
    struct Edge {
        unsigned column, byte, shift;
    };
    using Column = std::array<uint64_t, 6>;
    int _k;
    std::vector<std::vector<Edge>> _groups;
    std::vector<Column> _parity;
    std::array<uint8_t, 256> _reverse{};
};
#endif // LONG_LDPC_ENCODER_HPP
