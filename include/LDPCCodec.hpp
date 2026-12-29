#ifndef LDPCCODEC_HPP
#define LDPCCODEC_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "AlignedVector.hpp"

struct LdpcDecodeConfig;

/**
 * @brief LDPC Codec Wrapper (custom LDPC5041008 encoder + AFF3CT decoder).
 *
 * Keeps AFF3CT/MIPP implementation details out of CUDA translation units.
 */
class LDPCCodec {
public:
    using AlignedByteVector = std::vector<int8_t, AlignedAllocator<int8_t, 64>>;
    using AlignedIntVector = std::vector<int32_t, AlignedAllocator<int32_t, 64>>;
    using AlignedFloatVector = std::vector<float, AlignedAllocator<float, 64>>;
    using AlignedShortVector = std::vector<int16_t, AlignedAllocator<int16_t, 64>>;

    struct LDPCConfig {
        std::string h_matrix_path = "../LDPC_504_1008.alist";
        std::string g_matrix_path = "../LDPC_504_1008_G_fromH.alist";
        int decoder_iterations = 12;
        float nms_normalization_factor = 0.75f;
        size_t n_frames = 16;
        std::string enc_type = "LDPC_H";
        std::string enc_g_method = "IDENTITY";
        std::string dec_type = "BP_HORIZONTAL_LAYERED";
        std::string dec_implem = "NMS";
        std::string dec_simd = "INTER";
        bool use_custom_encoder = true;
        // When true, additionally build an int16 (Q16) layered-NMS decoder so the
        // AlignedShortVector decode_frame overload can be used. The float decoder
        // is always built; the float decode path is unaffected.
        bool fixed_point = false;
        int long_info_bits = 0;
        bool nr_bg2 = false; ///< Fixed BG2/Z64, 64 payload bytes per word.
    };

    enum class Usage { EncodeAndDecode, EncodeOnly };
    explicit LDPCCodec(const LDPCConfig& config, Usage usage = Usage::EncodeAndDecode);
    ~LDPCCodec();
    LDPCCodec(const LDPCCodec&) = delete;
    LDPCCodec& operator=(const LDPCCodec&) = delete;
    LDPCCodec(LDPCCodec&&) = delete;
    LDPCCodec& operator=(LDPCCodec&&) = delete;

    void encode_frame(const AlignedByteVector& input, AlignedIntVector& encoded_bits);
    void decode_frame(const AlignedFloatVector& llr_input, AlignedByteVector& decoded_bytes);
    // int16 (Q16) decode path. Requires LDPCConfig::fixed_point = true at
    // construction. Input LLRs are quantized int16 (pow2 scaled at the demapper).
    void decode_frame(const AlignedShortVector& llr_input, AlignedByteVector& decoded_bytes);

    /** @brief Number of codewords per AFF3CT decode call for the requested LLR precision. */
    size_t decode_batch_size(bool fixed_point) const;
    /** @brief Check short or BG2 word syndromes. Long codes defer to the packet's outer decoder. */
    bool words_valid(size_t first, size_t count) const;
    size_t get_K() const;
    size_t get_N() const;

    /**
     * @brief Pack bits into QPSK symbols (0-3).
     *
     * Each pair of bits corresponds to one QPSK symbol.
     */
    static void pack_bits_qpsk(const AlignedIntVector& bits, AlignedIntVector& qpsk_ints);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    static void unpack_bits(const AlignedByteVector& input_data, AlignedIntVector& unpacked_bits);
};

/**
 * @brief Build the default LDPC(1008,504) codec configuration.
 */
LDPCCodec::LDPCConfig make_ldpc_5041008_cfg();

/**
 * @brief Build a CPU LDPC(1008,504) codec using YAML decode settings.
 * @param decode_cfg Validated iteration, NMS normalization, and precision settings.
 * @throws std::invalid_argument If the decode settings are unsupported.
 */
LDPCCodec::LDPCConfig make_ldpc_5041008_cfg(const LdpcDecodeConfig& decode_cfg);

/** @brief Construct the CPU codec corresponding to the configured payload wire format. */
LDPCCodec::LDPCConfig make_payload_ldpc_cfg(const LdpcDecodeConfig& settings);

#endif // LDPCCODEC_HPP
