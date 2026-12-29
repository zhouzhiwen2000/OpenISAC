#ifndef OPENISAC_FEC_LDPCDECODECONFIG_HPP
#define OPENISAC_FEC_LDPCDECODECONFIG_HPP

#include <cstring>
#include <cmath>
#include <stdexcept>
#include <string>
#include "LdpcRateMatching.hpp"
#include "LdpcProfile.hpp"

struct LdpcDecodeConfig {
    LdpcCodeRate code_rate = LdpcCodeRate::R12; ///< Payload rate; control coding is unchanged.
    int decoder_iterations = 12;            ///< Maximum iterations; syndrome early stopping stays enabled.
    float nms_normalization_factor = 0.75f; ///< NMS check-node scale in (0, 1].
    bool fixed_point = false;               // use int16 (Q16) layered-NMS decoder instead of float32
    int fixed_point_scale = 16;             // pow2 multiplier applied at the demapper before int16 saturation
    LdpcProfile profile;
};

/**
 * @brief Validate CPU LDPC iteration and normalization settings.
 * @throws std::invalid_argument If iterations are not positive, the NMS factor
 * is outside (0, 1], or Q16 uses a factor other than a multiple of 1/8.
 */
inline void validate_ldpc_decode_config(const LdpcDecodeConfig& cfg) {
    if (cfg.profile.nr_bg2 && (cfg.profile.long_code || cfg.profile.outer != PayloadOuterCode::None ||
                               cfg.code_rate != LdpcCodeRate::R12))
        throw std::invalid_argument("ldpc.code_mode nr_bg2 requires rate 1/2 and outer_code none");
    if (cfg.profile.long_info_bits != 13320 && cfg.profile.long_info_bits != 14400)
        throw std::invalid_argument("ldpc.long_info_bits must be 13320 or 14400");
    if (cfg.decoder_iterations < 1) {
        throw std::invalid_argument("ldpc.decoder_iterations must be >= 1");
    }
    // UE builds use -ffast-math; inspect the exponent to reject NaN/Inf even
    // when the compiler assumes floating-point values are finite.
    uint32_t factor_bits = 0;
    static_assert(sizeof(factor_bits) == sizeof(cfg.nms_normalization_factor));
    std::memcpy(&factor_bits, &cfg.nms_normalization_factor, sizeof(factor_bits));
    if ((factor_bits & 0x7f800000u) == 0x7f800000u ||
        !(cfg.nms_normalization_factor > 0.0f && cfg.nms_normalization_factor <= 1.0f)) {
        throw std::invalid_argument("ldpc.nms_normalization_factor must be finite and in (0, 1]");
    }
    const float scaled_factor = cfg.nms_normalization_factor * 8.0f;
    if (cfg.fixed_point && scaled_factor != std::round(scaled_factor)) {
        throw std::invalid_argument(
            "Q16 ldpc.nms_normalization_factor must be a multiple of 0.125 in [0.125, 1]");
    }
}

#endif // OPENISAC_FEC_LDPCDECODECONFIG_HPP
