#ifndef OPENISAC_SENSING_RDMTI_HPP
#define OPENISAC_SENSING_RDMTI_HPP

#include <cmath>
#include <cstdint>

/** @brief Per-channel coefficients for a 15th-order Butterworth high-pass.
 * Trapezoidal integrators keep small cutoff/sample-rate ratios usable in FP32.
 * Zero selects the original fixed SOS response.
 */
struct RdMti {
    static constexpr uint32_t custom_code = (1u << 19) - 1;
    static constexpr uint32_t max_decihz = custom_code - 2;
    uint32_t decihz = 0;
    bool custom = false;
    float sos[8][6] = {{0.993542f, -1.987084f, 0.993542f, 1.000000f, -1.993112f, 0.993951f},
                       {0.981889f, -1.963778f, 0.981889f, 1.000000f, -1.981389f, 0.982224f},
                       {0.971190f, -1.942380f, 0.971190f, 1.000000f, -1.970564f, 0.971395f},
                       {0.961860f, -1.923721f, 0.961860f, 1.000000f, -1.961077f, 0.961903f},
                       {0.954245f, -1.908491f, 0.954245f, 1.000000f, -1.953298f, 0.954121f},
                       {0.948614f, -1.897228f, 0.948614f, 1.000000f, -1.947526f, 0.948346f},
                       {0.945158f, -1.890316f, 0.945158f, 1.000000f, -1.943975f, 0.944795f},
                       {0.971593f, -0.971593f, 0.000000f, 1.000000f, -0.971389f, 0.000000f}};
    float g = 0, gain[8]{}, feedback[7]{};

    /** @brief Prewarp the single-sided -3 dB frequency at the current slow-time rate. */
    static RdMti design(uint32_t value, double rate) {
        RdMti result{};
        if (!value)
            return result;
        result.decihz = value;
        const double g = std::tan(M_PI * (value / 10.0) / rate);
        result.g = static_cast<float>(g);
        for (int i = 0; i < 7; ++i) {
            const double k = 2 * std::cos((i + 1) * M_PI / 15);
            result.gain[i] = static_cast<float>(1 / (1 + g * (g + k)));
            result.feedback[i] = static_cast<float>(g + k);
        }
        result.gain[7] = static_cast<float>(1 / (1 + g));
        return result;
    }

    /** @brief Process one I or Q lane through a biquad or the final first-order stage. */
    inline float step(int stage, float x, float& a, float& b) const {
        if (stage == 7) {
            const float high = (x - a) * gain[7];
            a += (2 * g) * high;
            return high;
        }
        const float high = (x - b - feedback[stage] * a) * gain[stage];
        const float band = a + g * high;
        a += (2 * g) * high;
        b += (2 * g) * band;
        return high;
    }
};

#endif
