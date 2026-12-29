#ifndef OPENISAC_LINK_ERTMTIMINGPAYLOAD_HPP
#define OPENISAC_LINK_ERTMTIMINGPAYLOAD_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include "AlignedVector.hpp"

struct ErtmTimingPayloadView {
    uint32_t fft_size = 0;
    double sample_rate = 0.0;
    int32_t duti_samples = 0;          ///< DUTI applied on UL measure frame M
    uint32_t seq = 0;                  ///< Diagnostic / de-dup only (not air frame)
    uint32_t timeline_epoch = 0;       ///< Canonical OTA epoch32 of measure frame M
    uint64_t ul_measure_frame_seq = 0; ///< Absolute air-frame index M at BS UL-RX
    bool bs_pps_anchor_valid = false;  ///< BS frame-0/PPS anchor is usable
    int64_t bs_last_pps_ticks = -1;    ///< Raw BS time_last_pps() in BS clock ticks
    int64_t bs_t0_to_pps_ticks = 0;    ///< wrap_1s(B_0 - P_B), in BS clock ticks
    int64_t bs_frame_ticks = 0;        ///< BS air-frame period in clock ticks
    double bs_tick_rate = 0.0;         ///< BS clock tick rate in ticks/s
    AlignedVector channel_freq;
};

struct ErtmPpsPhaseObservation {
    bool valid = false;
    double r_bs_samples = 0.0;
    double r_ue_samples = 0.0;
    double phase_error_samples = 0.0; ///< wrap_1s(P_U - P_B), target zero
    int64_t bs_last_pps_ticks = -1;
    int64_t bs_t0_to_pps_ticks = -1;
    int64_t ue_last_pps_ns = -1;
    double bs_tick_rate = 0.0;
    double sample_rate = 0.0;
};

inline uint64_t add_mod_u64(uint64_t lhs, uint64_t rhs, uint64_t modulus) {
    if (modulus == 0) {
        return 0;
    }
    lhs %= modulus;
    rhs %= modulus;
    return lhs >= modulus - rhs ? lhs - (modulus - rhs) : lhs + rhs;
}

inline uint64_t mul_mod_u64(uint64_t lhs, uint64_t rhs, uint64_t modulus) {
    if (modulus == 0) {
        return 0;
    }
    uint64_t result = 0;
    lhs %= modulus;
    while (rhs != 0) {
        if ((rhs & 1u) != 0u) {
            result = add_mod_u64(result, lhs, modulus);
        }
        rhs >>= 1u;
        if (rhs != 0) {
            lhs = add_mod_u64(lhs, lhs, modulus);
        }
    }
    return result;
}

inline uint64_t signed_mod_i64(int64_t value, uint64_t modulus) {
    if (modulus == 0) {
        return 0;
    }
    if (value >= 0) {
        return static_cast<uint64_t>(value) % modulus;
    }
    const uint64_t magnitude = static_cast<uint64_t>(-(value + 1)) + 1u;
    const uint64_t remainder = magnitude % modulus;
    return remainder == 0 ? 0 : modulus - remainder;
}

/**
 * @brief Wrap a sample-domain interval into [-0.5 s, 0.5 s).
 */
inline double wrap_pps_phase_samples(double samples, double sample_rate) {
    if (!(sample_rate > 0.0) || !std::isfinite(sample_rate) || !std::isfinite(samples)) {
        return 0.0;
    }
    double wrapped = std::fmod(samples + 0.5 * sample_rate, sample_rate);
    if (wrapped < 0.0) {
        wrapped += sample_rate;
    }
    return wrapped - 0.5 * sample_rate;
}

/**
 * @brief Compute the UE-minus-BS PPS phase from one same-frame observation.
 *
 * For downlink frame N:
 *   P_U - P_B = wrap_1s(tau_DL_RF - TO_UE + r_B(N) - r_U(N)).
 * The BS anchor carried by each ERTM5 report is refreshed from time_last_pps()
 * before that report is packed and is only used to reconstruct r_B(N). This
 * function never reanchors either radio timeline or TO state.
 */
inline ErtmPpsPhaseObservation compute_ertm_pps_phase(const ErtmTimingPayloadView& report,
                                                      uint64_t dl_frame_seq, int64_t ue_frame_boundary_ns,
                                                      int64_t ue_last_pps_ns, double tau_dl_rf_samples,
                                                      double to_ue_samples) {
    ErtmPpsPhaseObservation out;
    if (!report.bs_pps_anchor_valid || report.bs_frame_ticks <= 0 || !(report.bs_tick_rate > 0.0) ||
        !std::isfinite(report.bs_tick_rate) || !(report.sample_rate > 0.0) ||
        !std::isfinite(report.sample_rate) || ue_frame_boundary_ns < 0 || ue_last_pps_ns < 0 ||
        !std::isfinite(tau_dl_rf_samples) || !std::isfinite(to_ue_samples)) {
        return out;
    }

    if (report.bs_tick_rate > static_cast<double>(std::numeric_limits<int64_t>::max())) {
        return out;
    }
    const int64_t rounded_tick_rate = static_cast<int64_t>(std::llround(report.bs_tick_rate));
    if (rounded_tick_rate <= 0 ||
        std::abs(report.bs_tick_rate - static_cast<double>(rounded_tick_rate)) > 0.5) {
        return out;
    }
    const uint64_t second_ticks = static_cast<uint64_t>(rounded_tick_rate);
    const uint64_t frame_phase_ticks =
        mul_mod_u64(dl_frame_seq, static_cast<uint64_t>(report.bs_frame_ticks) % second_ticks, second_ticks);
    const uint64_t r_bs_ticks =
        add_mod_u64(signed_mod_i64(report.bs_t0_to_pps_ticks, second_ticks), frame_phase_ticks, second_ticks);
    constexpr uint64_t kNanosecondsPerSecond = 1'000'000'000u;
    const uint64_t ue_boundary_phase_ns = signed_mod_i64(ue_frame_boundary_ns, kNanosecondsPerSecond);
    const uint64_t ue_pps_phase_ns = signed_mod_i64(ue_last_pps_ns, kNanosecondsPerSecond);
    const uint64_t r_ue_ns =
        add_mod_u64(ue_boundary_phase_ns, ue_pps_phase_ns == 0 ? 0 : kNanosecondsPerSecond - ue_pps_phase_ns,
                    kNanosecondsPerSecond);

    out.r_bs_samples = static_cast<double>(static_cast<long double>(r_bs_ticks) *
                                           static_cast<long double>(report.sample_rate) /
                                           static_cast<long double>(second_ticks));
    out.r_ue_samples =
        static_cast<double>(static_cast<long double>(r_ue_ns) * static_cast<long double>(report.sample_rate) /
                            static_cast<long double>(kNanosecondsPerSecond));
    out.bs_last_pps_ticks = report.bs_last_pps_ticks;
    out.bs_t0_to_pps_ticks = report.bs_t0_to_pps_ticks;
    out.ue_last_pps_ns = ue_last_pps_ns;
    out.bs_tick_rate = report.bs_tick_rate;
    out.sample_rate = report.sample_rate;
    out.phase_error_samples = wrap_pps_phase_samples(
        tau_dl_rf_samples - to_ue_samples + out.r_bs_samples - out.r_ue_samples, report.sample_rate);
    out.valid = true;
    return out;
}

/**
 * @brief eRTM UL channel report wire format (ERTM5).
 *
 * Layout (little-endian):
 *   magic[5]='ERTM5'
 *   fft_size u32, sample_rate f64, duti_samples i32, seq u32,
 *   timeline_epoch u32, ul_measure_frame_seq u64,
 *   pps_anchor_flags u32, bs_last_pps_ticks i64, bs_t0_to_pps_ticks i64,
 *   bs_frame_ticks i64, bs_tick_rate f64,
 *   channel_freq[fft_size] as interleaved f32 re/im.
 *
 * ERTM2/3/4 are rejected: ERTM2 lacks absolute frame identity, ERTM3 lacks
 * the BS PPS/frame-epoch anchor, and ERTM4 lacks the raw BS PPS timestamp
 * required to diagnose per-second PPS-anchor discontinuities.
 */
class ErtmTimingPayload {
public:
    static constexpr uint8_t kMagic[5] = {'E', 'R', 'T', 'M', '5'};
    static constexpr uint8_t kMagicV2[5] = {'E', 'R', 'T', 'M', '2'};
    static constexpr uint8_t kMagicV3[5] = {'E', 'R', 'T', 'M', '3'};
    static constexpr uint8_t kMagicV4[5] = {'E', 'R', 'T', 'M', '4'};
    static constexpr uint32_t kPpsAnchorValid = 0x01u;
    // Base ERTM3 header (37) + PPS flags/raw/t0/frame/rate (36).
    static constexpr size_t kHeaderBytes = 5 + 4 + 8 + 4 + 4 + 4 + 8 + 4 + 8 + 8 + 8 + 8;

    static bool looks_like(const uint8_t* data, size_t len) {
        return data != nullptr && len >= sizeof(kMagic) && std::memcmp(data, kMagic, sizeof(kMagic)) == 0;
    }

    static bool looks_like_v2(const uint8_t* data, size_t len) {
        return data != nullptr && len >= sizeof(kMagicV2) &&
               std::memcmp(data, kMagicV2, sizeof(kMagicV2)) == 0;
    }

    static bool looks_like_v3(const uint8_t* data, size_t len) {
        return data != nullptr && len >= sizeof(kMagicV3) &&
               std::memcmp(data, kMagicV3, sizeof(kMagicV3)) == 0;
    }

    static bool looks_like_v4(const uint8_t* data, size_t len) {
        return data != nullptr && len >= sizeof(kMagicV4) &&
               std::memcmp(data, kMagicV4, sizeof(kMagicV4)) == 0;
    }

    static bool pack(uint32_t seq, uint32_t fft_size, double sample_rate, int32_t duti_samples,
                     uint32_t timeline_epoch, uint64_t ul_measure_frame_seq, int64_t bs_last_pps_ticks,
                     int64_t bs_t0_to_pps_ticks, int64_t bs_frame_ticks, double bs_tick_rate,
                     const AlignedVector& channel_freq, std::vector<uint8_t>& out,
                     std::string* error = nullptr) {
        auto set_error = [error](const std::string& msg) {
            if (error)
                *error = msg;
        };
        if (fft_size == 0 || channel_freq.size() != fft_size) {
            set_error("channel frequency response size does not match fft_size");
            return false;
        }
        if (!(sample_rate > 0.0) || !std::isfinite(sample_rate)) {
            set_error("sample_rate must be finite and positive");
            return false;
        }
        if (bs_last_pps_ticks < 0 || bs_t0_to_pps_ticks < 0 || bs_frame_ticks <= 0 || !(bs_tick_rate > 0.0) ||
            !std::isfinite(bs_tick_rate)) {
            set_error("BS PPS ticks must be non-negative and frame/tick rates "
                      "must be finite and positive");
            return false;
        }
        const size_t total = kHeaderBytes + static_cast<size_t>(fft_size) * sizeof(float) * 2;
        if (total > std::numeric_limits<uint16_t>::max()) {
            set_error("eRTM payload exceeds LDPC mini-header payload limit");
            return false;
        }

        out.clear();
        out.reserve(total);
        out.insert(out.end(), std::begin(kMagic), std::end(kMagic));
        write_u32(out, fft_size);
        write_double(out, sample_rate);
        write_i32(out, duti_samples);
        write_u32(out, seq);
        write_u32(out, timeline_epoch);
        write_u64(out, ul_measure_frame_seq);
        write_u32(out, kPpsAnchorValid);
        write_i64(out, bs_last_pps_ticks);
        write_i64(out, bs_t0_to_pps_ticks);
        write_i64(out, bs_frame_ticks);
        write_double(out, bs_tick_rate);
        for (const auto& v : channel_freq) {
            write_float(out, v.real());
            write_float(out, v.imag());
        }
        return true;
    }

    /**
     * @brief Parse ERTM5 scalar header fields without touching @p out.channel_freq.
     *
     * Used to select a reusable cache slot before channel unpack so the slot's
     * existing channel buffer capacity can be preserved.
     */
    static bool peek(const uint8_t* data, size_t len, uint32_t expected_fft_size, ErtmTimingPayloadView& out,
                     std::string* error = nullptr) {
        auto set_error = [error](const std::string& msg) {
            if (error)
                *error = msg;
        };
        if ((looks_like_v2(data, len) || looks_like_v3(data, len) || looks_like_v4(data, len)) &&
            !looks_like(data, len)) {
            set_error("rejected legacy ERTM2/3/4 payload (raw PPS diagnostics required)");
            return false;
        }
        if (!looks_like(data, len)) {
            set_error("missing ERTM5 magic");
            return false;
        }
        if (len < kHeaderBytes) {
            set_error("payload shorter than ERTM5 header");
            return false;
        }

        size_t off = sizeof(kMagic);
        const uint32_t fft_size = read_u32(data, off);
        off += 4;
        const double sample_rate = read_double(data, off);
        off += 8;
        const int32_t duti_samples = read_i32(data, off);
        off += 4;
        const uint32_t seq = read_u32(data, off);
        off += 4;
        const uint32_t timeline_epoch = read_u32(data, off);
        off += 4;
        const uint64_t ul_measure_frame_seq = read_u64(data, off);
        off += 8;
        const uint32_t pps_anchor_flags = read_u32(data, off);
        off += 4;
        const int64_t bs_last_pps_ticks = read_i64(data, off);
        off += 8;
        const int64_t bs_t0_to_pps_ticks = read_i64(data, off);
        off += 8;
        const int64_t bs_frame_ticks = read_i64(data, off);
        off += 8;
        const double bs_tick_rate = read_double(data, off);
        off += 8;

        if (fft_size == 0 || fft_size != expected_fft_size) {
            set_error("ERTM5 fft_size mismatch");
            return false;
        }
        if (!(sample_rate > 0.0) || !std::isfinite(sample_rate)) {
            set_error("ERTM5 sample_rate must be finite and positive");
            return false;
        }
        if ((pps_anchor_flags & kPpsAnchorValid) == 0u || bs_last_pps_ticks < 0 || bs_t0_to_pps_ticks < 0 ||
            bs_frame_ticks <= 0 || !(bs_tick_rate > 0.0) || !std::isfinite(bs_tick_rate)) {
            set_error("ERTM5 BS PPS/frame anchor is invalid");
            return false;
        }
        const size_t expected_len = kHeaderBytes + static_cast<size_t>(fft_size) * sizeof(float) * 2;
        if (len != expected_len) {
            set_error("ERTM5 payload length mismatch");
            return false;
        }

        out.fft_size = fft_size;
        out.sample_rate = sample_rate;
        out.duti_samples = duti_samples;
        out.seq = seq;
        out.timeline_epoch = timeline_epoch;
        out.ul_measure_frame_seq = ul_measure_frame_seq;
        out.bs_pps_anchor_valid = true;
        out.bs_last_pps_ticks = bs_last_pps_ticks;
        out.bs_t0_to_pps_ticks = bs_t0_to_pps_ticks;
        out.bs_frame_ticks = bs_frame_ticks;
        out.bs_tick_rate = bs_tick_rate;
        return true;
    }

    /**
     * @brief Unpack ERTM5 into @p out, reusing @p out.channel_freq capacity when size matches.
     */
    static bool unpack(const uint8_t* data, size_t len, uint32_t expected_fft_size,
                       ErtmTimingPayloadView& out, std::string* error = nullptr) {
        if (!peek(data, len, expected_fft_size, out, error)) {
            return false;
        }
        // Capacity-preserving resize: no allocation when already sized to fft_size.
        if (out.channel_freq.size() != out.fft_size) {
            out.channel_freq.resize(out.fft_size);
        }
        size_t off = kHeaderBytes;
        for (uint32_t i = 0; i < out.fft_size; ++i) {
            const float re = read_float(data, off);
            off += 4;
            const float im = read_float(data, off);
            off += 4;
            out.channel_freq[i] = std::complex<float>(re, im);
        }
        return true;
    }

private:
    static void write_u32(std::vector<uint8_t>& out, uint32_t value) {
        out.push_back(static_cast<uint8_t>(value & 0xFFu));
        out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFu));
        out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFu));
    }

    static void write_u64(std::vector<uint8_t>& out, uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            out.push_back(static_cast<uint8_t>((value >> (i * 8)) & 0xFFu));
        }
    }

    static void write_i32(std::vector<uint8_t>& out, int32_t value) {
        write_u32(out, static_cast<uint32_t>(value));
    }

    static void write_i64(std::vector<uint8_t>& out, int64_t value) {
        write_u64(out, static_cast<uint64_t>(value));
    }

    static void write_float(std::vector<uint8_t>& out, float value) {
        uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(value), "Unexpected float size");
        std::memcpy(&bits, &value, sizeof(bits));
        write_u32(out, bits);
    }

    static void write_double(std::vector<uint8_t>& out, double value) {
        uint64_t bits = 0;
        static_assert(sizeof(bits) == sizeof(value), "Unexpected double size");
        std::memcpy(&bits, &value, sizeof(bits));
        for (int i = 0; i < 8; ++i) {
            out.push_back(static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu));
        }
    }

    static uint32_t read_u32(const uint8_t* data, size_t off) {
        return static_cast<uint32_t>(data[off]) | (static_cast<uint32_t>(data[off + 1]) << 8) |
               (static_cast<uint32_t>(data[off + 2]) << 16) | (static_cast<uint32_t>(data[off + 3]) << 24);
    }

    static uint64_t read_u64(const uint8_t* data, size_t off) {
        uint64_t bits = 0;
        for (int i = 0; i < 8; ++i) {
            bits |= static_cast<uint64_t>(data[off + static_cast<size_t>(i)]) << (i * 8);
        }
        return bits;
    }

    static int32_t read_i32(const uint8_t* data, size_t off) {
        return static_cast<int32_t>(read_u32(data, off));
    }

    static int64_t read_i64(const uint8_t* data, size_t off) {
        return static_cast<int64_t>(read_u64(data, off));
    }

    static float read_float(const uint8_t* data, size_t off) {
        const uint32_t bits = read_u32(data, off);
        float value = 0.0f;
        static_assert(sizeof(bits) == sizeof(value), "Unexpected float size");
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    static double read_double(const uint8_t* data, size_t off) {
        uint64_t bits = 0;
        for (int i = 0; i < 8; ++i) {
            bits |= static_cast<uint64_t>(data[off + static_cast<size_t>(i)]) << (i * 8);
        }
        double value = 0.0;
        static_assert(sizeof(bits) == sizeof(value), "Unexpected double size");
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
};

#endif // OPENISAC_LINK_ERTMTIMINGPAYLOAD_HPP
