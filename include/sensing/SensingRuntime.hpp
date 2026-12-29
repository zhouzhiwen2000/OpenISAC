#ifndef OPENISAC_SENSING_RUNTIME_HPP
#define OPENISAC_SENSING_RUNTIME_HPP

#include <cstddef>
#include <cstdint>

/** @brief Sensing settings applied together at a specified OFDM symbol boundary. */
struct SharedSensingRuntime {
    std::size_t sensing_symbol_stride = 20;
    uint32_t frame_decimation = 1;
    bool enable_mti = true;
    uint32_t mti_cutoff_decihz = 0;
    /** @brief Return the sampling rate before output frame decimation. */
    template <class C> double slow_time_rate(const C& cfg) const {
        return cfg.rf_sampling.sample_rate / (cfg.ofdm.fft_size + cfg.ofdm.cp_length) / sensing_symbol_stride;
    }
    /** @brief Check both cutoff edits and changes to the sampling stride. */
    template <class C> bool valid_mti(const C& cfg) const {
        return !mti_cutoff_decihz || (!cfg.sensing.rd_mti.custom && sensing_symbol_stride &&
                                      mti_cutoff_decihz < 5.0 * slow_time_rate(cfg));
    }
    bool skip_sensing_fft = true;
    uint32_t windows = 0; // WIND: range in bits 0-1, Doppler in bits 2-3
    bool cfar_enabled = false;
    int cfar_train_doppler = 20;
    int cfar_train_range = 20;
    int cfar_guard_doppler = 10;
    int cfar_guard_range = 10;
    float cfar_alpha_db = 16.989700f;
    int cfar_min_range_bin = 0;
    int cfar_dc_exclusion_bins = 0;
    float cfar_min_power_db = 0.0f;
    float cfar_os_rank_percent = 75.0f;
    int cfar_os_suppress_doppler = 2;
    int cfar_os_suppress_range = 2;
    bool micro_doppler_enabled = true;
    int micro_doppler_range_bin = 0;
    int micro_doppler_fft_size = 256;
    uint64_t generation = 1;
    uint64_t apply_symbol_index = 0;
};

#endif // OPENISAC_SENSING_RUNTIME_HPP
