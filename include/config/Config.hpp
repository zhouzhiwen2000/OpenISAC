#ifndef OPENISAC_CONFIG_CONFIG_HPP
#define OPENISAC_CONFIG_CONFIG_HPP

#include <cstring>
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include "config/DdConfig.hpp"
#include "sensing/RdMti.hpp"
#include "config/IqRecordingConfig.hpp"
#include "DigitalModulation.hpp"
#include "link/ArqConfig.hpp"
#include "fec/LdpcDecodeConfig.hpp"
#include "Xr1710gConfig.hpp"
#include "sensing/SensingWireFormat.hpp"

inline constexpr const char* kEqualizerModeZf = "zf";
inline constexpr const char* kEqualizerModeMmse = "mmse";
inline constexpr const char* kChannelTrackingModeOff = "disabled";
inline constexpr const char* kChannelTrackingModePilotPhase = "pilot_phase";
inline constexpr const char* kSensingDelayCorrectionModeLosTracking = "los_tracking";
inline constexpr const char* kSensingDelayCorrectionModeErtmAbsolute = "ertm_absolute";
inline constexpr const char* kErtmTimingMetricDelayMagnitude = "delay_magnitude";
inline constexpr const char* kErtmTimingMetricMaximumLikelihood = "maximum_likelihood";

/**
 * @brief Per sensing RX channel configuration.
 *
 * Used by BS for multi-channel monostatic sensing reception.
 */
struct SensingRxChannelConfig {
    uint32_t usrp_channel = 0;                   // USRP RX channel index
    std::string device_args = "";                // Optional per-channel USRP args
    std::string clock_source = "";               // Optional per-channel USRP clock/REF source override
    std::string time_source = "";                // Optional per-channel USRP time/PPS source override
    std::string wire_format = "";                // Optional per-channel RX wire format override
    double rx_gain = 0.0;                        // RX gain for this channel
    int32_t alignment = 63;                      // Per-channel alignment offset (samples)
    std::string rx_antenna = "";                 // RX antenna for this channel (e.g., TX/RX, RX1)
    bool enable_system_delay_estimation = false; // Enable per-channel system delay estimation mode
    bool enable_sensing_output = true;           // Enable ZMQ output for this sensing channel
    int rx_cpu_core = -1;         // Dedicated SensingChannel::_rx_loop core; -1 = no explicit binding
    int processing_cpu_core = -1; // Dedicated SensingChannel::_sensing_loop core; -1 = no explicit binding
};

/**
 * @brief A single point scatterer / target used by the channel simulator.
 *
 * The simulated RX signal for each antenna is the superposition over targets of
 * the transmit waveform delayed by tau = 2*range_m/c, frequency-shifted by the
 * Doppler fd = 2*velocity_mps/lambda, scaled by the linear gain, and weighted by
 * the array steering vector for angle_deg.
 */
struct SimTarget {
    double range_m = 0.0;      // One-way range in meters (round-trip delay = 2*range/c)
    double velocity_mps = 0.0; // Radial velocity in m/s (positive = approaching)
    double gain_db = 0.0;      // Complex amplitude magnitude in dB
    double angle_deg = 0.0;    // Angle of arrival in degrees (used for steering vector)
};

/**
 * @brief One tap of the simulated communication-link tapped-delay-line channel.
 */
struct SimMultipathTap {
    int delay_samples = 0;  // Integer sample delay
    double gain_db = 0.0;   // Tap magnitude in dB
    double phase_deg = 0.0; // Tap phase in degrees
};

/**
 * @brief Channel simulator parameters (used when radio_backend == "sim").
 *
 * Shared by the BS, UE, and the standalone ChannelSimulator hub.
 * The `session` string namespaces the POSIX shared-memory segments so all three
 * processes attach to the same simulated "air".
 */
struct SimConfig {
    std::string session = "oisac_sim"; // shm namespace shared by all processes
    bool enable_comm_rx = true;        // produce the communication RX channel (run with UE)
    bool enable_sensing_rx = true;     // produce the monostatic sensing RX channels (one per antenna)
    bool enable_uplink = false;        // route the UE->BS uplink stream (UE TX -> BS uplink RX)
    bool pacing_enabled = true;        // pace the simulator to wall-clock sample time
    double noise_power_dbfs = -100.0;  // AWGN power per RX channel (dBFS); very low = effectively off
    bool snr_control_enable = false;   // Enable target-SNR scaling of clean signal before AWGN
    double target_snr_db = 40.0;       // Target SNR when snr_control_enable is true
    int control_port = 10002;          // ZMQ ROUTER port for ChannelSimulator runtime controls
    double cfo_hz = 0.0; // Initial BS->UE CFO; reciprocal UL is opposite/scaled and TX-retuned (Hz)
    double sample_rate_offset_ppm = 0.0; // UE sample clock offset relative to the BS clock (ppm)
    int timing_offset_samples = 0;       // Constant integer sample delay injected on RX
    // Physical ULA element spacing in meters. The steering vector's electrical spacing
    // (d/lambda) is derived from this and `center_freq`, so the simulated angles track
    // the carrier exactly like a real array would (the sensing viewers invert the
    // measured phase slope back to an angle using this same PHYSICAL spacing). The
    // default 42.83 mm equals lambda/2 at 3.5 GHz and matches ANTENNA_SPACING_M in the
    // viewers; with it the recovered angle is correct at any center_freq.
    double array_spacing_m = 0.04283;
    // Legacy: ULA spacing directly in wavelengths (frequency-independent). Only used
    // when `array_spacing_m` is set to <= 0; prefer `array_spacing_m` for correct
    // angle recovery across center_freq.
    double array_spacing_lambda = 0.5;                // ULA element spacing in wavelengths
    std::vector<SimMultipathTap> comm_multipath_taps; // Comm-link TDL taps (empty => single unit tap)
    std::vector<SimTarget> targets;                   // Point scatterers for monostatic sensing
    std::vector<SimTarget>
        bistatic_targets; // Scatterers for the bistatic (comm) channel; empty => reuse `targets`
    std::string steering_override_file = ""; // Optional [num_targets x num_rx_channels] complex<float> matrix
    size_t ring_capacity_samples = 1u << 22; // Per-stream shm ring capacity (complex<float> samples)
};

/**
 * @brief Duplexing scheme between the downlink (BS->UE) and uplink (UE->BS).
 *
 * TDD: uplink shares the downlink carrier and is time-multiplexed into a
 *      contiguous range of OFDM symbols within each frame, separated from the
 *      downlink by an optional guard interval (both measured in OFDM symbols).
 * FDD: uplink occupies a separate carrier (`ul_center_freq`) and transmits a
 *      continuous full-frame uplink. TDD ignores `ul_center_freq` and uses the
 *      downlink carrier.
 */
enum class DuplexMode : uint8_t {
    TDD = 0,
    FDD = 1,
};

inline constexpr const char* kDuplexModeTdd = "tdd";
inline constexpr const char* kDuplexModeFdd = "fdd";
inline constexpr const char* kUplinkIdleWaveformZero = "zero";
inline constexpr const char* kUplinkIdleWaveformRandomQpsk = "random_qpsk";

inline const char* duplex_mode_to_string(DuplexMode mode) {
    switch (mode) {
    case DuplexMode::FDD:
        return kDuplexModeFdd;
    case DuplexMode::TDD:
    default:
        return kDuplexModeTdd;
    }
}

inline bool parse_duplex_mode_string(const std::string& raw_mode, DuplexMode& out_mode) {
    std::string mode;
    mode.reserve(raw_mode.size());
    for (char ch : raw_mode) {
        mode.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (mode == kDuplexModeTdd) {
        out_mode = DuplexMode::TDD;
        return true;
    }
    if (mode == kDuplexModeFdd) {
        out_mode = DuplexMode::FDD;
        return true;
    }
    return false;
}

inline std::string normalize_uplink_idle_waveform_string(std::string waveform) {
    std::transform(waveform.begin(), waveform.end(), waveform.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (waveform == kUplinkIdleWaveformZero || waveform == kUplinkIdleWaveformRandomQpsk) {
        return waveform;
    }
    throw std::runtime_error("Invalid uplink.idle_waveform='" + waveform +
                             "'. Expected 'zero' or 'random_qpsk'.");
}

inline std::string normalize_channel_tracking_mode_string(std::string mode) {
    std::transform(mode.begin(), mode.end(), mode.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (mode.empty()) {
        return kChannelTrackingModePilotPhase;
    }
    if (mode == "off" || mode == "false" || mode == "0" || mode == "no") {
        return kChannelTrackingModeOff;
    }
    if (mode == kChannelTrackingModeOff || mode == kChannelTrackingModePilotPhase) {
        return mode;
    }
    return kChannelTrackingModePilotPhase;
}

inline std::string normalize_sensing_delay_correction_mode_string(const std::string& mode) {
    if (mode == kSensingDelayCorrectionModeLosTracking || mode == kSensingDelayCorrectionModeErtmAbsolute) {
        return mode;
    }
    throw std::runtime_error("Invalid sensing.sensing_delay_correction_mode='" + mode +
                             "'. Supported values: los_tracking, ertm_absolute.");
}

inline constexpr const char* kOCXOModeAuto = "auto";
inline constexpr const char* kOCXOModeFreq = "freq";
inline constexpr const char* kOCXOModePhase = "phase";
inline constexpr const char* kOCXOModePpsPhase = "pps_phase";
inline constexpr const char* kOCXOFllFastControlPi = "pi";
inline constexpr const char* kOCXOFllFastControlHalfStep = "half_step";
inline constexpr const char* kOCXOPhaseSetpointFreezeOnLock = "freeze_on_lock";
inline constexpr const char* kOCXOPhaseSetpointZero = "zero";
inline constexpr const char* kOCXOPhaseSetpointFixed = "fixed";

inline std::string normalize_ocxo_mode_string(std::string mode) {
    std::transform(mode.begin(), mode.end(), mode.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (mode == kOCXOModeAuto || mode == kOCXOModeFreq || mode == kOCXOModePhase ||
        mode == kOCXOModePpsPhase) {
        return mode;
    }
    throw std::runtime_error("Invalid sync_tracking.ocxo_mode='" + mode +
                             "'. Supported values: auto, freq, phase, pps_phase.");
}

inline std::string normalize_ocxo_fll_fast_control_mode_string(std::string mode) {
    std::transform(mode.begin(), mode.end(), mode.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (mode == kOCXOFllFastControlPi || mode == kOCXOFllFastControlHalfStep) {
        return mode;
    }
    throw std::runtime_error("Invalid sync_tracking.ocxo_fll_fast_control_mode='" + mode +
                             "'. Supported values: pi, half_step.");
}

inline std::string normalize_ocxo_phase_setpoint_mode_string(std::string mode) {
    std::transform(mode.begin(), mode.end(), mode.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (mode == kOCXOPhaseSetpointFreezeOnLock || mode == kOCXOPhaseSetpointZero ||
        mode == kOCXOPhaseSetpointFixed) {
        return mode;
    }
    throw std::runtime_error("Invalid sync_tracking.ocxo_phase_setpoint_mode='" + mode +
                             "'. Supported values: freeze_on_lock, zero, fixed.");
}

inline std::string normalize_ertm_timing_metric_string(std::string metric) {
    std::transform(metric.begin(), metric.end(), metric.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (metric == kErtmTimingMetricDelayMagnitude || metric == kErtmTimingMetricMaximumLikelihood) {
        return metric;
    }
    throw std::runtime_error("Invalid uplink.ertm_timing_metric='" + metric +
                             "'. Supported values: delay_magnitude, maximum_likelihood.");
}

/**
 * @brief Duplexing configuration shared by the BS and UE.
 *
 * The uplink reuses the identical OFDM numerology and frame structure as the
 * downlink (same fft_size/cp_length/pilot_symbol_pos/pilots), so the uplink RX can reuse
 * the downlink demod pipeline verbatim. In TDD the uplink occupies symbols
 * [ul_symbol_start, ul_symbol_start + ul_symbol_count); the first
 * `ul_guard_symbols` of that range are a blanked DL->UL guard (may be 0).
 */
struct DuplexConfig {
    DuplexMode mode = DuplexMode::TDD;
    size_t ul_symbol_start = 90;   // TDD: first uplink OFDM symbol within a frame
    size_t ul_symbol_count = 10;   // TDD: number of uplink symbols (0 => uplink disabled)
    size_t ul_guard_symbols = 1;   // TDD: guard symbols at the DL->UL boundary (within the UL range)
    double ul_center_freq = 2.5e9; // FDD: uplink carrier frequency in Hz; TDD ignored
};

/**
 * @brief Rectangular payload resource block in the OFDM time-frequency grid.
 *
 * Coordinates use absolute 0-based frame indices:
 * - symbol_start / symbol_count refer to OFDM symbols within one frame
 * - subcarrier_start / subcarrier_count refer to FFT-bin indices
 */
enum class DataResourceBlockKind : uint8_t {
    Payload = 0,
    SensingPilot = 1,
};

inline constexpr const char* kDataResourceBlockKindPayload = "payload";
inline constexpr const char* kDataResourceBlockKindSensingPilot = "sensing_pilot";

inline bool parse_data_resource_block_kind_string(const std::string& raw_kind,
                                                  DataResourceBlockKind& out_kind) {
    std::string kind;
    kind.reserve(raw_kind.size());
    for (char ch : raw_kind) {
        if (ch == '-' || ch == ' ') {
            kind.push_back('_');
        } else {
            kind.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
    }
    if (kind.empty() || kind == kDataResourceBlockKindPayload) {
        out_kind = DataResourceBlockKind::Payload;
        return true;
    }
    if (kind == kDataResourceBlockKindSensingPilot) {
        out_kind = DataResourceBlockKind::SensingPilot;
        return true;
    }
    return false;
}

struct DataResourceBlock {
    DataResourceBlockKind kind = DataResourceBlockKind::Payload;
    size_t symbol_start = 0;
    size_t symbol_count = 0;
    size_t subcarrier_start = 0;
    size_t subcarrier_count = 0;
};

inline constexpr const char* kSensingOutputModeDense = "dense";
inline constexpr const char* kSensingOutputModeCompactMask = "compact_mask";
inline constexpr const char* kSensingOnWireFormatCf32 = "cf32";
inline constexpr const char* kSensingOnWireFormatCf16 = "cf16";
inline constexpr const char* kCudaLdpcDecoderBackendGpu = "gpu";
inline constexpr const char* kCudaLdpcDecoderBackendCpu = "cpu";
inline constexpr const char* kCudaPrecisionProfileFp32 = "fp32";
inline constexpr const char* kCudaPrecisionProfileMixedFp16 = "mixed_fp16";

/**
 * @brief Shared payload-resource layout derived from Config.
 *
 * The flattened non-pilot order is:
 *   1. OFDM symbols in ascending absolute frame order, skipping reserved sync
 *      symbols and mid-frame pilots
 *   2. Within each data symbol, non-pilot subcarriers in ascending order
 *
 * payload_mask / payload_rank are indexed in that flattened order.
 */
struct DataResourceGridLayout {
    size_t num_symbols = 0;
    size_t fft_size = 0;
    size_t pilot_symbol_pos = 0;
    size_t data_symbol_count = 0;
    size_t midframe_pilot_symbol_count = 0;
    size_t num_non_pilot_subcarriers = 0;
    size_t non_pilot_re_count = 0;
    size_t payload_re_count = 0;
    size_t sensing_pilot_re_count = 0;

    std::vector<int> midframe_pilot_symbols;
    std::vector<uint8_t> midframe_pilot_symbol_mask;
    std::vector<int> midframe_pilot_symbol_to_rank;
    std::vector<int> data_symbol_to_actual_symbol;
    std::vector<int> actual_symbol_to_data_symbol;
    std::vector<int> non_pilot_subcarrier_indices;
    std::vector<int> subcarrier_to_non_pilot_index;
    std::vector<uint8_t> pilot_mask;
    std::vector<uint8_t> payload_mask;
    std::vector<uint8_t> sensing_pilot_mask;
    std::vector<int> payload_rank;
    std::vector<size_t> payload_offsets;
    std::vector<size_t> non_pilot_offsets;
};

/**
 * @brief Selected sensing RE layout for compact-mask sensing output.
 *
 * RE are stored in deterministic wire order:
 *   1. OFDM symbol index ascending
 *   2. FFT-bin index ascending within each symbol
 */
struct SensingMaskLayout {
    size_t num_symbols = 0;
    size_t fft_size = 0;
    size_t total_re_count = 0;
    uint32_t mask_hash = 0;

    std::vector<int> selected_symbols;
    std::vector<int> symbol_to_selected_rank;
    std::vector<size_t> selected_symbol_offsets;
    std::vector<int> flat_subcarrier_indices;

    bool empty() const { return total_re_count == 0; }
};

/**
 * @brief Structural analysis of a compact sensing mask.
 *
 * regular_subsampling_compatible means the compact mask selects:
 *   1. The same subcarrier set for every selected OFDM symbol.
 *   2. OFDM symbols that are equally spaced on the frame ring, including wrap-around.
 *
 * local_delay_doppler_supported is a stricter runtime gate used by the sensing
 * pipelines. It additionally requires the selected symbol count to fit inside
 * doppler_fft_size so the local slow-time FFT path can reuse the configured
 * Doppler dimension safely.
 */
struct CompactSensingMaskAnalysis {
    bool regular_subsampling_compatible = false;
    bool local_delay_doppler_supported = false;
    size_t selected_symbol_count = 0;
    size_t common_subcarrier_count = 0;
    size_t implicit_symbol_stride = 0;
    std::vector<int> selected_symbols;
    std::vector<int> common_subcarrier_indices;
    std::string incompatibility_reason;
    std::string runtime_restriction_reason;

    std::string effective_reason() const {
        if (!runtime_restriction_reason.empty()) {
            return runtime_restriction_reason;
        }
        return incompatibility_reason;
    }
};

struct SensingCfarParams {
    bool enabled = false;
    int train_doppler = 20;
    int train_range = 20;
    int guard_doppler = 10;
    int guard_range = 10;
    float alpha_db = 16.989700f; // 10 * log10(50)
    int min_range_bin = 0;
    int dc_exclusion_bins = 0;
    float min_power_db = 0.0f;
    float os_rank_percent = 75.0f;
    int os_suppress_doppler = 2;
    int os_suppress_range = 2;
    int max_points = 256;
};

struct SensingCfarStats {
    float noise_min = 0.0f;
    float noise_max = 0.0f;
    float thresh_min = 0.0f;
    float thresh_max = 0.0f;
    float power_min_db = 0.0f;
    uint32_t invalid_cells = 0;
    uint32_t nonfinite_cells = 0;
    uint32_t nonpositive_cells = 0;
};

struct SensingDetectionPoint {
    int32_t doppler_idx = 0;
    int32_t range_idx = 0;
};

struct SensingCluster {
    int32_t peak_doppler_idx = 0;
    int32_t peak_range_idx = 0;
    float peak_strength_db = 0.0f;
    uint32_t cluster_size = 0;
    float centroid_doppler_idx = 0.0f;
    float centroid_range_idx = 0.0f;
};

struct SensingMetadata {
    bool cfar_enabled = false;
    bool micro_doppler_enabled = false;
    uint32_t cfar_hits = 0;
    uint32_t cfar_shown_hits = 0;
    SensingCfarStats cfar_stats;
    std::vector<SensingDetectionPoint> cfar_points;
    std::vector<SensingCluster> target_clusters;
    std::vector<float> micro_doppler_spectrum;
    uint32_t micro_doppler_rows = 0;
    uint32_t micro_doppler_cols = 0;
    std::array<float, 4> micro_doppler_extent{{0.0f, 0.0f, 0.0f, 0.0f}};

    bool empty() const {
        return !cfar_enabled && !micro_doppler_enabled && cfar_points.empty() && target_clusters.empty() &&
               micro_doppler_spectrum.empty() && cfar_hits == 0 && cfar_shown_hits == 0;
    }
};

struct OfdmFrameConfig {
    size_t fft_size = 1024;
    size_t cp_length = 128;              // Cyclic prefix length
    size_t num_symbols = 100;            // Total on-air symbols
    size_t sensing_symbol_num = 100;     // Number of sensing symbols
    size_t frame_queue_size = 8;         // Capacity of demod RX frame queue
    size_t pilot_symbol_pos = 1;         // ZC pilot index
    bool enable_sec_sync_symbol = false; // Reserve pilot_symbol_pos-1 for the duplicate second sync symbol
    bool enable_cfo_training_sequence =
        false;                               // Reserve pilot_symbol_pos+1 for a repeated CFO training symbol
    size_t cfo_training_period_samples = 16; // Repetition period of the CFO training symbol in samples
    int zc_root = 29;                        // Zadoff-Chu sequence root index
    std::vector<size_t> pilot_positions = {571, 631, 692, 752, 812, 872, 933, 993,
                                           29,  89,  150, 210, 270, 330, 391, 451};
    std::vector<size_t>
        midframe_pilot_symbols; // Absolute mid-frame pilot symbols; comb pilot RE are preserved
    uint32_t midframe_pilot_seed = 0x4D46504Cu; // Deterministic BPSK pilot seed ("MFPL")
};

struct CudaConfig {
    std::string cuda_precision_profile = kCudaPrecisionProfileFp32; // CUDA numeric profile: fp32/mixed_fp16
    size_t cuda_mod_pipeline_slots = 2;                             // Number of CUDA mod pipeline slots
    size_t cuda_demod_pipeline_slots = 3;                           // Number of CUDA demod pipeline slots
    std::string cuda_ldpc_decoder_backend = kCudaLdpcDecoderBackendGpu; // CUDA demod LDPC backend: gpu/cpu
    size_t cuda_ldpc_worker_buffers = 3;            // Number of CUDA LDPC async worker batch buffers
    size_t cuda_ldpc_cross_frame_flush_frames = 2;  // Max frames to accumulate before CUDA LDPC batch decode
    double cuda_ldpc_cross_frame_flush_us = 1000.0; // Max CUDA LDPC cross-frame batch wait time
};

struct RfSamplingConfig {
    double sample_rate = 50e6;              // Sample rate
    double bandwidth = 50e6;                // Bandwidth
    double rx_gain = 0.0;                   // UE downlink RX gain
    bool rx_agc_enable = false;             // Enable hardware RX AGC via USRP gain control
    double rx_agc_low_threshold_db = 11.0;  // Increase gain when delay-spectrum peak is below this threshold
    double rx_agc_high_threshold_db = 13.0; // Decrease gain when delay-spectrum peak is above this threshold
    double rx_agc_max_step_db = 3.0;        // Maximum gain change per AGC update
    size_t rx_agc_update_frames = 4;        // Frame interval between AGC updates
};

struct RadioDeviceConfig {
    std::string device_args = "";
};

struct ClockTimeConfig {
    std::string clock_source = "internal"; // Clock source
    std::string time_source = "";          // Time source; UE empty resolves to internal
};

struct SyncTrackingConfig {
    size_t sync_queue_size = 8;                       // Capacity of demod sync-search queue
    double sync_cfo_alias_search_range_hz = 800000.0; // Max absolute CFO span covered by sync alias search
    int delay_adjust_step = 2;                        // Delay adjustment step
    double reset_hold_s = 0.5;    // Time window of persistent invalid delay before forcing a hard reset
    int desired_peak_pos = 20;    // Desired delay peak position to include non-causal components
    bool predictive_delay = true; // Enable CFO-based predictive delay compensation during alignment/tracking
    bool sfo_physical_frames = true; // Fit the SFO slope over elapsed frames, including missing peaks
    bool software_sync = true;       // Software synchronization flag
    bool hardware_sync = false;      // Hardware synchronization flag
    std::string hardware_sync_tty = "/dev/ttyUSB0"; // Hardware sync TTY device

    // OCXO discipline (MV197 defaults). auto/phase keep the legacy TO setpoint;
    // pps_phase explicitly selects the UE-minus-BS PPS phase anchor.
    // Mode: auto | freq | phase | pps_phase
    std::string ocxo_mode = "auto";
    // Plant / actuator (calibrated DAC map from docs/OCXO_PPM_MAPPING.md)
    double ocxo_dac_ppm_per_lsb = 9.708797e-7;
    int32_t ocxo_dac_zero_word = 493367;
    std::string ocxo_dac_state_file = ".openisac_ocxo_dac_state.yaml";
    double ocxo_max_abs_ppm = 0.45;
    double ocxo_actuator_max_slew_ppm_per_s = 0.01;
    // Startup one-target correction (Mode A: CFO, Mode B: TO_clock-slope SFO)
    bool ocxo_coarse_enable = true;
    double ocxo_coarse_gain = 1.0;
    double ocxo_coarse_max_abs_ppm = 0.2;
    double ocxo_coarse_obs_window_s = 1.0;
    double ocxo_coarse_control_period_s = 0.5;
    double ocxo_coarse_max_slew_ppm_per_s = 0.01;
    // Fast/slow frequency lock (Mode A: CFO, Mode B: TO_clock-slope SFO)
    double ocxo_fll_fast_obs_window_s = 1.0;
    double ocxo_fll_fast_control_period_s = 0.5;
    std::string ocxo_fll_fast_control_mode = kOCXOFllFastControlPi;
    double ocxo_fll_fast_kp = 0.5;
    double ocxo_fll_fast_ki = 0.03;
    double ocxo_fll_fast_max_slew_ppm_per_s = 0.005;
    double ocxo_fll_slow_obs_window_s = 10.0;
    double ocxo_fll_slow_control_period_s = 2.0;
    double ocxo_fll_slow_kp = 0.1;
    double ocxo_fll_slow_ki = 0.007;
    double ocxo_fll_slow_deadzone_ppm = 5.0e-5;
    double ocxo_fll_slow_max_slew_ppm_per_s = 0.005;
    double ocxo_fll_slow_enter_abs_ppm = 0.0005;
    double ocxo_fll_fast_enter_abs_ppm = 0.01;
    double ocxo_fll_switch_hold_s = 30.0;
    // Phase mode locks Alignment-continuous TO_clock to a configured setpoint;
    // PPS Phase is a separate explicit mode with a fixed zero PPS-phase target.
    double ocxo_phase_control_period_s = 5.0;
    double ocxo_phase_jump_gate_samples = 0.5;
    uint64_t ocxo_phase_max_report_age_frames = 256;
    std::string ocxo_phase_setpoint_mode = "freeze_on_lock";
    double ocxo_phase_setpoint_fixed_samples = 0.0;
    // Legacy key name; enables one PPSOUT AP transaction per Phase entry.
    bool ocxo_pps_initial_ap_enable = true;
    double ocxo_pps_initial_ap_max_abs_ns = 500.0e6;
    double ocxo_pps_initial_ap_settle_s = 2.0;
    double ocxo_pps_initial_ap_command_timeout_s = 3.0;
    size_t ocxo_pps_initial_ap_max_retries = 1;
    double ocxo_pps_initial_ap_deadzone_ns = 10.0;
    int ocxo_pps_initial_ap_polarity = 1; // AP command sign for positive P_U-P_B
    double ocxo_phase_kp = 2.0e-4;
    double ocxo_phase_ki = 1.0e-6;
    double ocxo_phase_max_slew_ppm_per_s = 5.0e-5;
    double ocxo_phase_enter_sfo_abs_ppm = 2.0e-4;
    double ocxo_phase_enter_hold_s = 30.0;
    double ocxo_phase_exit_sfo_abs_ppm = 0.01;
    double ocxo_phase_exit_hold_s = 10.0;

    // Residual-CFO pre-filter for Mode A OCXO Coarse/FLL (EWMA, not AKF).
    bool cfo_ewma_enable = true;
    double cfo_ewma_alpha = 0.02; // EWMA weight on new residual_ppm samples [0, 1]
};

struct EqualizerConfig {
    std::string equalizer_mode = kEqualizerModeMmse;                    // zf or mmse
    std::string channel_tracking_mode = kChannelTrackingModePilotPhase; // disabled or pilot_phase
    double equalizer_mag_floor = 1e-6;            // Lower bound for |H|^2 in channel inversion
    double channel_tracking_min_pilot_snr = 1e-4; // Minimum pilot residual weight before falling back
};

struct DownlinkConfig {
    double center_freq = 2.4e9; // Downlink RF center frequency
    double tx_gain = 0.0;       // BS downlink TX gain
    uint32_t tx_channel = 0;    // BS downlink TX channel index
    std::string tx_device_args = "";
    std::string tx_clock_source = "";
    std::string tx_time_source = "";
    std::string wire_format_tx = "sc16";
    size_t rx_channel = 0;               // UE downlink RX channel index
    std::string rx_antenna;              // Optional UE downlink receive port
    std::string rx_wire_format = "sc16"; // UE downlink RX wire format
    EqualizerConfig equalizer;
};

struct DownlinkPipelineConfig {
    size_t tx_circular_buffer_size = 8;   // Capacity of BS frame circular buffer
    size_t data_packet_buffer_size = 256; // Capacity of BS encoded packet buffer
};

// A normal timed UE start can be nearly two seconds ahead of the first write.
inline constexpr double kUplinkTxSendTimeoutSec = 3.0;

struct UplinkConfig {
    bool enabled = false; // UE->BS uplink master switch
    DuplexConfig duplex;  // Duplexing (TDD/FDD) + uplink frame structure
    int32_t bs_dl_ul_timing_diff =
        63;                         // BS: uplink-RX window offset relative to the TX frame anchor (samples)
    int32_t ue_timing_advance = 63; // UE: uplink-TX window advance relative to the RX frame anchor (samples)
    int bs_fft_advance_samples = 0; // BS: move the uplink FFT window into the CP by this many samples
    std::string idle_waveform = kUplinkIdleWaveformRandomQpsk; // UE idle UL payload RE: zero or random_qpsk
    bool debug_self_channel = false; // Estimate local-TX leakage channel from RX windows for DUTI/TADV debug
    bool debug_self_scan_spectrum =
        false; // Publish a peak-centered self-ZC matched-filter slice + metadata (needs debug_self_channel)
    size_t debug_self_scan_slice_samples =
        0; // Correlation samples around the peak; 0 = one OFDM symbol (fft_size + cp_length)
    bool ertm_to_enable = false; // Enable eRTM timing-offset estimation payloads/logs
    std::string ertm_timing_metric = kErtmTimingMetricDelayMagnitude; // Differential-TO metric
    size_t ertm_delay_oversample_factor = 10; // UE eRTM delay-spectrum IFFT oversampling factor
    bool ertm_debug_output_enabled = false;   // Publish UE-side eRTM debug spectra over ZMQ
    double ertm_dl_rf_delay_samples = 0.0;    // Calibrated downlink RF-chain delay in samples
    double ertm_ul_rf_delay_samples = 0.0;    // Calibrated uplink RF-chain delay in samples
    size_t ertm_report_interval_frames = 32;  // BS eRTM payload cadence in TX frames
    double rx_gain = 0.0;                     // BS uplink RX gain
    size_t rx_channel = 0;                    // BS uplink RX channel index
    std::string rx_antenna;                   // Optional BS uplink receive port
    std::string rx_wire_format = "sc16";      // BS uplink RX wire format
    std::string rx_device_args = "";          // BS uplink RX device args override (empty = shared TX device)
    std::string rx_clock_source = "";         // BS uplink RX clock source override (empty = TX clock source)
    std::string rx_time_source = "";          // BS uplink RX time source override (empty = TX time source)
    double tx_gain = 0.0;                     // UE uplink TX gain
    uint32_t tx_channel = 0;                  // UE uplink TX channel index
    std::string wire_format_tx = "sc16";      // UE uplink TX wire format
    EqualizerConfig equalizer;                // BS uplink equalizer/tracking
};

struct SensingConfig {
    DdConfig dd;
    RdMti rd_mti;
    int capture_port = 19640;
    std::string capture_bind = "0.0.0.0";
    size_t range_fft_size = 1024;  // Range FFT size
    size_t doppler_fft_size = 100; // Doppler FFT size
    size_t view_range_bins = 0;    // Backend RD view width (0 = full range_fft_size)
    size_t view_doppler_bins = 0;  // Backend RD view height (0 = full doppler_fft_size)
    std::string output_mode = kSensingOutputModeDense;
    SensingOnWireFormat on_wire_format = SensingOnWireFormat::ComplexFloat32;
    bool backend_processing_enabled = false;
    bool enable_mti = true; // Initial main-spectrum MTI setting
    std::vector<DataResourceBlock> mask_blocks;
    std::string rx_device_args = "";
    std::string rx_clock_source = "";
    std::string rx_time_source = "";
    std::string rx_wire_format = "sc16"; // BS sensing RX default wire format
    bool joint_rx = false; // One timed RX streamer per sensing device, independent of communication RX
    uint32_t rx_channel_count = 1;                   // Number of sensing RX channels
    std::vector<SensingRxChannelConfig> rx_channels; // Per-channel sensing RX config
    size_t symbol_stride = 20;                       // Default sensing STRD applied at startup
    uint32_t frame_decimation = 1;                   // Keep one complete sensing CPI out of N (1..1000)
    size_t paired_frame_queue_size = 16;             // Keep headroom above the default TX frame queue
    bool bi_enabled = true;
    bool bistatic_phase_reference = false; // LoS phase-only reference before MTI
    float phase_reference_min_coherence = 0.05f;
    std::string delay_correction_mode =
        kSensingDelayCorrectionModeLosTracking; // los_tracking or ertm_absolute
    bool ertm_clock_compensate = true; // Project an available eRTM offset to the current sensing frame
    double los_limit_samples = -1.0;   // Maximum LoS tracking error before using the measured peak (-1 off)
};

struct RadioConfig {
    std::string radio_backend = "uhd"; // "uhd", "sim", "omnisdr", or receive-only "xr1710g"
    bool timed_burst = false;          // UHD TDD only, one timestamp per active interval
    int tx_ahead_frames = 2;           // Submission lead relative to the RX clock
    int tx_advance_samples = 0;        // Fixed hardware delay, local TX samples
    radio::Xr1710gConfig xr1710g;
};

struct UdpEgressPacerConfig {
    bool enabled = false;         // Enable queued/paced UDP egress for decoded payload streams
    double target_mbps = 0.0;     // <=0: auto-estimate from enqueue rate; >0: fixed payload Mbps
    size_t queue_packets = 10240; // Max queued UDP datagrams before dropping oldest
    double max_delay_ms = 0.0;    // Drop queued datagrams older than this; <=0 disables age drop
};

struct NetworkOutputConfig {
    std::string default_out_ip = "127.0.0.1";
    bool mono_sensing_output_enabled = true;
    std::string mono_sensing_ip = "0.0.0.0";
    int mono_sensing_port = 8888;
    bool bi_sensing_output_enabled = true;
    std::string bi_sensing_ip = "0.0.0.0";
    int bi_sensing_port = 8889;
    int control_port = 9999;
    std::string uplink_channel_ip = "0.0.0.0";
    int uplink_channel_port = 12358;
    std::string uplink_pdf_ip = "0.0.0.0";
    int uplink_pdf_port = 12359;
    std::string uplink_constellation_ip = "0.0.0.0";
    int uplink_constellation_port = 12356;
    std::string uplink_self_channel_ip = "0.0.0.0";
    int uplink_self_channel_port = 12360;
    std::string uplink_self_pdf_ip = "0.0.0.0";
    int uplink_self_pdf_port = 12361;
    std::string uplink_self_scan_ip = "0.0.0.0";
    int uplink_self_scan_port = 12352;
    std::string channel_ip = "0.0.0.0";
    int channel_port = 12348;
    std::string pdf_ip = "0.0.0.0";
    int pdf_port = 12349;
    std::string constellation_ip = "0.0.0.0";
    int constellation_port = 12346;
    std::string ocxo_debug_ip = "0.0.0.0";
    int ocxo_debug_port = 12347;
    std::string ertm_debug_ip = "0.0.0.0";
    int ertm_debug_port = 12362;
    std::string udp_output_ip = "127.0.0.1";
    int udp_output_port = 50001;
    std::string udp_input_ip = "0.0.0.0"; // bind address
    int udp_input_port = 50000;
    std::string ul_udp_input_ip = "0.0.0.0"; // UE uplink payload UDP input
    int ul_udp_input_port = 50002;
    std::string ul_udp_output_ip = "127.0.0.1"; // BS decoded uplink UDP output
    int ul_udp_output_port = 50003;
    UdpEgressPacerConfig udp_egress_pacer;
};

struct CpuCoresConfig {
    std::vector<int> downlink_cpu_cores;     // BS: TX/mod/LDPC-encode/UDP-recv; UE: RX/process/bit-processing
    std::vector<int> demod_worker_cpu_cores; // UE CPU demod worker cores; empty = one unbound worker
    std::vector<int> ldpc_worker_cpu_cores;  // UE CPU LDPC decode worker cores; empty = one unbound worker
    std::vector<int>
        sensing_cpu_cores; // Dedicated sensing processing cores; empty = no explicit sensing binding
    std::vector<int> uplink_cpu_cores; // Dedicated uplink thread cores; empty = no explicit uplink binding
    int main_cpu_core = -1;            // Main-thread affinity; -1 = no explicit binding
};

/**
 * @brief Hierarchical text-log filter (see plans/active/hierarchical_logging.md).
 *
 * YAML:
 * @code
 * logging:
 *   default_level: warn
 *   timestamps: false
 *   force_error: true
 *   modules:
 *     demod.ldpc: debug
 *     cuda.demod: warn
 * @endcode
 *
 * Module paths match async_logger::LogModule registry (demod, cuda.ldpc, ...).
 * Unlisted modules inherit their parent; root inherits default_level.
 * Error is always printed when force_error is true.
 */
struct LoggingConfig {
    std::string default_level = "warn"; // off|error|warn|info|debug
    bool timestamps = false;
    bool force_error = true; // unrecoverable Error always emits
    // path -> level name (off|error|warn|info|debug). Missing paths inherit.
    std::map<std::string, std::string> modules;
};

struct MeasurementConfig {
    bool measurement_enable = false;
    std::string measurement_mode = "";
    std::string measurement_run_id = "";
    std::string measurement_output_dir = "";
    size_t measurement_payload_bytes = 1024;
    uint32_t measurement_prbs_seed = 0x5A;
    uint32_t measurement_packets_per_point = 1;
    size_t measurement_max_packets_per_frame = 1; // 0 = unlimited
};

struct ResourcePreviewConfig {
    bool data_resource_blocks_configured = false;
    std::vector<DataResourceBlock> data_resource_blocks;
    size_t payload_re_count = 0;
    size_t non_pilot_re_count = 0;
};

struct ModulationConfig {
    ModulationScheme scheme = ModulationScheme::Qpsk; ///< Payload mapping; control headers remain QPSK.
};

/**
 * @brief Typed runtime configuration.
 *
 * Mirrors the sectioned YAML layout. YAML is parsed once into this structure;
 * hot paths use typed fields instead of querying YAML nodes.
 */
struct Config {
    IqRecordingConfig iq_recording;
    ModulationConfig modulation;
    RadioConfig radio;
    SimConfig simulation; // Channel simulator parameters (used when radio.radio_backend == "sim")
    OfdmFrameConfig ofdm;
    CudaConfig cuda;
    SensingConfig sensing;
    RfSamplingConfig rf_sampling;
    RadioDeviceConfig radio_device;
    ClockTimeConfig clock_time;
    DownlinkConfig downlink;
    DownlinkPipelineConfig downlink_pipeline;
    UplinkConfig uplink;
    SyncTrackingConfig sync_tracking;
    MeasurementConfig measurement;
    NetworkOutputConfig network_output;
    ArqConfig downlink_arq;
    ArqConfig uplink_arq;
    CpuCoresConfig cpu_cores;
    LoggingConfig logging;
    ResourcePreviewConfig resource_preview;
    LdpcDecodeConfig ldpc;

    // Calculate total samples per frame
    size_t samples_per_frame() const { return ofdm.num_symbols * (ofdm.fft_size + ofdm.cp_length); }

    // Calculate synchronization samples
    size_t sync_samples() const { return 2 * samples_per_frame(); }
};

#endif // OPENISAC_CONFIG_CONFIG_HPP
