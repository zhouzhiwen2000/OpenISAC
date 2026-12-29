#ifndef OPENISAC_CONFIG_CONFIGDEFAULTS_HPP
#define OPENISAC_CONFIG_CONFIGDEFAULTS_HPP

#include "link/MeasurementPayload.hpp"
#include <filesystem>
#include "config/FrameLayout.hpp"

inline void normalize_equalizer_config(EqualizerConfig& equalizer) {
    if (equalizer.equalizer_mode != kEqualizerModeZf && equalizer.equalizer_mode != kEqualizerModeMmse) {
        LOG_G_WARN_M(Config) << "Unsupported equalizer_mode='" << equalizer.equalizer_mode
                             << "'. Falling back to '" << kEqualizerModeMmse << "'.";
        equalizer.equalizer_mode = kEqualizerModeMmse;
    }
    equalizer.channel_tracking_mode = normalize_channel_tracking_mode_string(equalizer.channel_tracking_mode);
    if (equalizer.equalizer_mag_floor <= 0.0 || !std::isfinite(equalizer.equalizer_mag_floor)) {
        LOG_G_WARN_M(Config) << "equalizer_mag_floor is invalid. Falling back to 1e-6.";
        equalizer.equalizer_mag_floor = 1e-6;
    }
    if (equalizer.channel_tracking_min_pilot_snr <= 0.0 ||
        !std::isfinite(equalizer.channel_tracking_min_pilot_snr)) {
        LOG_G_WARN_M(Config) << "channel_tracking_min_pilot_snr is invalid. Falling back to 1e-4.";
        equalizer.channel_tracking_min_pilot_snr = 1e-4;
    }
}

/** @brief Validate burst scheduling against the final, shared DL/UL geometry. */
inline void validate_timed_burst(const Config& cfg) {
    if (!cfg.radio.timed_burst)
        return;
    const auto layout = build_duplex_frame_layout(cfg);
    if (cfg.radio.radio_backend != "uhd" || layout.mode != DuplexMode::TDD || !layout.uplink_enabled ||
        layout.ul_count >= layout.num_symbols || layout.ul_count - layout.ul_guard < 2 ||
        !layout.warning.empty() || cfg.samples_per_frame() == 0)
        throw std::runtime_error("radio.timed_burst requires UHD and valid TDD downlink and uplink windows");
    if (cfg.radio.tx_ahead_frames < 1 || cfg.radio.tx_ahead_frames > 32)
        throw std::runtime_error("radio.tx_ahead_frames must be in [1, 32]");
    if (cfg.radio.tx_advance_samples < 0 ||
        static_cast<size_t>(cfg.radio.tx_advance_samples) >= cfg.samples_per_frame())
        throw std::runtime_error("radio.tx_advance_samples must be nonnegative and shorter than a frame");
}

inline Config make_default_bs_config() {
    Config cfg;
    cfg.ofdm.fft_size = 1024;
    cfg.ofdm.cp_length = 128;
    cfg.ofdm.pilot_symbol_pos = 1;
    cfg.ofdm.enable_sec_sync_symbol = false;
    cfg.ofdm.enable_cfo_training_sequence = false;
    cfg.ofdm.cfo_training_period_samples = 16;
    cfg.rf_sampling.sample_rate = 50e6;
    cfg.rf_sampling.bandwidth = 50e6;
    cfg.downlink.center_freq = 2.4e9;
    cfg.downlink.tx_gain = 30.0;
    cfg.downlink.tx_channel = 0;
    cfg.ofdm.zc_root = 29;
    cfg.ofdm.pilot_positions = {571, 631, 692, 752, 812, 872, 933, 993, 29, 89, 150, 210, 270, 330, 391, 451};
    cfg.ofdm.midframe_pilot_symbols = {};
    cfg.ofdm.midframe_pilot_seed = 0x4D46504Cu;
    cfg.ofdm.num_symbols = 100;
    cfg.sensing.output_mode = kSensingOutputModeDense;
    cfg.sensing.on_wire_format = SensingOnWireFormat::ComplexFloat32;
    cfg.sensing.backend_processing_enabled = false;
    cfg.cuda.cuda_mod_pipeline_slots = 2;
    cfg.cuda.cuda_precision_profile = kCudaPrecisionProfileFp32;
    cfg.network_output.mono_sensing_output_enabled = true;
    cfg.network_output.mono_sensing_ip = "";
    cfg.network_output.mono_sensing_port = 8888;
    cfg.network_output.control_port = 9999;
    cfg.network_output.uplink_channel_ip = "0.0.0.0";
    cfg.network_output.uplink_channel_port = 12358;
    cfg.network_output.uplink_pdf_ip = "0.0.0.0";
    cfg.network_output.uplink_pdf_port = 12359;
    cfg.network_output.uplink_constellation_ip = "0.0.0.0";
    cfg.network_output.uplink_constellation_port = 12356;
    cfg.network_output.uplink_self_channel_ip = "0.0.0.0";
    cfg.network_output.uplink_self_channel_port = 12360;
    cfg.network_output.uplink_self_pdf_ip = "0.0.0.0";
    cfg.network_output.uplink_self_pdf_port = 12361;
    cfg.sensing.rx_channel_count = 1;
    cfg.sensing.symbol_stride = 20;
    cfg.downlink_pipeline.tx_circular_buffer_size = 8;
    cfg.downlink_pipeline.data_packet_buffer_size = 256;
    cfg.sensing.paired_frame_queue_size = 16;
    cfg.network_output.udp_input_ip = "0.0.0.0";
    cfg.network_output.udp_input_port = 50000;
    cfg.radio.radio_backend = "uhd";
    cfg.simulation = SimConfig{};
    cfg.measurement.measurement_enable = false;
    cfg.measurement.measurement_mode = "";
    cfg.measurement.measurement_run_id = "";
    cfg.measurement.measurement_output_dir = "";
    cfg.measurement.measurement_payload_bytes = 1024;
    cfg.measurement.measurement_prbs_seed = 0x5A;
    cfg.measurement.measurement_packets_per_point = 1;
    cfg.measurement.measurement_max_packets_per_frame = 1;
    return cfg;
}

inline void normalize_udp_egress_pacer_config(UdpEgressPacerConfig& pacer) {
    if (pacer.target_mbps < 0.0) {
        pacer.target_mbps = 0.0;
    }
    if (pacer.queue_packets == 0) {
        LOG_G_WARN_M(Config) << "udp_egress_pacer_queue_packets=0 is invalid. Clamping to 1.";
        pacer.queue_packets = 1;
    }
    if (pacer.max_delay_ms < 0.0) {
        LOG_G_WARN_M(Config) << "udp_egress_pacer_max_delay_ms<0 is invalid. Clamping to 0 ms.";
        pacer.max_delay_ms = 0.0;
    }
}

inline void normalize_arq_config(ArqConfig& net) {
    if (net.arq_window_packets < 1) {
        LOG_G_WARN_M(Arq) << "arq_window_packets < 1, clamping to 1.";
        net.arq_window_packets = 1;
    }
    if (net.arq_window_packets > kMaxArqWindowPackets) {
        LOG_G_WARN_M(Arq) << "arq_window_packets exceeds the 16-bit sequence half-space; clamping to "
                          << kMaxArqWindowPackets << ".";
        net.arq_window_packets = kMaxArqWindowPackets;
    }
    if (net.arq_ack_bitmap_bits != 64) {
        LOG_G_WARN_M(Arq) << "arq_ack_bitmap_bits must be 64 for first pass; overriding.";
        net.arq_ack_bitmap_bits = 64;
    }
    if (net.arq_retransmit_timeout_ms < 0) {
        net.arq_retransmit_timeout_ms = 0;
    }
    if (net.arq_max_retries < 0) {
        net.arq_max_retries = 0;
    }
    if (net.arq_feedback_interval_ms < 0) {
        net.arq_feedback_interval_ms = 0;
    }
}

inline void normalize_bs_sensing_channels(Config& cfg) {
    normalize_sensing_fft_sizes(cfg, "BS sensing");
    normalize_sensing_view_bins(cfg, "BS sensing");
    cfg.cuda.cuda_precision_profile =
        normalize_cuda_precision_profile_string(cfg.cuda.cuda_precision_profile);
    if (cfg.cuda.cuda_mod_pipeline_slots == 0) {
        LOG_G_WARN_M(Cuda) << "cuda_mod_pipeline_slots=0 is invalid. Clamping to 1.";
        cfg.cuda.cuda_mod_pipeline_slots = 1;
    }
    if (cfg.downlink_pipeline.tx_circular_buffer_size == 0) {
        LOG_G_WARN_M(Config) << "tx_circular_buffer_size=0 is invalid. Clamping to 1.";
        cfg.downlink_pipeline.tx_circular_buffer_size = 1;
    }
    if (cfg.downlink_pipeline.data_packet_buffer_size == 0) {
        LOG_G_WARN_M(Sensing) << "data_packet_buffer_size=0 is invalid. Clamping to 1.";
        cfg.downlink_pipeline.data_packet_buffer_size = 1;
    }
    if (cfg.sensing.paired_frame_queue_size == 0) {
        LOG_G_WARN_M(Sensing) << "paired_frame_queue_size=0 is invalid. Clamping to 1.";
        cfg.sensing.paired_frame_queue_size = 1;
    }
    if (cfg.sensing.frame_decimation < 1 || cfg.sensing.frame_decimation > 1000) {
        throw std::runtime_error("sensing.frame_decimation must be between 1 and 1000");
    }
    if (cfg.sensing.symbol_stride == 0) {
        LOG_G_WARN_M(Sensing) << "sensing_symbol_stride=0 is invalid. Clamping to 1.";
        cfg.sensing.symbol_stride = 1;
    }
    if (cfg.measurement.measurement_enable) {
        if (cfg.measurement.measurement_mode.empty()) {
            cfg.measurement.measurement_mode = "internal_prbs";
        }
        if (!measurement_mode_enabled(cfg)) {
            LOG_G_WARN_M(Config) << "Unsupported BS measurement_mode='" << cfg.measurement.measurement_mode
                                 << "'. Disabling measurement mode.";
            cfg.measurement.measurement_enable = false;
        }
        if (cfg.measurement.measurement_payload_bytes < measurement_payload_header_size()) {
            LOG_G_WARN_M(Config) << "measurement_payload_bytes=" << cfg.measurement.measurement_payload_bytes
                                 << " is smaller than the measurement header. Clamping to "
                                 << measurement_payload_header_size() << '.';
            cfg.measurement.measurement_payload_bytes = measurement_payload_header_size();
        }
        if (cfg.measurement.measurement_packets_per_point == 0) {
            LOG_G_WARN_M(Config) << "measurement_packets_per_point=0 is invalid. Clamping to 1.";
            cfg.measurement.measurement_packets_per_point = 1;
        }
    }
    std::sort(cfg.ofdm.midframe_pilot_symbols.begin(), cfg.ofdm.midframe_pilot_symbols.end());
    cfg.ofdm.midframe_pilot_symbols.erase(
        std::unique(cfg.ofdm.midframe_pilot_symbols.begin(), cfg.ofdm.midframe_pilot_symbols.end()),
        cfg.ofdm.midframe_pilot_symbols.end());
    normalize_equalizer_config(cfg.uplink.equalizer);
    finalize_data_resource_grid_config(cfg, "BS");
    finalize_sensing_mask_config(cfg, "BS");

    auto make_default_ch0 = [&cfg]() {
        SensingRxChannelConfig ch;
        ch.usrp_channel = 0;
        ch.rx_gain = 30.0;
        ch.alignment = SensingRxChannelConfig{}.alignment;
        ch.clock_source = "";
        ch.time_source = "";
        ch.wire_format = "";
        ch.enable_system_delay_estimation = false;
        ch.enable_sensing_output = cfg.network_output.mono_sensing_output_enabled;
        return ch;
    };
    if (cfg.sensing.rx_channels.empty() && cfg.sensing.rx_channel_count > 0) {
        cfg.sensing.rx_channels.push_back(make_default_ch0());
        for (uint32_t i = 1; i < cfg.sensing.rx_channel_count; ++i) {
            auto ch = make_default_ch0();
            ch.usrp_channel = i;
            cfg.sensing.rx_channels.push_back(ch);
        }
    }

    if (cfg.sensing.rx_channel_count == 0) {
        cfg.sensing.rx_channels.clear();
    } else if (cfg.sensing.rx_channels.size() > cfg.sensing.rx_channel_count) {
        cfg.sensing.rx_channels.resize(cfg.sensing.rx_channel_count);
    } else if (cfg.sensing.rx_channels.size() < cfg.sensing.rx_channel_count) {
        const auto base =
            cfg.sensing.rx_channels.empty() ? make_default_ch0() : cfg.sensing.rx_channels.front();
        for (size_t i = cfg.sensing.rx_channels.size(); i < cfg.sensing.rx_channel_count; ++i) {
            auto ch = base;
            ch.usrp_channel = static_cast<uint32_t>(base.usrp_channel + i);
            cfg.sensing.rx_channels.push_back(ch);
        }
    }

    if (cfg.network_output.mono_sensing_ip.empty()) {
        cfg.network_output.mono_sensing_ip = "0.0.0.0";
    }
    if (cfg.network_output.uplink_channel_ip.empty()) {
        cfg.network_output.uplink_channel_ip = "0.0.0.0";
    }
    if (cfg.network_output.uplink_pdf_ip.empty()) {
        cfg.network_output.uplink_pdf_ip = "0.0.0.0";
    }
    if (cfg.network_output.uplink_constellation_ip.empty()) {
        cfg.network_output.uplink_constellation_ip = "0.0.0.0";
    }
    if (cfg.network_output.uplink_self_channel_ip.empty()) {
        cfg.network_output.uplink_self_channel_ip = "0.0.0.0";
    }
    if (cfg.network_output.uplink_self_pdf_ip.empty()) {
        cfg.network_output.uplink_self_pdf_ip = "0.0.0.0";
    }
    if (cfg.network_output.ertm_debug_ip.empty()) {
        cfg.network_output.ertm_debug_ip = "0.0.0.0";
    }
    if (cfg.network_output.mono_sensing_port <= 0) {
        LOG_G_WARN_M(Sensing) << "mono_sensing_port=" << cfg.network_output.mono_sensing_port
                              << " is invalid. Falling back to 8888.";
        cfg.network_output.mono_sensing_port = 8888;
    }
    if (cfg.network_output.ertm_debug_port <= 0 || cfg.network_output.ertm_debug_port > 65535) {
        LOG_G_WARN_M(Ertm) << "ertm_debug_port=" << cfg.network_output.ertm_debug_port
                           << " is invalid. Falling back to 12362.";
        cfg.network_output.ertm_debug_port = 12362;
    }

    cfg.sensing.rx_channel_count = static_cast<uint32_t>(cfg.sensing.rx_channels.size());
    if (cfg.sensing.joint_rx) {
        if (cfg.radio.tx_ahead_frames < 1 || cfg.radio.tx_ahead_frames > 32)
            throw std::runtime_error("Joint RX requires radio.tx_ahead_frames in [1, 32]");
        if (cfg.radio.radio_backend != "uhd")
            throw std::runtime_error("sensing.joint_rx requires radio.radio_backend=uhd");
        const auto& tx =
            cfg.downlink.tx_device_args.empty() ? cfg.radio_device.device_args : cfg.downlink.tx_device_args;
        const auto& ul = cfg.uplink.rx_device_args.empty() ? tx : cfg.uplink.rx_device_args;
        const auto& fallback =
            cfg.sensing.rx_device_args.empty() ? cfg.radio_device.device_args : cfg.sensing.rx_device_args;
        std::map<std::string, std::vector<uint32_t>> ports;
        std::map<std::string, std::string> formats;
        bool has_group = false;
        for (const auto& ch : cfg.sensing.rx_channels) {
            const auto& device = ch.device_args.empty() ? fallback : ch.device_args;
            const auto& wire = ch.wire_format.empty() ? cfg.sensing.rx_wire_format : ch.wire_format;
            auto& ids = ports[device];
            if (std::find(ids.begin(), ids.end(), ch.usrp_channel) != ids.end())
                throw std::runtime_error("Duplicate sensing RX port on the same device");
            if (uplink_enabled(cfg) && device == ul && ch.usrp_channel == cfg.uplink.rx_channel)
                throw std::runtime_error("Joint sensing RX and uplink RX cannot claim the same port");
            if (!ids.empty() && formats.at(device) != wire)
                throw std::runtime_error("Joint RX channels on the same device need the same wire format");
            if (std::abs(static_cast<int64_t>(ch.alignment)) > static_cast<int64_t>(cfg.samples_per_frame()))
                throw std::runtime_error("Joint RX alignment must be within one frame");
            formats[device] = wire;
            ids.push_back(ch.usrp_channel);
            has_group |= ids.size() > 1;
        }
        if (!has_group)
            throw std::runtime_error("sensing.joint_rx needs at least two sensing channels on one device");
    }
}

inline Config make_default_ue_config() {
    Config cfg;
    cfg.ofdm.fft_size = 1024;
    cfg.ofdm.cp_length = 128;
    cfg.ofdm.enable_sec_sync_symbol = false;
    cfg.ofdm.enable_cfo_training_sequence = false;
    cfg.ofdm.cfo_training_period_samples = 16;
    cfg.downlink.center_freq = 2.4e9;
    cfg.ofdm.pilot_positions = {571, 631, 692, 752, 812, 872, 933, 993, 29, 89, 150, 210, 270, 330, 391, 451};
    cfg.ofdm.midframe_pilot_symbols = {};
    cfg.ofdm.midframe_pilot_seed = 0x4D46504Cu;
    cfg.sensing.range_fft_size = 1024;
    cfg.sensing.doppler_fft_size = 100;
    cfg.ofdm.num_symbols = 100;
    cfg.ofdm.sensing_symbol_num = 100;
    cfg.cuda.cuda_demod_pipeline_slots = 3;
    cfg.cuda.cuda_precision_profile = kCudaPrecisionProfileFp32;
    cfg.cuda.cuda_ldpc_decoder_backend = kCudaLdpcDecoderBackendGpu;
    cfg.cuda.cuda_ldpc_worker_buffers = 3;
    cfg.cuda.cuda_ldpc_cross_frame_flush_frames = 2;
    cfg.cuda.cuda_ldpc_cross_frame_flush_us = 1000.0;
    cfg.ofdm.frame_queue_size = 8;
    cfg.sync_tracking.sync_queue_size = 8;
    cfg.ofdm.pilot_symbol_pos = 1;
    cfg.sync_tracking.sync_cfo_alias_search_range_hz = 800000.0;
    cfg.sync_tracking.reset_hold_s = 0.5;
    cfg.rf_sampling.sample_rate = 50e6;
    cfg.rf_sampling.bandwidth = 50e6;
    cfg.rf_sampling.rx_gain = 50.0;
    cfg.rf_sampling.rx_agc_enable = false;
    cfg.rf_sampling.rx_agc_low_threshold_db = 11.0;
    cfg.rf_sampling.rx_agc_high_threshold_db = 13.0;
    cfg.rf_sampling.rx_agc_max_step_db = 3.0;
    cfg.rf_sampling.rx_agc_update_frames = 4;
    cfg.ofdm.zc_root = 29;
    cfg.radio_device.device_args = "";
    cfg.sensing.bi_enabled = true;
    cfg.network_output.bi_sensing_output_enabled = true;
    cfg.network_output.bi_sensing_ip = "";
    cfg.network_output.bi_sensing_port = 8889;
    cfg.network_output.control_port = 10000;
    cfg.network_output.channel_ip = "0.0.0.0";
    cfg.network_output.channel_port = 12348;
    cfg.network_output.pdf_ip = "0.0.0.0";
    cfg.network_output.pdf_port = 12349;
    cfg.network_output.uplink_self_channel_ip = "0.0.0.0";
    cfg.network_output.uplink_self_channel_port = 12350;
    cfg.network_output.uplink_self_pdf_ip = "0.0.0.0";
    cfg.network_output.uplink_self_pdf_port = 12351;
    cfg.network_output.constellation_ip = "0.0.0.0";
    cfg.network_output.constellation_port = 12346;
    cfg.network_output.ocxo_debug_ip = "0.0.0.0";
    cfg.network_output.ocxo_debug_port = 12347;
    cfg.network_output.udp_output_ip = "";
    cfg.sync_tracking.software_sync = true;
    cfg.sync_tracking.predictive_delay = true;
    cfg.sync_tracking.cfo_ewma_enable = true;
    cfg.sync_tracking.cfo_ewma_alpha = 0.02;
    cfg.downlink.equalizer.equalizer_mode = kEqualizerModeMmse;
    cfg.downlink.equalizer.channel_tracking_mode = kChannelTrackingModePilotPhase;
    cfg.downlink.equalizer.equalizer_mag_floor = 1e-6;
    cfg.downlink.equalizer.channel_tracking_min_pilot_snr = 1e-4;
    cfg.sensing.output_mode = kSensingOutputModeDense;
    cfg.sensing.on_wire_format = SensingOnWireFormat::ComplexFloat32;
    cfg.sensing.backend_processing_enabled = false;
    cfg.sensing.symbol_stride = 20;
    cfg.radio.radio_backend = "uhd";
    cfg.simulation = SimConfig{};
    cfg.measurement.measurement_enable = false;
    cfg.measurement.measurement_mode = "";
    cfg.measurement.measurement_run_id = "";
    cfg.measurement.measurement_output_dir = "";
    cfg.measurement.measurement_payload_bytes = 1024;
    cfg.measurement.measurement_prbs_seed = 0x5A;
    cfg.measurement.measurement_packets_per_point = 1;
    cfg.measurement.measurement_max_packets_per_frame = 1;
    return cfg;
}

inline std::string resolve_ue_time_source(const Config& cfg) {
    return cfg.clock_time.time_source.empty() ? std::string("internal") : cfg.clock_time.time_source;
}

/** @brief Reject UE modes unsupported by the external XR1710G RX source. */
inline void validate_xr1710g_ue_config(const Config& cfg) {
    if (cfg.radio.radio_backend != "xr1710g")
        return;
    if (uplink_enabled(cfg) || cfg.downlink_arq.arq_enabled || cfg.uplink.ertm_to_enable)
        throw std::runtime_error("XR1710G is receive-only: disable duplex/uplink, ARQ feedback and eRTM");
    if (cfg.sync_tracking.hardware_sync || cfg.sync_tracking.predictive_delay ||
        !cfg.sync_tracking.software_sync)
        throw std::runtime_error("XR1710G requires software_sync=true, hardware_sync=false and "
                                 "predictive_delay=false; its RF/sample-clock relation is uncalibrated");
    if (cfg.downlink.rx_channel != 0 || cfg.downlink.rx_wire_format != "sc16")
        throw std::runtime_error("XR1710G requires downlink.rx_channel=0 and rx_wire_format=sc16");
    if (cfg.clock_time.clock_source != "internal" || resolve_ue_time_source(cfg) != "internal")
        throw std::runtime_error("XR1710G requires internal clock and time sources; PPS is unsupported");
}

inline void validate_ue_pps_phase_config(const Config& cfg) {
    if (cfg.sync_tracking.ocxo_mode != kOCXOModePpsPhase) {
        return;
    }
    if (!cfg.sync_tracking.hardware_sync) {
        throw std::runtime_error("sync_tracking.ocxo_mode=pps_phase requires "
                                 "sync_tracking.hardware_sync=true.");
    }
    if (!cfg.uplink.ertm_to_enable) {
        throw std::runtime_error("sync_tracking.ocxo_mode=pps_phase requires "
                                 "uplink.ertm_to_enable=true.");
    }
    const std::string time_source = resolve_ue_time_source(cfg);
    if (cfg.clock_time.clock_source != "external" || time_source != "external") {
        throw std::runtime_error("sync_tracking.ocxo_mode=pps_phase requires "
                                 "radio_device.clock_source=external and "
                                 "radio_device.time_source=external; got clock_source='" +
                                 cfg.clock_time.clock_source + "', time_source='" + time_source + "'.");
    }
    if (cfg.sync_tracking.ocxo_pps_initial_ap_max_retries > 3) {
        throw std::runtime_error("sync_tracking.ocxo_pps_initial_ap_max_retries must be in [0, 3].");
    }
    if (!cfg.sync_tracking.ocxo_pps_initial_ap_enable) {
        LOG_G_WARN_M(Config) << "sync_tracking.ocxo_mode=pps_phase has phase-entry AP disabled; "
                                "a large PPS residual may remain and the slew-limited "
                                "Phase PI may not remove it quickly.";
    }
}

inline void finalize_ue_network_defaults(Config& cfg) {
    normalize_sensing_fft_sizes(cfg, "deBS sensing");
    normalize_sensing_view_bins(cfg, "deBS sensing");
    cfg.cuda.cuda_precision_profile =
        normalize_cuda_precision_profile_string(cfg.cuda.cuda_precision_profile);
    if (cfg.cuda.cuda_demod_pipeline_slots == 0) {
        LOG_G_WARN_M(Cuda) << "cuda_demod_pipeline_slots=0 is invalid. Clamping to 1.";
        cfg.cuda.cuda_demod_pipeline_slots = 1;
    }
    cfg.cuda.cuda_ldpc_decoder_backend =
        normalize_cuda_ldpc_decoder_backend_string(cfg.cuda.cuda_ldpc_decoder_backend);
    if (cfg.cuda.cuda_ldpc_worker_buffers < 2) {
        LOG_G_WARN_M(Cuda) << "cuda_ldpc_worker_buffers<2 is invalid. Clamping to 2.";
        cfg.cuda.cuda_ldpc_worker_buffers = 2;
    }
    if (cfg.cuda.cuda_ldpc_cross_frame_flush_frames == 0) {
        LOG_G_WARN_M(Cuda) << "cuda_ldpc_cross_frame_flush_frames=0 is invalid. Clamping to 1.";
        cfg.cuda.cuda_ldpc_cross_frame_flush_frames = 1;
    }
    if (cfg.cuda.cuda_ldpc_cross_frame_flush_us < 0.0) {
        LOG_G_WARN_M(Cuda) << "cuda_ldpc_cross_frame_flush_us<0 is invalid. Clamping to 0 us.";
        cfg.cuda.cuda_ldpc_cross_frame_flush_us = 0.0;
    }
    if (cfg.ofdm.frame_queue_size == 0) {
        LOG_G_WARN_M(Config) << "frame_queue_size=0 is invalid. Clamping to 1.";
        cfg.ofdm.frame_queue_size = 1;
    }
    if (cfg.sync_tracking.sync_queue_size == 0) {
        LOG_G_WARN_M(Config) << "sync_queue_size=0 is invalid. Clamping to 1.";
        cfg.sync_tracking.sync_queue_size = 1;
    }
    if (cfg.sync_tracking.sync_cfo_alias_search_range_hz < 0.0 ||
        !std::isfinite(cfg.sync_tracking.sync_cfo_alias_search_range_hz)) {
        LOG_G_WARN_M(Config) << "sync_cfo_alias_search_range_hz is invalid. Clamping to 0 Hz.";
        cfg.sync_tracking.sync_cfo_alias_search_range_hz = 0.0;
    }
    if (cfg.sync_tracking.reset_hold_s <= 0.0) {
        LOG_G_WARN_M(Sensing) << "reset_hold_s<=0 is invalid. Clamping to 0.5 s.";
        cfg.sync_tracking.reset_hold_s = 0.5;
    }
    if (cfg.sensing.frame_decimation < 1 || cfg.sensing.frame_decimation > 1000) {
        throw std::runtime_error("sensing.frame_decimation must be between 1 and 1000");
    }
    if (cfg.sensing.symbol_stride == 0) {
        LOG_G_WARN_M(Sensing) << "sensing_symbol_stride=0 is invalid. Clamping to 1.";
        cfg.sensing.symbol_stride = 1;
    }
    if (cfg.rf_sampling.rx_agc_update_frames == 0) {
        LOG_G_WARN_M(Config) << "rx_agc_update_frames=0 is invalid. Clamping to 1.";
        cfg.rf_sampling.rx_agc_update_frames = 1;
    }
    if (cfg.rf_sampling.rx_agc_max_step_db <= 0.0) {
        LOG_G_WARN_M(Config) << "rx_agc_max_step_db<=0 is invalid. Clamping to 1 dB.";
        cfg.rf_sampling.rx_agc_max_step_db = 1.0;
    }
    if (cfg.rf_sampling.rx_agc_low_threshold_db >= cfg.rf_sampling.rx_agc_high_threshold_db) {
        LOG_G_WARN_M(Config)
            << "rx_agc_low_threshold_db>=rx_agc_high_threshold_db is invalid. Resetting to 11/13 dB.";
        cfg.rf_sampling.rx_agc_low_threshold_db = 11.0;
        cfg.rf_sampling.rx_agc_high_threshold_db = 13.0;
    }
    normalize_equalizer_config(cfg.downlink.equalizer);
    {
        std::sort(cfg.ofdm.midframe_pilot_symbols.begin(), cfg.ofdm.midframe_pilot_symbols.end());
        cfg.ofdm.midframe_pilot_symbols.erase(
            std::unique(cfg.ofdm.midframe_pilot_symbols.begin(), cfg.ofdm.midframe_pilot_symbols.end()),
            cfg.ofdm.midframe_pilot_symbols.end());
    }
    if (cfg.measurement.measurement_enable) {
        if (cfg.measurement.measurement_mode.empty()) {
            cfg.measurement.measurement_mode = "internal_prbs";
        }
        if (!measurement_mode_enabled(cfg)) {
            LOG_G_WARN_M(Config) << "Unsupported UE measurement_mode='" << cfg.measurement.measurement_mode
                                 << "'. Disabling measurement mode.";
            cfg.measurement.measurement_enable = false;
        }
        if (cfg.measurement.measurement_payload_bytes < measurement_payload_header_size()) {
            LOG_G_WARN_M(Config) << "measurement_payload_bytes=" << cfg.measurement.measurement_payload_bytes
                                 << " is smaller than the measurement header. Clamping to "
                                 << measurement_payload_header_size() << '.';
            cfg.measurement.measurement_payload_bytes = measurement_payload_header_size();
        }
        if (cfg.measurement.measurement_packets_per_point == 0) {
            LOG_G_WARN_M(Config) << "measurement_packets_per_point=0 is invalid. Clamping to 1.";
            cfg.measurement.measurement_packets_per_point = 1;
        }
    }
    finalize_data_resource_grid_config(cfg, "UE");
    finalize_sensing_mask_config(cfg, "UE");
    if (cfg.network_output.bi_sensing_ip.empty())
        cfg.network_output.bi_sensing_ip = "0.0.0.0";
    if (cfg.network_output.channel_ip.empty())
        cfg.network_output.channel_ip = "0.0.0.0";
    if (cfg.network_output.pdf_ip.empty())
        cfg.network_output.pdf_ip = "0.0.0.0";
    if (cfg.network_output.constellation_ip.empty())
        cfg.network_output.constellation_ip = "0.0.0.0";
    if (cfg.network_output.uplink_self_channel_ip.empty())
        cfg.network_output.uplink_self_channel_ip = "0.0.0.0";
    if (cfg.network_output.uplink_self_pdf_ip.empty())
        cfg.network_output.uplink_self_pdf_ip = "0.0.0.0";
    if (cfg.network_output.ertm_debug_ip.empty())
        cfg.network_output.ertm_debug_ip = "0.0.0.0";
    if (cfg.network_output.ertm_debug_port <= 0 || cfg.network_output.ertm_debug_port > 65535) {
        LOG_G_WARN_M(Ertm) << "ertm_debug_port=" << cfg.network_output.ertm_debug_port
                           << " is invalid. Falling back to 12362.";
        cfg.network_output.ertm_debug_port = 12362;
    }
    if (cfg.network_output.ocxo_debug_ip.empty())
        cfg.network_output.ocxo_debug_ip = "0.0.0.0";
    if (cfg.network_output.ocxo_debug_port <= 0 || cfg.network_output.ocxo_debug_port > 65535) {
        LOG_G_WARN_M(Ocxo) << "ocxo_debug_port=" << cfg.network_output.ocxo_debug_port
                           << " is invalid. Falling back to 12347.";
        cfg.network_output.ocxo_debug_port = 12347;
    }
    if (cfg.network_output.udp_output_ip.empty())
        cfg.network_output.udp_output_ip = cfg.network_output.default_out_ip;
    normalize_udp_egress_pacer_config(cfg.network_output.udp_egress_pacer);
}

inline void log_ue_sync_mode(const Config& cfg) {
    if (cfg.sync_tracking.hardware_sync && cfg.sync_tracking.software_sync) {
        LOG_G_INFO_M(Config) << "Both software_sync and hardware_sync are enabled.";
    } else if (cfg.sync_tracking.hardware_sync) {
        LOG_G_INFO_M(Config) << "Hardware sync enabled.";
    } else if (cfg.sync_tracking.software_sync) {
        LOG_G_INFO_M(Config) << "Software sync enabled.";
    } else {
        LOG_G_WARN_M(Config) << "Both software_sync and hardware_sync are disabled.";
    }
    LOG_G_INFO_M(Config) << "Predictive delay compensation "
                         << (cfg.sync_tracking.predictive_delay ? "enabled." : "disabled.");
}

inline void log_ue_agc_mode(const Config& cfg) {
    if (!cfg.rf_sampling.rx_agc_enable) {
        LOG_G_INFO_M(Agc) << "RX AGC disabled. Using fixed RX gain: " << cfg.rf_sampling.rx_gain << " dB";
        return;
    }
    LOG_G_INFO_M(Agc) << "RX AGC enabled. low_threshold_db=" << cfg.rf_sampling.rx_agc_low_threshold_db
                      << ", high_threshold_db=" << cfg.rf_sampling.rx_agc_high_threshold_db
                      << ", max_step_db=" << cfg.rf_sampling.rx_agc_max_step_db
                      << ", update_frames=" << cfg.rf_sampling.rx_agc_update_frames;
}

#endif // OPENISAC_CONFIG_CONFIGDEFAULTS_HPP
