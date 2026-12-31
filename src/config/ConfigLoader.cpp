#include <yaml-cpp/yaml.h>
#include "config/ConfigLoader.hpp"
#include "config/ConfigDefaults.hpp"

#include "runtime/Paths.hpp"

/**
 * @brief Parse the radio_backend + simulation block from a YAML node.
 *
 * Shared by the BS and UE config loaders. Missing keys keep their
 * struct defaults so existing (hardware) configs are unaffected.
 */
void load_simulation_config(const YAML::Node& config, Config& cfg) {
    if (config["radio"] && config["radio"].IsMap() && config["radio"]["radio_backend"]) {
        cfg.radio.radio_backend = config["radio"]["radio_backend"].as<std::string>();
    }
    if (cfg.radio.radio_backend != "uhd" && cfg.radio.radio_backend != "sim" &&
        cfg.radio.radio_backend != "omnisdr" && cfg.radio.radio_backend != "xr1710g") {
        throw std::runtime_error("Unknown radio.radio_backend: " + cfg.radio.radio_backend);
    }
    const auto radio_node = config["radio"];
    if (radio_node && radio_node.IsMap()) {
        if (radio_node["timed_burst"])
            cfg.radio.timed_burst = radio_node["timed_burst"].as<bool>();
        if (radio_node["tx_ahead_frames"])
            cfg.radio.tx_ahead_frames = radio_node["tx_ahead_frames"].as<int>();
        if (radio_node["tx_advance_samples"])
            cfg.radio.tx_advance_samples = radio_node["tx_advance_samples"].as<int>();
        if (radio_node["xr1710g_shm"])
            cfg.radio.xr1710g.shm_name = radio_node["xr1710g_shm"].as<std::string>();
        if (radio_node["xr1710g_center_freq"])
            cfg.radio.xr1710g.center_freq = radio_node["xr1710g_center_freq"].as<double>();
        if (radio_node["xr1710g_attach_timeout_s"])
            cfg.radio.xr1710g.attach_timeout_s = radio_node["xr1710g_attach_timeout_s"].as<double>();
        if (radio_node["xr1710g_pll_command"])
            cfg.radio.xr1710g.pll_command = radio_node["xr1710g_pll_command"].as<std::string>();
    }
    cfg.radio.xr1710g.sample_rate = cfg.rf_sampling.sample_rate;
    if (config["simulation"] && config["simulation"].IsMap()) {
        const YAML::Node& sim_node = config["simulation"];
        SimConfig& sim = cfg.simulation;
        if (sim_node["session"])
            sim.session = sim_node["session"].as<std::string>();
        if (sim_node["enable_comm_rx"])
            sim.enable_comm_rx = sim_node["enable_comm_rx"].as<bool>();
        if (sim_node["enable_sensing_rx"])
            sim.enable_sensing_rx = sim_node["enable_sensing_rx"].as<bool>();
        if (sim_node["enable_uplink"])
            sim.enable_uplink = sim_node["enable_uplink"].as<bool>();
        if (sim_node["pacing_enabled"])
            sim.pacing_enabled = sim_node["pacing_enabled"].as<bool>();
        if (sim_node["noise_power_dbfs"])
            sim.noise_power_dbfs = sim_node["noise_power_dbfs"].as<double>();
        if (sim_node["snr_control_enable"])
            sim.snr_control_enable = sim_node["snr_control_enable"].as<bool>();
        if (sim_node["target_snr_db"])
            sim.target_snr_db = sim_node["target_snr_db"].as<double>();
        if (sim_node["control_port"])
            sim.control_port = sim_node["control_port"].as<int>();
        if (sim_node["cfo_hz"])
            sim.cfo_hz = sim_node["cfo_hz"].as<double>();
        if (sim_node["sample_rate_offset_ppm"])
            sim.sample_rate_offset_ppm = sim_node["sample_rate_offset_ppm"].as<double>();
        if (sim_node["timing_offset_samples"])
            sim.timing_offset_samples = sim_node["timing_offset_samples"].as<int>();
        if (sim_node["array_spacing_m"])
            sim.array_spacing_m = sim_node["array_spacing_m"].as<double>();
        if (sim_node["array_spacing_lambda"])
            sim.array_spacing_lambda = sim_node["array_spacing_lambda"].as<double>();
        if (sim_node["ring_capacity_samples"])
            sim.ring_capacity_samples = sim_node["ring_capacity_samples"].as<size_t>();
        if (sim_node["steering_override_file"])
            sim.steering_override_file = sim_node["steering_override_file"].as<std::string>();
        auto load_tap_seq = [](const YAML::Node& seq, std::vector<SimMultipathTap>& out_list) {
            out_list.clear();
            for (const auto& node : seq) {
                SimMultipathTap tap;
                if (node["delay_samples"])
                    tap.delay_samples = node["delay_samples"].as<int>();
                if (node["gain_db"])
                    tap.gain_db = node["gain_db"].as<double>();
                if (node["phase_deg"])
                    tap.phase_deg = node["phase_deg"].as<double>();
                out_list.push_back(tap);
            }
        };
        if (sim_node["comm_multipath_taps"] && sim_node["comm_multipath_taps"].IsSequence()) {
            load_tap_seq(sim_node["comm_multipath_taps"], sim.comm_multipath_taps);
        }
        auto load_target_seq = [](const YAML::Node& seq, std::vector<SimTarget>& out_list) {
            out_list.clear();
            for (const auto& node : seq) {
                SimTarget tgt;
                if (node["range_m"])
                    tgt.range_m = node["range_m"].as<double>();
                if (node["velocity_mps"])
                    tgt.velocity_mps = node["velocity_mps"].as<double>();
                if (node["gain_db"])
                    tgt.gain_db = node["gain_db"].as<double>();
                if (node["angle_deg"])
                    tgt.angle_deg = node["angle_deg"].as<double>();
                out_list.push_back(tgt);
            }
        };
        if (sim_node["targets"] && sim_node["targets"].IsSequence()) {
            load_target_seq(sim_node["targets"], sim.targets);
        }
        if (sim_node["bistatic_targets"] && sim_node["bistatic_targets"].IsSequence()) {
            load_target_seq(sim_node["bistatic_targets"], sim.bistatic_targets);
        }
    }
}

// Parse the duplexing block. Shared by the BS and UE config loaders so both
// agree on the DL/UL/guard symbol partition. Schema:
//   uplink:
//     enabled: true | false
//     duplex_mode: tdd | fdd
//     symbol_start: <size_t>     # TDD: first uplink OFDM symbol
//     symbol_count: <size_t>     # TDD: uplink symbol count (0 => uplink off)
//     guard_symbols: <size_t>    # TDD: guard symbols at the DL->UL boundary
//     center_freq: <double>      # FDD only: uplink carrier (Hz)
//   bs_dl_ul_timing_diff: <int>  # BS startup default (samples)
//   ue_timing_advance: <int>     # UE startup default (samples)
inline void load_duplex_config(const YAML::Node& config, Config& cfg) {
    const YAML::Node ul = config["uplink"] && config["uplink"].IsMap() ? config["uplink"] : YAML::Node();
    if (ul["enabled"]) {
        cfg.uplink.enabled = ul["enabled"].as<bool>();
    }
    if (ul["duplex_mode"]) {
        const std::string raw = ul["duplex_mode"].as<std::string>();
        DuplexMode mode = cfg.uplink.duplex.mode;
        if (parse_duplex_mode_string(raw, mode)) {
            cfg.uplink.duplex.mode = mode;
        }
    }
    if (ul) {
        if (ul["symbol_start"])
            cfg.uplink.duplex.ul_symbol_start = ul["symbol_start"].as<size_t>();
        if (ul["symbol_count"])
            cfg.uplink.duplex.ul_symbol_count = ul["symbol_count"].as<size_t>();
        if (ul["guard_symbols"])
            cfg.uplink.duplex.ul_guard_symbols = ul["guard_symbols"].as<size_t>();
        if (cfg.uplink.duplex.mode == DuplexMode::FDD && ul["center_freq"]) {
            cfg.uplink.duplex.ul_center_freq = ul["center_freq"].as<double>();
        }
        if (ul["debug_self_channel"])
            cfg.uplink.debug_self_channel = ul["debug_self_channel"].as<bool>();
        if (ul["debug_self_scan_spectrum"])
            cfg.uplink.debug_self_scan_spectrum = ul["debug_self_scan_spectrum"].as<bool>();
        if (ul["debug_self_scan_slice_samples"]) {
            // 0 keeps the runtime default: one OFDM symbol (fft + CP).
            cfg.uplink.debug_self_scan_slice_samples = ul["debug_self_scan_slice_samples"].as<size_t>();
        }
        if (ul["ertm_to_enable"])
            cfg.uplink.ertm_to_enable = ul["ertm_to_enable"].as<bool>();
        if (ul["ertm_timing_metric"]) {
            cfg.uplink.ertm_timing_metric =
                normalize_ertm_timing_metric_string(ul["ertm_timing_metric"].as<std::string>());
        }
        if (ul["ertm_debug_output_enabled"]) {
            cfg.uplink.ertm_debug_output_enabled = ul["ertm_debug_output_enabled"].as<bool>();
        }
        if (ul["ertm_dl_rf_delay_samples"]) {
            cfg.uplink.ertm_dl_rf_delay_samples = ul["ertm_dl_rf_delay_samples"].as<double>();
        }
        if (ul["ertm_ul_rf_delay_samples"]) {
            cfg.uplink.ertm_ul_rf_delay_samples = ul["ertm_ul_rf_delay_samples"].as<double>();
        }
        if (ul["ertm_report_interval_frames"]) {
            cfg.uplink.ertm_report_interval_frames =
                std::max<size_t>(1, ul["ertm_report_interval_frames"].as<size_t>());
        }
    }
    if (cfg.uplink.duplex.mode != DuplexMode::FDD) {
        cfg.uplink.duplex.ul_center_freq = 0.0;
    }
    if (ul["bs_dl_ul_timing_diff"]) {
        cfg.uplink.bs_dl_ul_timing_diff = ul["bs_dl_ul_timing_diff"].as<int32_t>();
    }
    if (ul["ue_timing_advance"]) {
        cfg.uplink.ue_timing_advance = ul["ue_timing_advance"].as<int32_t>();
    }
    if (ul["idle_waveform"]) {
        cfg.uplink.idle_waveform =
            normalize_uplink_idle_waveform_string(ul["idle_waveform"].as<std::string>());
    }
    const YAML::Node net = config["network_output"] && config["network_output"].IsMap()
                               ? config["network_output"]
                               : YAML::Node();
    if (net["self_channel_ip"]) {
        cfg.network_output.uplink_self_channel_ip = net["self_channel_ip"].as<std::string>();
    }
    if (net["self_channel_port"]) {
        cfg.network_output.uplink_self_channel_port = net["self_channel_port"].as<int>();
    }
    if (net["self_pdf_ip"]) {
        cfg.network_output.uplink_self_pdf_ip = net["self_pdf_ip"].as<std::string>();
    }
    if (net["self_pdf_port"]) {
        cfg.network_output.uplink_self_pdf_port = net["self_pdf_port"].as<int>();
    }
    if (net["self_scan_ip"]) {
        cfg.network_output.uplink_self_scan_ip = net["self_scan_ip"].as<std::string>();
    }
    if (net["self_scan_port"]) {
        cfg.network_output.uplink_self_scan_port = net["self_scan_port"].as<int>();
    }
}

namespace config_detail {
inline YAML::Node section_node(const YAML::Node& config, const char* key) {
    const YAML::Node section = config[key];
    return (section && section.IsMap()) ? section : YAML::Node();
}

inline YAML::Node radio_device_section(const YAML::Node& config) {
    const YAML::Node device = section_node(config, "radio_device");
    const YAML::Node legacy = section_node(config, "usrp_device");
    if (!legacy.IsMap())
        return device;
    if (!device.IsMap())
        return legacy;
    YAML::Node merged = YAML::Clone(legacy);
    for (const auto& entry : device)
        merged[entry.first.as<std::string>()] = entry.second;
    return merged;
}

inline bool reject_top_level_config_values(const YAML::Node& config, const char* context_name) {
    if (!config || !config.IsMap()) {
        LOG_G_ERROR_M(Config) << context_name << " root must be a YAML mapping of section maps.";
        return false;
    }
    for (auto it = config.begin(); it != config.end(); ++it) {
        const std::string key = it->first.as<std::string>();
        const YAML::Node value = it->second;
        if (!value.IsMap()) {
            LOG_G_ERROR_M(Config) << context_name << " top-level key '" << key
                                  << "' is no longer supported. Move settings under their section.";
            return false;
        }
    }
    return true;
}

template <typename T> inline void load_value(const YAML::Node& section, const char* key, T& value) {
    if (section && section[key]) {
        value = section[key].as<T>();
    }
}

inline void load_pilot_symbol_pos(const YAML::Node& ofdm, OfdmFrameConfig& frame) {
    if (ofdm && ofdm["sync_pos"] && ofdm["pilot_symbol_pos"])
        throw std::runtime_error("Specify only one of sync_pos and pilot_symbol_pos.");
    load_value(ofdm, ofdm && ofdm["pilot_symbol_pos"] ? "pilot_symbol_pos" : "sync_pos",
               frame.pilot_symbol_pos);
}

inline void load_ldpc_decode_config(const YAML::Node& section, LdpcDecodeConfig& cfg) {
    if (section && section["code_mode"]) {
        const auto mode = section["code_mode"].as<std::string>();
        if (mode != "short" && mode != "long" && mode != "nr_bg2")
            throw std::invalid_argument("ldpc.code_mode must be short, long or nr_bg2");
        cfg.profile.long_code = mode == "long";
        cfg.profile.nr_bg2 = mode == "nr_bg2";
    }
    load_value(section, "long_info_bits", cfg.profile.long_info_bits);
    if (section && section["outer_code"]) {
        const auto outer = section["outer_code"].as<std::string>();
        if (outer == "none")
            cfg.profile.outer = PayloadOuterCode::None;
        else if (outer == "bch2_crc24")
            cfg.profile.outer = PayloadOuterCode::Bch2Crc24;
        else if (outer == "bch4_crc24")
            cfg.profile.outer = PayloadOuterCode::Bch4Crc24;
        else
            throw std::invalid_argument("ldpc.outer_code must be none, bch2_crc24 or bch4_crc24");
    }
    if (section && section["code_rate"])
        cfg.code_rate = parse_ldpc_code_rate(section["code_rate"].as<std::string>());
    load_value(section, "decoder_iterations", cfg.decoder_iterations);
    load_value(section, "nms_normalization_factor", cfg.nms_normalization_factor);
    load_value(section, "fixed_point", cfg.fixed_point);
    load_value(section, "fixed_point_scale", cfg.fixed_point_scale);
    validate_ldpc_decode_config(cfg);
}

inline void load_logging_config(const YAML::Node& config, LoggingConfig& logging) {
    const YAML::Node section = section_node(config, "logging");
    if (!section) {
        return;
    }
    load_value(section, "default_level", logging.default_level);
    load_value(section, "timestamps", logging.timestamps);
    load_value(section, "force_error", logging.force_error);
    if (section["modules"] && section["modules"].IsMap()) {
        logging.modules.clear();
        for (auto it = section["modules"].begin(); it != section["modules"].end(); ++it) {
            if (!it->first || !it->second || !it->second.IsScalar()) {
                continue;
            }
            logging.modules[it->first.as<std::string>()] = it->second.as<std::string>();
        }
    }
}

inline bool yaml_node_is_blank_scalar(const YAML::Node& node) {
    if (!node || !node.IsScalar())
        return false;
    const std::string raw = node.as<std::string>();
    return raw.find_first_not_of(" \t\r\n") == std::string::npos;
}

inline void load_optional_int_yaml(const YAML::Node& node, int& value) {
    if (!node || yaml_node_is_blank_scalar(node))
        return;
    value = node.as<int>();
}

inline bool load_resource_blocks_from_yaml(std::vector<DataResourceBlock>& out_blocks,
                                           const YAML::Node& config, const char* key,
                                           const char* context_name, bool* key_present = nullptr) {
    const YAML::Node blocks = config[key];
    if (!blocks) {
        if (key_present != nullptr) {
            *key_present = false;
        }
        out_blocks.clear();
        return true;
    }
    if (!blocks.IsSequence()) {
        LOG_G_ERROR_M(Config) << context_name << " key '" << key << "' must be a YAML sequence.";
        return false;
    }
    if (key_present != nullptr) {
        *key_present = true;
    }

    out_blocks.clear();
    out_blocks.reserve(blocks.size());
    for (size_t idx = 0; idx < blocks.size(); ++idx) {
        const YAML::Node& node = blocks[idx];
        if (!node.IsMap()) {
            LOG_G_ERROR_M(Config) << context_name << ' ' << key << "[" << idx << "] must be a YAML map.";
            return false;
        }
        if (!node["symbol_start"] || !node["symbol_count"] || !node["subcarrier_start"] ||
            !node["subcarrier_count"]) {
            LOG_G_ERROR_M(Config)
                << context_name << ' ' << key << "[" << idx
                << "] must define symbol_start, symbol_count, subcarrier_start, and subcarrier_count.";
            return false;
        }

        DataResourceBlock block;
        if (std::strcmp(key, "data_resource_blocks") == 0 && node["kind"]) {
            const std::string raw_kind = node["kind"].as<std::string>();
            if (!parse_data_resource_block_kind_string(raw_kind, block.kind)) {
                LOG_G_ERROR_M(Sensing) << context_name << ' ' << key << "[" << idx << "] kind must be '"
                                       << kDataResourceBlockKindPayload << "' or '"
                                       << kDataResourceBlockKindSensingPilot << "'.";
                return false;
            }
        }
        block.symbol_start = node["symbol_start"].as<size_t>();
        block.symbol_count = node["symbol_count"].as<size_t>();
        block.subcarrier_start = node["subcarrier_start"].as<size_t>();
        block.subcarrier_count = node["subcarrier_count"].as<size_t>();
        out_blocks.push_back(block);
    }
    return true;
}

inline bool load_data_resource_blocks_from_yaml(Config& cfg, const YAML::Node& config,
                                                const char* context_name) {
    bool key_present = false;
    if (!load_resource_blocks_from_yaml(cfg.resource_preview.data_resource_blocks, config,
                                        "data_resource_blocks", context_name, &key_present)) {
        return false;
    }
    cfg.resource_preview.data_resource_blocks_configured = key_present;
    return true;
}

inline bool load_sensing_mask_blocks_from_yaml(Config& cfg, const YAML::Node& config,
                                               const char* context_name) {
    return load_resource_blocks_from_yaml(cfg.sensing.mask_blocks, config, "mask_blocks", context_name);
}
// Normalize each SOS once, then check stability at the actual single-precision coefficients.
inline void load_rd_mti(Config& cfg, const YAML::Node& sensing) {
    auto& filter = cfg.sensing.rd_mti;
    filter = {};
    const auto node = sensing["mti"];
    if (!node)
        return;
    if (!node.IsMap())
        throw std::invalid_argument("sensing.mti must be a mapping");
    const auto mode = node["mode"] ? node["mode"].as<std::string>() : "tunable";
    if (mode == "tunable") {
        const double hz = node["cutoff_hz"] ? node["cutoff_hz"].as<double>() : 0;
        if (!std::isfinite(hz) || hz < 0 || hz > RdMti::max_decihz / 10.0 ||
            std::abs(hz * 10 - std::round(hz * 10)) > 1e-7)
            throw std::invalid_argument("sensing.mti.cutoff_hz must be 0..52428.5 in 0.1 Hz steps");
        const auto mask = analyze_compact_sensing_mask(cfg);
        const auto stride = mask.local_delay_doppler_supported
                                ? mask.implicit_symbol_stride
                                : std::max<size_t>(1, cfg.sensing.symbol_stride);
        const double fs = cfg.rf_sampling.sample_rate / (cfg.ofdm.fft_size + cfg.ofdm.cp_length) / stride;
        if (hz && !(hz < fs / 2))
            throw std::invalid_argument("sensing.mti.cutoff_hz must be below slow-time Nyquist");
        filter = RdMti::design(static_cast<uint32_t>(std::llround(hz * 10)), fs);
        return;
    }
    if (mode != "custom")
        throw std::invalid_argument("sensing.mti.mode must be tunable or custom");
    const auto rows = node["sos"];
    if (!rows || !rows.IsSequence() || !rows.size() || rows.size() > 8)
        throw std::invalid_argument("sensing.mti.sos requires 1..8 sections");
    filter.custom = true;
    for (size_t i = 0; i < 8; ++i) {
        auto& c = filter.sos[i];
        if (i >= rows.size()) {
            std::fill_n(c, 6, 0.f);
            c[0] = c[3] = 1;
            continue;
        }
        const auto row = rows[i];
        if (!row.IsSequence() || row.size() != 6)
            throw std::invalid_argument("Expected MTI SOS [b0,b1,b2,a0,a1,a2]");
        const double a0 = row[3].as<double>();
        if (!std::isfinite(a0) || a0 == 0)
            throw std::invalid_argument("Invalid MTI SOS a0");
        for (size_t j = 0; j < 6; ++j) {
            c[j] = static_cast<float>(row[j].as<double>() / a0);
            if (!std::isfinite(c[j]))
                throw std::invalid_argument("Invalid MTI SOS coefficient");
        }
        if (std::abs(c[5]) >= 1 || std::abs(c[4]) >= 1.0 + c[5])
            throw std::invalid_argument("Unstable sensing.mti.sos section " + std::to_string(i + 1));
    }
}
} // namespace config_detail
inline void load_bs_downlink_arq_config(const YAML::Node& downlink, ArqConfig& net) {
    config_detail::load_value(downlink, "arq_enabled", net.arq_enabled);
    config_detail::load_value(downlink, "arq_window_packets", net.arq_window_packets);
    config_detail::load_value(downlink, "arq_retransmit_timeout_ms", net.arq_retransmit_timeout_ms);
    config_detail::load_value(downlink, "arq_max_retries", net.arq_max_retries);
}

inline void load_ue_downlink_arq_config(const YAML::Node& downlink, ArqConfig& net) {
    config_detail::load_value(downlink, "arq_enabled", net.arq_enabled);
    config_detail::load_value(downlink, "arq_ordered_delivery", net.arq_ordered_delivery);
    config_detail::load_value(downlink, "arq_window_packets", net.arq_window_packets);
    config_detail::load_value(downlink, "arq_feedback_interval_ms", net.arq_feedback_interval_ms);
}

inline void load_bs_uplink_arq_config(const YAML::Node& uplink, ArqConfig& net) {
    config_detail::load_value(uplink, "arq_enabled", net.arq_enabled);
    config_detail::load_value(uplink, "arq_ordered_delivery", net.arq_ordered_delivery);
    config_detail::load_value(uplink, "arq_window_packets", net.arq_window_packets);
    config_detail::load_value(uplink, "arq_feedback_interval_ms", net.arq_feedback_interval_ms);
}

inline void load_ue_uplink_arq_config(const YAML::Node& uplink, ArqConfig& net) {
    config_detail::load_value(uplink, "arq_enabled", net.arq_enabled);
    config_detail::load_value(uplink, "arq_window_packets", net.arq_window_packets);
    config_detail::load_value(uplink, "arq_retransmit_timeout_ms", net.arq_retransmit_timeout_ms);
    config_detail::load_value(uplink, "arq_max_retries", net.arq_max_retries);
}

bool load_bs_config_from_yaml(Config& cfg, const std::string& filepath) {
    if (!path_exists(filepath)) {
        return false;
    }
    try {
        YAML::Node config = YAML::LoadFile(filepath);
        if (!config_detail::reject_top_level_config_values(config, "BS config")) {
            return false;
        }
        const YAML::Node ofdm = config_detail::section_node(config, "ofdm_frame");
        const YAML::Node cuda = config_detail::section_node(config, "cuda");
        const YAML::Node sensing = config_detail::section_node(config, "sensing");
        const YAML::Node rf = config_detail::section_node(config, "rf_sampling");
        const YAML::Node device = config_detail::radio_device_section(config);
        const YAML::Node clock = config_detail::section_node(config, "clock_time");
        const YAML::Node downlink = config_detail::section_node(config, "downlink");
        const YAML::Node uplink = config_detail::section_node(config, "uplink");
        const YAML::Node measurement = config_detail::section_node(config, "measurement");
        const YAML::Node network = config_detail::section_node(config, "network_output");
        const YAML::Node cpu = config_detail::section_node(config, "cpu_cores");
        const YAML::Node runtime = config_detail::section_node(config, "runtime");
        const YAML::Node resource_preview = config_detail::section_node(config, "resource_preview");
        const YAML::Node ldpc = config_detail::section_node(config, "ldpc");

        config_detail::load_ldpc_decode_config(ldpc, cfg.ldpc);
        const YAML::Node modulation = config_detail::section_node(config, "modulation");
        if (modulation["scheme"]) {
            cfg.modulation.scheme = parse_modulation_scheme(modulation["scheme"].as<std::string>());
        }
        if (cfg.ldpc.profile.nr_bg2 && cfg.modulation.scheme != ModulationScheme::Qpsk)
            throw std::invalid_argument("ldpc.code_mode nr_bg2 requires modulation.scheme QPSK");

        config_detail::load_value(ofdm, "fft_size", cfg.ofdm.fft_size);
        config_detail::load_value(ofdm, "cp_length", cfg.ofdm.cp_length);
        config_detail::load_pilot_symbol_pos(ofdm, cfg.ofdm);
        config_detail::load_value(ofdm, "enable_sec_sync_symbol", cfg.ofdm.enable_sec_sync_symbol);
        config_detail::load_value(ofdm, "enable_cfo_training_sequence",
                                  cfg.ofdm.enable_cfo_training_sequence);
        config_detail::load_value(ofdm, "cfo_training_period_samples", cfg.ofdm.cfo_training_period_samples);
        config_detail::load_value(ofdm, "zc_root", cfg.ofdm.zc_root);
        config_detail::load_value(ofdm, "num_symbols", cfg.ofdm.num_symbols);
        config_detail::load_value(ofdm, "sensing_symbol_num", cfg.ofdm.sensing_symbol_num);
        if (ofdm["pilot_positions"]) {
            cfg.ofdm.pilot_positions = ofdm["pilot_positions"].as<std::vector<size_t>>();
        }
        if (ofdm["midframe_pilot_symbols"]) {
            cfg.ofdm.midframe_pilot_symbols = ofdm["midframe_pilot_symbols"].as<std::vector<size_t>>();
        }
        config_detail::load_value(ofdm, "midframe_pilot_seed", cfg.ofdm.midframe_pilot_seed);

        if (cuda["cuda_precision_profile"]) {
            cfg.cuda.cuda_precision_profile =
                normalize_cuda_precision_profile_string(cuda["cuda_precision_profile"].as<std::string>());
        }
        config_detail::load_value(cuda, "cuda_mod_pipeline_slots", cfg.cuda.cuda_mod_pipeline_slots);

        cfg.sensing.dd.update(sensing);
        cfg.iq_recording.update(config["iq_recording"]);
        config_detail::load_value(sensing, "capture_port", cfg.sensing.capture_port);
        config_detail::load_value(sensing, "capture_bind", cfg.sensing.capture_bind);
        config_detail::load_value(sensing, "range_fft_size", cfg.sensing.range_fft_size);
        config_detail::load_value(sensing, "doppler_fft_size", cfg.sensing.doppler_fft_size);
        config_detail::load_value(sensing, "view_range_bins", cfg.sensing.view_range_bins);
        config_detail::load_value(sensing, "view_doppler_bins", cfg.sensing.view_doppler_bins);
        config_detail::load_value(sensing, "output_mode", cfg.sensing.output_mode);
        if (sensing["on_wire_format"]) {
            cfg.sensing.on_wire_format =
                parse_sensing_on_wire_format_string(sensing["on_wire_format"].as<std::string>());
        }
        config_detail::load_value(sensing, "backend_processing_enabled",
                                  cfg.sensing.backend_processing_enabled);
        config_detail::load_value(sensing, "rx_device_args", cfg.sensing.rx_device_args);
        config_detail::load_value(sensing, "rx_clock_source", cfg.sensing.rx_clock_source);
        config_detail::load_value(sensing, "rx_time_source", cfg.sensing.rx_time_source);
        config_detail::load_value(sensing, "rx_wire_format", cfg.sensing.rx_wire_format);
        config_detail::load_value(sensing, "enable_mti", cfg.sensing.enable_mti);
        config_detail::load_value(sensing, "symbol_stride", cfg.sensing.symbol_stride);
        config_detail::load_value(sensing, "frame_decimation", cfg.sensing.frame_decimation);
        config_detail::load_value(sensing, "paired_frame_queue_size", cfg.sensing.paired_frame_queue_size);
        config_detail::load_value(sensing, "joint_rx", cfg.sensing.joint_rx);
        const bool has_sensing_count_key = static_cast<bool>(sensing["rx_channel_count"]);
        if (has_sensing_count_key) {
            cfg.sensing.rx_channel_count = sensing["rx_channel_count"].as<uint32_t>();
        }
        if (sensing["rx_channels"] && sensing["rx_channels"].IsSequence()) {
            cfg.sensing.rx_channels.clear();
            for (const auto& node : sensing["rx_channels"]) {
                SensingRxChannelConfig ch;
                if (node["usrp_channel"])
                    ch.usrp_channel = node["usrp_channel"].as<uint32_t>();
                if (node["device_args"])
                    ch.device_args = node["device_args"].as<std::string>();
                if (node["clock_source"])
                    ch.clock_source = node["clock_source"].as<std::string>();
                if (node["time_source"])
                    ch.time_source = node["time_source"].as<std::string>();
                if (node["wire_format"])
                    ch.wire_format = node["wire_format"].as<std::string>();
                if (node["rx_gain"])
                    ch.rx_gain = node["rx_gain"].as<double>();
                if (node["alignment"])
                    ch.alignment = node["alignment"].as<int32_t>();
                if (node["rx_antenna"])
                    ch.rx_antenna = node["rx_antenna"].as<std::string>();
                if (node["enable_system_delay_estimation"]) {
                    ch.enable_system_delay_estimation = node["enable_system_delay_estimation"].as<bool>();
                }
                if (node["enable_sensing_output"]) {
                    ch.enable_sensing_output = node["enable_sensing_output"].as<bool>();
                }
                config_detail::load_optional_int_yaml(node["rx_cpu_core"], ch.rx_cpu_core);
                config_detail::load_optional_int_yaml(node["processing_cpu_core"], ch.processing_cpu_core);
                cfg.sensing.rx_channels.push_back(ch);
            }
            if (!has_sensing_count_key) {
                cfg.sensing.rx_channel_count = static_cast<uint32_t>(cfg.sensing.rx_channels.size());
            }
        }

        config_detail::load_value(rf, "sample_rate", cfg.rf_sampling.sample_rate);
        config_detail::load_value(rf, "bandwidth", cfg.rf_sampling.bandwidth);

        config_detail::load_value(device, "device_args", cfg.radio_device.device_args);
        config_detail::load_value(clock, "clock_source", cfg.clock_time.clock_source);
        config_detail::load_value(clock, "time_source", cfg.clock_time.time_source);

        config_detail::load_value(downlink, "center_freq", cfg.downlink.center_freq);
        config_detail::load_value(downlink, "tx_gain", cfg.downlink.tx_gain);
        config_detail::load_value(downlink, "tx_channel", cfg.downlink.tx_channel);
        config_detail::load_value(downlink, "tx_device_args", cfg.downlink.tx_device_args);
        config_detail::load_value(downlink, "tx_clock_source", cfg.downlink.tx_clock_source);
        config_detail::load_value(downlink, "tx_time_source", cfg.downlink.tx_time_source);
        config_detail::load_value(downlink, "wire_format_tx", cfg.downlink.wire_format_tx);
        config_detail::load_value(downlink, "tx_circular_buffer_size",
                                  cfg.downlink_pipeline.tx_circular_buffer_size);
        config_detail::load_value(downlink, "data_packet_buffer_size",
                                  cfg.downlink_pipeline.data_packet_buffer_size);

        config_detail::load_value(uplink, "bs_fft_advance_samples", cfg.uplink.bs_fft_advance_samples);
        if (cfg.uplink.bs_fft_advance_samples < 0 ||
            static_cast<size_t>(cfg.uplink.bs_fft_advance_samples) > cfg.ofdm.cp_length) {
            throw std::runtime_error("uplink.bs_fft_advance_samples must be in [0, ofdm_frame.cp_length]");
        }
        config_detail::load_value(uplink, "rx_gain", cfg.uplink.rx_gain);
        config_detail::load_value(uplink, "rx_channel", cfg.uplink.rx_channel);
        config_detail::load_value(uplink, "rx_antenna", cfg.uplink.rx_antenna);
        config_detail::load_value(uplink, "rx_wire_format", cfg.uplink.rx_wire_format);
        config_detail::load_value(uplink, "rx_device_args", cfg.uplink.rx_device_args);
        config_detail::load_value(uplink, "rx_clock_source", cfg.uplink.rx_clock_source);
        config_detail::load_value(uplink, "rx_time_source", cfg.uplink.rx_time_source);
        config_detail::load_value(uplink, "rx_agc_enable", cfg.rf_sampling.rx_agc_enable);
        config_detail::load_value(uplink, "rx_agc_low_threshold_db", cfg.rf_sampling.rx_agc_low_threshold_db);
        config_detail::load_value(uplink, "rx_agc_high_threshold_db",
                                  cfg.rf_sampling.rx_agc_high_threshold_db);
        config_detail::load_value(uplink, "rx_agc_max_step_db", cfg.rf_sampling.rx_agc_max_step_db);
        config_detail::load_value(uplink, "rx_agc_update_frames", cfg.rf_sampling.rx_agc_update_frames);
        config_detail::load_value(uplink, "equalizer_mode", cfg.uplink.equalizer.equalizer_mode);
        if (uplink["channel_tracking_mode"]) {
            cfg.uplink.equalizer.channel_tracking_mode =
                normalize_channel_tracking_mode_string(uplink["channel_tracking_mode"].as<std::string>());
        }
        config_detail::load_value(uplink, "equalizer_mag_floor", cfg.uplink.equalizer.equalizer_mag_floor);
        config_detail::load_value(uplink, "channel_tracking_min_pilot_snr",
                                  cfg.uplink.equalizer.channel_tracking_min_pilot_snr);

        load_simulation_config(config, cfg);
        if (cfg.radio.radio_backend == "xr1710g") {
            throw std::runtime_error(
                "XR1710G is a receive-only UE backend; BS needs a transmit-capable radio");
        }
        load_duplex_config(config, cfg);

        config_detail::load_value(measurement, "measurement_enable", cfg.measurement.measurement_enable);
        config_detail::load_value(measurement, "measurement_mode", cfg.measurement.measurement_mode);
        config_detail::load_value(measurement, "measurement_run_id", cfg.measurement.measurement_run_id);
        config_detail::load_value(measurement, "measurement_output_dir",
                                  cfg.measurement.measurement_output_dir);
        config_detail::load_value(measurement, "measurement_payload_bytes",
                                  cfg.measurement.measurement_payload_bytes);
        config_detail::load_value(measurement, "measurement_prbs_seed",
                                  cfg.measurement.measurement_prbs_seed);
        config_detail::load_value(measurement, "measurement_packets_per_point",
                                  cfg.measurement.measurement_packets_per_point);
        config_detail::load_value(measurement, "measurement_max_packets_per_frame",
                                  cfg.measurement.measurement_max_packets_per_frame);

        config_detail::load_value(network, "udp_input_ip", cfg.network_output.udp_input_ip);
        config_detail::load_value(network, "udp_input_port", cfg.network_output.udp_input_port);
        config_detail::load_value(network, "udp_output_ip", cfg.network_output.ul_udp_output_ip);
        config_detail::load_value(network, "udp_output_port", cfg.network_output.ul_udp_output_port);
        config_detail::load_value(network, "udp_egress_pacer_enabled",
                                  cfg.network_output.udp_egress_pacer.enabled);
        config_detail::load_value(network, "udp_egress_pacer_target_mbps",
                                  cfg.network_output.udp_egress_pacer.target_mbps);
        config_detail::load_value(network, "udp_egress_pacer_queue_packets",
                                  cfg.network_output.udp_egress_pacer.queue_packets);
        config_detail::load_value(network, "udp_egress_pacer_max_delay_ms",
                                  cfg.network_output.udp_egress_pacer.max_delay_ms);
        config_detail::load_value(network, "mono_sensing_output_enabled",
                                  cfg.network_output.mono_sensing_output_enabled);
        config_detail::load_value(network, "mono_sensing_ip", cfg.network_output.mono_sensing_ip);
        config_detail::load_value(network, "mono_sensing_port", cfg.network_output.mono_sensing_port);
        config_detail::load_value(network, "uplink_channel_ip", cfg.network_output.uplink_channel_ip);
        config_detail::load_value(network, "uplink_channel_port", cfg.network_output.uplink_channel_port);
        config_detail::load_value(network, "uplink_pdf_ip", cfg.network_output.uplink_pdf_ip);
        config_detail::load_value(network, "uplink_pdf_port", cfg.network_output.uplink_pdf_port);
        config_detail::load_value(network, "uplink_constellation_ip",
                                  cfg.network_output.uplink_constellation_ip);
        config_detail::load_value(network, "uplink_constellation_port",
                                  cfg.network_output.uplink_constellation_port);
        config_detail::load_value(network, "ertm_debug_ip", cfg.network_output.ertm_debug_ip);
        config_detail::load_value(network, "ertm_debug_port", cfg.network_output.ertm_debug_port);
        config_detail::load_value(network, "control_port", cfg.network_output.control_port);

        load_bs_downlink_arq_config(downlink, cfg.downlink_arq);
        normalize_arq_config(cfg.downlink_arq);
        load_bs_uplink_arq_config(uplink, cfg.uplink_arq);
        normalize_arq_config(cfg.uplink_arq);

        config_detail::load_value(cpu, "downlink_cpu_cores", cfg.cpu_cores.downlink_cpu_cores);
        config_detail::load_value(cpu, "uplink_cpu_cores", cfg.cpu_cores.uplink_cpu_cores);
        config_detail::load_value(cpu, "main_cpu_core", cfg.cpu_cores.main_cpu_core);
        config_detail::load_logging_config(config, cfg.logging);

        if (!config_detail::load_data_resource_blocks_from_yaml(cfg, resource_preview, "BS config")) {
            return false;
        }
        if (!config_detail::load_sensing_mask_blocks_from_yaml(cfg, resource_preview, "BS config")) {
            return false;
        }
        validate_timed_burst(cfg);
        config_detail::load_rd_mti(cfg, sensing);
        if (cfg.sensing.capture_port < 0 ||
            (cfg.sensing.capture_port &&
             cfg.sensing.capture_port + 2ULL * cfg.sensing.rx_channel_count > 65536))
            throw std::invalid_argument("Invalid sensing.capture_port");
        if (cfg.sensing.dd.enabled && (!cfg.sensing.capture_port || cfg.sensing.output_mode != "dense"))
            throw std::invalid_argument("DD requires dense sensing and a nonzero capture_port");
        if (sensing["dd"])
            cfg.sensing.dd.validate(std::max(cfg.ofdm.fft_size, cfg.sensing.range_fft_size),
                                    cfg.rf_sampling.sample_rate / (cfg.ofdm.fft_size + cfg.ofdm.cp_length));
        normalize_udp_egress_pacer_config(cfg.network_output.udp_egress_pacer);
        return true;
    } catch (const YAML::Exception& e) {
        LOG_G_ERROR_M(Config) << "Error parsing YAML config: " << e.what();
        return false;
    } catch (const std::exception& e) {
        LOG_G_ERROR_M(Config) << "Invalid BS config: " << e.what();
        return false;
    }
}

bool load_ue_config_from_yaml(Config& cfg, const std::string& filepath) {
    if (!path_exists(filepath)) {
        return false;
    }
    try {
        YAML::Node config = YAML::LoadFile(filepath);
        if (!config_detail::reject_top_level_config_values(config, "UE config")) {
            return false;
        }
        const YAML::Node ofdm = config_detail::section_node(config, "ofdm_frame");
        const YAML::Node cuda = config_detail::section_node(config, "cuda");
        const YAML::Node sensing = config_detail::section_node(config, "sensing");
        const YAML::Node rf = config_detail::section_node(config, "rf_sampling");
        const YAML::Node device = config_detail::radio_device_section(config);
        const YAML::Node downlink = config_detail::section_node(config, "downlink");
        const YAML::Node uplink = config_detail::section_node(config, "uplink");
        const YAML::Node sync = config_detail::section_node(config, "sync_tracking");
        const YAML::Node measurement = config_detail::section_node(config, "measurement");
        const YAML::Node network = config_detail::section_node(config, "network_output");
        const YAML::Node cpu = config_detail::section_node(config, "cpu_cores");
        const YAML::Node runtime = config_detail::section_node(config, "runtime");
        const YAML::Node resource_preview = config_detail::section_node(config, "resource_preview");
        const YAML::Node ldpc = config_detail::section_node(config, "ldpc");

        config_detail::load_ldpc_decode_config(ldpc, cfg.ldpc);
        const YAML::Node modulation = config_detail::section_node(config, "modulation");
        if (modulation["scheme"]) {
            cfg.modulation.scheme = parse_modulation_scheme(modulation["scheme"].as<std::string>());
        }
        if (cfg.ldpc.profile.nr_bg2 && cfg.modulation.scheme != ModulationScheme::Qpsk)
            throw std::invalid_argument("ldpc.code_mode nr_bg2 requires modulation.scheme QPSK");

        config_detail::load_value(ofdm, "fft_size", cfg.ofdm.fft_size);
        config_detail::load_value(ofdm, "cp_length", cfg.ofdm.cp_length);
        config_detail::load_pilot_symbol_pos(ofdm, cfg.ofdm);
        config_detail::load_value(ofdm, "enable_sec_sync_symbol", cfg.ofdm.enable_sec_sync_symbol);
        config_detail::load_value(ofdm, "enable_cfo_training_sequence",
                                  cfg.ofdm.enable_cfo_training_sequence);
        config_detail::load_value(ofdm, "cfo_training_period_samples", cfg.ofdm.cfo_training_period_samples);
        config_detail::load_value(ofdm, "num_symbols", cfg.ofdm.num_symbols);
        config_detail::load_value(ofdm, "sensing_symbol_num", cfg.ofdm.sensing_symbol_num);
        config_detail::load_value(ofdm, "frame_queue_size", cfg.ofdm.frame_queue_size);
        config_detail::load_value(ofdm, "zc_root", cfg.ofdm.zc_root);
        if (ofdm["pilot_positions"]) {
            cfg.ofdm.pilot_positions = ofdm["pilot_positions"].as<std::vector<size_t>>();
        }
        if (ofdm["midframe_pilot_symbols"]) {
            cfg.ofdm.midframe_pilot_symbols = ofdm["midframe_pilot_symbols"].as<std::vector<size_t>>();
        }
        config_detail::load_value(ofdm, "midframe_pilot_seed", cfg.ofdm.midframe_pilot_seed);

        if (cuda["cuda_precision_profile"]) {
            cfg.cuda.cuda_precision_profile =
                normalize_cuda_precision_profile_string(cuda["cuda_precision_profile"].as<std::string>());
        }
        config_detail::load_value(cuda, "cuda_demod_pipeline_slots", cfg.cuda.cuda_demod_pipeline_slots);
        if (cuda["cuda_ldpc_decoder_backend"]) {
            cfg.cuda.cuda_ldpc_decoder_backend = normalize_cuda_ldpc_decoder_backend_string(
                cuda["cuda_ldpc_decoder_backend"].as<std::string>());
        }
        config_detail::load_value(cuda, "cuda_ldpc_worker_buffers", cfg.cuda.cuda_ldpc_worker_buffers);
        config_detail::load_value(cuda, "cuda_ldpc_cross_frame_flush_frames",
                                  cfg.cuda.cuda_ldpc_cross_frame_flush_frames);
        config_detail::load_value(cuda, "cuda_ldpc_cross_frame_flush_us",
                                  cfg.cuda.cuda_ldpc_cross_frame_flush_us);

        config_detail::load_value(sensing, "bi_enabled", cfg.sensing.bi_enabled);
        config_detail::load_value(sensing, "ertm_clock_compensate", cfg.sensing.ertm_clock_compensate);
        config_detail::load_value(sensing, "los_limit_samples", cfg.sensing.los_limit_samples);
        const double limit = cfg.sensing.los_limit_samples;
        if (!std::isfinite(limit) || (limit < 0 && limit != -1)) {
            throw std::runtime_error("sensing.los_limit_samples must be -1 or a finite nonnegative value");
        }
        config_detail::load_value(sensing, "bistatic_phase_reference", cfg.sensing.bistatic_phase_reference);
        config_detail::load_value(sensing, "phase_reference_min_coherence",
                                  cfg.sensing.phase_reference_min_coherence);
        uint32_t coherence_bits;
        std::memcpy(&coherence_bits, &cfg.sensing.phase_reference_min_coherence, sizeof(coherence_bits));
        // Positive IEEE-754 float bit ordering also rejects NaN/Inf under fast-math.
        if (coherence_bits == 0 || coherence_bits > 0x3f800000u) {
            throw std::runtime_error("sensing.phase_reference_min_coherence must be in (0, 1]");
        }
        config_detail::load_value(sensing, "range_fft_size", cfg.sensing.range_fft_size);
        config_detail::load_value(sensing, "doppler_fft_size", cfg.sensing.doppler_fft_size);
        config_detail::load_value(sensing, "output_mode", cfg.sensing.output_mode);
        if (sensing["sensing_delay_correction_mode"]) {
            cfg.sensing.delay_correction_mode = normalize_sensing_delay_correction_mode_string(
                sensing["sensing_delay_correction_mode"].as<std::string>());
        }
        if (sensing["on_wire_format"]) {
            cfg.sensing.on_wire_format =
                parse_sensing_on_wire_format_string(sensing["on_wire_format"].as<std::string>());
        }
        config_detail::load_value(sensing, "backend_processing_enabled",
                                  cfg.sensing.backend_processing_enabled);
        config_detail::load_value(sensing, "view_range_bins", cfg.sensing.view_range_bins);
        config_detail::load_value(sensing, "view_doppler_bins", cfg.sensing.view_doppler_bins);
        config_detail::load_value(sensing, "enable_mti", cfg.sensing.enable_mti);
        config_detail::load_value(sensing, "symbol_stride", cfg.sensing.symbol_stride);
        config_detail::load_value(sensing, "frame_decimation", cfg.sensing.frame_decimation);

        config_detail::load_value(rf, "sample_rate", cfg.rf_sampling.sample_rate);
        config_detail::load_value(rf, "bandwidth", cfg.rf_sampling.bandwidth);
        config_detail::load_value(rf, "rx_gain", cfg.rf_sampling.rx_gain);
        config_detail::load_value(rf, "rx_agc_enable", cfg.rf_sampling.rx_agc_enable);
        config_detail::load_value(rf, "rx_agc_low_threshold_db", cfg.rf_sampling.rx_agc_low_threshold_db);
        config_detail::load_value(rf, "rx_agc_high_threshold_db", cfg.rf_sampling.rx_agc_high_threshold_db);
        config_detail::load_value(rf, "rx_agc_max_step_db", cfg.rf_sampling.rx_agc_max_step_db);
        config_detail::load_value(rf, "rx_agc_update_frames", cfg.rf_sampling.rx_agc_update_frames);

        config_detail::load_value(device, "device_args", cfg.radio_device.device_args);
        config_detail::load_value(device, "clock_source", cfg.clock_time.clock_source);
        config_detail::load_value(device, "time_source", cfg.clock_time.time_source);

        config_detail::load_value(downlink, "center_freq", cfg.downlink.center_freq);
        config_detail::load_value(downlink, "rx_wire_format", cfg.downlink.rx_wire_format);
        config_detail::load_value(downlink, "rx_antenna", cfg.downlink.rx_antenna);
        config_detail::load_value(downlink, "rx_channel", cfg.downlink.rx_channel);
        config_detail::load_value(downlink, "equalizer_mode", cfg.downlink.equalizer.equalizer_mode);
        if (downlink["channel_tracking_mode"]) {
            cfg.downlink.equalizer.channel_tracking_mode =
                normalize_channel_tracking_mode_string(downlink["channel_tracking_mode"].as<std::string>());
        }
        config_detail::load_value(downlink, "equalizer_mag_floor",
                                  cfg.downlink.equalizer.equalizer_mag_floor);
        config_detail::load_value(downlink, "channel_tracking_min_pilot_snr",
                                  cfg.downlink.equalizer.channel_tracking_min_pilot_snr);

        config_detail::load_value(uplink, "tx_gain", cfg.uplink.tx_gain);
        config_detail::load_value(uplink, "tx_channel", cfg.uplink.tx_channel);
        config_detail::load_value(uplink, "wire_format_tx", cfg.uplink.wire_format_tx);

        config_detail::load_value(sync, "sync_queue_size", cfg.sync_tracking.sync_queue_size);
        config_detail::load_value(sync, "sync_cfo_alias_search_range_hz",
                                  cfg.sync_tracking.sync_cfo_alias_search_range_hz);
        config_detail::load_value(sync, "reset_hold_s", cfg.sync_tracking.reset_hold_s);
        config_detail::load_value(sync, "software_sync", cfg.sync_tracking.software_sync);
        config_detail::load_value(sync, "predictive_delay", cfg.sync_tracking.predictive_delay);
        config_detail::load_value(sync, "sfo_physical_frames", cfg.sync_tracking.sfo_physical_frames);
        config_detail::load_value(sync, "hardware_sync", cfg.sync_tracking.hardware_sync);
        config_detail::load_value(sync, "hardware_sync_tty", cfg.sync_tracking.hardware_sync_tty);
        if (sync["ocxo_mode"]) {
            cfg.sync_tracking.ocxo_mode = normalize_ocxo_mode_string(sync["ocxo_mode"].as<std::string>());
        }
        config_detail::load_value(sync, "ocxo_dac_ppm_per_lsb", cfg.sync_tracking.ocxo_dac_ppm_per_lsb);
        config_detail::load_value(sync, "ocxo_dac_zero_word", cfg.sync_tracking.ocxo_dac_zero_word);
        config_detail::load_value(sync, "ocxo_dac_state_file", cfg.sync_tracking.ocxo_dac_state_file);
        config_detail::load_value(sync, "ocxo_max_abs_ppm", cfg.sync_tracking.ocxo_max_abs_ppm);
        config_detail::load_value(sync, "ocxo_actuator_max_slew_ppm_per_s",
                                  cfg.sync_tracking.ocxo_actuator_max_slew_ppm_per_s);
        config_detail::load_value(sync, "ocxo_coarse_enable", cfg.sync_tracking.ocxo_coarse_enable);
        config_detail::load_value(sync, "ocxo_coarse_gain", cfg.sync_tracking.ocxo_coarse_gain);
        config_detail::load_value(sync, "ocxo_coarse_max_abs_ppm", cfg.sync_tracking.ocxo_coarse_max_abs_ppm);
        config_detail::load_value(sync, "ocxo_coarse_obs_window_s",
                                  cfg.sync_tracking.ocxo_coarse_obs_window_s);
        config_detail::load_value(sync, "ocxo_coarse_control_period_s",
                                  cfg.sync_tracking.ocxo_coarse_control_period_s);
        config_detail::load_value(sync, "ocxo_coarse_max_slew_ppm_per_s",
                                  cfg.sync_tracking.ocxo_coarse_max_slew_ppm_per_s);
        config_detail::load_value(sync, "ocxo_fll_fast_obs_window_s",
                                  cfg.sync_tracking.ocxo_fll_fast_obs_window_s);
        config_detail::load_value(sync, "ocxo_fll_fast_control_period_s",
                                  cfg.sync_tracking.ocxo_fll_fast_control_period_s);
        if (sync["ocxo_fll_fast_control_mode"]) {
            cfg.sync_tracking.ocxo_fll_fast_control_mode = normalize_ocxo_fll_fast_control_mode_string(
                sync["ocxo_fll_fast_control_mode"].as<std::string>());
        }
        config_detail::load_value(sync, "ocxo_fll_fast_kp", cfg.sync_tracking.ocxo_fll_fast_kp);
        config_detail::load_value(sync, "ocxo_fll_fast_ki", cfg.sync_tracking.ocxo_fll_fast_ki);
        config_detail::load_value(sync, "ocxo_fll_fast_max_slew_ppm_per_s",
                                  cfg.sync_tracking.ocxo_fll_fast_max_slew_ppm_per_s);
        config_detail::load_value(sync, "ocxo_fll_slow_obs_window_s",
                                  cfg.sync_tracking.ocxo_fll_slow_obs_window_s);
        config_detail::load_value(sync, "ocxo_fll_slow_control_period_s",
                                  cfg.sync_tracking.ocxo_fll_slow_control_period_s);
        config_detail::load_value(sync, "ocxo_fll_slow_kp", cfg.sync_tracking.ocxo_fll_slow_kp);
        config_detail::load_value(sync, "ocxo_fll_slow_ki", cfg.sync_tracking.ocxo_fll_slow_ki);
        config_detail::load_value(sync, "ocxo_fll_slow_deadzone_ppm",
                                  cfg.sync_tracking.ocxo_fll_slow_deadzone_ppm);
        config_detail::load_value(sync, "ocxo_fll_slow_max_slew_ppm_per_s",
                                  cfg.sync_tracking.ocxo_fll_slow_max_slew_ppm_per_s);
        config_detail::load_value(sync, "ocxo_fll_slow_enter_abs_ppm",
                                  cfg.sync_tracking.ocxo_fll_slow_enter_abs_ppm);
        config_detail::load_value(sync, "ocxo_fll_fast_enter_abs_ppm",
                                  cfg.sync_tracking.ocxo_fll_fast_enter_abs_ppm);
        config_detail::load_value(sync, "ocxo_fll_switch_hold_s", cfg.sync_tracking.ocxo_fll_switch_hold_s);
        config_detail::load_value(sync, "ocxo_phase_control_period_s",
                                  cfg.sync_tracking.ocxo_phase_control_period_s);
        config_detail::load_value(sync, "ocxo_phase_jump_gate_samples",
                                  cfg.sync_tracking.ocxo_phase_jump_gate_samples);
        config_detail::load_value(sync, "ocxo_phase_max_report_age_frames",
                                  cfg.sync_tracking.ocxo_phase_max_report_age_frames);
        if (sync["ocxo_phase_setpoint_mode"]) {
            cfg.sync_tracking.ocxo_phase_setpoint_mode =
                normalize_ocxo_phase_setpoint_mode_string(sync["ocxo_phase_setpoint_mode"].as<std::string>());
        }
        config_detail::load_value(sync, "ocxo_phase_setpoint_fixed_samples",
                                  cfg.sync_tracking.ocxo_phase_setpoint_fixed_samples);
        config_detail::load_value(sync, "ocxo_pps_initial_ap_enable",
                                  cfg.sync_tracking.ocxo_pps_initial_ap_enable);
        config_detail::load_value(sync, "ocxo_pps_initial_ap_max_abs_ns",
                                  cfg.sync_tracking.ocxo_pps_initial_ap_max_abs_ns);
        config_detail::load_value(sync, "ocxo_pps_initial_ap_settle_s",
                                  cfg.sync_tracking.ocxo_pps_initial_ap_settle_s);
        config_detail::load_value(sync, "ocxo_pps_initial_ap_command_timeout_s",
                                  cfg.sync_tracking.ocxo_pps_initial_ap_command_timeout_s);
        config_detail::load_value(sync, "ocxo_pps_initial_ap_max_retries",
                                  cfg.sync_tracking.ocxo_pps_initial_ap_max_retries);
        config_detail::load_value(sync, "ocxo_pps_initial_ap_deadzone_ns",
                                  cfg.sync_tracking.ocxo_pps_initial_ap_deadzone_ns);
        config_detail::load_value(sync, "ocxo_pps_initial_ap_polarity",
                                  cfg.sync_tracking.ocxo_pps_initial_ap_polarity);
        config_detail::load_value(sync, "ocxo_phase_kp", cfg.sync_tracking.ocxo_phase_kp);
        config_detail::load_value(sync, "ocxo_phase_ki", cfg.sync_tracking.ocxo_phase_ki);
        config_detail::load_value(sync, "ocxo_phase_max_slew_ppm_per_s",
                                  cfg.sync_tracking.ocxo_phase_max_slew_ppm_per_s);
        config_detail::load_value(sync, "ocxo_phase_enter_sfo_abs_ppm",
                                  cfg.sync_tracking.ocxo_phase_enter_sfo_abs_ppm);
        config_detail::load_value(sync, "ocxo_phase_enter_hold_s", cfg.sync_tracking.ocxo_phase_enter_hold_s);
        config_detail::load_value(sync, "ocxo_phase_exit_sfo_abs_ppm",
                                  cfg.sync_tracking.ocxo_phase_exit_sfo_abs_ppm);
        config_detail::load_value(sync, "ocxo_phase_exit_hold_s", cfg.sync_tracking.ocxo_phase_exit_hold_s);
        if (sync["ocxo_freq_use_cfo"] || sync["ocxo_freq_use_sfo"] || sync["ocxo_freq_obs_window_s"] ||
            sync["ocxo_freq_control_period_s"] || sync["ocxo_freq_kp_capture"] ||
            sync["ocxo_freq_ki_capture"] || sync["ocxo_freq_kp_hold"] || sync["ocxo_freq_ki_hold"] ||
            sync["ocxo_freq_deadzone_ppm"] || sync["ocxo_freq_max_slew_capture_ppm_per_s"] ||
            sync["ocxo_freq_max_slew_hold_ppm_per_s"] || sync["ocxo_freq_switch_abs_ppm"] ||
            sync["ocxo_freq_switch_hold_s"] || sync["ocxo_freq_unlock_abs_ppm"] ||
            sync["ocxo_phase_unwrap_jump_gate_samples"] || sync["ocxo_phase_kf_capture"] ||
            sync["ocxo_phase_kf_hold"] || sync["ocxo_phase_max_slew_capture_ppm_per_s"] ||
            sync["ocxo_phase_max_slew_hold_ppm_per_s"] || sync["ocxo_phase_lock_to_err_samples"] ||
            sync["ocxo_phase_lock_slope_ppm"] || sync["ocxo_phase_lock_hold_s"] ||
            sync["ocxo_phase_unlock_to_err_samples"] || sync["ocxo_phase_enter_cfo_abs_ppm"] ||
            sync["ocxo_phase_exit_cfo_abs_ppm"] || sync["ocxo_phase_exit_confirm_abs_ppm"]) {
            LOG_G_WARN_M(Config) << "Removed OCXO keys are ignored; "
                                 << "use ocxo_coarse_* / ocxo_fll_* / current ocxo_phase_* keys.";
        }
        if (sync["ocxo_pi_kp_fast"] || sync["ocxo_pi_ki_fast"] || sync["ocxo_pi_kp_slow"] ||
            sync["ocxo_pi_ki_slow"] || sync["ocxo_pi_max_step_fast_ppm"] ||
            sync["ocxo_pi_max_step_slow_ppm"] || sync["ocxo_pi_max_step_ppm"] ||
            sync["ocxo_pi_switch_abs_error_ppm"] || sync["ocxo_pi_switch_hold_s"]) {
            LOG_G_WARN_M(Config) << "Deprecated OCXO PI keys (ocxo_pi_*) are ignored; "
                                 << "use ocxo_mode / ocxo_coarse_* / ocxo_fll_* / ocxo_phase_* instead.";
        }
        config_detail::load_value(sync, "cfo_ewma_enable", cfg.sync_tracking.cfo_ewma_enable);
        config_detail::load_value(sync, "cfo_ewma_alpha", cfg.sync_tracking.cfo_ewma_alpha);
        if (sync["akf_enable"] || sync["akf_bootstrap_frames"] || sync["akf_innovation_window"] ||
            sync["akf_max_lag"] || sync["akf_adapt_interval"] || sync["akf_gate_sigma"] ||
            sync["akf_tikhonov_lambda"] || sync["akf_update_smooth"] || sync["akf_q_wf_min"] ||
            sync["akf_q_wf_max"] || sync["akf_q_rw_min"] || sync["akf_q_rw_max"] || sync["akf_r_min"] ||
            sync["akf_r_max"]) {
            LOG_G_WARN_M(Config) << "Deprecated CFO AKF keys (akf_*) are ignored; "
                                 << "use cfo_ewma_enable / cfo_ewma_alpha instead.";
            // One-shot migration convenience: map old master enable if new key absent.
            if (!sync["cfo_ewma_enable"] && sync["akf_enable"]) {
                cfg.sync_tracking.cfo_ewma_enable = sync["akf_enable"].as<bool>();
            }
        }
        if (cfg.sync_tracking.cfo_ewma_alpha <= 0.0 || cfg.sync_tracking.cfo_ewma_alpha > 1.0 ||
            !std::isfinite(cfg.sync_tracking.cfo_ewma_alpha)) {
            LOG_G_WARN_M(Config) << "sync_tracking.cfo_ewma_alpha out of range; clamping to (0, 1]";
            cfg.sync_tracking.cfo_ewma_alpha =
                std::min(std::max(cfg.sync_tracking.cfo_ewma_alpha, 1e-6), 1.0);
            if (!(cfg.sync_tracking.cfo_ewma_alpha > 0.0) ||
                !std::isfinite(cfg.sync_tracking.cfo_ewma_alpha)) {
                cfg.sync_tracking.cfo_ewma_alpha = 0.02;
            }
        }
        config_detail::load_value(sync, "desired_peak_pos", cfg.sync_tracking.desired_peak_pos);

        config_detail::load_value(measurement, "measurement_enable", cfg.measurement.measurement_enable);
        config_detail::load_value(measurement, "measurement_mode", cfg.measurement.measurement_mode);
        config_detail::load_value(measurement, "measurement_run_id", cfg.measurement.measurement_run_id);
        config_detail::load_value(measurement, "measurement_output_dir",
                                  cfg.measurement.measurement_output_dir);
        config_detail::load_value(measurement, "measurement_payload_bytes",
                                  cfg.measurement.measurement_payload_bytes);
        config_detail::load_value(measurement, "measurement_prbs_seed",
                                  cfg.measurement.measurement_prbs_seed);
        config_detail::load_value(measurement, "measurement_packets_per_point",
                                  cfg.measurement.measurement_packets_per_point);
        config_detail::load_value(measurement, "measurement_max_packets_per_frame",
                                  cfg.measurement.measurement_max_packets_per_frame);

        config_detail::load_value(network, "bi_sensing_output_enabled",
                                  cfg.network_output.bi_sensing_output_enabled);
        config_detail::load_value(network, "bi_sensing_ip", cfg.network_output.bi_sensing_ip);
        config_detail::load_value(network, "bi_sensing_port", cfg.network_output.bi_sensing_port);
        config_detail::load_value(network, "control_port", cfg.network_output.control_port);
        config_detail::load_value(network, "channel_ip", cfg.network_output.channel_ip);
        config_detail::load_value(network, "channel_port", cfg.network_output.channel_port);
        config_detail::load_value(network, "pdf_ip", cfg.network_output.pdf_ip);
        config_detail::load_value(network, "pdf_port", cfg.network_output.pdf_port);
        config_detail::load_value(network, "constellation_ip", cfg.network_output.constellation_ip);
        config_detail::load_value(network, "constellation_port", cfg.network_output.constellation_port);
        config_detail::load_value(network, "udp_input_ip", cfg.network_output.ul_udp_input_ip);
        config_detail::load_value(network, "udp_input_port", cfg.network_output.ul_udp_input_port);
        config_detail::load_value(network, "udp_output_ip", cfg.network_output.udp_output_ip);
        config_detail::load_value(network, "udp_output_port", cfg.network_output.udp_output_port);
        config_detail::load_value(network, "udp_egress_pacer_enabled",
                                  cfg.network_output.udp_egress_pacer.enabled);
        config_detail::load_value(network, "udp_egress_pacer_target_mbps",
                                  cfg.network_output.udp_egress_pacer.target_mbps);
        config_detail::load_value(network, "udp_egress_pacer_queue_packets",
                                  cfg.network_output.udp_egress_pacer.queue_packets);
        config_detail::load_value(network, "udp_egress_pacer_max_delay_ms",
                                  cfg.network_output.udp_egress_pacer.max_delay_ms);
        config_detail::load_value(network, "self_channel_ip", cfg.network_output.uplink_self_channel_ip);
        config_detail::load_value(network, "self_channel_port", cfg.network_output.uplink_self_channel_port);
        config_detail::load_value(network, "self_pdf_ip", cfg.network_output.uplink_self_pdf_ip);
        config_detail::load_value(network, "self_pdf_port", cfg.network_output.uplink_self_pdf_port);
        config_detail::load_value(network, "self_scan_ip", cfg.network_output.uplink_self_scan_ip);
        config_detail::load_value(network, "self_scan_port", cfg.network_output.uplink_self_scan_port);
        config_detail::load_value(network, "ertm_debug_ip", cfg.network_output.ertm_debug_ip);
        config_detail::load_value(network, "ertm_debug_port", cfg.network_output.ertm_debug_port);
        config_detail::load_value(network, "ocxo_debug_ip", cfg.network_output.ocxo_debug_ip);
        config_detail::load_value(network, "ocxo_debug_port", cfg.network_output.ocxo_debug_port);

        load_ue_downlink_arq_config(downlink, cfg.downlink_arq);
        normalize_arq_config(cfg.downlink_arq);
        load_ue_uplink_arq_config(uplink, cfg.uplink_arq);
        normalize_arq_config(cfg.uplink_arq);

        config_detail::load_value(runtime, "default_out_ip", cfg.network_output.default_out_ip);
        config_detail::load_logging_config(config, cfg.logging);

        load_simulation_config(config, cfg);
        load_duplex_config(config, cfg);
        if (uplink["ertm_delay_oversample_factor"]) {
            const int64_t factor = uplink["ertm_delay_oversample_factor"].as<int64_t>();
            cfg.uplink.ertm_delay_oversample_factor =
                static_cast<size_t>(std::min<int64_t>(128, std::max<int64_t>(1, factor)));
        }
        if (!cfg.uplink.ertm_to_enable &&
            cfg.sensing.delay_correction_mode == kSensingDelayCorrectionModeErtmAbsolute) {
            throw std::runtime_error(
                "sensing.sensing_delay_correction_mode=ertm_absolute requires uplink.ertm_to_enable=true");
        }

        config_detail::load_value(cpu, "downlink_cpu_cores", cfg.cpu_cores.downlink_cpu_cores);
        config_detail::load_value(cpu, "demod_worker_cpu_cores", cfg.cpu_cores.demod_worker_cpu_cores);
        config_detail::load_value(cpu, "ldpc_worker_cpu_cores", cfg.cpu_cores.ldpc_worker_cpu_cores);
        config_detail::load_value(cpu, "sensing_cpu_cores", cfg.cpu_cores.sensing_cpu_cores);
        config_detail::load_value(cpu, "uplink_cpu_cores", cfg.cpu_cores.uplink_cpu_cores);
        config_detail::load_value(cpu, "main_cpu_core", cfg.cpu_cores.main_cpu_core);
        if (cfg.cpu_cores.downlink_cpu_cores.size() > 3 && cfg.cpu_cores.demod_worker_cpu_cores.empty()) {
            cfg.cpu_cores.demod_worker_cpu_cores.assign(cfg.cpu_cores.downlink_cpu_cores.begin() + 3,
                                                        cfg.cpu_cores.downlink_cpu_cores.end());
            cfg.cpu_cores.downlink_cpu_cores.resize(3);
        }
        if (cfg.cpu_cores.downlink_cpu_cores.size() > 3) {
            throw std::runtime_error(
                "UE downlink_cpu_cores now accepts [rx_proc, process_proc, bit_processing_proc]. "
                "Move OFDM demod workers to cpu_cores.demod_worker_cpu_cores and sensing_process_proc "
                "to cpu_cores.sensing_cpu_cores.");
        }

        validate_xr1710g_ue_config(cfg);
        if (cfg.sensing.bistatic_phase_reference &&
            (!cfg.sensing.bi_enabled || cfg.sensing.output_mode != kSensingOutputModeDense ||
             cfg.sensing.delay_correction_mode != kSensingDelayCorrectionModeLosTracking)) {
            throw std::runtime_error(
                "sensing.bistatic_phase_reference requires bi_enabled=true, dense output and los_tracking");
        }
        validate_ue_pps_phase_config(cfg);

        if (!config_detail::load_data_resource_blocks_from_yaml(cfg, resource_preview, "UE config")) {
            return false;
        }
        if (!config_detail::load_sensing_mask_blocks_from_yaml(cfg, resource_preview, "UE config")) {
            return false;
        }
        validate_timed_burst(cfg);
        config_detail::load_rd_mti(cfg, sensing);
        normalize_udp_egress_pacer_config(cfg.network_output.udp_egress_pacer);
        return true;
    } catch (const YAML::Exception& e) {
        LOG_G_ERROR_M(Config) << "Error parsing YAML config: " << e.what();
        return false;
    } catch (const std::exception& e) {
        LOG_G_ERROR_M(Config) << "Invalid UE config: " << e.what();
        return false;
    }
}
