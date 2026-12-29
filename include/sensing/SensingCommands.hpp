#ifndef OPENISAC_SENSING_SENSINGCOMMANDS_HPP
#define OPENISAC_SENSING_SENSINGCOMMANDS_HPP

#include <algorithm>
#include <cstdint>
#include "AsyncLogger.hpp"
#include "sensing/SensingRuntime.hpp"
#include "sensing/RdMti.hpp"

/** @brief Decode common wire controls and schedule each update on the owning session. */
template <class Handler, class Schedule> void register_rd_commands(Handler& handler, Schedule schedule) {
    handler.register_command("MTFC", [schedule](int32_t value) {
        // PARM bits 13..31 carry the value plus one. Zero denotes an older backend.
        if (value >= 0 && value <= static_cast<int32_t>(RdMti::max_decihz))
            schedule([value](SharedSensingRuntime& cfg) { cfg.mti_cutoff_decihz = value; });
    });
    handler.register_command("WIND", [schedule](int32_t value) {
        if (value >= 0 && value <= 15)
            schedule([value](SharedSensingRuntime& cfg) { cfg.windows = value; });
    });
    handler.register_command("FDEC", [schedule](int32_t value) {
        if (value < 1 || value > 1000) {
            LOG_G_WARN() << "Ignoring FDEC: expected 1..1000";
            return;
        }
        schedule([value](SharedSensingRuntime& cfg) { cfg.frame_decimation = static_cast<uint32_t>(value); });
        LOG_G_INFO() << "Sensing frame decimation requested: " << value;
    });
    handler.register_command("CFEN", [schedule](int32_t value) {
        const bool enabled = (value != 0);
        schedule([enabled](SharedSensingRuntime& cfg) { cfg.cfar_enabled = enabled; });
        LOG_G_INFO_M(Sensing) << "Received CFEN command: " << (enabled ? 1 : 0);
    });

    handler.register_command("CFTD", [schedule](int32_t value) {
        schedule([value](SharedSensingRuntime& cfg) { cfg.cfar_train_doppler = std::max(0, value); });
    });

    handler.register_command("CFTR", [schedule](int32_t value) {
        schedule([value](SharedSensingRuntime& cfg) { cfg.cfar_train_range = std::max(0, value); });
    });

    handler.register_command("CFGD", [schedule](int32_t value) {
        schedule([value](SharedSensingRuntime& cfg) { cfg.cfar_guard_doppler = std::max(0, value); });
    });

    handler.register_command("CFGR", [schedule](int32_t value) {
        schedule([value](SharedSensingRuntime& cfg) { cfg.cfar_guard_range = std::max(0, value); });
    });

    handler.register_command("CFAL", [schedule](int32_t value) {
        schedule(
            [value](SharedSensingRuntime& cfg) { cfg.cfar_alpha_db = static_cast<float>(value) / 100.0f; });
    });

    handler.register_command("CFMR", [schedule](int32_t value) {
        schedule([value](SharedSensingRuntime& cfg) { cfg.cfar_min_range_bin = std::max(0, value); });
    });

    handler.register_command("CFDC", [schedule](int32_t value) {
        schedule([value](SharedSensingRuntime& cfg) { cfg.cfar_dc_exclusion_bins = std::max(0, value); });
    });

    handler.register_command("CFMP", [schedule](int32_t value) {
        schedule([value](SharedSensingRuntime& cfg) {
            cfg.cfar_min_power_db = static_cast<float>(value) / 100.0f;
        });
    });
    handler.register_command("CFRK", [schedule](int32_t value) {
        schedule([value](SharedSensingRuntime& cfg) {
            cfg.cfar_os_rank_percent = static_cast<float>(std::clamp(value, 0, 10000)) / 100.0f;
        });
    });
    handler.register_command("CFSD", [schedule](int32_t value) {
        schedule([value](SharedSensingRuntime& cfg) { cfg.cfar_os_suppress_doppler = std::max(0, value); });
    });
    handler.register_command("CFSR", [schedule](int32_t value) {
        schedule([value](SharedSensingRuntime& cfg) { cfg.cfar_os_suppress_range = std::max(0, value); });
    });
}

/** @brief Bistatic receivers also derive a spectrum from the RD stream. */
template <class Handler, class Schedule>
void register_bistatic_sensing_commands(Handler& handler, Schedule schedule) {
    register_rd_commands(handler, schedule);
    handler.register_command("MDEN", [schedule](int32_t value) {
        const bool enabled = (value != 0);
        schedule([enabled](SharedSensingRuntime& cfg) { cfg.micro_doppler_enabled = enabled; });
    });

    handler.register_command("MDFT", [schedule](int32_t value) {
        if (value < 256 || value > 2048 || (value & (value - 1)))
            return;
        schedule([value](SharedSensingRuntime& cfg) { cfg.micro_doppler_fft_size = value; });
    });
    handler.register_command("MDRB", [schedule](int32_t value) {
        schedule([value](SharedSensingRuntime& cfg) { cfg.micro_doppler_range_bin = std::max(0, value); });
    });
}

#endif // OPENISAC_SENSING_SENSINGCOMMANDS_HPP
