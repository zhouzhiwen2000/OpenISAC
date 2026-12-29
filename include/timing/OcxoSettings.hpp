#ifndef OPENISAC_TIMING_OCXOSETTINGS_HPP
#define OPENISAC_TIMING_OCXOSETTINGS_HPP

#include "OCXOControl.hpp"
#include "config/Config.hpp"

inline OCXODiscipliner::Params make_ocxo_discipliner_params(const Config& cfg) {
    OCXODiscipliner::Params p;
    const std::string& mode = cfg.sync_tracking.ocxo_mode;
    if (mode == kOCXOModeFreq) {
        p.policy = OCXODiscipliner::ModePolicy::Freq;
    } else if (mode == kOCXOModePpsPhase) {
        p.policy = OCXODiscipliner::ModePolicy::PpsPhase;
    } else if (mode == kOCXOModePhase) {
        p.policy = OCXODiscipliner::ModePolicy::Phase;
    } else {
        p.policy = OCXODiscipliner::ModePolicy::Auto;
    }
    p.samples_per_frame = static_cast<double>(cfg.samples_per_frame());
    p.max_abs_u_ppm = cfg.sync_tracking.ocxo_max_abs_ppm;
    p.coarse_enable = cfg.sync_tracking.ocxo_coarse_enable;
    p.coarse_gain = cfg.sync_tracking.ocxo_coarse_gain;
    p.coarse_max_abs_ppm = cfg.sync_tracking.ocxo_coarse_max_abs_ppm;
    p.coarse_obs_window_s = cfg.sync_tracking.ocxo_coarse_obs_window_s;
    p.coarse_control_period_s = cfg.sync_tracking.ocxo_coarse_control_period_s;
    p.coarse_max_slew_ppm_per_s = cfg.sync_tracking.ocxo_coarse_max_slew_ppm_per_s;
    p.fll_fast_obs_window_s = cfg.sync_tracking.ocxo_fll_fast_obs_window_s;
    p.fll_fast_control_period_s = cfg.sync_tracking.ocxo_fll_fast_control_period_s;
    p.fll_fast_control_mode = cfg.sync_tracking.ocxo_fll_fast_control_mode == kOCXOFllFastControlHalfStep
                                  ? OCXODiscipliner::FllFastControlMode::HalfStep
                                  : OCXODiscipliner::FllFastControlMode::Pi;
    p.fll_fast_kp = cfg.sync_tracking.ocxo_fll_fast_kp;
    p.fll_fast_ki = cfg.sync_tracking.ocxo_fll_fast_ki;
    p.fll_fast_max_slew_ppm_per_s = cfg.sync_tracking.ocxo_fll_fast_max_slew_ppm_per_s;
    p.fll_slow_obs_window_s = cfg.sync_tracking.ocxo_fll_slow_obs_window_s;
    p.fll_slow_control_period_s = cfg.sync_tracking.ocxo_fll_slow_control_period_s;
    p.fll_slow_kp = cfg.sync_tracking.ocxo_fll_slow_kp;
    p.fll_slow_ki = cfg.sync_tracking.ocxo_fll_slow_ki;
    p.fll_slow_deadzone_ppm = cfg.sync_tracking.ocxo_fll_slow_deadzone_ppm;
    p.fll_slow_max_slew_ppm_per_s = cfg.sync_tracking.ocxo_fll_slow_max_slew_ppm_per_s;
    p.fll_slow_enter_abs_ppm = cfg.sync_tracking.ocxo_fll_slow_enter_abs_ppm;
    p.fll_fast_enter_abs_ppm = cfg.sync_tracking.ocxo_fll_fast_enter_abs_ppm;
    p.fll_switch_hold_s = cfg.sync_tracking.ocxo_fll_switch_hold_s;
    p.phase_control_period_s = cfg.sync_tracking.ocxo_phase_control_period_s;
    p.phase_jump_gate_samples = cfg.sync_tracking.ocxo_phase_jump_gate_samples;
    p.phase_max_report_age_frames = cfg.sync_tracking.ocxo_phase_max_report_age_frames;
    const std::string& setpoint_mode = cfg.sync_tracking.ocxo_phase_setpoint_mode;
    if (setpoint_mode == kOCXOPhaseSetpointZero) {
        p.phase_setpoint_mode = OCXODiscipliner::SetpointMode::Zero;
    } else if (setpoint_mode == kOCXOPhaseSetpointFixed) {
        p.phase_setpoint_mode = OCXODiscipliner::SetpointMode::Fixed;
    } else {
        p.phase_setpoint_mode = OCXODiscipliner::SetpointMode::FreezeOnLock;
    }
    p.phase_setpoint_fixed_samples = cfg.sync_tracking.ocxo_phase_setpoint_fixed_samples;
    p.phase_kp = cfg.sync_tracking.ocxo_phase_kp;
    p.phase_ki = cfg.sync_tracking.ocxo_phase_ki;
    p.phase_max_slew_ppm_per_s = cfg.sync_tracking.ocxo_phase_max_slew_ppm_per_s;
    p.phase_enter_sfo_abs_ppm = cfg.sync_tracking.ocxo_phase_enter_sfo_abs_ppm;
    p.phase_enter_hold_s = cfg.sync_tracking.ocxo_phase_enter_hold_s;
    p.phase_exit_sfo_abs_ppm = cfg.sync_tracking.ocxo_phase_exit_sfo_abs_ppm;
    p.phase_exit_hold_s = cfg.sync_tracking.ocxo_phase_exit_hold_s;
    return p;
}

inline OCXOPpsInitialAligner::Params make_ocxo_pps_initial_aligner_params(const Config& cfg) {
    OCXOPpsInitialAligner::Params p;
    p.enable = cfg.sync_tracking.ocxo_pps_initial_ap_enable;
    p.max_abs_adjust_ns = cfg.sync_tracking.ocxo_pps_initial_ap_max_abs_ns;
    p.settle_s = cfg.sync_tracking.ocxo_pps_initial_ap_settle_s;
    p.command_timeout_s = cfg.sync_tracking.ocxo_pps_initial_ap_command_timeout_s;
    p.max_retries = cfg.sync_tracking.ocxo_pps_initial_ap_max_retries;
    p.deadzone_ns = cfg.sync_tracking.ocxo_pps_initial_ap_deadzone_ns;
    p.command_polarity = cfg.sync_tracking.ocxo_pps_initial_ap_polarity;
    return p;
}

#endif // OPENISAC_TIMING_OCXOSETTINGS_HPP
