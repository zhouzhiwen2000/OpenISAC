#ifndef OCXO_CONTROL_HPP
#define OCXO_CONTROL_HPP

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>

/**
 * @brief Light-weight EWMA filter for residual CFO error (ppm).
 *
 * Replaces the former adaptive Kalman filter. Used only as a pre-filter before
 * OCXODiscipliner (Mode A Coarse/FLL CFO observation).
 *
 *   filtered <- (1 - alpha) * filtered + alpha * raw
 *
 * Control actions (OCXO ppm steps) are injected so the filter does not treat
 * self-induced residual steps as fresh measurement.
 */
class CfoErrorEwma {
public:
    struct Params {
        bool enable = true;
        double alpha = 0.02; // 0..1; higher = faster tracking / less smoothing
    };

    struct UpdateResult {
        double raw_error_ppm = 0.0;
        double filtered_error_ppm = 0.0;
        bool initialized = false;
    };

    CfoErrorEwma() { configure(Params{}); }

    explicit CfoErrorEwma(const Params& params) { configure(params); }

    void configure(const Params& params) {
        _params = sanitize(params);
        reset();
    }

    void reset() {
        _initialized = false;
        _filtered = 0.0;
        _pending_control_delta_ppm = 0.0;
    }

    /**
     * @brief Inject an applied OCXO command step (ppm of the UE clock).
     *
     * The Mode A plant has negative residual gain: a positive OCXO command step
     * reduces a positive residual by the same ppm amount. Shift the filter
     * prediction by the resulting residual step so the controller does not
     * re-see its own action as a fresh disturbance.
     */
    void notify_control_action(double applied_delta_ppm) {
        if (!_params.enable || !std::isfinite(applied_delta_ppm)) {
            return;
        }
        if (std::abs(applied_delta_ppm) <= 1e-15) {
            return;
        }
        _pending_control_delta_ppm += applied_delta_ppm;
    }

    UpdateResult update(double raw_error_ppm) {
        UpdateResult out;
        out.raw_error_ppm = std::isfinite(raw_error_ppm) ? raw_error_ppm : 0.0;

        if (!_params.enable) {
            _pending_control_delta_ppm = 0.0;
            out.filtered_error_ppm = out.raw_error_ppm;
            out.initialized = false;
            return out;
        }

        // Apply pending plant steps before the measurement update. Residual
        // change is the negative of the applied actuator command.
        if (_initialized && std::abs(_pending_control_delta_ppm) > 1e-15) {
            _filtered -= _pending_control_delta_ppm;
        }
        _pending_control_delta_ppm = 0.0;

        if (!_initialized) {
            _filtered = out.raw_error_ppm;
            _initialized = true;
            out.filtered_error_ppm = _filtered;
            out.initialized = true;
            return out;
        }

        const double a = _params.alpha;
        _filtered = (1.0 - a) * _filtered + a * out.raw_error_ppm;
        out.filtered_error_ppm = _filtered;
        out.initialized = true;
        return out;
    }

    double filtered_error_ppm() const { return _filtered; }
    bool initialized() const { return _initialized; }

private:
    Params _params{};
    bool _initialized = false;
    double _filtered = 0.0;
    double _pending_control_delta_ppm = 0.0;

    static Params sanitize(const Params& in) {
        Params p = in;
        if (!(p.alpha > 0.0) || !std::isfinite(p.alpha)) {
            p.alpha = 0.02;
        }
        p.alpha = std::min(std::max(p.alpha, 1e-6), 1.0);
        return p;
    }
};

/**
 * @brief Staged OCXO frequency/phase disciplining loop.
 *
 * Mode A drives Coarse/FLL from residual CFO (same sign as the plant-oriented
 * residual: +OCXO reduces +residual). Mode B estimates raw clock SFO from the
 * Alignment-continuous eRTM TO_clock slope, then controls with the negated
 * slope so UE-local OCXO is negative-feedback on the bench; debug still
 * reports the raw slope in to_slope_ppm. Legacy Phase/Auto lock TO_clock with
 * error (setpoint - to_clock); explicit PpsPhase locks measured UE-minus-BS
 * PPS phase to zero after an optional one-shot PPSOUT placement.
 */
class OCXODiscipliner {
public:
    /** Maximum sync-loss interval that retains the active loop stage. */
    static constexpr double kReacquisitionModeHoldS = 30.0;
    /** Minimum continuous fault interval before an automatic stage downgrade. */
    static constexpr double kDegradationHoldS = 10.0;

    enum class ModePolicy { Auto, Freq, Phase, PpsPhase };

    enum class ActiveMode { Off, FreqAlign, PhaseLock };

    enum class FrequencySource { None, Cfo, ToSlope };

    enum class FllFastControlMode { Pi, HalfStep };

    enum class Stage { Coarse, FllFast, FllSlow, Phase, Freeze };

    enum class TransitionReason {
        None,
        Reset,
        CoarseComplete,
        CoarseOvershoot,
        FllStable,
        FllUnstable,
        PhaseReady,
        PhaseSfoConfirmed,
        ToStale,
        ToJump,
        FrequencySourceChanged,
        ControlFrozen
    };

    enum class ReacquisitionAction { Waiting, Preserved, Reset };

    struct ReacquisitionResult {
        ReacquisitionAction action = ReacquisitionAction::Preserved;
        Stage previous_stage = Stage::Freeze;
        double elapsed_s = 0.0;
    };

    enum class SetpointMode { FreezeOnLock, Zero, Fixed };

    struct Params {
        ModePolicy policy = ModePolicy::Auto;
        double samples_per_frame = 115200.0;
        double max_abs_u_ppm = 0.45;

        bool coarse_enable = true;
        double coarse_gain = 1.0;
        double coarse_max_abs_ppm = 0.2;
        double coarse_obs_window_s = 1.0;
        double coarse_control_period_s = 0.5;
        double coarse_max_slew_ppm_per_s = 0.01;

        double fll_fast_obs_window_s = 1.0;
        double fll_fast_control_period_s = 0.5;
        FllFastControlMode fll_fast_control_mode = FllFastControlMode::Pi;
        double fll_fast_kp = 0.5;
        double fll_fast_ki = 0.03;
        double fll_fast_max_slew_ppm_per_s = 0.005;
        double fll_slow_obs_window_s = 10.0;
        double fll_slow_control_period_s = 2.0;
        double fll_slow_kp = 0.1;
        double fll_slow_ki = 0.007;
        double fll_slow_deadzone_ppm = 5.0e-5;
        double fll_slow_max_slew_ppm_per_s = 0.005;
        double fll_slow_enter_abs_ppm = 0.0005;
        double fll_fast_enter_abs_ppm = 0.01;
        double fll_switch_hold_s = 30.0;

        double phase_control_period_s = 5.0;
        double phase_jump_gate_samples = 0.5;
        uint64_t phase_max_report_age_frames = 256;
        SetpointMode phase_setpoint_mode = SetpointMode::FreezeOnLock;
        double phase_setpoint_fixed_samples = 0.0;
        double phase_kp = 2.0e-4;
        double phase_ki = 1.0e-6;
        double phase_max_slew_ppm_per_s = 5.0e-5;
        double phase_enter_sfo_abs_ppm = 2.0e-4;
        double phase_enter_hold_s = 30.0;
        double phase_exit_sfo_abs_ppm = 0.01;
        double phase_exit_hold_s = kDegradationHoldS;
    };

    struct Observation {
        bool cfo_valid = false;
        double cfo_ppm = 0.0;
        bool to_valid = false;
        double to_ue_samples = 0.0;
        int32_t to_alignment_samples = 0;
        uint64_t to_timeline_epoch = 0;
        uint64_t to_frame_seq = 0;
        uint64_t to_sync_generation = 0;
        uint64_t to_report_age_frames = 0;
        bool to_is_new = false;
        bool pps_phase_valid = false;
        double pps_phase_error_samples = 0.0; ///< P_U-P_B, target zero
        bool phase_control_ready = true;      ///< false while one-shot AP is pending
        bool allow_control = true;
    };

    struct UpdateResult {
        bool request_control = false;
        double desired_delta_ppm = 0.0;
        double applied_delta_ppm = 0.0;
        double command_ppm = 0.0;
        double cfo_error_ppm = 0.0;
        double frequency_error_ppm = 0.0; ///< Plant-oriented FLL error; Mode B is -to_slope_ppm
        FrequencySource frequency_source = FrequencySource::None;
        double to_raw = 0.0;
        double to_clock = 0.0;
        double to_err = 0.0; ///< Active Phase error: TO setpoint or PPS phase
        double pps_phase_error_samples = 0.0;
        double to_slope_ppm = 0.0; ///< Raw TO_clock regression slope before plant-sign mapping
        bool to_slope_valid = false;
        double alignment_feedforward_samples = 0.0;
        double coarse_target_ppm = 0.0;
        double coarse_outstanding_ppm = 0.0;
        bool to_jump_rejected = false;
        bool stage_changed = false;
        ActiveMode mode = ActiveMode::Off;
        Stage stage = Stage::Freeze;
        TransitionReason transition_reason = TransitionReason::None;
    };

    OCXODiscipliner() { configure(Params{}); }

    explicit OCXODiscipliner(const Params& params) { configure(params); }

    void configure(const Params& params) {
        _params = sanitize_params(params);
        reset_tracking_at_command(0.0);
    }

    /**
     * @brief Reset observations and loop stages while retaining the command.
     */
    void reset() { reset_tracking_at_command(_u_ppm); }

    /**
     * @brief Reset observations and loop stages while retaining the DAC command.
     *
     * Long synchronization reacquisition restarts estimation, not the physical
     * OCXO operating point. The retained command is clamped to the configured
     * actuator range and becomes the initial integrator/output state.
     */
    void reset_tracking_at_command(double retained_command_ppm) {
        _stage = _params.coarse_enable ? Stage::Coarse : Stage::FllFast;
        _u_ppm = std::isfinite(retained_command_ppm)
                     ? clamp(retained_command_ppm, -_params.max_abs_u_ppm, _params.max_abs_u_ppm)
                     : 0.0;
        _prev_control_error = 0.0;
        _has_prev_error = false;
        _stable_time_s = 0.0;
        _phase_exit_time_s = 0.0;
        _degradation_pending.fill(false);
        _degradation_started.fill({});
        _pending_frequency_source = FrequencySource::None;
        _last_control_time = {};
        _has_control_time = false;
        clear_observation_window();
        _coarse_target_valid = false;
        _coarse_target_ppm = 0.0;
        _last_applied_delta_ppm = 0.0;
        _frequency_source = FrequencySource::None;
        _frozen = false;
        _freeze_started = {};
        _pending_to_jump = false;
        _pending_to_discontinuity = false;
        _reacquisition_hold_active = false;
        _reacquisition_started = {};
        reset_to_anchor(true);
        refresh_debug_state();
    }

    void reanchor_to(bool allow_state_changes = true) {
        if (_reacquisition_hold_active) {
            reset_to_anchor(false);
            _pending_to_discontinuity = false;
            refresh_debug_state();
            return;
        }
        reset_to_anchor(allow_state_changes);
    }

    /** @brief Freeze loop time and retain the active stage during sync search. */
    void begin_reacquisition_hold() { begin_reacquisition_hold_at(std::chrono::steady_clock::now()); }

    /** @brief Deterministic-time overload for reacquisition tests. */
    void begin_reacquisition_hold_at(std::chrono::steady_clock::time_point now) {
        if (!_reacquisition_hold_active) {
            _reacquisition_hold_active = true;
            _reacquisition_started = now;
        }
        enter_freeze(now);
        reset_to_anchor(false);
        _pending_to_discontinuity = false;
        refresh_debug_state();
    }

    /**
     * @brief Decide whether recovered tracking may retain its previous stage.
     *
     * Phase remains frozen until the new timeline establishes a valid TO/PPS
     * observation. A hold longer than @p preserve_mode_s resets loop stages
     * while retaining the current DAC command.
     */
    ReacquisitionResult prepare_reacquisition_resume(const Observation& obs, double preserve_mode_s) {
        return prepare_reacquisition_resume_at(obs, preserve_mode_s, std::chrono::steady_clock::now());
    }

    /** @brief Deterministic-time overload for reacquisition tests. */
    ReacquisitionResult prepare_reacquisition_resume_at(const Observation& obs, double preserve_mode_s,
                                                        std::chrono::steady_clock::time_point now) {
        ReacquisitionResult result;
        result.previous_stage = _stage;
        if (!_reacquisition_hold_active) {
            return result;
        }

        result.elapsed_s = std::max(0.0, std::chrono::duration<double>(now - _reacquisition_started).count());
        if (result.elapsed_s > std::max(preserve_mode_s, 0.0)) {
            const double retained_command_ppm = _u_ppm;
            reset_tracking_at_command(retained_command_ppm);
            result.action = ReacquisitionAction::Reset;
            return result;
        }

        // A Phase loop cannot resume until the new timeline has established
        // its TO/PPS anchor. update_at(allow_control=false) may ingest that
        // anchor while the original stage remains frozen.
        if (_stage == Stage::Phase &&
            (!phase_observation_is_fresh(obs) || (!uses_pps_phase() && !_to_setpoint_valid))) {
            result.action = ReacquisitionAction::Waiting;
            return result;
        }

        _reacquisition_hold_active = false;
        _reacquisition_started = {};
        result.action = ReacquisitionAction::Preserved;
        return result;
    }

    /** @return True while a synchronization reacquisition hold is pending. */
    bool reacquisition_hold_active() const { return _reacquisition_hold_active; }

    double command_ppm() const { return _u_ppm; }
    Stage stage() const { return _stage; }

    void commit_applied_delta(double applied_delta_ppm) {
        if (!std::isfinite(applied_delta_ppm)) {
            applied_delta_ppm = 0.0;
        }
        const double before = _u_ppm;
        _u_ppm = clamp(_u_ppm + applied_delta_ppm, -_params.max_abs_u_ppm, _params.max_abs_u_ppm);
        const double committed = _u_ppm - before;
        _last_applied_delta_ppm = committed;
        refresh_debug_state();
    }

    UpdateResult debug_state() const { return _debug_state; }

    static int stage_code(Stage s) {
        switch (s) {
        case Stage::Coarse:
            return 0;
        case Stage::FllFast:
            return 1;
        case Stage::FllSlow:
            return 2;
        case Stage::Phase:
            return 3;
        case Stage::Freeze:
            return 4;
        }
        return 4;
    }

    static const char* mode_policy_name(ModePolicy p) {
        switch (p) {
        case ModePolicy::Auto:
            return "auto";
        case ModePolicy::Freq:
            return "freq";
        case ModePolicy::Phase:
            return "phase";
        case ModePolicy::PpsPhase:
            return "pps_phase";
        }
        return "auto";
    }

    static const char* active_mode_name(ActiveMode m) {
        switch (m) {
        case ActiveMode::Off:
            return "off";
        case ActiveMode::FreqAlign:
            return "freq";
        case ActiveMode::PhaseLock:
            return "phase";
        }
        return "off";
    }

    static const char* frequency_source_name(FrequencySource source) {
        switch (source) {
        case FrequencySource::None:
            return "none";
        case FrequencySource::Cfo:
            return "cfo";
        case FrequencySource::ToSlope:
            return "to_slope";
        }
        return "none";
    }

    static const char* stage_name(Stage s) {
        switch (s) {
        case Stage::Coarse:
            return "coarse";
        case Stage::FllFast:
            return "fll_fast";
        case Stage::FllSlow:
            return "fll_slow";
        case Stage::Phase:
            return "phase";
        case Stage::Freeze:
            return "freeze";
        }
        return "freeze";
    }

    static const char* transition_reason_name(TransitionReason reason) {
        switch (reason) {
        case TransitionReason::None:
            return "none";
        case TransitionReason::Reset:
            return "reset";
        case TransitionReason::CoarseComplete:
            return "coarse_complete";
        case TransitionReason::CoarseOvershoot:
            return "coarse_overshoot";
        case TransitionReason::FllStable:
            return "fll_stable";
        case TransitionReason::FllUnstable:
            return "fll_unstable";
        case TransitionReason::PhaseReady:
            return "phase_ready";
        case TransitionReason::PhaseSfoConfirmed:
            return "phase_sfo_confirmed";
        case TransitionReason::ToStale:
            return "to_stale";
        case TransitionReason::ToJump:
            return "to_jump";
        case TransitionReason::FrequencySourceChanged:
            return "frequency_source_changed";
        case TransitionReason::ControlFrozen:
            return "control_frozen";
        }
        return "none";
    }

    UpdateResult update(const Observation& obs) { return update_at(obs, std::chrono::steady_clock::now()); }

    UpdateResult update_at(const Observation& obs, std::chrono::steady_clock::time_point now) {
        UpdateResult out;
        out.command_ppm = _u_ppm;
        out.stage = _stage;
        out.cfo_error_ppm = obs.cfo_valid && std::isfinite(obs.cfo_ppm) ? obs.cfo_ppm : 0.0;
        out.to_raw = std::isfinite(obs.to_ue_samples) ? obs.to_ue_samples : 0.0;
        _pps_phase_valid = obs.pps_phase_valid && std::isfinite(obs.pps_phase_error_samples);
        if (_pps_phase_valid) {
            _pps_phase_error_samples = obs.pps_phase_error_samples;
        }
        if (obs.to_valid && obs.to_is_new) {
            ingest_new_to_report(obs, now, out);
        }
        populate_to_debug(out);

        if (!obs.allow_control) {
            enter_freeze(now);
            out.mode = ActiveMode::Off;
            out.stage = Stage::Freeze;
            out.transition_reason = TransitionReason::ControlFrozen;
            _debug_state = out;
            return out;
        }
        leave_freeze(now);

        if (apply_pending_to_event(now, out)) {
            out.mode = _stage == Stage::Phase ? ActiveMode::PhaseLock : ActiveMode::FreqAlign;
            out.stage = _stage;
            out.command_ppm = _u_ppm;
            populate_to_debug(out);
            _debug_state = out;
            return out;
        }

        const bool phase_observation_stale =
            _stage == Stage::Phase &&
            (!phase_observation_is_fresh(obs) || (!uses_pps_phase() && !_to_setpoint_valid));
        if (phase_observation_stale) {
            if (degradation_confirmed(TransitionReason::ToStale, now)) {
                transition_to(Stage::FllFast, TransitionReason::ToStale, out);
            }
            out.mode = _stage == Stage::Phase ? ActiveMode::PhaseLock : ActiveMode::FreqAlign;
            out.stage = _stage;
            out.command_ppm = _u_ppm;
            populate_to_debug(out);
            _debug_state = out;
            return out;
        }
        clear_degradation_candidate(TransitionReason::ToStale);
        if (_to_slope_valid) {
            clear_degradation_candidate(TransitionReason::ToJump);
        }
        if (prepare_frequency_source(obs, now, out)) {
            out.mode = _stage == Stage::Phase ? ActiveMode::PhaseLock : ActiveMode::FreqAlign;
            out.stage = _stage;
            out.command_ppm = _u_ppm;
            populate_to_debug(out);
            _debug_state = out;
            return out;
        }

        switch (_stage) {
        case Stage::Coarse:
            out = update_coarse(obs, now, out);
            break;
        case Stage::FllFast:
        case Stage::FllSlow:
            out = update_fll(obs, now, out);
            break;
        case Stage::Phase:
            out = update_phase(obs, now, out);
            break;
        case Stage::Freeze:
            transition_to(Stage::FllFast, TransitionReason::ControlFrozen, out);
            break;
        }
        out.mode = _stage == Stage::Phase ? ActiveMode::PhaseLock : ActiveMode::FreqAlign;
        out.stage = _stage;
        out.command_ppm = _u_ppm;
        populate_to_debug(out);
        _debug_state = out;
        return out;
    }

private:
    Params _params{};
    Stage _stage = Stage::Coarse;
    double _u_ppm = 0.0;
    double _prev_control_error = 0.0;
    bool _has_prev_error = false;
    double _stable_time_s = 0.0;
    double _phase_exit_time_s = 0.0;
    std::chrono::steady_clock::time_point _last_control_time{};
    bool _has_control_time = false;

    double _obs_sum = 0.0;
    size_t _obs_count = 0;
    std::chrono::steady_clock::time_point _obs_window_start{};
    bool _has_obs_window = false;

    bool _coarse_target_valid = false;
    double _coarse_target_ppm = 0.0;

    bool _to_anchor_valid = false;
    double _to_last_raw = 0.0;
    int32_t _to_last_alignment = 0;
    uint64_t _to_last_timeline_epoch = 0;
    uint64_t _to_last_frame_seq = 0;
    uint64_t _to_last_sync_generation = 0;
    double _to_clock = 0.0;
    double _to_setpoint = 0.0;
    bool _to_setpoint_valid = false;
    double _pps_phase_error_samples = 0.0;
    bool _pps_phase_valid = false;
    double _to_slope_ppm = 0.0;
    bool _to_slope_valid = false;
    double _alignment_feedforward_samples = 0.0;
    double _last_applied_delta_ppm = 0.0;

    struct ToSlopePoint {
        uint64_t frame_seq = 0;
        double to_clock = 0.0;
        std::chrono::steady_clock::time_point observed_at{};
    };
    std::deque<ToSlopePoint> _to_slope_points;
    FrequencySource _frequency_source = FrequencySource::None;
    bool _frozen = false;
    std::chrono::steady_clock::time_point _freeze_started{};
    bool _pending_to_jump = false;
    bool _pending_to_discontinuity = false;
    static constexpr size_t kTransitionReasonCount = static_cast<size_t>(TransitionReason::ControlFrozen) + 1;
    std::array<bool, kTransitionReasonCount> _degradation_pending{};
    std::array<std::chrono::steady_clock::time_point, kTransitionReasonCount> _degradation_started{};
    FrequencySource _pending_frequency_source = FrequencySource::None;
    bool _reacquisition_hold_active = false;
    std::chrono::steady_clock::time_point _reacquisition_started{};
    UpdateResult _debug_state{};

    static double clamp(double v, double lo, double hi) { return std::max(lo, std::min(hi, v)); }

    static Params sanitize_params(const Params& in) {
        Params p = in;
        p.samples_per_frame = std::max(p.samples_per_frame, 1.0);
        p.max_abs_u_ppm = std::max(p.max_abs_u_ppm, 0.0);
        p.coarse_gain = std::max(p.coarse_gain, 0.0);
        p.coarse_max_abs_ppm = std::max(p.coarse_max_abs_ppm, 0.0);
        p.coarse_obs_window_s = std::max(p.coarse_obs_window_s, 0.0);
        p.coarse_control_period_s = std::max(p.coarse_control_period_s, 0.01);
        p.coarse_max_slew_ppm_per_s = std::max(p.coarse_max_slew_ppm_per_s, 0.0);
        p.fll_fast_obs_window_s = std::max(p.fll_fast_obs_window_s, 0.0);
        p.fll_fast_control_period_s = std::max(p.fll_fast_control_period_s, 0.01);
        p.fll_fast_kp = std::max(p.fll_fast_kp, 0.0);
        p.fll_fast_ki = std::max(p.fll_fast_ki, 0.0);
        p.fll_fast_max_slew_ppm_per_s = std::max(p.fll_fast_max_slew_ppm_per_s, 0.0);
        p.fll_slow_obs_window_s = std::max(p.fll_slow_obs_window_s, 0.0);
        p.fll_slow_control_period_s = std::max(p.fll_slow_control_period_s, 0.01);
        p.fll_slow_kp = std::max(p.fll_slow_kp, 0.0);
        p.fll_slow_ki = std::max(p.fll_slow_ki, 0.0);
        p.fll_slow_deadzone_ppm = std::max(p.fll_slow_deadzone_ppm, 0.0);
        p.fll_slow_max_slew_ppm_per_s = std::max(p.fll_slow_max_slew_ppm_per_s, 0.0);
        p.fll_slow_enter_abs_ppm = std::max(p.fll_slow_enter_abs_ppm, 0.0);
        p.fll_fast_enter_abs_ppm = std::max(p.fll_fast_enter_abs_ppm, p.fll_slow_enter_abs_ppm);
        p.fll_switch_hold_s = std::max(p.fll_switch_hold_s, 0.0);
        p.phase_control_period_s = std::max(p.phase_control_period_s, 0.1);
        p.phase_jump_gate_samples = std::max(p.phase_jump_gate_samples, 0.0);
        p.phase_kp = std::max(p.phase_kp, 0.0);
        p.phase_ki = std::max(p.phase_ki, 0.0);
        p.phase_max_slew_ppm_per_s = std::max(p.phase_max_slew_ppm_per_s, 0.0);
        p.phase_enter_sfo_abs_ppm = std::max(p.phase_enter_sfo_abs_ppm, 0.0);
        p.phase_enter_hold_s = std::max(p.phase_enter_hold_s, 0.0);
        p.phase_exit_sfo_abs_ppm = std::max(p.phase_exit_sfo_abs_ppm, p.phase_enter_sfo_abs_ppm);
        p.phase_exit_hold_s = std::max(p.phase_exit_hold_s, kDegradationHoldS);
        return p;
    }

    bool valid_cfo(const Observation& obs) const { return obs.cfo_valid && std::isfinite(obs.cfo_ppm); }

    bool to_is_fresh(const Observation& obs) const {
        return _params.policy != ModePolicy::Freq && obs.to_valid && _to_anchor_valid &&
               obs.to_report_age_frames <= _params.phase_max_report_age_frames &&
               std::isfinite(obs.to_ue_samples);
    }

    bool uses_pps_phase() const { return _params.policy == ModePolicy::PpsPhase; }

    bool phase_observation_is_fresh(const Observation& obs) const {
        if (!to_is_fresh(obs)) {
            return false;
        }
        return !uses_pps_phase() || (obs.pps_phase_valid && std::isfinite(obs.pps_phase_error_samples));
    }

    bool mode_b_requested(const Observation& obs) const {
        if (_params.policy == ModePolicy::Phase || _params.policy == ModePolicy::PpsPhase) {
            return true;
        }
        if (_params.policy == ModePolicy::Freq) {
            return false;
        }
        return to_is_fresh(obs);
    }

    FrequencySource selected_frequency_source(const Observation& obs) const {
        return mode_b_requested(obs) ? FrequencySource::ToSlope : FrequencySource::Cfo;
    }

    /**
     * @brief Plant-oriented Mode B frequency error from TO_clock slope.
     *
     * Raw regression slope is retained in to_slope_ppm_ for debug. Bench with
     * the OCXO on the local UE clock showed Mode B FLL as positive feedback when
     * the loop used +to_slope as the control error (Mode A CFO residual was
     * already negative-feedback). Negate once for Coarse/FLL so +OCXO ppm
     * reduces the controlled error (same plant-gain convention as Mode A).
     */
    double mode_b_frequency_error_ppm() const { return -_to_slope_ppm; }

    /**
     * @brief Plant-oriented legacy Phase error from Alignment-continuous TO.
     *
     * Uses the opposite of (to_clock - setpoint) so the velocity-form Phase PI
     * matches the Mode B FLL sign on the same TO_clock state. PPS Phase keeps
     * its own error (and ocxo_pps_initial_ap_polarity) unchanged.
     */
    double mode_b_to_phase_error_samples() const {
        if (!_to_setpoint_valid) {
            return 0.0;
        }
        return _to_setpoint - _to_clock;
    }

    bool frequency_observation(const Observation& obs, double& error_ppm) const {
        if (_frequency_source == FrequencySource::ToSlope) {
            if (!obs.to_is_new || !to_is_fresh(obs) || !_to_slope_valid) {
                return false;
            }
            error_ppm = mode_b_frequency_error_ppm();
            return true;
        }
        if (_frequency_source == FrequencySource::Cfo && valid_cfo(obs)) {
            error_ppm = obs.cfo_ppm;
            return true;
        }
        return false;
    }

    double to_slope_window_s() const {
        switch (_stage) {
        case Stage::Coarse:
            return _params.coarse_obs_window_s;
        case Stage::FllFast:
            return _params.fll_fast_obs_window_s;
        case Stage::FllSlow:
        case Stage::Phase:
            return _params.fll_slow_obs_window_s;
        case Stage::Freeze:
            return _params.fll_fast_obs_window_s;
        }
        return _params.fll_fast_obs_window_s;
    }

    double max_to_slope_window_s() const {
        return std::max(
            {_params.coarse_obs_window_s, _params.fll_fast_obs_window_s, _params.fll_slow_obs_window_s});
    }

    void clear_to_slope_history() {
        _to_slope_points.clear();
        _to_slope_ppm = 0.0;
        _to_slope_valid = false;
    }

    void update_to_slope_estimate(std::chrono::steady_clock::time_point now) {
        const double max_window_s = max_to_slope_window_s();
        while (_to_slope_points.size() > 2) {
            const double second_age_s =
                std::chrono::duration<double>(now - _to_slope_points[1].observed_at).count();
            if (second_age_s <= max_window_s) {
                break;
            }
            _to_slope_points.pop_front();
        }

        if (_to_slope_points.size() < 2) {
            _to_slope_ppm = 0.0;
            _to_slope_valid = false;
            return;
        }

        const double required_window_s = to_slope_window_s();
        size_t first = 0;
        if (required_window_s <= 0.0) {
            first = _to_slope_points.size() - 2;
        } else {
            while (first + 1 < _to_slope_points.size()) {
                const double next_age_s =
                    std::chrono::duration<double>(now - _to_slope_points[first + 1].observed_at).count();
                if (next_age_s < required_window_s) {
                    break;
                }
                ++first;
            }
            const double coverage_s = std::chrono::duration<double>(_to_slope_points.back().observed_at -
                                                                    _to_slope_points[first].observed_at)
                                          .count();
            if (coverage_s + 1e-12 < required_window_s) {
                _to_slope_ppm = 0.0;
                _to_slope_valid = false;
                return;
            }
        }

        const uint64_t base_frame = _to_slope_points[first].frame_seq;
        double mean_x = 0.0;
        double mean_y = 0.0;
        size_t count = 0;
        for (size_t i = first; i < _to_slope_points.size(); ++i) {
            const double x =
                static_cast<double>(_to_slope_points[i].frame_seq - base_frame) * _params.samples_per_frame;
            mean_x += x;
            mean_y += _to_slope_points[i].to_clock;
            ++count;
        }
        mean_x /= static_cast<double>(count);
        mean_y /= static_cast<double>(count);

        double covariance = 0.0;
        double variance = 0.0;
        for (size_t i = first; i < _to_slope_points.size(); ++i) {
            const double x =
                static_cast<double>(_to_slope_points[i].frame_seq - base_frame) * _params.samples_per_frame;
            const double dx = x - mean_x;
            covariance += dx * (_to_slope_points[i].to_clock - mean_y);
            variance += dx * dx;
        }
        _to_slope_ppm = variance > 0.0 ? covariance / variance * 1.0e6 : 0.0;
        _to_slope_valid = variance > 0.0 && std::isfinite(_to_slope_ppm);
        if (!_to_slope_valid) {
            _to_slope_ppm = 0.0;
        }
    }

    void append_to_slope_point(uint64_t frame_seq, double to_clock,
                               std::chrono::steady_clock::time_point now) {
        _to_slope_points.push_back(ToSlopePoint{frame_seq, to_clock, now});
        update_to_slope_estimate(now);
    }

    bool prepare_frequency_source(const Observation& obs, std::chrono::steady_clock::time_point now,
                                  UpdateResult& out) {
        const FrequencySource selected = selected_frequency_source(obs);
        if (_frequency_source == FrequencySource::None) {
            _frequency_source = selected;
        } else if (_frequency_source != selected) {
            if (_stage == Stage::FllSlow || _stage == Stage::Phase) {
                if (_pending_frequency_source != selected) {
                    clear_degradation_candidate(TransitionReason::FrequencySourceChanged);
                    _pending_frequency_source = selected;
                }
                if (!degradation_confirmed(TransitionReason::FrequencySourceChanged, now)) {
                    out.frequency_source = _frequency_source;
                    return false;
                }
            }
            _frequency_source = selected;
            _pending_frequency_source = FrequencySource::None;
            reset_control_history();
            if (_coarse_target_valid) {
                _coarse_target_valid = false;
                _coarse_target_ppm = _u_ppm;
                transition_to(Stage::FllFast, TransitionReason::FrequencySourceChanged, out);
            } else if (_stage == Stage::FllSlow || _stage == Stage::Phase) {
                transition_to(Stage::FllFast, TransitionReason::FrequencySourceChanged, out);
            } else {
                out.transition_reason = TransitionReason::FrequencySourceChanged;
            }
        } else {
            _pending_frequency_source = FrequencySource::None;
            clear_degradation_candidate(TransitionReason::FrequencySourceChanged);
        }
        out.frequency_source = _frequency_source;
        return out.stage_changed;
    }

    void clear_observation_window() {
        _obs_sum = 0.0;
        _obs_count = 0;
        _obs_window_start = {};
        _has_obs_window = false;
    }

    void reset_control_history() {
        clear_observation_window();
        _has_prev_error = false;
        _has_control_time = false;
        _stable_time_s = 0.0;
        _phase_exit_time_s = 0.0;
    }

    bool degradation_confirmed(TransitionReason reason, std::chrono::steady_clock::time_point now) {
        const size_t index = static_cast<size_t>(reason);
        if (index >= kTransitionReasonCount) {
            return false;
        }
        if (!_degradation_pending[index]) {
            _degradation_pending[index] = true;
            _degradation_started[index] = now;
            return false;
        }
        return std::chrono::duration<double>(now - _degradation_started[index]).count() >= kDegradationHoldS;
    }

    void clear_degradation_candidate(TransitionReason reason) {
        const size_t index = static_cast<size_t>(reason);
        if (index >= kTransitionReasonCount) {
            return;
        }
        _degradation_pending[index] = false;
        _degradation_started[index] = {};
    }

    void clear_degradation_candidate() {
        _degradation_pending.fill(false);
        _degradation_started.fill({});
        _pending_frequency_source = FrequencySource::None;
    }

    void enter_freeze(std::chrono::steady_clock::time_point now) {
        if (!_frozen) {
            _frozen = true;
            _freeze_started = now;
        }
    }

    void leave_freeze(std::chrono::steady_clock::time_point now) {
        if (!_frozen) {
            return;
        }
        const auto frozen_duration = now - _freeze_started;
        if (_has_control_time) {
            _last_control_time += frozen_duration;
        }
        if (_has_obs_window) {
            _obs_window_start += frozen_duration;
        }
        for (size_t i = 0; i < kTransitionReasonCount; ++i) {
            if (_degradation_pending[i]) {
                _degradation_started[i] += frozen_duration;
            }
        }
        _frozen = false;
        _freeze_started = {};
    }

    void cancel_coarse_target() {
        _coarse_target_valid = false;
        _coarse_target_ppm = _u_ppm;
    }

    bool apply_pending_to_event(std::chrono::steady_clock::time_point now, UpdateResult& out) {
        if (!_pending_to_jump && !_pending_to_discontinuity) {
            return false;
        }
        const bool jump = _pending_to_jump;
        _pending_to_jump = false;
        _pending_to_discontinuity = false;
        if (jump) {
            // Force a fresh absolute anchor so zero/fixed setpoints cannot hide
            // the rejected offset indefinitely.
            clear_to_slope_history();
            _to_anchor_valid = false;
            out.to_jump_rejected = true;
        }
        if (!uses_pps_phase() && _params.phase_setpoint_mode == SetpointMode::FreezeOnLock) {
            _to_setpoint_valid = false;
        }
        const TransitionReason reason = jump ? TransitionReason::ToJump : TransitionReason::ToStale;
        if ((_stage == Stage::FllSlow || _stage == Stage::Phase) && !degradation_confirmed(reason, now)) {
            return true;
        }
        if (_stage == Stage::FllFast) {
            reset_control_history();
            out.transition_reason = reason;
        } else {
            transition_to(Stage::FllFast, reason, out);
        }
        return true;
    }

    void reset_to_anchor(bool allow_state_changes) {
        _to_anchor_valid = false;
        _to_last_raw = 0.0;
        _to_last_alignment = 0;
        _to_last_timeline_epoch = 0;
        _to_last_frame_seq = 0;
        _to_last_sync_generation = 0;
        _to_clock = 0.0;
        _to_setpoint = 0.0;
        _to_setpoint_valid = false;
        _pps_phase_error_samples = 0.0;
        _pps_phase_valid = false;
        clear_to_slope_history();
        _alignment_feedforward_samples = 0.0;
        if (!allow_state_changes) {
            _pending_to_discontinuity = true;
            return;
        }
        if (!uses_pps_phase() && _params.phase_setpoint_mode == SetpointMode::FreezeOnLock) {
            _to_setpoint_valid = false;
        }
        if (_stage == Stage::Phase || _stage == Stage::FllSlow) {
            _pending_to_discontinuity = true;
        }
    }

    void refresh_debug_state() {
        _debug_state.command_ppm = _u_ppm;
        _debug_state.applied_delta_ppm = _last_applied_delta_ppm;
        _debug_state.coarse_target_ppm = _coarse_target_ppm;
        _debug_state.coarse_outstanding_ppm = _coarse_target_valid ? _coarse_target_ppm - _u_ppm : 0.0;
        _debug_state.to_clock = _to_clock;
        _debug_state.to_err = uses_pps_phase() ? (_pps_phase_valid ? _pps_phase_error_samples : 0.0)
                                               : mode_b_to_phase_error_samples();
        _debug_state.pps_phase_error_samples = _pps_phase_valid ? _pps_phase_error_samples : 0.0;
        _debug_state.to_slope_ppm = _to_slope_ppm;
        _debug_state.to_slope_valid = _to_slope_valid;
        _debug_state.alignment_feedforward_samples = _alignment_feedforward_samples;
        _debug_state.stage = _stage;
    }

    void populate_to_debug(UpdateResult& out) const {
        out.frequency_source = _frequency_source;
        out.to_clock = _to_clock;
        out.to_err = uses_pps_phase() ? (_pps_phase_valid ? _pps_phase_error_samples : 0.0)
                                      : mode_b_to_phase_error_samples();
        out.pps_phase_error_samples = _pps_phase_valid ? _pps_phase_error_samples : 0.0;
        out.to_slope_ppm = _to_slope_ppm;
        out.to_slope_valid = _to_slope_valid;
        out.alignment_feedforward_samples = _alignment_feedforward_samples;
        out.coarse_target_ppm = _coarse_target_ppm;
        out.coarse_outstanding_ppm = _coarse_target_valid ? _coarse_target_ppm - _u_ppm : 0.0;
        out.applied_delta_ppm = _last_applied_delta_ppm;
    }

    void transition_to(Stage next, TransitionReason reason, UpdateResult& out) {
        if (_stage == next) {
            return;
        }
        if (_stage == Stage::Coarse && next != Stage::Coarse) {
            cancel_coarse_target();
        }
        _stage = next;
        out.stage_changed = true;
        out.transition_reason = reason;
        clear_degradation_candidate();
        reset_control_history();
        if (next == Stage::Phase) {
            if (!uses_pps_phase()) {
                if (_params.phase_setpoint_mode == SetpointMode::Zero) {
                    _to_setpoint = 0.0;
                } else if (_params.phase_setpoint_mode == SetpointMode::Fixed) {
                    _to_setpoint = _params.phase_setpoint_fixed_samples;
                } else {
                    _to_setpoint = _to_clock;
                }
                _to_setpoint_valid = true;
            }
            // Phase uses velocity-form PI around the inherited FLL command.
            // Seed at zero so fixed/zero TO setpoints and post-AP PPS errors
            // receive the normal proportional response.
            _prev_control_error = 0.0;
            _has_prev_error = true;
        }
    }

    bool collect_window(double value, double required_window_s, std::chrono::steady_clock::time_point now,
                        double& average, double& elapsed_s) {
        if (!std::isfinite(value)) {
            return false;
        }
        if (!_has_obs_window) {
            _has_obs_window = true;
            _obs_window_start = now;
        }
        _obs_sum += value;
        ++_obs_count;
        elapsed_s = std::chrono::duration<double>(now - _obs_window_start).count();
        if (elapsed_s < required_window_s || _obs_count == 0) {
            return false;
        }
        average = _obs_sum / static_cast<double>(_obs_count);
        return true;
    }

    void request_delta(double desired_delta_ppm, UpdateResult& out) {
        const double room_lo = -_params.max_abs_u_ppm - _u_ppm;
        const double room_hi = _params.max_abs_u_ppm - _u_ppm;
        desired_delta_ppm = clamp(desired_delta_ppm, room_lo, room_hi);
        out.desired_delta_ppm = desired_delta_ppm;
        out.request_control = std::abs(desired_delta_ppm) > 1e-15;
    }

    double velocity_pi_delta(double error_value, double kp, double ki, double deadzone_value,
                             double max_slew_ppm_per_s, double dt) {
        if (!std::isfinite(error_value) || dt <= 0.0) {
            return 0.0;
        }
        double e = error_value;
        if (std::abs(e) < deadzone_value) {
            e = 0.0;
        }
        double de = 0.0;
        if (_has_prev_error) {
            de = e - _prev_control_error;
        }
        double delta = (kp * de + ki * dt * e);
        const double max_step = max_slew_ppm_per_s * dt;
        delta = clamp(delta, -max_step, max_step);
        _prev_control_error = e;
        _has_prev_error = true;
        return delta;
    }

    UpdateResult update_coarse(const Observation& obs, std::chrono::steady_clock::time_point now,
                               UpdateResult out) {
        double frequency_error_ppm = 0.0;
        if (!frequency_observation(obs, frequency_error_ppm)) {
            return out;
        }
        out.frequency_error_ppm = frequency_error_ppm;
        out.frequency_source = _frequency_source;
        if (!_coarse_target_valid) {
            double average = frequency_error_ppm;
            if (_frequency_source != FrequencySource::ToSlope) {
                double elapsed_s = 0.0;
                if (!collect_window(frequency_error_ppm, _params.coarse_obs_window_s, now, average,
                                    elapsed_s)) {
                    return out;
                }
            }
            const double relative_target =
                clamp(_params.coarse_gain * average, -_params.coarse_max_abs_ppm, _params.coarse_max_abs_ppm);
            _coarse_target_ppm =
                clamp(_u_ppm + relative_target, -_params.max_abs_u_ppm, _params.max_abs_u_ppm);
            _coarse_target_valid = true;
            clear_observation_window();
            _last_control_time = now;
            _has_control_time = true;
        }

        const double outstanding = _coarse_target_ppm - _u_ppm;
        if (std::abs(outstanding) <= 1e-12) {
            transition_to(Stage::FllFast, TransitionReason::CoarseComplete, out);
            return out;
        }
        if (std::abs(frequency_error_ppm) <= 1e-12 || outstanding * frequency_error_ppm < 0.0) {
            transition_to(Stage::FllFast, TransitionReason::CoarseOvershoot, out);
            return out;
        }

        const double dt = _has_control_time
                              ? std::max(std::chrono::duration<double>(now - _last_control_time).count(),
                                         _params.coarse_control_period_s)
                              : _params.coarse_control_period_s;
        if (_has_control_time && std::chrono::duration<double>(now - _last_control_time).count() <
                                     _params.coarse_control_period_s) {
            return out;
        }
        request_delta(clamp(outstanding, -_params.coarse_max_slew_ppm_per_s * dt,
                            _params.coarse_max_slew_ppm_per_s * dt),
                      out);
        _last_control_time = now;
        _has_control_time = true;
        return out;
    }

    UpdateResult update_fll(const Observation& obs, std::chrono::steady_clock::time_point now,
                            UpdateResult out) {
        double frequency_error_ppm = 0.0;
        if (!frequency_observation(obs, frequency_error_ppm)) {
            return out;
        }
        out.frequency_error_ppm = frequency_error_ppm;
        out.frequency_source = _frequency_source;
        const bool fast = _stage == Stage::FllFast;
        const double obs_window = fast ? _params.fll_fast_obs_window_s : _params.fll_slow_obs_window_s;
        const double control_period =
            fast ? _params.fll_fast_control_period_s : _params.fll_slow_control_period_s;
        const bool regression_slope = _frequency_source == FrequencySource::ToSlope;
        double average = frequency_error_ppm;
        double window_s = 0.0;
        if (!regression_slope) {
            if (!collect_window(frequency_error_ppm, obs_window, now, average, window_s)) {
                return out;
            }
        }
        double dt = _has_control_time
                        ? std::chrono::duration<double>(now - _last_control_time).count()
                        : (regression_slope ? control_period : std::max(window_s, control_period));
        const bool fll_unstable = !fast && std::abs(average) >= _params.fll_fast_enter_abs_ppm;
        if (!fast && !fll_unstable) {
            // Recovery cancels the downgrade dwell immediately, even when the
            // normal FLL control period has not elapsed yet.
            clear_degradation_candidate(TransitionReason::FllUnstable);
        }
        if (fll_unstable && degradation_confirmed(TransitionReason::FllUnstable, now)) {
            transition_to(Stage::FllFast, TransitionReason::FllUnstable, out);
            return out;
        }
        if (_has_control_time && dt < control_period) {
            return out;
        }
        if (!regression_slope) {
            clear_observation_window();
        }
        dt = std::max(dt, control_period);
        out.frequency_error_ppm = average;
        out.frequency_source = _frequency_source;

        if (fast) {
            if (std::abs(average) <= _params.fll_slow_enter_abs_ppm) {
                _stable_time_s += dt;
                if (_stable_time_s >= _params.fll_switch_hold_s) {
                    transition_to(Stage::FllSlow, TransitionReason::FllStable, out);
                    return out;
                }
            } else {
                _stable_time_s = 0.0;
            }
        }

        if (_stage == Stage::FllSlow && phase_observation_is_fresh(obs) &&
            _frequency_source == FrequencySource::ToSlope && _to_slope_valid &&
            std::abs(average) <= _params.phase_enter_sfo_abs_ppm) {
            _stable_time_s += dt;
            if (_stable_time_s >= _params.phase_enter_hold_s) {
                transition_to(Stage::Phase, TransitionReason::PhaseReady, out);
                return out;
            }
        } else if (_stage == Stage::FllSlow) {
            _stable_time_s = 0.0;
        }

        const bool now_fast = _stage == Stage::FllFast;
        double delta = 0.0;
        if (now_fast && _params.fll_fast_control_mode == FllFastControlMode::HalfStep) {
            const double max_step = _params.fll_fast_max_slew_ppm_per_s * dt;
            delta = clamp(0.5 * average, -max_step, max_step);
        } else {
            delta = velocity_pi_delta(
                average, now_fast ? _params.fll_fast_kp : _params.fll_slow_kp,
                now_fast ? _params.fll_fast_ki : _params.fll_slow_ki,
                now_fast ? 0.0 : _params.fll_slow_deadzone_ppm,
                now_fast ? _params.fll_fast_max_slew_ppm_per_s : _params.fll_slow_max_slew_ppm_per_s, dt);
        }
        request_delta(delta, out);
        _last_control_time = now;
        _has_control_time = true;
        return out;
    }

    void anchor_to(const Observation& obs, std::chrono::steady_clock::time_point now) {
        _to_anchor_valid = true;
        _to_last_raw = obs.to_ue_samples;
        _to_last_alignment = obs.to_alignment_samples;
        _to_last_timeline_epoch = obs.to_timeline_epoch;
        _to_last_frame_seq = obs.to_frame_seq;
        _to_last_sync_generation = obs.to_sync_generation;
        _to_clock = obs.to_ue_samples;
        clear_to_slope_history();
        append_to_slope_point(obs.to_frame_seq, _to_clock, now);
        _alignment_feedforward_samples = 0.0;
    }

    void ingest_new_to_report(const Observation& obs, std::chrono::steady_clock::time_point now,
                              UpdateResult& out) {
        if (!std::isfinite(obs.to_ue_samples) || obs.to_timeline_epoch == 0) {
            return;
        }
        const bool same_timeline = _to_anchor_valid && obs.to_timeline_epoch == _to_last_timeline_epoch &&
                                   obs.to_sync_generation == _to_last_sync_generation &&
                                   obs.to_frame_seq > _to_last_frame_seq;
        if (!same_timeline) {
            const bool replaced_existing_anchor = _to_anchor_valid;
            anchor_to(obs, now);
            if (replaced_existing_anchor) {
                _pending_to_discontinuity = true;
            }
            if (!uses_pps_phase()) {
                if (_params.phase_setpoint_mode == SetpointMode::FreezeOnLock) {
                    if (_reacquisition_hold_active && _stage == Stage::Phase) {
                        _to_setpoint = _to_clock;
                        _to_setpoint_valid = true;
                    }
                } else {
                    _to_setpoint = _params.phase_setpoint_mode == SetpointMode::Zero
                                       ? 0.0
                                       : _params.phase_setpoint_fixed_samples;
                    _to_setpoint_valid = true;
                }
            }
            return;
        }

        const double raw_delta = obs.to_ue_samples - _to_last_raw;
        const double alignment_delta =
            static_cast<double>(obs.to_alignment_samples) - static_cast<double>(_to_last_alignment);
        const double clock_delta = raw_delta - alignment_delta;
        _alignment_feedforward_samples = -alignment_delta;
        _to_last_raw = obs.to_ue_samples;
        _to_last_alignment = obs.to_alignment_samples;
        _to_last_frame_seq = obs.to_frame_seq;
        if (std::abs(clock_delta) > _params.phase_jump_gate_samples) {
            out.to_jump_rejected = true;
            clear_to_slope_history();
            _pending_to_jump = true;
            return;
        }

        _to_clock += clock_delta;
        append_to_slope_point(obs.to_frame_seq, _to_clock, now);
    }

    UpdateResult update_phase(const Observation& obs, std::chrono::steady_clock::time_point now,
                              UpdateResult out) {
        if (!phase_observation_is_fresh(obs) || (!uses_pps_phase() && !_to_setpoint_valid)) {
            return out;
        }
        out.frequency_source = FrequencySource::ToSlope;
        out.frequency_error_ppm = _to_slope_valid ? mode_b_frequency_error_ppm() : 0.0;
        if (uses_pps_phase()) {
            _pps_phase_error_samples = obs.pps_phase_error_samples;
            _pps_phase_valid = true;
        }
        if (uses_pps_phase() && !obs.phase_control_ready) {
            // AP is a one-shot coarse phase placement. Stay in Phase/PLL while
            // it is queued/settling, but do not ask SF to chase the pre-AP error.
            return out;
        }
        double control_dt = _has_control_time
                                ? std::chrono::duration<double>(now - _last_control_time).count()
                                : _params.phase_control_period_s;
        if (_has_control_time && control_dt < _params.phase_control_period_s) {
            return out;
        }
        control_dt = std::max(control_dt, _params.phase_control_period_s);

        const bool exit_confirmed =
            _to_slope_valid && std::abs(_to_slope_ppm) >= _params.phase_exit_sfo_abs_ppm;
        _phase_exit_time_s = exit_confirmed ? _phase_exit_time_s + control_dt : 0.0;
        if (_phase_exit_time_s >= _params.phase_exit_hold_s) {
            transition_to(Stage::FllFast, TransitionReason::PhaseSfoConfirmed, out);
            return out;
        }

        const double phase_error =
            uses_pps_phase() ? obs.pps_phase_error_samples : mode_b_to_phase_error_samples();
        const double delta = velocity_pi_delta(phase_error, _params.phase_kp, _params.phase_ki, 0.0,
                                               _params.phase_max_slew_ppm_per_s, control_dt);
        request_delta(delta, out);
        _last_control_time = now;
        _has_control_time = true;
        return out;
    }
};

/**
 * @brief One-shot coarse PPSOUT placement gate for each Phase entry.
 *
 * AP changes only the external PPSDO output phase. It does not modify USRP
 * time, the air-frame timeline, eRTM cache, TO_clock, or the PLL command. Each
 * FllSlow-to-Phase entry rearms one AP transaction unless the residual is
 * already inside the deadzone and the previous hardware transaction is in a
 * terminal state. Once AP succeeds and a post-adjustment PPS observation
 * arrives, the gate stays done for that Phase residence and the normal Phase SF
 * loop remains active. Missing post-AP observations use bounded retries based
 * on a fresh residual phase.
 */
class OCXOPpsInitialAligner {
public:
    enum class CommandStatus { Idle, Queued, InFlight, Succeeded, Failed };

    enum class QueueResult { Queued, Busy, Failed };

    enum class State { Armed, WaitingForCommand, Settling, Done, Failed };

    struct Params {
        bool enable = true;
        double max_abs_adjust_ns = 500.0e6;
        double settle_s = 2.0;
        double command_timeout_s = 3.0;
        size_t max_retries = 1;
        double deadzone_ns = 10.0;
        int command_polarity = 1;
    };

    struct Observation {
        bool phase_stage = false;
        bool phase_valid = false;
        double phase_error_samples = 0.0;
        double sample_rate = 0.0;
        uint64_t publication_generation = 0;
        CommandStatus command_status = CommandStatus::Idle;
    };

    struct UpdateResult {
        bool request_adjust = false;
        bool request_hardware_rearm = false;
        bool phase_entry_rearm = false;
        int64_t adjustment_ns = 0;
        size_t retry_count = 0;
        bool phase_control_ready = false;
        bool state_changed = false;
        State state = State::Armed;
    };

    OCXOPpsInitialAligner() { configure(Params{}); }
    explicit OCXOPpsInitialAligner(const Params& params) { configure(params); }

    void configure(const Params& params) {
        _params = params;
        _params.max_abs_adjust_ns = std::clamp(_params.max_abs_adjust_ns, 0.0, 500.0e6);
        _params.settle_s = std::max(_params.settle_s, 0.0);
        _params.command_timeout_s = std::max(_params.command_timeout_s, 0.1);
        _params.deadzone_ns = std::max(_params.deadzone_ns, 0.0);
        _params.command_polarity = _params.command_polarity < 0 ? -1 : 1;
        reset();
    }

    void reset() {
        arm_cycle();
        _phase_stage_active = false;
    }

    State state() const { return _state; }
    bool phase_control_ready() const { return _state == State::Done || _state == State::Failed; }

    bool notify_command_queue_result(QueueResult result) {
        const State before = _state;
        if (_state == State::WaitingForCommand) {
            if (result == QueueResult::Busy) {
                _state = State::Armed;
                _request_started = {};
            } else if (result == QueueResult::Failed) {
                _state = State::Failed;
            }
        }
        return _state != before;
    }

    static int state_code(State state) {
        switch (state) {
        case State::Armed:
            return 0;
        case State::WaitingForCommand:
            return 1;
        case State::Settling:
            return 2;
        case State::Done:
            return 3;
        case State::Failed:
            return 4;
        }
        return 4;
    }

    static const char* state_name(State state) {
        switch (state) {
        case State::Armed:
            return "armed";
        case State::WaitingForCommand:
            return "waiting_for_command";
        case State::Settling:
            return "settling";
        case State::Done:
            return "done";
        case State::Failed:
            return "failed";
        }
        return "failed";
    }

    UpdateResult update(const Observation& obs) { return update_at(obs, std::chrono::steady_clock::now()); }

    UpdateResult update_at(const Observation& obs, std::chrono::steady_clock::time_point now) {
        UpdateResult out;
        const State before = _state;
        const bool phase_entry = obs.phase_stage && !_phase_stage_active;
        _phase_stage_active = obs.phase_stage;
        const bool phase_observation_valid = obs.phase_valid && std::isfinite(obs.phase_error_samples) &&
                                             obs.sample_rate > 0.0 && std::isfinite(obs.sample_rate);
        const double phase_error_ns =
            phase_observation_valid ? obs.phase_error_samples * 1.0e9 / obs.sample_rate : 0.0;
        const bool command_terminal = obs.command_status == CommandStatus::Idle ||
                                      obs.command_status == CommandStatus::Succeeded ||
                                      obs.command_status == CommandStatus::Failed;
        const bool aligned_terminal_reentry = phase_entry && _params.enable && phase_observation_valid &&
                                              command_terminal &&
                                              std::abs(phase_error_ns) <= _params.deadzone_ns;
        if (phase_entry) {
            arm_cycle();
            if (aligned_terminal_reentry) {
                _state = State::Done;
            } else {
                out.request_hardware_rearm = _params.enable;
                out.phase_entry_rearm = _params.enable;
            }
        }
        out.retry_count = _retry_count;
        if (_state == State::Armed && obs.phase_stage && phase_observation_valid &&
            obs.command_status == CommandStatus::Idle &&
            (_retry_count == 0 || obs.publication_generation > _retry_after_publication_generation)) {
            if (std::abs(phase_error_ns) <= _params.deadzone_ns) {
                _state = State::Done;
                out.state_changed = _state != before;
                out.state = _state;
                out.phase_control_ready = true;
                return out;
            }
            const double requested_ns =
                std::clamp(static_cast<double>(_params.command_polarity) * phase_error_ns,
                           -_params.max_abs_adjust_ns, _params.max_abs_adjust_ns);
            out.adjustment_ns = static_cast<int64_t>(std::llround(requested_ns));
            out.request_adjust = true;
            _request_publication_generation = obs.publication_generation;
            _request_started = now;
            _state = State::WaitingForCommand;
        } else if (_state == State::WaitingForCommand) {
            if (obs.command_status == CommandStatus::Succeeded) {
                _settle_started = now;
                _state = State::Settling;
            } else if (obs.command_status == CommandStatus::Failed) {
                // Do not deadlock Phase if AP transport fails. The PLL may still
                // converge through SF, while diagnostics preserve the failure.
                _state = State::Failed;
            } else if (std::chrono::duration<double>(now - _request_started).count() >=
                       _params.command_timeout_s + 0.5) {
                // The serial worker owns the configured wall-clock deadline.
                // This is only a guard for a missing terminal status update.
                _state = State::Failed;
            }
        } else if (_state == State::Settling) {
            const double elapsed_s = std::chrono::duration<double>(now - _settle_started).count();
            if (elapsed_s >= _params.settle_s && obs.phase_valid &&
                obs.publication_generation > _request_publication_generation) {
                _state = State::Done;
            } else if (elapsed_s >= _params.settle_s + _params.command_timeout_s) {
                if (_retry_count < _params.max_retries) {
                    ++_retry_count;
                    _retry_after_publication_generation = _request_publication_generation;
                    _state = State::Armed;
                    out.request_hardware_rearm = true;
                } else {
                    // Bounded fallback: do not block SF forever after all
                    // post-AP observation retries have been exhausted.
                    _state = State::Failed;
                }
            }
        }

        out.state_changed = _state != before;
        out.state = _state;
        out.retry_count = _retry_count;
        out.phase_control_ready = phase_control_ready();
        return out;
    }

private:
    void arm_cycle() {
        _state = _params.enable ? State::Armed : State::Done;
        _request_publication_generation = 0;
        _retry_after_publication_generation = 0;
        _retry_count = 0;
        _request_started = {};
        _settle_started = {};
    }
    Params _params{};
    State _state = State::Armed;
    bool _phase_stage_active = false;
    uint64_t _request_publication_generation = 0;
    uint64_t _retry_after_publication_generation = 0;
    size_t _retry_count = 0;
    std::chrono::steady_clock::time_point _request_started{};
    std::chrono::steady_clock::time_point _settle_started{};
};

#endif // OCXO_CONTROL_HPP
