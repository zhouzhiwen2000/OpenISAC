#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include "UeSensingTiming.hpp"

int main() try {
    using State = ErtmAbsoluteFrameState;
    // Air capture N=2469 lost its downlink peak during BS underflow.
    if (State::valid_measurement(false, .954590, 10.005) ||
        State::valid_measurement(true, .153980, -12.326) ||
        State::valid_measurement(false, .153980, -12.326) ||
        State::valid_measurement(true, std::numeric_limits<double>::quiet_NaN(), 0.) ||
        State::valid_measurement(true, .95, std::numeric_limits<double>::infinity()) ||
        !State::valid_measurement(true, .25, -12.326))
        throw std::runtime_error("eRTM quality gate");
    if (!State::fresh(164, 100, 8) || State::fresh(165, 100, 8) || !State::fresh(228, 100, 32) ||
        State::fresh(229, 100, 32) || State::fresh(99, 100, 32))
        throw std::runtime_error("eRTM validity interval");
    State::CachedReport report{};
    report.view.timeline_epoch = 3;
    report.view.ul_measure_frame_seq = 2455;
    State attempts;
    attempts.mark_attempted(report);
    if (attempts.is_unused(report) || attempts.snapshot().available)
        throw std::runtime_error("rejected pair reused");
    ++report.view.ul_measure_frame_seq;
    if (!attempts.is_unused(report))
        throw std::runtime_error("new report suppressed");

    Config cfg{};
    cfg.ofdm.fft_size = 1024;
    cfg.ofdm.cp_length = 128;
    cfg.ofdm.num_symbols = 100;
    cfg.ofdm.pilot_symbol_pos = 1;
    DuplexFrameLayout layout{};
    layout.mode = DuplexMode::TDD;
    layout.ul_start = 90;
    layout.ul_guard = 1;
    AirFrameIdentity id{};
    id.valid = true;
    id.timeline_epoch = 3;
    id.frame_seq = 100;
    id.ue_frame_start_time_ns = 0;
    ErtmAbsoluteFrameState ertm;
    if (!ertm.publish(0, 7., 3, 90, id, 0, 1).accepted)
        throw std::runtime_error("publish");
    auto snap = ertm.snapshot();
    UeSensingTiming timing;
    UeSensingTiming::Frame frame{id, 1, 0, 0, -3.f, float(-2 * M_PI * 0.25 / 102400)};
    auto check = [&](double expected) {
        const auto result = timing.select(cfg, layout, 50e6, frame, &snap);
        if (!(std::abs(result - expected) < 1e-5))
            throw std::runtime_error("incorrect sensing offset");
    };
    auto advance = [&] {
        ++id.frame_seq;
        id.ue_frame_start_time_ns += 2304000;
    };
    check(7 + .25 * 4.55);
    advance();
    check(7 + .25 * 5.55);
    // A newly observed rate must not retroactively change the midpoint projection.
    advance();
    frame.sfo = 0;
    check(7 + .25 * 6.55);
    advance();
    check(7 + .25 * 6.55);
    frame.sfo = float(-2 * M_PI * 0.25 / 102400);
    cfg.sensing.ertm_clock_compensate = false;
    advance();
    check(7.);
    cfg.sensing.ertm_clock_compensate = true;
    id.frame_seq += 40;
    advance();
    check(-3.);
    advance();
    check(-3.);
    if (!ertm.publish(0, 7., 3, id.frame_seq - 4, id, 0, 1).accepted)
        throw std::runtime_error("refresh");
    snap = ertm.snapshot();
    frame.sfo = -frame.sfo;
    layout.mode = DuplexMode::FDD;
    check(7 - .25 * 2.005);
    advance();
    frame.alignment_shift = 1;
    check(-3.);
    frame.alignment_shift = 0;
    ++snap.request_gen;
    advance();
    check(-3.);
    if (ertm.snapshot().to_ue_samples != 7.)
        throw std::runtime_error("raw TO changed");
    // Expire by M even when N was refreshed more recently. The threshold
    // protects the fallback, and a new publication restarts integration.
    cfg.uplink.ertm_report_interval_frames = 8;
    cfg.sensing.los_limit_samples = .5;
    frame.peak_valid = true;
    frame.observed_delay = 8;
    frame.sfo = 0;
    for (bool compensate : {false, true}) {
        cfg.sensing.ertm_clock_compensate = compensate;
        advance();
        if (!ertm.publish(0, 7., 3, id.frame_seq - 64, id, 0, 1).accepted)
            throw std::runtime_error("publish at age limit");
        snap = ertm.snapshot();
        check(7.);
        advance();
        check(8.);
        advance();
        check(8.);
    }
    advance();
    cfg.uplink.ertm_report_interval_frames = 300;
    frame.sfo = float(-2 * M_PI * .01 / 102400);
    ertm.publish(0, 7., 3, id.frame_seq - 10, id, 0, 1);
    snap = ertm.snapshot();
    layout.mode = DuplexMode::TDD;
    for (int k = 0; k <= 1001; ++k) {
        if (k == 1000)
            frame.sfo = 0;
        check(7.0455 + .01 * std::min(k, 1000));
        advance();
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
