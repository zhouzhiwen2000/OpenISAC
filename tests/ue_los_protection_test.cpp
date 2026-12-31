#include <cmath>
#include <iostream>
#include <stdexcept>
#include "UeSensingTiming.hpp"

int main() try {
    Config cfg{};
    cfg.ofdm.fft_size = 1024;
    cfg.ofdm.cp_length = 128;
    cfg.ofdm.num_symbols = 100;
    DuplexFrameLayout layout{};
    AirFrameIdentity id{};
    id.valid = true;
    id.timeline_epoch = 3;
    id.frame_seq = 100;
    UeSensingTiming timing;
    UeSensingTiming::Frame frame{id, 1, 0, 0, 1.f, float(-2 * M_PI * 0.25 / 102400), 8.f, true};
    ErtmAbsoluteFrameState::PublishSnapshot snap{};
    auto check = [&](double expected) {
        const float result = timing.select(cfg, layout, 50e6, frame, &snap);
        if (!(std::abs(result - expected) < 1e-5))
            throw std::runtime_error("unexpected LOS value at frame " + std::to_string(id.frame_seq) +
                                     " got " + std::to_string(result));
        ++id.frame_seq;
    };
    check(1.);
    cfg.sensing.los_limit_samples = .5;
    frame.observed_delay = 1.5f;
    check(1.);
    snap.available = true;
    snap.to_ue_samples = 17.;
    snap.dl_identity = id;
    snap.sync_generation = 1;
    snap.rx_alignment_shift_samples = 1;
    frame.observed_delay = 8;
    check(8.);
    frame.peak_valid = false;
    frame.alignment = 1;
    check(7.25);
    frame.alignment = 0;
    check(7.5);
    ++id.frame_seq;
    check(1.);
    frame.peak_valid = true;
    check(8.);
    ++frame.generation;
    frame.peak_valid = false;
    check(1.);
    frame.peak_valid = true;
    check(8.);
    snap.sync_generation = frame.generation;
    snap.rx_alignment_shift_samples = 0;
    snap.dl_identity = id;
    snap.ul_measure_frame_seq = id.frame_seq;
    ++snap.pub_gen;
    cfg.sensing.ertm_clock_compensate = false;
    check(17.);
    snap.available = false;
    frame.peak_valid = false;
    check(1.);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
