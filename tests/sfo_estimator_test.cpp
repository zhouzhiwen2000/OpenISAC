#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "dsp/Ofdm.hpp"
#include "UeFrameIntervals.hpp"

namespace {
void require(bool ok, const char* reason) {
    if (!ok)
        throw std::runtime_error(reason);
}

void warm(SFOEstimator& estimator) {
    for (int i = 0; i < 10; ++i) {
        estimator.apply_alignment_without_observation(-1);
        estimator.update(std::numeric_limits<float>::quiet_NaN(), 8);
        estimator.update(33, 2);
        require(!estimator.has_estimate() && estimator.get_sensing_delay_offset() == 0,
                "warmup must count only valid peaks and ignore their coordinates");
    }
}

void irregular_peaks() {
    SFOEstimator est(4);
    warm(est);
    est.update(0, 0);
    est.update(.25f, 0);
    const float before = est.get_sensing_delay_offset();
    est.apply_alignment_without_observation(3);
    require(est.get_sensing_delay_offset() == before - 3, "dropped peak lost its alignment");
    est.update(-2.5f, 0);
    require(!est.has_estimate(), "a missed peak consumed a regression slot");
    est.update(-.25f, -2);
    // Restored delays [0, .25, .5, .75] at t = [0, 1, 3, 4]. The physical
    // slope is 1.75 / 10, not a rescaling by the overall delivery ratio.
    require(est.has_estimate() && est.window_has_gaps(), "missing window diagnostic");
    // The legacy FP32 regression can use approximate division with -ffast-math.
    require(std::abs(est.get_sfo_per_frame() - .25f) <= std::numeric_limits<float>::epsilon() &&
                est.get_physical_sfo_per_frame() == .175f,
            "wrong slope for irregular peaks");
    const float last = est.get_sensing_delay_offset();
    est.update(std::numeric_limits<float>::infinity(), -1);
    require(est.get_sensing_delay_offset() == last + 1, "invalid peak advanced feedback");
    for (int i = 0; i < 4; ++i)
        est.update(1.75f - i * .25f, 0);
    require(est.window_has_gaps() && est.get_physical_sfo_per_frame() == -.25f,
            "leading miss or previous coordinates leaked into the slope");
    for (int i = 0; i < 4; ++i)
        est.update(i * .125f, 0);
    require(!est.window_has_gaps() && est.get_physical_sfo_per_frame() == est.get_sfo_per_frame(),
            "contiguous window must restore the original regression exactly");
}

void elapsed_frames() {
    for (int sign : {-1, 1}) {
        SFOEstimator explicit_frames(1000), skipped_frames(1000);
        warm(explicit_frames);
        warm(skipped_frames);
        int alignment = 0, time = 0;
        for (int i = 0; i < 1000; ++i) {
            const int step = 1 + (i * 7) % 5;
            time += step;
            const int delta = i % 17 == 0 ? sign * 3 : 0;
            alignment += delta;
            const float value = sign * time / 16.0f - alignment;
            for (int j = 1; j < step; ++j)
                explicit_frames.apply_alignment_without_observation(0);
            explicit_frames.update(value, delta);
            skipped_frames.update(value, delta, step);
        }
        require(explicit_frames.has_estimate() && skipped_frames.window_has_gaps(),
                "dropped frames must advance time");
        require(skipped_frames.get_physical_sfo_per_frame() == sign / 16.0f &&
                    explicit_frames.get_physical_sfo_per_frame() == sign / 16.0f,
                "known frame steps disagree with an explicit physical timeline");
        require(explicit_frames.get_sfo_per_frame() == skipped_frames.get_sfo_per_frame() &&
                    explicit_frames.get_sensing_delay_offset() == skipped_frames.get_sensing_delay_offset(),
                "a frame step changed the legacy fit or delay feedback");
    }
}

void limits_and_reset() {
    for (size_t size : {0, 1}) {
        try {
            SFOEstimator invalid(size);
            throw std::runtime_error("accepted too few observations");
        } catch (const std::invalid_argument&) {
        }
    }
    SFOEstimator est(2);
    warm(est);
    est.update(0, 0);
    est.apply_alignment_without_observation(1, 2);
    est.update(.5f, 0);
    require(est.get_sfo_per_frame() == 0 && est.get_physical_sfo_per_frame() == .5f,
            "clipped observation slope must not suppress a valid physical slope");
    est.update(0, 0);
    est.update(-3.01f, 0, 3);
    require(est.get_physical_sfo_per_frame() == 0, "physical slope beyond one sample per frame");
    est.update(0, 0);
    est.update(1, 0, uint64_t{1} << 34);
    require(est.get_physical_sfo_per_frame() == 0x1p-34f, "large elapsed frame count truncated");

    est.update(-9, 4);
    est.update(5, 9, 0);
    require(!est.has_estimate() && !est.window_has_gaps() && est.get_physical_sfo_per_frame() == 0 &&
                est.get_sfo_per_frame() == 0 && est.get_sensing_delay_offset() == 0,
            "untrusted time step must discard the old timeline");
    for (int i = 0; i < 9; ++i)
        est.update(0, 0);
    est.update(.25f, 0);
    require(!est.has_estimate(), "first peak after reset counted in the fit");
    est.update(.5f, 0);
    require(est.has_estimate() && !est.window_has_gaps() &&
                std::abs(est.get_physical_sfo_per_frame() - .25f) <= std::numeric_limits<float>::epsilon(),
            "reset failed to restart peak warmup");
    est.apply_alignment_without_observation(4, 0);
    require(!est.has_estimate() && est.get_sensing_delay_offset() == 0, "gap reset left stale state");
    warm(est);
    est.update(9, 0);
    est.reset();
    warm(est);
    est.update(0, 0);
    require(!est.has_estimate(), "partial window survived reset");
}
void frame_intervals() {
    UeFrameIntervals clock;
    AirFrameIdentity id;
    id.valid = true;
    id.timeline_epoch = 1;
    id.ue_frame_start_time_ns = 0;
    auto tick = [&](int frames, int64_t ns, int delta = 0) {
        id.frame_seq += frames;
        id.ue_frame_start_time_ns += ns;
        return clock.step(id, 1, delta, 50e6, 115200, 128);
    };
    require(tick(0, 0) == 1, "initial slot");
    require(tick(2, 4608000) == 2, "skipped slot");
    require(tick(1, 2306000, 100) == 1, "known alignment");
    require(tick(1, 2324000) == 0, "partial time jump");
    require(tick(2, 2304000) == 0, "conflicting identities");
    require(tick(0, 0) == 0, "duplicate");
    ++id.timeline_epoch;
    require(tick(1, 2304000) == 0, "changed epoch");
    id.valid = false;
    require(tick(0, 6912000) == 3, "unanchored RX timestamp");
}
} // namespace

int main() try {
    frame_intervals();
    irregular_peaks();
    elapsed_frames();
    limits_and_reset();
    std::cout << "SFO physical frame spacing and legacy feedback passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
