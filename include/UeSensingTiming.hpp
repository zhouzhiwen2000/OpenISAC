#ifndef OPENISAC_UE_SENSING_TIMING_HPP
#define OPENISAC_UE_SENSING_TIMING_HPP

#include <cmath>
#include <cstdint>
#include <optional>

#include "UeFrameIntervals.hpp"
#include "ErtmAbsoluteFrameState.hpp"
#include "config/FrameLayout.hpp"

/** @brief Sensing-only delay selection shared by CPU and device demodulators. */
class UeSensingTiming {
public:
    /** @brief Inputs frozen with each demodulated frame. SFO is radians per bin per symbol. */
    struct Frame {
        const AirFrameIdentity& identity;
        uint64_t generation;
        int32_t alignment_shift;
        int alignment;
        float tracking_delay;
        float sfo;
        float observed_delay = 0;
        bool peak_valid = false;
    };

    /** @brief Select the delay in samples before adding the user display offset. */
    float select(const Config& cfg, const DuplexFrameLayout& layout, double rx_rate, const Frame& frame,
                 const ErtmAbsoluteFrameState::PublishSnapshot* snap) {
        using State = ErtmAbsoluteFrameState;
        const double slope =
            -double(frame.sfo) * double(cfg.ofdm.fft_size) * cfg.ofdm.num_symbols / (2.0 * M_PI);
        const uint64_t step = _intervals.step(frame.identity, frame.generation, frame.alignment, rx_rate,
                                              cfg.samples_per_frame(), cfg.ofdm.cp_length);
        // The slope measured at this boundary applies from here to the next boundary.
        if (!step || !snap || !snap->available || snap->clear_gen != snap->request_gen ||
            (_projection && frame.identity.frame_seq < _projection->frame))
            _projection.reset();
        if (snap && snap->available && snap->clear_gen == snap->request_gen &&
            State::finite_value(snap->to_ue_samples)) {
            const auto& n = snap->dl_identity;
            const auto& i = frame.identity;
            // A discontinuity can happen without a reset of the radio. Only a measurement
            // paired at the new boundary (or published later) belongs to this segment.
            if (!step &&
                (i.frame_seq != n.frame_seq || i.ue_frame_start_time_ns != n.ue_frame_start_time_ns ||
                 i.timeline_epoch != n.timeline_epoch || !i.valid)) {
                _invalid_pub = snap->pub_gen;
            }
            if (i.valid && n.valid && i.timeline_epoch == n.timeline_epoch &&
                snap->sync_generation == frame.generation &&
                snap->rx_alignment_shift_samples == frame.alignment_shift && i.frame_seq >= n.frame_seq &&
                State::fresh(i.frame_seq, snap->ul_measure_frame_seq,
                             cfg.uplink.ertm_report_interval_frames) &&
                n.frame_seq >= snap->ul_measure_frame_seq && _invalid_pub != snap->pub_gen) {
                // The raw TO belongs to the midpoint of M's UL and N's DL sync symbols.
                double value = snap->to_ue_samples;
                if (cfg.sensing.ertm_clock_compensate) {
                    if (!State::finite_value(slope)) {
                        _invalid_pub = snap->pub_gen;
                        _projection.reset();
                    } else if (_projection && _projection->publication == snap->pub_gen) {
                        auto& prior = *_projection;
                        prior.delay += prior.slope * double(i.frame_seq - prior.frame);
                        prior.frame = i.frame_seq;
                        prior.slope = slope;
                    } else {
                        const double ul = double(layout.ul_sample_offset(cfg)) /
                                              double(cfg.ofdm.fft_size + cfg.ofdm.cp_length) +
                                          UplinkFrameLayout::pilot_symbol_pos;
                        const double spacing =
                            (ul - double(cfg.ofdm.pilot_symbol_pos)) / cfg.ofdm.num_symbols;
                        const double age = double(i.frame_seq - n.frame_seq) +
                                           0.5 * (double(n.frame_seq - snap->ul_measure_frame_seq) - spacing);
                        _projection = Projection{snap->pub_gen, i.frame_seq, value + slope * age, slope};
                    }
                    if (_projection)
                        value = _projection->delay;
                }
                if (_invalid_pub != snap->pub_gen && State::finite_value(value)) {
                    _protected.reset();
                    return static_cast<float>(value);
                }
            }
        }

        const double limit = cfg.sensing.los_limit_samples;
        if (limit < 0) {
            return frame.tracking_delay;
        }
        if (frame.peak_valid && State::finite_value(frame.observed_delay) &&
            std::abs(double(frame.tracking_delay) - frame.observed_delay) > limit) {
            _protected = frame.observed_delay;
        } else if (!frame.peak_valid && _protected && step == 1 && State::finite_value(slope)) {
            *_protected += slope - frame.alignment;
        } else {
            _protected.reset();
        }
        return _protected ? static_cast<float>(*_protected) : frame.tracking_delay;
    }

private:
    struct Projection {
        uint64_t publication, frame;
        double delay, slope;
    };
    std::optional<Projection> _projection;
    UeFrameIntervals _intervals;
    std::optional<uint64_t> _invalid_pub;
    std::optional<double> _protected;
};

#endif // OPENISAC_UE_SENSING_TIMING_HPP
