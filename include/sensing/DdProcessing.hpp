#ifndef OPENISAC_DD_PROCESSING_HPP
#define OPENISAC_DD_PROCESSING_HPP

#include "sensing/SensingDsp.hpp"

namespace dd {
using IQ = std::complex<float>;

/** @brief In-place worker FFT, with a fixed buffer for the life of a plan. */
class Transform {
    fftwf_plan _plan = nullptr;

public:
    AlignedVector data;
    Transform() = default;
    Transform(const Transform&) = delete;
    Transform& operator=(const Transform&) = delete;
    ~Transform() {
        if (_plan)
            fftwf_destroy_plan(_plan);
    }
    void setup(size_t length, int direction) {
        if (data.size() == length && _plan)
            return;
        if (_plan)
            fftwf_destroy_plan(_plan);
        _plan = nullptr;
        data.resize(length);
        auto* p = reinterpret_cast<fftwf_complex*>(data.data());
        _plan = fftwf_plan_dft_1d(length, p, p, direction, FFTW_ESTIMATE);
        if (!_plan)
            throw std::runtime_error("DD FFT allocation failed");
    }
    void run() { fftwf_execute(_plan); }
};

/** @brief Fourth-order Butterworth high-pass, two independent delays per SOS and complex channel. */
class HighPass {
    struct Section {
        double b, a1, a2;
        using Delays = std::vector<double, AlignedAllocator<double>>;
        Delays z1, z2;
    };
    std::array<Section, 2> _sections;

public:
    /** @brief Reset at a time discontinuity. Warm up until the slowest pole decays by 60 dB. */
    size_t reset(size_t width, double fs, double cutoff) {
        const double w = 2 * M_PI * cutoff / fs;
        double radius = 0;
        for (size_t i = 0; i < 2; i++) {
            auto& s = _sections[i];
            const double alpha = std::sin(w) * std::cos((2 * i + 1) * M_PI / 8);
            s.b = (1 + std::cos(w)) / (2 * (1 + alpha));
            s.a1 = -2 * std::cos(w) / (1 + alpha);
            s.a2 = (1 - alpha) / (1 + alpha);
            s.z1.assign(2 * width, 0);
            s.z2.assign(2 * width, 0);
            radius = std::max(radius, std::sqrt(s.a2));
        }
        return static_cast<size_t>(std::ceil(std::log(1e-3) / std::log(radius)));
    }
    /** @brief Move only the I/Q delays that still refer to the same physical bin. */
    bool move_gates(size_t old_start, size_t new_start, size_t width) {
        const size_t old_end = old_start + _sections[0].z1.size() / 2;
        const auto begin = std::max(old_start, new_start);
        const auto end = std::min(old_end, new_start + width);
        for (auto& s : _sections) {
            for (auto* state : {&s.z1, &s.z2}) {
                Section::Delays next(width * 2, 0);
                if (end > begin)
                    std::copy_n(state->data() + 2 * (begin - old_start), 2 * (end - begin),
                                next.data() + 2 * (begin - new_start));
                state->swap(next);
            }
        }
        return new_start >= old_start && new_start + width <= old_end;
    }
    /** @brief Run both SOS in double precision for each independent I/Q lane. */
    void apply(IQ* values, size_t width) {
        auto* __restrict__ data = reinterpret_cast<float*>(values);
        auto& first = _sections[0];
        auto& second = _sections[1];
        auto* __restrict__ a = first.z1.data();
        auto* __restrict__ b = first.z2.data();
        auto* __restrict__ c = second.z1.data();
        auto* __restrict__ d = second.z2.data();
#pragma omp simd
        for (size_t i = 0; i < 2 * width; ++i) {
            const double input = data[i] * first.b;
            const double y = input + a[i];
            a[i] = b[i] - 2 * input - first.a1 * y;
            b[i] = input - first.a2 * y;
            const double u = second.b * y;
            const double output = u + c[i];
            c[i] = d[i] - 2 * u - second.a1 * output;
            d[i] = u - second.a2 * output;
            data[i] = static_cast<float>(output);
        }
    }
};

/** @brief Stateful range-gate processing. One output column per hop, including across frame boundaries. */
class Processor {
    Transform _forward, _range, _slow;
    AlignedFloatVector _rw, _sw;
    AlignedVector _history;
    HighPass _filter;
    size_t _cursor = 0;
    double _norm = 1, _cycles = 0;
    AlignedVector _mix;
    size_t _settling_rows = 0;

public:
    size_t gate_start = 0, warmup = 0;
    void reset(const DdConfig& c, size_t n, size_t bins, double fs) {
        _forward.setup(n, FFTW_FORWARD);
        _range.setup(bins, FFTW_BACKWARD);
        WindowGenerator::generate(_rw, n, sensing_window_id(c.range_window));
        gate_start = std::min<size_t>(std::max(0, c.bin - c.gates / 2), bins - c.gates);
        configure_stft(c);
        warmup = _settling_rows = c.mti ? _filter.reset(c.domain == "csi" ? n : c.gates, fs, c.cutoff_hz) : 0;
    }
    /** @brief Rebuild the spectrum grid independently of the input high-pass filter. */
    void configure_stft(const DdConfig& c) {
        const auto& p = c.profile();
        _slow.setup(p.fft, FFTW_FORWARD);
        WindowGenerator::generate(_sw, p.window, sensing_window_id(c.stft_window));
        _norm = 0;
        for (auto w : _sw)
            _norm += w;
        _cycles = 0;
        _mix.clear();
        double gain = 0;
        for (auto w : _rw)
            gain += w;
        _norm *= gain;
        _history.resize(p.window);
        _cursor = 0;
    }
    /** @brief Restart STFT overlap while retaining the continuous MTI delays. */
    void next_burst() { _cursor = 0; }
    /** @brief Cache the negative frequency rotation for one STFT window.
     * Each column uses a single reference. Its constant phase drops out of the magnitude.
     */
    void set_center(double cycles_per_sample) {
        if (_cycles == cycles_per_sample)
            return;
        _cycles = cycles_per_sample;
        if (_cycles == 0) {
            _mix.clear();
            return;
        }
        _mix.resize(_sw.size());
        for (size_t i = 0; i < _mix.size(); ++i)
            _mix[i] = std::polar(1.0, -2.0 * M_PI * _cycles * i);
    }

    /** @brief A contiguous rolling gate change invalidates STFT overlap but preserves matched SOS delays. */
    void retune(const DdConfig& c, size_t bins) {
        const auto old = gate_start;
        gate_start = std::min<size_t>(std::max(0, c.bin - c.gates / 2), bins - c.gates);
        _cursor = 0;
        const bool ready = !c.mti || c.domain == "csi" || _filter.move_gates(old, gate_start, c.gates);
        warmup = ready ? 0 : _settling_rows;
    }
    /** @brief Emit shifted, unfiltered LS CSI for the frontend. */
    void estimate(const IQ* rx, const IQ* tx, IQ* out) {
        size_t n = _forward.data.size();
        std::copy_n(rx, n, _forward.data.data());
        _forward.run();
        // Two contiguous SIMD spans avoid a dynamic modulo per subcarrier.
        const size_t split = n - n / 2;
        const auto* freq = _forward.data.data();
#pragma omp simd
        for (size_t k = 0; k < split; ++k)
            out[k + n / 2] = SensingProcessor::estimate_sensing_bin(freq[k], tx[k]);
#pragma omp simd
        for (size_t k = 0; k < n / 2; ++k)
            out[k] = SensingProcessor::estimate_sensing_bin(freq[k + split], tx[k + split]);
    }
    void range(const IQ* csi, IQ* gate, size_t width) {
        for (size_t k = 0; k < _rw.size(); k++)
            _range.data[k] = csi[k] * _rw[k];
        std::fill(_range.data.begin() + _rw.size(), _range.data.end(), IQ{});
        _range.run();
        if (gate)
            std::copy_n(_range.data.data() + gate_start, width, gate);
    }
    /** @brief Preserve raw gates before any filtering, including when filtering in the CSI domain. */
    void process(const DdConfig& c, IQ* csi, IQ* raw, IQ* full, IQ* post, bool filter, bool valid,
                 std::vector<float>& spectra) {
        if (raw || full)
            range(csi, raw, c.gates);
        if (full)
            std::copy_n(_range.data.data(), _range.data.size(), full);
        if (!filter)
            return;
        if (c.mti && c.domain == "csi")
            _filter.apply(csi, _rw.size());
        auto* gate = _range.data.data() + gate_start;
        if ((!raw && !full) || (c.mti && c.domain == "csi"))
            range(csi, nullptr, c.gates);
        process_gates(c, gate, post, valid, spectra);
    }
    /** @brief Continue from the same range bins for host and device transforms. */
    void process_gates(const DdConfig& c, IQ* gate, IQ* post, bool valid, std::vector<float>& spectra) {
        const auto& p = c.profile();
        if (c.mti && c.domain == "range_gate")
            _filter.apply(gate, c.gates);
        if (post)
            std::copy_n(gate, c.gates, post);
        if (!valid)
            return;
        const auto w = _history.size();
        _history[_cursor++ % w] = gate[c.bin - gate_start];
        if (_cursor < w || (_cursor - w) % p.hop)
            return;
        const size_t head = _cursor % w;
        for (size_t i = 0; i < w - head; ++i)
            _slow.data[i] = _history[head + i] * _sw[i];
        for (size_t i = w - head; i < w; ++i)
            _slow.data[i] = _history[i - (w - head)] * _sw[i];
        // Compensate body motion without suppressing the reflection. MTI runs on unshifted IQ.
        if (!_mix.empty()) {
            for (size_t i = 0; i < w; ++i)
                _slow.data[i] *= _mix[i];
        }
        std::fill(_slow.data.begin() + w, _slow.data.end(), IQ{});
        _slow.run();
        const size_t length = _slow.data.size();
        const size_t base = spectra.size();
        spectra.resize(base + length);
        for (size_t k = 0; k < length; ++k) {
            const auto x = _slow.data[k];
            const size_t shifted = k < length - length / 2 ? k + length / 2 : k - (length - length / 2);
            spectra[base + shifted] = 20.0f * std::log10(static_cast<float>(std::abs(x) / _norm) + 1e-12f);
        }
    }
};
} // namespace dd
#endif
