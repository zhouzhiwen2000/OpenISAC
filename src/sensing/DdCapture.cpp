#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <thread>
#include <sched.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>
#include "AsyncLogger.hpp"
#include "BufferPool.hpp"
#include "CaptureAffinity.hpp"
#include "ZmqTransport.hpp"
#include "sensing/DdCapture.hpp"
#include "sensing/IqRecorder.hpp"
#include "sensing/DdProcessing.hpp"

namespace {
using dd::IQ;
struct Block {
    uint64_t first = 0, epoch = 0;
    size_t stride = 0, rows = 0, offset = 0;
    AlignedVector rx, tx;
    std::vector<uint8_t> shared;
    DdCapture::Response response;
};

} // namespace

struct DdCapture::Impl {
    const Config& cfg;
    const uint32_t channel;
    const size_t n, bins, frame;
    const double rate;
    const bool backend;
    const Response& calibration;
    Response active_response;
    DdConfig settings;
    int pending_bin = -1;
    double pending_hz = 0, center_hz = 0;
    IqRecorder& recorder;
    IqRecordingConfig recording;
    SPSCRingBuffer<Block> blocks;
    std::atomic<bool> stopping{false};
    std::atomic<uint64_t> schedule{0}, drops{0}, resume{0};
    std::thread worker;
    Block* staged = nullptr; // Only the sensing producer touches this pointer.
    uint64_t reused_rows = 0, worker_us = 0;
    uint64_t epoch = 0, capture = 0, first = 0, used = 0, target = 0, sequence = 0, gaps = 0;
    uint64_t expected = 0, next_start = 0;
    bool new_burst = false;
    bool armed = false, retune = false;
    std::string error;

    dd::Processor dsp;
    AlignedVector csi, raw, filtered, ranges, tmp;
    std::vector<float> spectra;
    Impl(const Config& config, uint32_t id, IqRecorder& iq, const Response& response)
        : cfg(config), channel(id), n(cfg.ofdm.fft_size), bins(std::max(n, cfg.sensing.range_fft_size)),
          frame(cfg.ofdm.num_symbols), rate(cfg.rf_sampling.sample_rate / (n + cfg.ofdm.cp_length)),
          backend(cfg.sensing.backend_processing_enabled), calibration(response), settings(cfg.sensing.dd),
          recorder(iq), recording(cfg.iq_recording) {
        worker = std::thread([this] {
            sched_param param{};
            pthread_setschedparam(pthread_self(), SCHED_OTHER, &param);
#ifdef __linux__
            pthread_setname_np(pthread_self(), "dd-worker");
            capture::set_background_affinity(cfg);
#endif
            try {
                run();
            } catch (const std::exception& e) {
                schedule = 0;
                LOG_G_WARN_M(Sensing) << "Capture CH " << channel << " stopped: " << e.what();
            }
        });
    }
    ~Impl() {
        stopping = true;
        worker.join();
    }
    bool should_arm(const DdConfig& next, bool fire) const {
        return next.enabled && (next.mode == "rolling" || next.trigger == "auto" || fire);
    }
    void prepare(const DdConfig& next, bool fire) {
        if (!should_arm(next, fire) && !(next.enabled && next.mti))
            return;
        if (!blocks.capacity()) {
            const size_t bytes = n * frame * sizeof(IQ);
            if (bytes > (32u << 20))
                throw std::runtime_error("DD frame exceeds buffer limit");
            blocks.reset(DdCapture::queue_depth(n * frame), [&] {
                Block b;
                b.rx.resize(frame * n);
                b.tx.resize(frame * n);
                b.shared.resize(frame);
                return b;
            });
        }
    }
    void reset(bool fire) {
        schedule = 0;
        resume = 0;
        expected = next_start = 0;
        new_burst = false;
        ++epoch;
        retune = false;
        used = sequence = 0;
        const auto& p = settings.profile();
        const double fs = rate / p.stride;
        target = static_cast<uint64_t>(std::ceil(fs * p.span_ms / 1000));
        armed = should_arm(settings, fire);
        if (!armed && !(settings.enabled && settings.mti))
            return;
        schedule = (epoch << 16) | static_cast<unsigned>(p.stride);
    }
    void control(zmq::socket_t& socket) {
        zmq::message_t msg;
        if (!socket.recv(msg, zmq::recv_flags::dontwait))
            return;
        YAML::Node reply;
        try {
            const auto request = YAML::Load(msg.to_string());
            const auto action = request["action"].as<std::string>("get");
            if (action == "track") {
                const int bin = request["bin"].as<int>();
                const double hz = request["hz"].as<double>();
                // A fixed gate accepts frequency updates only for its current delay.
                if (!settings.enabled ||
                    (!settings.track_strongest && (!settings.cancel_center || bin != settings.bin)))
                    throw std::invalid_argument("Tracking disabled or stale reference gate");
                if (bin < 0 || bin >= static_cast<int>(bins) || !std::isfinite(hz) ||
                    std::abs(hz) >= rate / (2 * settings.profile().stride))
                    throw std::invalid_argument("Target outside micro-Doppler range or Nyquist band");
                pending_bin = bin;
                pending_hz = hz;
            } else if (action == "start_iq_group") {
                if (request["settings"])
                    throw std::invalid_argument("Configure each IQ channel before group start");
                const auto channels = request["channels"].as<std::vector<uint32_t>>();
                const auto symbol = request["symbol"] ? request["symbol"].as<uint64_t>() : 0;
                recorder.start_group(channels, symbol);
            } else if (action == "set" || action == "fire" || action == "trigger_iq") {
                auto next = settings;
                auto iq = recording;
                if (request["settings"]) {
                    next.update(request["settings"]);
                    iq.update(request["settings"]["iq_recording"]);
                }
                next.validate(bins, rate);
                if (next.accelerator == "gpu")
                    throw std::invalid_argument("GPU DD requires a GPU BS");
                if (action == "fire" && (!next.enabled || next.mode != "burst"))
                    throw std::invalid_argument("Enable Burst before triggering");
                if (action == "trigger_iq" && (!iq.enabled || !iq.points || iq.mode != "triggered"))
                    throw std::invalid_argument("Enable triggered IQ recording and select a point");
                auto before = settings;
                before.refresh_ms = next.refresh_ms;
                const bool changed = YAML::Dump(before.settings()) != YAML::Dump(next.settings());
                const bool new_iq = YAML::Dump(recording.settings()) != YAML::Dump(iq.settings());
                const bool records_dd = iq.enabled && (iq.points & ~(iq_bit(IqPoint::DdCsi) - 1u));
                const bool prime = !backend && next.enabled && (iq.points & iq_bit(IqPoint::DdMti)) &&
                                   iq.enabled &&
                                   (!recording.enabled || !(recording.points & iq_bit(IqPoint::DdMti)));
                before.bin = next.bin;
                before.gates = next.gates;
                const bool gates_only = changed && !prime && armed && next.mode == "rolling" &&
                                        used >= dsp.warmup && used &&
                                        YAML::Dump(before.settings()) == YAML::Dump(next.settings());
                // Timing and STFT edits cannot change the samples entering the IIR.
                const bool live_burst =
                    !prime && schedule && settings.mode == "burst" && next.mode == "burst" && next.enabled &&
                    settings.mti && next.mti && settings.cutoff_hz == next.cutoff_hz &&
                    settings.domain == next.domain && settings.burst.stride == next.burst.stride &&
                    settings.bin == next.bin && settings.gates == next.gates &&
                    settings.range_window == next.range_window && settings.accelerator == next.accelerator &&
                    settings.frontend_output == next.frontend_output;
                const bool trigger_live = live_burst && (action == "fire" || changed);
                const bool restart = !gates_only && !trigger_live && (changed || action == "fire" || prime);
                const bool fire = action == "fire" || next.trigger == "single";
                if (restart)
                    prepare(next, fire);
                if (new_iq || (changed && records_dd) || action == "trigger_iq")
                    recorder.configure(iq, next, action == "trigger_iq");
                if (next.track_strongest != settings.track_strongest ||
                    (!next.track_strongest && (!next.cancel_center || next.bin != settings.bin)) ||
                    !next.enabled || next.mode != settings.mode ||
                    next.profile().stride != settings.profile().stride) {
                    pending_bin = -1;
                    center_hz = 0;
                }
                recording = iq;
                settings = next;
                error.clear();
                if (gates_only) {
                    // Leave the producer clock and its already queued rows intact.
                    ++epoch;
                    retune = true;
                } else if (restart) {
                    reset(fire);
                } else if (trigger_live) {
                    if (changed) {
                        ++epoch;
                        const auto& p = settings.burst;
                        target = static_cast<uint64_t>(std::ceil(rate / p.stride * p.span_ms / 1000));
                        if (expected)
                            dsp.configure_stft(settings);
                    }
                    if (expected && (changed || used)) {
                        // Retain the unexpired portion of the initial settling interval.
                        dsp.warmup -= std::min<uint64_t>(dsp.warmup, used);
                        used = 0;
                        retune = false;
                        new_burst = true;
                    }
                    armed = should_arm(settings, fire);
                    next_start = 0;
                }
            } else if (action != "get")
                throw std::invalid_argument("Unknown capture action");
        } catch (const std::exception& e) {
            reply["rejected"] = e.what();
        }
        reply["settings"] = settings.settings();
        reply["center_hz"] = center_hz;
        reply["backend"] = backend;
        reply["gpu_active"] = false;
        reply["gpu_available"] = false;
        reply["gpu_rows"] = 0;
        reply["calibrated"] = bool(active_response);
        reply["epoch"] = epoch;
        reply["id"] = capture;
        reply["armed"] = armed;
        reply["samples"] = used > dsp.warmup ? used - dsp.warmup : 0;
        reply["target"] = target;
        reply["dd_drops"] = drops.load();
        reply["reused_rows"] = reused_rows;
        reply["worker_us"] = worker_us;
        recorder.status(reply);
        reply["gaps"] = gaps;
        reply["error"] = error;

        reply["bins"] = bins;
        reply["symbol_rate"] = rate;
        socket.send(zmq::buffer(YAML::Dump(reply)), zmq::send_flags::none);
    }
    void process(Block& b, zmq::socket_t& pub) {
        // The last row of a burst need not coincide with the end of an OFDM frame.
        size_t start = 0;
        while (start < b.rows && schedule) {
            if (b.first + start * b.stride < resume)
                start = (resume - b.first + b.stride - 1) / b.stride;
            if (start >= b.rows)
                break;
            start += process_chunk(b, start, pub);
        }
    }
    size_t process_chunk(Block& b, size_t start, zmq::socket_t& pub) {
        const auto& p = settings.profile();
        const bool burst = settings.mode == "burst";
        const double fs = rate / p.stride;
        const uint64_t index = b.first + start * p.stride;
        if (expected && index != expected)
            ++gaps;
        if (index != expected || active_response != b.response) {
            active_response = b.response;
            expected = used = 0;
            retune = false;
        }
        // Only change gates between complete bursts. Rolling retunes keep the
        // producer timeline and matched MTI states, just like manual gate changes.
        if (pending_bin >= 0 && (pending_bin == settings.bin || !used || (!burst && used >= dsp.warmup))) {
            if (pending_bin != settings.bin) {
                auto next = settings;
                next.bin = pending_bin;
                if (recording.enabled && (recording.points & ~(iq_bit(IqPoint::DdCsi) - 1u)))
                    recorder.configure(recording, next, false);
                settings.bin = pending_bin;
                retune = expected != 0 && !burst;
                if (burst)
                    expected = 0;
                ++epoch;
            }
            center_hz = pending_hz;
            pending_bin = -1;
        }
        const bool carry = expected && (retune || new_burst);
        if (!expected || retune || new_burst) {
            if (!expected)
                dsp.reset(settings, n, bins, fs);
            else if (retune)
                dsp.retune(settings, bins);
            else
                dsp.next_burst();
            new_burst = false;
            used = 0;
            retune = false;
            ++capture;
            sequence = 0;
        }
        const double shift_hz = settings.cancel_center ? center_hz : 0;
        if (backend)
            dsp.set_center(shift_hz / fs);
        const bool idle = burst && (!armed || index < next_start);
        size_t rows = b.rows - start;
        if (idle && armed)
            rows = std::min<uint64_t>(rows, (next_start - index + p.stride - 1) / p.stride);
        else if (burst && !idle)
            rows = std::min<uint64_t>(rows, target + dsp.warmup - used);
        const size_t skip = idle ? rows : (used < dsp.warmup ? std::min<size_t>(rows, dsp.warmup - used) : 0);
        if (!idle && !used)
            first = index;

        auto record = [&](IqPoint point, const IQ* ptr, size_t width) {
            if (idle)
                return;
            const size_t discard = point == IqPoint::DdMti ? skip : 0;
            if (rows > discard)
                OPENISAC_IQ_TAP(&recorder, point, index + discard * p.stride, p.stride, ptr + discard * width,
                                rows - discard, width, 0, 0, dsp.gate_start, capture,
                                point == IqPoint::DdMti);
        };
        const auto points = idle ? 0 : recorder.points_in(index, index + rows * p.stride);
        const bool full = points & iq_bit(IqPoint::DdRange);
        const bool pre = points & iq_bit(IqPoint::DdGate);
        const bool post = settings.mti && (points & iq_bit(IqPoint::DdMti));
        const bool gate_wire = !backend && settings.frontend_output == "range_gate";
        const bool csi_filter = settings.mti && settings.domain == "csi";
        const bool send_filtered = gate_wire && csi_filter;
        const bool want_raw = pre || (gate_wire && !csi_filter);
        const bool want_post = post || send_filtered;
        // Keep MTI primed for manual triggers, but don't build unselected recording matrices.
        const bool filter =
            backend || send_filtered ||
            (settings.mti && recording.enabled && (recording.points & iq_bit(IqPoint::DdMti)));
        if (want_raw)
            raw.resize(rows * settings.gates);
        if (full)
            ranges.resize(rows * bins);
        if (want_post)
            filtered.resize(rows * settings.gates);
        spectra.clear();
        csi.resize(rows * n);
        for (size_t r = 0; r < rows; r++) {
            const auto* tx = b.tx.data() + (r + start) * n;
            auto* out = csi.data() + r * n;
            if (b.shared[r + start]) {
                std::copy_n(tx, n, out);
                ++reused_rows;
            } else
                dsp.estimate(b.rx.data() + (r + start) * n, tx, out);
            if (active_response) {
                for (size_t k = 0; k < n; ++k)
                    out[k] *= (*active_response)[k];
            }
        }
        record(IqPoint::DdCsi, csi.data(), n);
        // CSI subscribers always receive unfiltered data even if the BS records MTI.
        const bool preserve = filter && csi_filter && !backend && !gate_wire;
        if (preserve)
            tmp = csi;
        auto* src = preserve ? tmp.data() : csi.data();
        if (filter || want_raw || full) {
            for (size_t r = 0; r < rows; r++)
                dsp.process(settings, src + r * n, want_raw ? raw.data() + r * settings.gates : nullptr,
                            full ? ranges.data() + r * bins : nullptr,
                            want_post ? filtered.data() + r * settings.gates : nullptr, filter,
                            backend && r >= skip, spectra);
        }
        if (pre)
            record(IqPoint::DdGate, raw.data(), settings.gates);
        if (full)
            record(IqPoint::DdRange, ranges.data(), bins);
        if (post)
            record(IqPoint::DdMti, filtered.data(), settings.gates);
        expected = index + rows * p.stride;
        if (idle) {
            // Frontends filtering raw IQ need the intervening rows, even while waiting for a trigger.
            dsp.warmup -= std::min(dsp.warmup, rows);
            if (backend || send_filtered)
                return rows;
        } else {
            used += rows;
        }
        const bool done = burst && !idle && used == target + dsp.warmup;
        std::ostringstream hdr;
        hdr << std::setprecision(15) << "{\"version\":1,\"channel\":" << channel << ",\"epoch\":" << epoch
            << ",\"id\":" << capture << ",\"seq\":" << sequence++ << ",\"first\":" << index
            << ",\"stride\":" << p.stride << ",\"fs\":" << fs << ",\"rows\":" << rows << ",\"skip\":" << skip
            << ",\"target\":" << target << ",\"burst\":" << burst << ",\"done\":" << done
            << ",\"bins\":" << bins << ",\"n\":" << n << ",\"bin\":" << settings.bin << ",\"range_window\":\""
            << settings.range_window << "\",\"stft_window\":\"" << settings.stft_window << "\""
            << ",\"cancel_center\":" << settings.cancel_center << ",\"shift_hz\":" << shift_hz
            << ",\"gates\":" << settings.gates << ",\"mti\":" << settings.mti
            << ",\"csi_mti\":" << (settings.domain == "csi") << ",\"cutoff\":" << settings.cutoff_hz
            << ",\"window\":" << p.window << ",\"hop\":" << p.hop << ",\"fft\":" << p.fft
            << ",\"idle\":" << idle << ",\"carry\":" << carry << ",\"gate_iq\":" << gate_wire
            << ",\"gate_filtered\":" << send_filtered << ",\"gate_start\":" << dsp.gate_start
            << ",\"calibrated\":" << bool(active_response) << ",\"backend\":" << backend << "}";
        pub.send(zmq::buffer(hdr.str()), zmq::send_flags::sndmore);
        if (backend)
            pub.send(zmq::buffer(spectra.data(), spectra.size() * sizeof(float)), zmq::send_flags::none);
        else if (gate_wire) {
            const auto& wire = send_filtered ? filtered : raw;
            pub.send(zmq::buffer(wire.data(), wire.size() * sizeof(IQ)), zmq::send_flags::none);
        } else
            pub.send(zmq::buffer(csi.data(), csi.size() * sizeof(IQ)), zmq::send_flags::none);
        if (done) {
            used = 0;
            new_burst = true;
            if (settings.trigger == "auto") {
                const uint64_t period = std::ceil(rate * settings.period_ms / 1000);
                next_start = first + dsp.warmup * p.stride + std::max<uint64_t>(target * p.stride, period);
                if (!settings.mti)
                    resume = next_start;
            } else {
                armed = false;
                if (!settings.mti)
                    schedule = 0;
            }
            dsp.warmup = 0;
            if (!settings.mti)
                expected = 0;
        }
        return rows;
    }
    void run() {
        auto& ctx = zmq_transport::global_context();
        zmq::socket_t rep(ctx, zmq::socket_type::rep), pub(ctx, zmq::socket_type::pub);
        const auto port = cfg.sensing.capture_port + 2 * channel;
        const auto addr = "tcp://" + cfg.sensing.capture_bind + ":";
        rep.set(zmq::sockopt::linger, 0);
        rep.set(zmq::sockopt::maxmsgsize, int64_t(16384));
        pub.set(zmq::sockopt::linger, 0);
        pub.set(zmq::sockopt::sndhwm, 64);
        rep.bind(addr + std::to_string(port));
        pub.bind(addr + std::to_string(port + 1));

        try {
            if (settings.enabled && settings.accelerator == "gpu")
                throw std::invalid_argument("GPU DD requires a GPU BS");
            const bool fire = settings.trigger == "single";
            prepare(settings, fire);
            reset(fire);
        } catch (const std::exception& e) {
            armed = false;
            settings.enabled = false;
            settings.accelerator = "auto";
            error = e.what();
        }
        for (;;) {
            bool busy = false;
            if (!stopping)
                control(rep);
            if (auto* b = blocks.consumer_slot()) {
                const auto start_time = std::chrono::steady_clock::now();
                bool ok = schedule && b->epoch == (schedule.load(std::memory_order_relaxed) >> 16);
                if (ok) {
                    try {
                        process(*b, pub);
                    } catch (const std::exception& e) {
                        error = e.what();
                        schedule = 0;
                        armed = false;
                    }
                }
                worker_us += std::chrono::duration_cast<std::chrono::microseconds>(
                                 std::chrono::steady_clock::now() - start_time)
                                 .count();
                blocks.consumer_pop();
                busy = true;
            }
            if (!busy) {
                if (stopping)
                    break;
                std::this_thread::sleep_for(std::chrono::microseconds(schedule ? 350 : 10000));
            }
        }
    }
};

DdCapture::DdCapture(const Config& cfg, uint32_t channel, IqRecorder& iq, const Response& response)
    : _fft(cfg.ofdm.fft_size) {
    if (cfg.sensing.capture_port && cfg.sensing.output_mode == "dense") {
        static std::once_flag once;
        std::call_once(once, [] { fftwf_make_planner_thread_safe(); });
        _impl = std::make_unique<Impl>(cfg, channel, iq, response);
    }
}
DdCapture::~DdCapture() = default;
IQ* DdCapture::begin(uint64_t first, size_t count, const AlignedVector& rx, size_t& offset, size_t& stride) {
    auto& s = *_impl;
    const auto cmd = s.schedule.load();
    if (!cmd || first + count <= s.resume.load())
        return nullptr;
    stride = cmd & 65535;
    offset = (stride - first % stride) % stride;
    if (offset >= count)
        return nullptr;
    // Each bounded queue slot holds at most one TX reference until processing completes.
    auto* b = s.blocks.producer_slot();
    const size_t len = _fft + s.cfg.ofdm.cp_length;
    if (!b || count > s.frame || rx.size() < count * len) {
        ++s.drops;
        return nullptr;
    }
    s.staged = b;
    b->response = std::atomic_load(&s.calibration);
    b->epoch = cmd >> 16;
    b->first = first + offset;
    b->offset = offset;
    b->stride = stride;
    b->rows = 0;
    for (size_t i = offset; i < count; i += stride) {
        std::copy_n(rx.data() + i * len + s.cfg.ofdm.cp_length, _fft, b->rx.data() + _fft * b->rows++);
    }
    std::fill_n(b->shared.data(), b->rows, 0);
    return b->tx.data();
}
bool DdCapture::stage(uint64_t first, size_t count, const AlignedVector& rx) {
    size_t offset, stride;
    return _impl && begin(first, count, rx, offset, stride);
}
void DdCapture::share(uint64_t symbol, const IQ* row) {
    auto& b = *_impl->staged;
    if (symbol < b.first)
        return;
    const auto delta = symbol - b.first;
    if (delta % b.stride)
        return;
    const auto i = delta / b.stride;
    if (i >= b.rows)
        return;
    std::copy_n(row, _fft, b.tx.data() + i * _fft);
    b.shared[i] = 1;
}
void DdCapture::finish(const SymbolVector& tx) {
    auto& b = *_impl->staged;
    for (size_t i = 0; i < b.rows; ++i) {
        if (!b.shared[i])
            std::copy_n(tx[b.offset + i * b.stride].data(), _fft, b.tx.data() + i * _fft);
    }
    commit();
}
void DdCapture::commit() {
    _impl->staged = nullptr;
    _impl->blocks.producer_commit();
}
