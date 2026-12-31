#include <algorithm>
#include <array>
#include <chrono>
#include <locale>
#include <sstream>
#include <string_view>
#ifdef __linux__
#include <pthread.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#include "AsyncLogger.hpp"
#include "CaptureAffinity.hpp"
#include "ZmqTransport.hpp"
#include "config/FrameLayout.hpp"
#include "runtime/ModuleProfile.hpp"
#include "runtime/StudioStatus.hpp"
#include "sensing/IqRecorder.hpp"
#include "sensing/SensingRuntime.hpp"

#ifdef __linux__
namespace {
using namespace studio_profile;
using Clock = std::chrono::steady_clock;

constexpr std::string_view names[] = {"radio_tx",    "radio_rx",    "udp_input",  "udp_output",
                                      "ldpc_encode", "ldpc_decode", "ofdm_mod",   "ofdm_demod",
                                      "sync",        "reference",   "sensing_rx", "sensing",
                                      "rd",          "recording",   "ertm",       "measurement"};
static_assert(std::size(names) == kModules);

struct Totals {
    uint64_t calls = 0, samples = 0, ns = 0;
    Clock::time_point time{};

    bool read(size_t index) {
        const size_t count = std::min<size_t>(next_lane.load(std::memory_order_relaxed), kLanes);
        for (size_t lane = 0; lane < count; ++lane) {
            auto& slot = counters[lane][index];
            for (int retry = 0;; ++retry) {
                if (retry == 4)
                    return false;
                const auto seq = slot.sequence.load(std::memory_order_acquire);
                if (seq & 1)
                    continue;
                const auto n = slot.calls.load(std::memory_order_relaxed);
                const auto timed = slot.samples.load(std::memory_order_relaxed);
                const auto total = slot.nanoseconds.load(std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_acquire);
                if (seq == slot.sequence.load(std::memory_order_relaxed)) {
                    calls += n;
                    samples += timed;
                    ns += total;
                    break;
                }
            }
        }
        time = Clock::now();
        return true;
    }
};

class Subscriptions {
    std::array<Totals, kModules> _previous{};
    uint32_t _generation = 0;
    bool _watching = false;

public:
    ~Subscriptions() {
        for (auto& control : controls)
            control.generation.store(0, std::memory_order_relaxed);
    }

    // XPUB delivers the first subscribe and the last unsubscribe for each
    // exact topic, including disconnects. Neither operation edits radio settings.
    bool refresh(zmq::socket_t& pub) {
        zmq::message_t message;
        for (int i = 0; i < 128 && pub.recv(message, zmq::recv_flags::dontwait); ++i) {
            if (!message.size())
                continue;
            const auto* data = static_cast<const char*>(message.data());
            const bool enable = data[0] == 1;
            const std::string_view topic(data + 1, message.size() - 1);
            if (topic == "status ") {
                _watching = enable;
                continue;
            }
            if (topic.substr(0, 8) != "profile/")
                continue;
            const auto it = std::find(std::begin(names), std::end(names), topic.substr(8));
            if (it == std::end(names))
                continue;
            const size_t index = it - std::begin(names);
            auto& control = controls[index];
            if (!enable) {
                control.generation.store(0, std::memory_order_relaxed);
                continue;
            }
            auto& last = _previous[index];
            last = {};
            last.read(index);
            control.sample_mask.store((*it == "ldpc_encode" || it->substr(0, 4) == "udp_") ? 15 : 0,
                                      std::memory_order_relaxed);
            control.window.store(control.window.load(std::memory_order_relaxed) + 1,
                                 std::memory_order_relaxed);
            control.generation.store(++_generation, std::memory_order_relaxed);
        }
        return _watching;
    }

    void write_metrics(std::ostream& out) {
        bool first = true;
        for (size_t index = 0; index < kModules; ++index) {
            auto& control = controls[index];
            if (!control.generation.load(std::memory_order_relaxed))
                continue;
            auto& last = _previous[index];
            Totals now;
            if (!now.read(index))
                continue;
            const double seconds = std::chrono::duration<double>(now.time - last.time).count();
            if (last.time == Clock::time_point{} || seconds < 0.25) {
                last = now;
                continue;
            }
            const auto calls = now.calls - last.calls, samples = now.samples - last.samples;
            const double rate = calls / seconds;
            unsigned mask = 0;
            while (rate > 512 * (mask + 1) && mask < 255)
                mask = mask * 2 + 1;
            if (calls)
                control.sample_mask.store(static_cast<uint8_t>(mask), std::memory_order_relaxed);
            control.window.store(control.window.load(std::memory_order_relaxed) + 1,
                                 std::memory_order_relaxed);
            if (!first)
                out << ',';
            first = false;
            out << '"' << names[index] << R"(":{"calls":)" << calls << R"(,"samples":)" << samples
                << R"(,"rate":)" << rate << R"(,"mean_us":)";
            if (samples)
                out << (now.ns - last.ns) / (1000.0 * samples);
            else
                out << "null";
            out << '}';
            last = now;
        }
    }
};

void write_sensing(std::ostream& out, const Config& cfg, bool bs, const SharedSensingRuntime& shared,
                   std::mutex& mutex) {
    const auto count = bs ? cfg.sensing.rx_channel_count : unsigned(cfg.sensing.bi_enabled);
    out << R"({"channels":)" << count << R"(,"rd":)";
    if (count) {
        SharedSensingRuntime s;
        {
            std::lock_guard<std::mutex> lock(mutex);
            s = shared;
        }
        out << R"({"backend":)" << cfg.sensing.backend_processing_enabled << R"(,"mti":)" << s.enable_mti
            << R"(,"cfar":)" << s.cfar_enabled << R"(,"cutoff":)";
        if (cfg.sensing.rd_mti.custom)
            out << "null";
        else
            out << s.mti_cutoff_decihz / 10.0;
        out << R"(,"stride":)" << s.sensing_symbol_stride << R"(,"decimation":)" << s.frame_decimation << '}';
    } else {
        out << "null";
    }
    out << R"(,"iq":[)";
    for (uint32_t ch = 0; bs && ch < count; ++ch) {
        if (ch)
            out << ',';
        const auto iq = IqRecorder::snapshot(cfg, ch);
        if (!iq.state) {
            out << "null";
            continue;
        }
        // Both strings are closed sets validated by IqRecordingConfig and IqRecorder.
        out << R"({"state":")" << iq.state << R"(","mode":")" << iq.mode << R"(","points":[)";
        bool first = true;
        for (size_t i = 0; i < kIqNames.size(); ++i) {
            if (!(iq.points & (1u << i)))
                continue;
            if (!first)
                out << ',';
            first = false;
            out << '"' << kIqNames[i] << '"';
        }
        out << "]}";
    }
    out << "]}";
}
} // namespace
#endif

void StudioStatus::start(const Config& cfg, bool bs, const SharedSensingRuntime& sensing,
                         std::mutex& sensing_mutex) {
#ifdef __linux__
    if (_thread.joinable())
        return;
    _stopping = false;
    try {
        _thread = std::thread([this, &cfg, bs, &sensing, &sensing_mutex] {
            pthread_setname_np(pthread_self(), "ois-status");
            sched_param param{};
            pthread_setschedparam(pthread_self(), SCHED_OTHER, &param);
            setpriority(PRIO_PROCESS, 0, std::max(10, getpriority(PRIO_PROCESS, 0)));
            capture::set_background_affinity(cfg);
            try {
                zmq::socket_t pub(zmq_transport::global_context(), zmq::socket_type::xpub);
                pub.set(zmq::sockopt::linger, 0);
                pub.set(zmq::sockopt::sndhwm, 2);
                pub.set(zmq::sockopt::maxmsgsize, int64_t(256));
                const auto uid = geteuid();
                if (zmq_setsockopt(pub.handle(), ZMQ_IPC_FILTER_UID, &uid, sizeof(uid)) != 0)
                    throw zmq::error_t();
                pub.bind("ipc://@openisac.studio.v1." + std::to_string(uid) + "." + std::to_string(getpid()));
                Subscriptions subscriptions;
                std::unique_lock<std::mutex> lock(_mutex);
                while (!_stopping) {
                    const auto next = Clock::now() + std::chrono::seconds(1);
                    lock.unlock();
                    if (subscriptions.refresh(pub)) {
                        std::ostringstream out;
                        out.imbue(std::locale::classic());
                        out << std::boolalpha << R"(status {"version":1,"pid":)" << getpid() << R"(,"side":")"
                            << (bs ? "bs" : "ue") << R"(","sensing":)";
                        write_sensing(out, cfg, bs, sensing, sensing_mutex);
                        out << R"(,"metrics":{)";
                        subscriptions.write_metrics(out);
                        out << "}}";
                        const auto packet = out.str();
                        pub.send(zmq::buffer(packet), zmq::send_flags::dontwait);
                    }
                    lock.lock();
                    _wake.wait_until(lock, next, [this] { return _stopping; });
                }
            } catch (const std::exception& e) {
                LOG_G_WARN_M(Config) << "Studio status unavailable: " << e.what();
            }
        });
    } catch (const std::exception& e) {
        LOG_G_WARN_M(Config) << "Studio status thread unavailable: " << e.what();
    }
#endif
}

void StudioStatus::stop() {
    if (!_thread.joinable())
        return;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        _stopping = true;
    }
    _wake.notify_one();
    _thread.join();
}
