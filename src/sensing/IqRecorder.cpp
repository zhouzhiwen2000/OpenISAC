#include <cstring>
#include <deque>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <map>
#include <thread>
#include <sched.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>
#include "runtime/ModuleProfile.hpp"
#include "BufferPool.hpp"
#include "CaptureAffinity.hpp"
#include "config/Config.hpp"
#include "sensing/IqRecorder.hpp"

namespace {
using IQ = IqRecorder::IQ;
constexpr auto kWaiting = UINT64_MAX;
constexpr size_t kSlotSamples = 131072;
constexpr size_t kGateSamples = 8192;
enum Lane : size_t { RdMatrix, DdMatrix, RdInput, DdGates, DdInput, TxInput, LaneCount };
constexpr uint32_t raw_points = iq_bit(IqPoint::DdRx) | iq_bit(IqPoint::DdTx);
constexpr bool raw_lane(size_t lane) {
    return lane == DdInput || lane == TxInput;
}
constexpr Lane lane_for(IqPoint point) {
    if (point == IqPoint::DdRx)
        return DdInput;
    if (point == IqPoint::DdTx)
        return TxInput;
    if (point == IqPoint::RdRx)
        return RdInput;
    if (point == IqPoint::DdGate || point == IqPoint::DdMti)
        return DdGates;
    return point >= IqPoint::DdRx ? DdMatrix : RdMatrix;
}
// Only the control path touches the registry. All logical channels in a BS borrow
// the same Config. Holding the lock also pins registrations through group activation.
std::mutex control_mutex;
std::map<std::pair<const Config*, uint32_t>, IqRecorder*> recorders;

enum class Decision { Pending, Commit, Cancel };
struct Group {
    std::atomic<Decision> decision{Decision::Pending};
    uint64_t target = 0;
};
struct Plan {
    IqRecordingConfig config;
    DdConfig dd;
    uint64_t revision = 0;
    uint64_t duration = 0, period = 0;
    std::shared_ptr<Group> group;
    std::atomic<uint64_t> local_start{kWaiting};
    uint64_t start() const {
        if (!group)
            return local_start.load();
        return group->decision.load() == Decision::Commit ? group->target : kWaiting;
    }
};
struct Chunk {
    std::shared_ptr<Plan> plan;
    IqPoint point{};
    uint64_t first = 0, interval = 0, capture = 0;
    size_t stride = 0, width = 0, rows = 0, gate = 0, span = 0;
    bool mti = false;
    // One queue reservation covers both raw planes, including a drop at capacity.
    bool paired() const { return point == IqPoint::DdTx && (plan->config.points & iq_bit(IqPoint::DdRx)); }
    size_t bytes() const { return rows * width * sizeof(IqRecorder::IQ) * (paired() ? 2 : 1); }
    std::unique_ptr<std::byte[]> data;
};

struct Stream {
    std::ofstream file;
    uint64_t next = 0, revision = 0, interval = 0, capture = 0;
    size_t stride = 0, width = 0, gate = 0, span = 0;
    bool mti = false;
    uint64_t samples = 0;
    std::string name;
    void close() {
        if (file.is_open()) {
            file.close();
            if (!file)
                throw std::runtime_error("IQ close failed: " + name);
        }
    }
    void write(const Config& cfg, uint32_t channel, const Chunk& b, const void* data, IqPoint tap) {
        const bool matrix = tap == IqPoint::RdMap;
        const auto& plan = *b.plan;
        if (!file.is_open() || first_changed(b, matrix)) {
            close();
            std::filesystem::create_directories("capture");
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::system_clock::now().time_since_epoch())
                                .count();
            const auto* point = kIqNames[static_cast<unsigned>(tap)];
            name = "capture/" + std::string(point) + "_ch" + std::to_string(channel) + "_" +
                   std::to_string(ns) + "_" + std::to_string(getpid()) + ".c64";
            YAML::Node meta = plan.dd.settings();
            meta["iq_recording"] = plan.config.settings();
            meta["point"] = point;
            if (tap == IqPoint::DdTx || tap == IqPoint::DdRx) {
                meta["domain"] = tap == IqPoint::DdTx ? "frequency" : "time";
                meta["cp_included"] = false;
                if (tap == IqPoint::DdTx)
                    meta["fftshift"] = false;
            }
            meta["channel"] = channel;
            meta["revision"] = plan.revision;
            meta["trigger_symbol"] = plan.start();
            meta["interval"] = b.interval;
            meta["capture_id"] = b.capture;
            meta["first_symbol"] = b.first;
            meta["stride"] = b.stride;
            meta["width"] = b.width;
            meta["format"] = "complex64";
            meta["sample_rate_hz"] = cfg.rf_sampling.sample_rate;
            meta["center_frequency_hz"] = cfg.downlink.center_freq;
            meta["fft_size"] = cfg.ofdm.fft_size;
            meta["cp_length"] = cfg.ofdm.cp_length;
            meta["range_fft_size"] = std::max(cfg.ofdm.fft_size, cfg.sensing.range_fft_size);
            meta["mti_applied"] = b.mti;
            if (matrix) {
                meta["rows_per_map"] = b.rows;
                meta["symbols_per_map"] = b.span;
            }
            if (tap == IqPoint::DdGate || tap == IqPoint::DdMti)
                meta["first_bin"] = b.gate;
            if (stride) {
                meta["previous_next_symbol"] = next;
                meta["gap_symbols"] = b.first >= next ? b.first - next : 0;
                meta["timeline_rewind"] = b.first < next;
            }
            std::ofstream info(name + ".yaml");
            info << meta << std::endl;
            if (!info)
                throw std::runtime_error("Failed to write IQ metadata");
            file.open(name, std::ios::binary);
            stride = b.stride;
            width = b.width;
            gate = b.gate;
            interval = b.interval;
            capture = b.capture;
            revision = plan.revision;
            span = b.span;
            mti = b.mti;
        }
        file.write(static_cast<const char*>(data), b.rows * b.width * sizeof(IQ));
        if (!file)
            throw std::runtime_error("Failed to write " + name);
        samples += b.rows;
        next = b.first + b.span;
    }
    bool first_changed(const Chunk& b, bool matrix) const {
        return next != b.first || revision != b.plan->revision || interval != b.interval ||
               capture != b.capture || stride != b.stride || width != b.width || gate != b.gate ||
               mti != b.mti || (matrix && span != b.span);
    }
};
} // namespace

struct IqRecorder::Impl {
    const Config& cfg;
    const uint32_t channel;
    const double rate;
    std::shared_ptr<Plan> plan;
    std::atomic<uint64_t> drops{0}, now{0};
    std::atomic<bool> track{false}, seen{false}, stop{false}, failed{false};
    std::mutex status_lock;
    std::string error;
    std::array<std::string, kIqNames.size()> names{};
    std::array<Stream, kIqNames.size()> streams;
    // One producer per lane. Publish a lane once, never resize it while the writer can see it.
    std::array<SPSCRingBuffer<Chunk>, LaneCount> lanes;
    std::atomic<unsigned> initialized{0};
    std::thread writer, rx_writer;
    std::atomic<uint32_t> rx_open{0};
    std::atomic<uint64_t> rx_pending{0}, rx_buffered{0};
    size_t rd_capacity = kSlotSamples;
    Impl(const Config& config, uint32_t id)
        : cfg(config), channel(id),
          rate(cfg.rf_sampling.sample_rate / (cfg.ofdm.fft_size + cfg.ofdm.cp_length)) {}
    ~Impl() {
        stop = true;
        if (writer.joinable())
            writer.join();
        if (rx_writer.joinable())
            rx_writer.join();
    }
    const char* state(const Plan& current, uint64_t start, uint64_t now) const {
        const auto elapsed = now >= start ? now - start : 0;
        const auto& c = current.config;
        return !c.enabled               ? "off"
               : !c.points              ? "no points"
               : failed                 ? "write error"
               : start == kWaiting      ? "armed"
               : now < start            ? "scheduled"
               : c.mode == "continuous" ? "recording"
               : c.mode == "periodic"
                   ? (elapsed % current.period < current.duration ? "recording" : "waiting")
               : elapsed < current.duration ? "recording"
               : (rx_pending || rx_open)    ? "writing"
                                            : "complete";
    }
    void prepare(uint32_t mask) {
        std::array<bool, LaneCount> required{};
        for (size_t i = 0; i < kIqNames.size(); ++i) {
            const auto point = static_cast<IqPoint>(i);
            if (point == IqPoint::DdRx && (mask & iq_bit(IqPoint::DdTx)))
                continue;
            if (mask & iq_bit(point))
                required[lane_for(point)] = true;
        }
        for (size_t i = 0; i < lanes.size(); ++i) {
            if (!required[i] || (initialized.load() & (1u << i)))
                continue;
            // Ten new sidecars can stall the writer for several frames. Keep at least 21
            // complete three-matrix DD frames at 1024 x 100, without charging gate-only captures.
            size_t capacity = i == DdGates ? kGateSamples : kSlotSamples;
            size_t count = 64;
            if (i == RdMatrix) {
                // Keep an entire map atomic, with a bounded number of outstanding transfers.
                const size_t width = std::max(cfg.ofdm.fft_size, cfg.sensing.range_fft_size);
                constexpr size_t limit = 16 * kSlotSamples;
                rd_capacity = capacity =
                    std::max(kSlotSamples, std::min(limit / width, cfg.sensing.doppler_fft_size) * width);
                count = std::max<size_t>(4, 12 * kSlotSamples / capacity);
            } else if (i == RdInput) {
                capacity = cfg.ofdm.fft_size;
                count = std::clamp<size_t>((8u << 20) / (capacity * sizeof(IQ)), 16, 4096);
            }
            lanes[i].reset(count, [&] {
                Chunk b;
                if (i == TxInput) {
                    b.data.reset(new std::byte[2 * capacity * sizeof(IQ)]{});

                } else if (i == DdInput)
                    b.data.reset(new std::byte[capacity * sizeof(IQ)]{});
                else
                    b.data.reset(new std::byte[capacity * sizeof(IQ)]);
                return b;
            });
            initialized.fetch_or(1u << i, std::memory_order_release);
        }
    }
    void launch(uint32_t points) {
        if ((points & raw_points) && !rx_writer.joinable())
            rx_writer = std::thread([this] { run(true); });
        if ((points & ~raw_points) && !writer.joinable())
            writer = std::thread([this] { run(false); });
    }
    void write_chunk(const Chunk& chunk, const void* data) {
        write_plane(chunk, data, chunk.point);
        if (chunk.paired())
            write_plane(chunk, static_cast<const std::byte*>(data) + chunk.rows * chunk.width * sizeof(IQ),
                        IqPoint::DdRx);
    }
    void write_plane(const Chunk& chunk, const void* data, IqPoint tap) {
        const auto i = static_cast<unsigned>(tap);
        auto& s = streams[i];
        studio_profile::Scope profile_recording(studio_profile::Module::Recording);
        s.write(cfg, channel, chunk, data, tap);
        if (raw_points & iq_bit(tap))
            rx_open.fetch_or(iq_bit(tap));
        if (s.name != names[i]) {
            std::lock_guard<std::mutex> guard(status_lock);
            names[i] = s.name;
        }
    }
    void run(bool raw) {
        sched_param param{};
        pthread_setschedparam(pthread_self(), SCHED_OTHER, &param);
#ifdef __linux__
        capture::set_background_affinity(cfg);
#endif
        // Only the RX writer owns this FIFO. Keep the producer's preallocated slots hot.
        std::deque<Chunk> buffered;
        uint64_t limit = 0;
#ifdef __linux__
        pthread_setname_np(pthread_self(), raw ? "iq-rx-writer" : "iq-dsp-writer");
        const long pages = sysconf(_SC_AVPHYS_PAGES), page_size = sysconf(_SC_PAGESIZE);
        if (raw && pages > 0 && page_size > 0)
            limit = std::min<uint64_t>(4ULL << 30, uint64_t(pages) * page_size / 4 /
                                                       std::max<size_t>(1, cfg.sensing.rx_channel_count));
#endif
        for (;;) {
            // Stop only after scanning all lanes once after the producers have left.
            const bool draining = stop.load();
            bool busy = false;
            if (!buffered.empty()) {
                const auto& front = buffered.front();
                const auto& p = front.plan;
                if (draining || failed || rx_buffered >= limit || now >= p->start() + p->duration ||
                    (p->config.mode != "single" && p->config.mode != "triggered") ||
                    std::atomic_load(&plan) != p) {
                    try {
                        if (!failed)
                            write_chunk(front, front.data.get());
                    } catch (const std::exception& e) {
                        std::lock_guard<std::mutex> guard(status_lock);
                        error = e.what();
                        failed = true;
                    }
                    rx_buffered -= front.bytes();
                    buffered.pop_front();
                    --rx_pending;
                    busy = true;
                }
            }
            const unsigned ready = initialized.load(std::memory_order_acquire);
            for (size_t index = 0; index < lanes.size(); ++index) {
                if (raw_lane(index) != raw || !(ready & (1u << index)))
                    continue;
                auto& lane = lanes[index];
                auto* b = lane.consumer_slot();
                if (!b)
                    continue;
                busy = true;
                bool deferred = false;
                try {
                    const auto* data = b->data.get();
                    if (!failed) {
                        const auto& mode = b->plan->config.mode;
                        const bool finite = mode == "single" || mode == "triggered";
                        if (raw && (!buffered.empty() || (finite && limit && !draining &&
                                                          now < b->plan->start() + b->plan->duration))) {
                            const size_t bytes = b->bytes();
                            auto copy = std::unique_ptr<std::byte[]>(new std::byte[bytes]);
                            std::memcpy(copy.get(), data, bytes);
                            buffered.emplace_back();
                            auto& saved = buffered.back();
                            saved = std::move(*b);
                            b->data = std::move(saved.data);
                            saved.data = std::move(copy);
                            rx_buffered += bytes;
                            deferred = true;
                        } else {
                            write_chunk(*b, data);
                        }
                    }
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> guard(status_lock);
                    error = e.what();
                    failed = true;
                }
                b->plan.reset();
                lane.consumer_pop();
                if (raw && !deferred)
                    --rx_pending;
            }
            if (!busy) {
                const auto current = std::atomic_load(&plan);
                const bool finished = current && current->config.mode != "continuous" &&
                                      current->config.mode != "periodic" && current->start() != kWaiting &&
                                      now.load() >= current->start() + current->duration;
                for (size_t i = 0; i < streams.size(); ++i) {
                    if (raw_lane(lane_for(static_cast<IqPoint>(i))) != raw)
                        continue;
                    auto& s = streams[i];
                    if (s.file.is_open() &&
                        (!current || s.revision != current->revision || failed || draining ||
                         (finished && (raw || s.next >= current->start() + current->duration)))) {
                        try {
                            s.close();
                            if (raw)
                                rx_open.fetch_and(~iq_bit(static_cast<IqPoint>(i)));
                        } catch (const std::exception& e) {
                            std::lock_guard<std::mutex> guard(status_lock);
                            error = e.what();
                            failed = true;
                        }
                    }
                }
                if (draining && buffered.empty())
                    break;
                std::this_thread::sleep_for(
                    std::chrono::microseconds(current && current->config.enabled && !finished ? 400 : 4000));
            }
        }
    }
};

IqRecorder::IqRecorder(const Config& cfg, uint32_t channel) : _impl(std::make_unique<Impl>(cfg, channel)) {
    configure(cfg.iq_recording, cfg.sensing.dd);
    std::lock_guard<std::mutex> lock(control_mutex);
    if (!recorders.emplace(std::make_pair(&cfg, channel), this).second)
        throw std::logic_error("Duplicate IQ channel");
}
IqRecorder::~IqRecorder() {
    std::lock_guard<std::mutex> lock(control_mutex);
    recorders.erase({&_impl->cfg, _impl->channel});
}

void IqRecorder::configure(const IqRecordingConfig& config, const DdConfig& dd, bool trigger) {
    std::lock_guard<std::mutex> lock(control_mutex);
    auto& s = *_impl;
    auto old = std::atomic_load(&s.plan);
    if (old && old->group && s.now < old->group->target && config.enabled)
        throw std::invalid_argument("Wait for the scheduled IQ start or disable recording");
    auto next = std::make_shared<Plan>();
    next->config = config;
    next->dd = dd;
    next->revision = old ? old->revision + 1 : 1;
    next->duration = std::max<uint64_t>(1, std::ceil(config.duration_ms * s.rate / 1000));
    next->period = std::max<uint64_t>(1, std::ceil(config.period_ms * s.rate / 1000));
    // Geometry changes rotate the file without moving the trigger window.
    const bool keep_window =
        !trigger && old && old->config.enabled && old->config.points && old->config.mode == config.mode;
    if (keep_window)
        next->local_start = old->start();
    const bool active = config.enabled && config.points &&
                        (config.mode != "triggered" || trigger || next->start() != kWaiting);
    // Reserve selected lanes when arming. Allocating buffers at
    // trigger time can stall the DD consumer long enough to lose its first rows.
    if (config.enabled && config.points) {
        s.prepare(config.points);
        // Prepare each writer locally so the group command only publishes plans.
        s.launch(config.points);
    }
    _mask = 0;
    std::atomic_store(&s.plan, next);
    {
        std::lock_guard<std::mutex> guard(s.status_lock);
        s.error.clear();
        s.failed = false;
    }
    s.track = config.enabled && config.points;
    if (!s.track)
        s.seen = false;
    if (active)
        _mask = config.points;
}
uint64_t IqRecorder::start_group(const std::vector<uint32_t>& channels, uint64_t symbol) {
    std::lock_guard<std::mutex> lock(control_mutex);
    const auto& cfg = _impl->cfg;
    if (channels.empty() || std::find(channels.begin(), channels.end(), _impl->channel) == channels.end())
        throw std::invalid_argument("Include the control channel in the IQ group");
    struct Member {
        IqRecorder* sink;
        std::shared_ptr<Plan> old, next;
        uint32_t mask;
    };
    std::vector<Member> members;
    auto group = std::make_shared<Group>();
    const uint64_t boundary = cfg.ofdm.num_symbols;
    if (!boundary)
        throw std::invalid_argument("Invalid IQ frame size");
    const auto reference = std::atomic_load(&_impl->plan);
    for (auto id : channels) {
        auto it = recorders.find({&cfg, id});
        if (it == recorders.end())
            throw std::invalid_argument("Unknown IQ channel " + std::to_string(id));
        auto* sink = it->second;
        if (std::any_of(members.begin(), members.end(), [sink](const Member& m) { return m.sink == sink; }))
            throw std::invalid_argument("Duplicate IQ channel");
        auto& s = *sink->_impl;
        auto old = std::atomic_load(&s.plan);
        const auto& c = old->config;
        if (!c.enabled || !c.points || s.failed || !s.seen)
            throw std::invalid_argument("Enable IQ points and wait for data on channel " +
                                        std::to_string(id));
        if (c.mode != reference->config.mode ||
            (c.mode != "continuous" && reference->duration != old->duration) ||
            (c.mode == "periodic" && reference->period != old->period))
            throw std::invalid_argument("Match IQ mode, duration and period across the group");
        if (old->group && s.now < old->group->target)
            throw std::invalid_argument("An IQ start is already scheduled");
        auto next = std::make_shared<Plan>();
        next->config = c;
        next->dd = old->dd;
        next->duration = old->duration;
        next->period = old->period;
        next->revision = old->revision + 1;
        next->group = group;
        members.push_back({sink, old, next, sink->_mask.load()});
    }
    uint64_t latest = 0;
    for (auto& m : members)
        latest = std::max(latest, m.sink->_impl->now.load());
    const auto lead = std::max<uint64_t>(2 * boundary, std::ceil(_impl->rate * 0.05));
    if (!symbol)
        symbol = ((latest + lead + boundary - 1) / boundary) * boundary;
    if (symbol <= latest || symbol % boundary || symbol > kWaiting - reference->duration)
        throw std::invalid_argument("Choose a future IQ symbol on an OFDM frame boundary");
    group->target = symbol;
    // Install inactive plans first. A producer reaching the deadline during
    // publication vetoes the whole transaction without blocking its DSP thread.
    for (auto& m : members) {
        std::atomic_store(&m.sink->_impl->plan, m.next);
        m.sink->_mask = m.next->config.points;
    }
    for (auto& m : members)
        if (m.sink->_impl->now >= symbol)
            group->decision = Decision::Cancel;
    auto pending = Decision::Pending;
    if (!group->decision.compare_exchange_strong(pending, Decision::Commit)) {
        for (auto& m : members) {
            std::atomic_store(&m.sink->_impl->plan, m.old);
            m.sink->_mask = m.mask;
        }
        throw std::runtime_error("IQ deadline passed during scheduling");
    }
    return symbol;
}
void IqRecorder::tick(uint64_t first) {
    auto& s = *_impl;
    if (!s.track.load(std::memory_order_relaxed))
        return;
    s.now = first;
    if (!s.seen.load(std::memory_order_relaxed))
        s.seen = true;
    if (!_mask.load())
        return;
    const auto plan = std::atomic_load(&s.plan);
    if (plan->group) {
        if (first >= plan->group->target && plan->group->decision.load() == Decision::Pending) {
            auto pending = Decision::Pending;
            plan->group->decision.compare_exchange_strong(pending, Decision::Cancel);
        }
        return;
    }
    uint64_t waiting = kWaiting;
    if (plan->local_start.load(std::memory_order_relaxed) == kWaiting)
        plan->local_start.compare_exchange_strong(waiting, first);
}
void IqRecorder::receive_frame(uint64_t first, const IQ* data, size_t samples, size_t symbols,
                               const TxSource* tx) {
    tick(first);
    const auto point = selected(IqPoint::DdTx) ? IqPoint::DdTx : IqPoint::DdRx;
    if (!selected(point))
        return;
    const auto& ofdm = _impl->cfg.ofdm;
    const size_t pitch = ofdm.fft_size + ofdm.cp_length;
    if (!symbols)
        return;
    if (!data || !pitch || symbols > samples / pitch) {
        ++_impl->drops;
        return;
    }
    submit(point, first, 1, data + ofdm.cp_length, symbols, ofdm.fft_size, pitch, 0, 0, 0, false, tx);
}
uint32_t IqRecorder::points_in(uint64_t first, uint64_t end) const {
    if (!_mask.load(std::memory_order_relaxed) || _impl->failed || first >= end)
        return 0;
    const auto plan = std::atomic_load(&_impl->plan);
    const auto start = plan->start();
    if (start >= end)
        return 0;
    const auto elapsed = first > start ? first - start : 0;
    if (plan->config.mode == "continuous" || elapsed < plan->duration)
        return plan->config.points;
    if (plan->config.mode != "periodic")
        return 0;
    const auto phase = elapsed % plan->period;
    return phase < plan->duration || end - first > plan->period - phase ? plan->config.points : 0;
}
void IqRecorder::submit(IqPoint point, uint64_t first, size_t stride, const void* data, size_t rows,
                        size_t width, size_t pitch, size_t span, size_t gate, uint64_t capture, bool mti,
                        const TxSource* tx) {
    if (!selected(point))
        return;
    auto& s = *_impl;
    const auto plan = std::atomic_load(&s.plan);
    const auto start = plan->start();
    if (s.failed || !(plan->config.points & iq_bit(point)) || start == kWaiting || !stride || !width || !rows)
        return;
    if (point == IqPoint::DdRx && (plan->config.points & iq_bit(IqPoint::DdTx)))
        return;
    const bool matrix = point == IqPoint::RdMap;
    const auto queue = lane_for(point);
    const size_t capacity = matrix ? s.rd_capacity : queue == DdGates ? kGateSamples : kSlotSamples;
    if ((point == IqPoint::RdRx && (width != s.cfg.ofdm.fft_size || rows != 1)) || width > capacity ||
        (matrix && rows > capacity / width)) {
        ++s.drops;
        return;
    }
    if (!pitch)
        pitch = width;
    const auto* src = static_cast<const char*>(data);
    auto& lane = s.lanes[queue];
    const bool periodic = plan->config.mode == "periodic";
    const bool continuous = plan->config.mode == "continuous";
    size_t i = 0;
    if (first < start) {
        if (matrix)
            return;
        i = (start - first + stride - 1) / stride;
    }
    while (i < rows) {
        const uint64_t index = first + i * stride;
        const uint64_t interval = periodic ? (index - start) / plan->period : 0;
        const auto phase = index - start - interval * plan->period;
        if (!continuous && phase >= plan->duration) {
            if (!periodic || matrix)
                return;
            i += (plan->period - phase + stride - 1) / stride;
            continue;
        }
        size_t count = std::min(rows - i, capacity / width);
        if (!matrix && !continuous)
            count = std::min<uint64_t>(count, (plan->duration - phase + stride - 1) / stride);
        auto* b = lane.producer_slot();
        if (!b) {
            ++s.drops;
            return;
        }
        auto* dst = b->data.get();
        if (point == IqPoint::DdTx) {
            if (tx && tx->row) {
                for (size_t r = 0; r < count; ++r)
                    std::memcpy(dst + r * width * sizeof(IQ), tx->row(tx->context, i + r),
                                width * sizeof(IQ));
            } else {
                ++s.drops;
                return;
            }
            dst += count * width * sizeof(IQ);
        }
        if (point != IqPoint::DdTx || (plan->config.points & iq_bit(IqPoint::DdRx))) {
            auto* from = src + i * pitch * sizeof(IQ);
            if (pitch == width)
                std::memcpy(dst, from, count * width * sizeof(IQ));
            else
                for (size_t r = 0; r < count; r++)
                    std::memcpy(dst + r * width * sizeof(IQ), from + r * pitch * sizeof(IQ),
                                width * sizeof(IQ));
        }
        b->point = point;
        b->plan = plan;
        b->first = index;
        b->interval = interval;
        b->rows = count;
        b->width = width;
        b->stride = stride;
        b->gate = gate;
        b->capture = capture;
        b->mti = mti;
        b->span = matrix ? span : count * stride;
        if (raw_lane(queue))
            ++s.rx_pending;
        lane.producer_commit();
        i += count;
    }
}
IqRecorder::Snapshot IqRecorder::snapshot(const Config& cfg, uint32_t channel) {
    std::unique_lock<std::mutex> lock(control_mutex, std::try_to_lock);
    if (!lock)
        return {};
    auto it = recorders.find({&cfg, channel});
    if (it == recorders.end())
        return {};
    const auto& s = *it->second->_impl;
    const auto plan = std::atomic_load(&s.plan);
    return {s.state(*plan, plan->start(), s.now.load()), plan->config.mode, plan->config.points};
}

void IqRecorder::status(YAML::Node& result) const {
    auto& s = *_impl;
    auto plan = std::atomic_load(&s.plan);
    const auto start = plan->start();
    const auto now = s.now.load();
    const auto state = s.state(*plan, start, now);
    result["iq_rx_buffered_bytes"] = s.rx_buffered.load();
    result["iq_state"] = state;
    result["iq_now_symbol"] = now;
    result["iq_frame_symbols"] = s.cfg.ofdm.num_symbols;
    if (start != kWaiting)
        result["iq_trigger_symbol"] = start;
    result["iq_recording"] = plan->config.settings();
    result["iq_drops"] = s.drops.load();
    result["iq_revision"] = plan->revision;
    std::lock_guard<std::mutex> guard(s.status_lock);
    result["iq_error"] = s.error;
    for (size_t i = 0; i < s.names.size(); i++)
        if (!s.names[i].empty())
            result["files"][kIqNames[i]] = s.names[i];
}
