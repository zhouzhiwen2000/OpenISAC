#ifndef OPENISAC_MODULE_PROFILE_HPP
#define OPENISAC_MODULE_PROFILE_HPP

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace studio_profile {
// Counters live entirely inside the radio process. Only the status thread
// writes controls, and each worker owns a separate row of cache lines.
enum class Module {
    RadioTx,
    RadioRx,
    UdpInput,
    UdpOutput,
    LdpcEncode,
    LdpcDecode,
    OfdmMod,
    OfdmDemod,
    Sync,
    Reference,
    SensingRx,
    Sensing,
    Rd,
    Recording,
    Ertm,
    Measurement,
    Count
};
struct alignas(64) Slot {
    std::atomic<uint64_t> sequence{0}, calls{0}, samples{0}, nanoseconds{0};
    uint32_t last_window = 0;
};
static_assert(sizeof(Slot) == 64);
constexpr size_t kModules = static_cast<size_t>(Module::Count);
constexpr size_t kLanes = 256;
struct alignas(64) Control {
    std::atomic<uint32_t> generation{0}, window{0};
    std::atomic<uint8_t> sample_mask{0};
};
inline Control controls[kModules];
inline Slot counters[kLanes][kModules];
inline std::atomic<unsigned> next_lane{0};

/** @brief Time a host-side operation only when its Studio module is enabled. */
class Scope {
    using Clock = std::chrono::steady_clock;
    Control* _control;
    Slot* _slot = nullptr;
    uint32_t _generation;
    bool _timed = false;
    Clock::time_point _start;

    void begin(size_t index) noexcept {
        // A worker claims a cache-line-aligned row once. No shared counter
        // increments, locks or allocations on subsequent calls.
        thread_local const unsigned lane = next_lane.fetch_add(1, std::memory_order_relaxed);
        if (lane >= kLanes)
            return;
        _slot = &counters[lane][index];
        thread_local uint32_t random = 1;
        random = random * 1664525u + 1013904223u;
        const auto mask = _control->sample_mask.load(std::memory_order_relaxed);
        // Always capture the first call in a window, even for a single packet.
        const auto window = _control->window.load(std::memory_order_relaxed);
        _timed = _slot->last_window != window || ((random >> 24) & mask) == 0;
        if (_timed) {
            _slot->last_window = window;
            _start = Clock::now();
        }
    }

public:
    explicit Scope(Module module, bool active = true) noexcept {
        if (active) {
            const auto index = static_cast<size_t>(module);
            _control = &controls[index];
            _generation = _control->generation.load(std::memory_order_relaxed);
            if (_generation)
                begin(index);
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() { finish(); }

    /** @brief Stop before downstream queue waits, or discard an unsuccessful receive. */
    void finish(bool record = true) noexcept {
        auto* slot = _slot;
        if (!slot)
            return;
        _slot = nullptr;
        if (!record || _control->generation.load(std::memory_order_relaxed) != _generation)
            return;
        if (_timed) {
            const auto ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - _start).count();
            // Odd sequence while publishing a sample. The status thread retries torn snapshots.
            const auto seq = slot->sequence.load(std::memory_order_relaxed);
            slot->sequence.store(seq + 1, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);
            slot->nanoseconds.store(slot->nanoseconds.load(std::memory_order_relaxed) + ns,
                                    std::memory_order_relaxed);
            slot->samples.store(slot->samples.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
            slot->calls.store(slot->calls.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
            slot->sequence.store(seq + 2, std::memory_order_release);
        } else {
            slot->calls.store(slot->calls.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        }
    }
};
} // namespace studio_profile
#endif
