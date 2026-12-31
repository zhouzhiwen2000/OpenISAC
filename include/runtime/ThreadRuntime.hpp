#ifndef OPENISAC_RUNTIME_THREADRUNTIME_HPP
#define OPENISAC_RUNTIME_THREADRUNTIME_HPP

#include <cstdio>
#include <cstring>
#include <alloca.h>
#include <atomic>
#include <chrono>
#include <thread>
#include <pthread.h>
#include <sched.h>
#include "config/Config.hpp"
#include "AsyncLogger.hpp"
#include "ThreadScheduling.hpp"

/**
 * @brief Relax the CPU without leaving the core (hard real-time safe).
 *
 * Prefer this over yield/sleep on TX/RX sample paths: once a SCHED_FIFO thread
 * sleeps or yields, wake latency is unbounded under load.
 */
inline void rt_cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    // compiler barrier only
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

/**
 * @brief Busy-spin helper for hard real-time SPSC polling / short-send retry.
 *
 * Never yields or sleeps — the thread keeps the CPU. Use on USRP TX/RX threads
 * that must meet timed deadlines. Prefer @ref SPSCBackoff on best-effort
 * workers (UDP, LDPC, etc.) where burning a core is undesirable.
 */
class SPSCBusySpin {
public:
    void reset() { _spins = 0; }

    void pause() {
        ++_spins;
        rt_cpu_relax();
    }

    uint32_t spins() const { return _spins; }

private:
    uint32_t _spins = 0;
};

/**
 * @brief Cooperative backoff helper for lock-free SPSC queue polling.
 *
 * Starts with a few scheduler yields, then falls back to short sleeps if the
 * queue stays empty/full. This avoids mutex blocking on the hot path while
 * keeping idle CPU burn bounded.
 *
 * @warning Not for hard real-time sample TX/RX threads — yield/sleep can
 *          postpone the next wake indefinitely. Use @ref SPSCBusySpin there.
 */
class SPSCBackoff {
public:
    void reset() { _attempts = 0; }

    void pause() {
        if (_attempts < 16) {
            ++_attempts;
            std::this_thread::yield();
            return;
        }
        if (_attempts < 64) {
            ++_attempts;
            std::this_thread::sleep_for(std::chrono::microseconds(25));
            return;
        }
        ++_attempts;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }

private:
    uint32_t _attempts = 0;
};

template <typename Queue, typename U, typename StopPredicate>
bool spsc_wait_push(Queue& queue, U&& value, StopPredicate&& should_stop) {
    SPSCBackoff backoff;
    while (true) {
        if (queue.try_push(std::forward<U>(value))) {
            backoff.reset();
            return true;
        }
        if (should_stop()) {
            return false;
        }
        backoff.pause();
    }
}

template <typename Queue, typename T, typename StopPredicate>
bool spsc_wait_pop(Queue& queue, T& out, StopPredicate&& should_stop) {
    SPSCBackoff backoff;
    while (true) {
        if (queue.try_pop(out)) {
            backoff.reset();
            return true;
        }
        if (should_stop()) {
            return false;
        }
        backoff.pause();
    }
}

inline std::optional<size_t> configured_core_to_optional(int configured_core) {
    if (configured_core < 0) {
        return std::nullopt;
    }
    return static_cast<size_t>(configured_core);
}

inline std::optional<size_t> core_from_list_hint(const std::vector<int>& cores, size_t hint) {
    if (cores.empty()) {
        return std::nullopt;
    }
    return configured_core_to_optional(cores[hint % cores.size()]);
}

inline std::optional<size_t> core_from_list_index(const std::vector<int>& cores, size_t index) {
    if (index >= cores.size()) {
        return std::nullopt;
    }
    return configured_core_to_optional(cores[index]);
}

inline std::optional<size_t> downlink_core_from_hint(const Config& cfg, size_t hint) {
    return core_from_list_hint(cfg.cpu_cores.downlink_cpu_cores, hint);
}

inline std::optional<size_t> ue_downlink_core_from_role(const Config& cfg, size_t role) {
    return core_from_list_index(cfg.cpu_cores.downlink_cpu_cores, role);
}

inline std::optional<size_t> sensing_core_from_hint(const Config& cfg, size_t hint) {
    return core_from_list_hint(cfg.cpu_cores.sensing_cpu_cores, hint);
}

inline std::optional<size_t> uplink_core_from_hint(const Config& cfg, size_t hint) {
    return core_from_list_hint(cfg.cpu_cores.uplink_cpu_cores, hint);
}

inline std::optional<size_t> main_thread_core(const Config& cfg) {
    return configured_core_to_optional(cfg.cpu_cores.main_cpu_core);
}

inline bool bind_current_thread_to_core(const std::optional<size_t>& core) {
    if (!core.has_value()) {
        return false;
    }
#if defined(__linux__)
    // UHD 3.15 on JetPack exposes the declaration but not the shared-library
    // symbol. Use the native Linux API for CPU, CUDA, and HIP runtimes alike.
    if (*core >= CPU_SETSIZE) {
        LOG_G_WARN_M(Config) << "CPU affinity index out of range: " << *core;
        return false;
    }
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(*core, &cpuset);
    const int error = pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
    if (error != 0) {
        LOG_G_WARN_M(Config) << "Failed to bind thread to CPU " << *core << ": " << std::strerror(error);
        return false;
    }
#else
    return false; // CPU pinning is available on Linux.
#endif
    return true;
}

/** @brief Name a runtime role once at thread entry, within Linux's 15-byte comm limit. */
inline void name_runtime_thread(const char* role, size_t index = 0) {
#ifdef __linux__
    char name[48]{};
    std::snprintf(name, sizeof(name), "ois-%.5s%zu", role, index);
    name[15] = 0;
    pthread_setname_np(pthread_self(), name);
#else
    (void)role;
    (void)index;
#endif
}

inline bool bind_current_thread_from_downlink_hint(const Config& cfg, size_t hint) {
    name_runtime_thread("dl", hint);
    return bind_current_thread_to_core(downlink_core_from_hint(cfg, hint));
}

inline bool bind_current_thread_from_ue_downlink_role(const Config& cfg, size_t role) {
    name_runtime_thread("dl", role);
    return bind_current_thread_to_core(ue_downlink_core_from_role(cfg, role));
}

inline bool bind_current_thread_from_ue_demod_worker(const Config& cfg, size_t worker_idx) {
    name_runtime_thread("demod", worker_idx);
    if (!cfg.cpu_cores.demod_worker_cpu_cores.empty()) {
        return bind_current_thread_to_core(
            core_from_list_index(cfg.cpu_cores.demod_worker_cpu_cores, worker_idx));
    }
    // No dedicated worker cores configured: leave the worker unbound. Pinning it
    // to the process_proc core would place two RT threads (spinning collector +
    // saturated DSP worker) on one core, which is strictly worse than letting
    // the scheduler separate them.
    return false;
}

inline bool bind_current_thread_from_ue_ldpc_worker(const Config& cfg, size_t worker_idx) {
    name_runtime_thread("ldpc", worker_idx);
    if (!cfg.cpu_cores.ldpc_worker_cpu_cores.empty()) {
        return bind_current_thread_to_core(
            core_from_list_index(cfg.cpu_cores.ldpc_worker_cpu_cores, worker_idx));
    }
    // Same rationale as the demod workers: unbound beats sharing the
    // bit_processing collector core.
    return false;
}

inline bool bind_current_thread_from_sensing_hint(const Config& cfg, size_t hint) {
    name_runtime_thread("bi", hint);
    return bind_current_thread_to_core(sensing_core_from_hint(cfg, hint));
}

inline bool bind_current_thread_from_uplink_hint(const Config& cfg, size_t hint) {
    name_runtime_thread("ul", hint);
    return bind_current_thread_to_core(uplink_core_from_hint(cfg, hint));
}

inline bool bind_current_thread_to_main_core(const Config& cfg) {
    name_runtime_thread("main", 0);
    return bind_current_thread_to_core(main_thread_core(cfg));
}

inline void prefault_thread_stack(size_t bytes = 512 * 1024) {
    constexpr size_t page_size = 4096;
    volatile char* stack = static_cast<volatile char*>(alloca(bytes));
    for (size_t i = 0; i < bytes; i += page_size) {
        stack[i] = 0;
    }
    if (bytes > 0) {
        stack[bytes - 1] = 0;
    }
}

/**
 * @brief Convert Config.logging into AsyncLogger runtime filter and apply it.
 *
 * Safe to call after YAML load (and again if config is hot-reloaded later).
 * Unknown module paths are ignored with a warning.
 */
inline void apply_logging_config(const LoggingConfig& logging) {
    async_logger::LoggerRuntimeConfig rt;
    async_logger::LogLevel default_level = async_logger::LogLevel::Warn;
    if (!async_logger::parse_log_level(logging.default_level, default_level)) {
        LOG_G_WARN_M(Config) << "logging.default_level='" << logging.default_level
                             << "' is invalid; using warn.";
        default_level = async_logger::LogLevel::Warn;
    }
    rt.default_level = default_level;
    rt.timestamps = logging.timestamps;
    rt.force_error = logging.force_error;

    for (const auto& kv : logging.modules) {
        const std::string& path = kv.first;
        const std::string& level_text = kv.second;
        std::string lower = level_text;
        for (char& c : lower) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (lower == "inherit" || lower == "default") {
            continue; // leave as inherit
        }
        async_logger::LogLevel level = async_logger::LogLevel::Info;
        if (!async_logger::parse_log_level(level_text, level)) {
            LOG_G_WARN_M(Config) << "logging.modules['" << path << "']='" << level_text
                                 << "' is invalid; ignoring.";
            continue;
        }
        if (async_logger::find_log_module_by_path(path) == async_logger::LogModule::Count) {
            LOG_G_WARN_M(Config) << "logging.modules path '" << path
                                 << "' is not a known log module; ignoring.";
            continue;
        }
        rt.module_levels[path] = level;
    }

    async_logger::AsyncLogger::instance().configure(rt);
}

#endif // OPENISAC_RUNTIME_THREADRUNTIME_HPP
