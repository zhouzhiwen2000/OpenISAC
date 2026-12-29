#ifndef OPENISAC_CAPTURE_AFFINITY_HPP
#define OPENISAC_CAPTURE_AFFINITY_HPP

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include "config/Config.hpp"

namespace capture {
// Save the launch mask before the sensing producer pins itself.
inline const auto launch_mask = [] {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0)
        CPU_ZERO(&allowed);
    return allowed;
}();

/** @brief Share non-reserved CPUs between capture workers without overriding the launch mask. */
inline void set_background_affinity(const Config& cfg) {
    auto mask = launch_mask;
    auto exclude = [&](int core) {
        if (core >= 0 && core < CPU_SETSIZE)
            CPU_CLR(core, &mask);
    };
    exclude(cfg.cpu_cores.main_cpu_core);
    for (int core : cfg.cpu_cores.downlink_cpu_cores)
        exclude(core);
    for (int core : cfg.cpu_cores.uplink_cpu_cores)
        exclude(core);
    for (int core : cfg.cpu_cores.sensing_cpu_cores)
        exclude(core);
    for (const auto& rx : cfg.sensing.rx_channels) {
        exclude(rx.rx_cpu_core);
        exclude(rx.processing_cpu_core);
    }
    if (!CPU_COUNT(&mask))
        mask = launch_mask;
    if (CPU_COUNT(&mask))
        pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
}
} // namespace capture
#endif
#endif
