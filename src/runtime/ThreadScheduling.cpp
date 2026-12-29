#include "ThreadScheduling.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <pthread.h>
#include <sched.h>

#include "AsyncLogger.hpp"

namespace radio {

void set_thread_priority(float priority, bool realtime) {
    if (!(priority >= -1.0f && priority <= 1.0f)) {
        LOG_G_WARN_M(Config) << "Thread priority outside [-1, 1]: " << priority;
        return;
    }
    const int policy = realtime ? SCHED_RR : SCHED_OTHER;
    const int low = sched_get_priority_min(policy);
    const int high = sched_get_priority_max(policy);
    if (low < 0 || high < 0) {
        LOG_G_WARN_M(Config) << "Cannot query scheduling priority range: " << std::strerror(errno);
        return;
    }
    sched_param params{};
    params.sched_priority = low + static_cast<int>(std::max(0.0f, priority) * (high - low));
    const int error = pthread_setschedparam(pthread_self(), policy, &params);
    if (error != 0)
        LOG_G_WARN_M(Config) << "Cannot set thread scheduling priority: " << std::strerror(error);
}

} // namespace radio
