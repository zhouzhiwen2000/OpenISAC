#ifndef OPENISAC_RUNTIME_STUDIO_STATUS_HPP
#define OPENISAC_RUNTIME_STUDIO_STATUS_HPP

#include <condition_variable>
#include <mutex>
#include <thread>

struct Config;
struct SharedSensingRuntime;

/** @brief Publish local Studio snapshots from a normal-priority worker. */
class StudioStatus {
    std::mutex _mutex;
    std::condition_variable _wake;
    std::thread _thread;
    bool _stopping = false;

public:
    ~StudioStatus() { stop(); }

    /** @brief Start once the engine owns stable configuration and sensing state. */
    void start(const Config& cfg, bool bs, const SharedSensingRuntime& sensing, std::mutex& sensing_mutex);

    /** @brief Stop the publisher and release all profiling subscriptions. */
    void stop();
};

#endif // OPENISAC_RUNTIME_STUDIO_STATUS_HPP
