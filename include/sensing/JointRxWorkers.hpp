#ifndef OPENISAC_SENSING_JOINTRXWORKERS_HPP
#define OPENISAC_SENSING_JOINTRXWORKERS_HPP

#include <atomic>
#include <memory>
#include <vector>
#include "RadioTypes.hpp"

/** @brief Lifecycle shared by CPU and GPU receiver groups. */
struct JointRxWorker {
    virtual ~JointRxWorker() = default;
    virtual void start(const radio::TimeSpec& origin, std::atomic<bool>& running) = 0;
    virtual void stop() = 0;
    virtual void join() = 0;
};

/** @brief BS owns each group once. Members and queues must outlive this owner. */
class JointRxWorkers {
public:
    JointRxWorkers() = default;
    JointRxWorkers(const JointRxWorkers&) = delete;
    JointRxWorkers& operator=(const JointRxWorkers&) = delete;
    ~JointRxWorkers() {
        stop();
        join();
    }
    /** @brief Register a fully wired group before starting any workers. */
    void add(std::shared_ptr<JointRxWorker> worker) { _workers.push_back(std::move(worker)); }
    /** @brief Launch the sole producer for each group after all consumers are ready. */
    void start(const radio::TimeSpec& origin, std::atomic<bool>& running) {
        for (auto& worker : _workers)
            worker->start(origin, running);
    }
    /** @brief Signal every producer before closing the channel queues. */
    void stop() {
        for (auto& worker : _workers)
            worker->stop();
    }
    /** @brief Wait for producers before releasing any channel resources. */
    void join() {
        for (auto& worker : _workers)
            worker->join();
    }

private:
    std::vector<std::shared_ptr<JointRxWorker>> _workers;
};

#endif // OPENISAC_SENSING_JOINTRXWORKERS_HPP
