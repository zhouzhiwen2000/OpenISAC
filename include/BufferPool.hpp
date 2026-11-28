#ifndef BUFFER_POOL_HPP
#define BUFFER_POOL_HPP

#include <atomic>
#include <cstddef>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

/**
 * @brief Thread-safe Object Pool for Memory Reuse.
 *
 * Provides a pool of pre-allocated objects that can be acquired and released
 * to avoid repeated heap allocations. Uses mutex-based synchronization for
 * thread safety. Objects are created using a factory function that allows
 * custom initialization (e.g., pre-sized vectors).
 *
 * Usage pattern:
 * - Producer thread: acquire() -> use object -> move to consumer
 * - Consumer thread: use object -> release() to return to pool
 *
 * If the pool is empty when acquire() is called, a new object is created
 * using the factory function (graceful degradation).
 *
 * @tparam T Type of objects to pool (must be movable)
 */
template <typename T> class ObjectPool {
public:
    using FactoryFunc = std::function<T()>;

    /**
     * @brief Construct an object pool with initial capacity.
     *
     * @param initial_size Number of objects to pre-allocate
     * @param factory Function that creates a new properly-initialized object
     */
    ObjectPool(size_t initial_size, FactoryFunc factory, size_t max_available = 0)
        : _factory(std::move(factory)), _max_available(max_available) {
        _pool.reserve(initial_size);
        for (size_t i = 0; i < initial_size; ++i) {
            _pool.push_back(_factory());
        }
    }

    /**
     * @brief Acquire an object from the pool.
     *
     * If the pool is empty, creates a new object using the factory function.
     * The returned object is moved out of the pool.
     *
     * @return T An object ready for use
     */
    T acquire() {
        std::lock_guard<std::mutex> lock(_mutex);
        if (_pool.empty()) {
            // Pool exhausted, create new object
            return _factory();
        }
        T obj = std::move(_pool.back());
        _pool.pop_back();
        return obj;
    }

    /**
     * @brief Return an object to the pool for reuse.
     *
     * The object is moved into the pool. Caller should not use the
     * object after calling release().
     *
     * @param obj Object to return to the pool
     */
    void release(T&& obj) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (_max_available > 0 && _pool.size() >= _max_available) {
            return;
        }
        _pool.push_back(std::move(obj));
    }

    /**
     * @brief Get the number of available objects in the pool.
     *
     * @return size_t Number of objects currently in the pool
     */
    size_t available() const {
        std::lock_guard<std::mutex> lock(_mutex);
        return _pool.size();
    }

    /**
     * @brief Pre-allocate additional objects into the pool.
     *
     * @param count Number of additional objects to create
     */
    void prefill(size_t count) {
        std::lock_guard<std::mutex> lock(_mutex);
        _pool.reserve(_pool.size() + count);
        for (size_t i = 0; i < count; ++i) {
            _pool.push_back(_factory());
        }
    }

private:
    FactoryFunc _factory;
    size_t _max_available = 0;
    std::vector<T> _pool;
    mutable std::mutex _mutex;
};

/**
 * @brief Single-producer single-consumer fixed-slot ring buffer.
 *
 * Storage is pre-allocated at construction/reset time and then reused without
 * further allocation. The producer and consumer communicate only through the
 * atomic head/tail indices, so queue access itself is lock-free.
 *
 * @tparam T Slot type stored in the ring.
 */
template <typename T> class SPSCRingBuffer {
public:
    using FactoryFunc = std::function<T()>;
    using value_type = T;

    SPSCRingBuffer() = default;

    explicit SPSCRingBuffer(size_t capacity) {
        reset(capacity, []() { return T{}; });
    }

    SPSCRingBuffer(size_t capacity, FactoryFunc factory) { reset(capacity, std::move(factory)); }

    SPSCRingBuffer(const SPSCRingBuffer&) = delete;
    SPSCRingBuffer& operator=(const SPSCRingBuffer&) = delete;

    template <typename Factory> void reset(size_t capacity, Factory&& factory) {
        _slots.clear();
        _slots.reserve(capacity);
        for (size_t i = 0; i < capacity; ++i) {
            _slots.push_back(factory());
        }
        _head.store(0, std::memory_order_relaxed);
        _tail.store(0, std::memory_order_relaxed);
    }

    bool empty() const {
        return _head.load(std::memory_order_acquire) == _tail.load(std::memory_order_acquire);
    }

    bool full() const {
        if (_slots.empty()) {
            return true;
        }
        const size_t head = _head.load(std::memory_order_acquire);
        const size_t tail = _tail.load(std::memory_order_acquire);
        return (head - tail) >= _slots.size();
    }

    size_t size() const {
        const size_t head = _head.load(std::memory_order_acquire);
        const size_t tail = _tail.load(std::memory_order_acquire);
        return head - tail;
    }

    size_t capacity() const { return _slots.size(); }

    T* producer_slot() {
        if (_slots.empty()) {
            return nullptr;
        }
        const size_t head = _head.load(std::memory_order_relaxed);
        const size_t tail = _tail.load(std::memory_order_acquire);
        if ((head - tail) >= _slots.size()) {
            return nullptr;
        }
        return &_slots[head % _slots.size()];
    }

    void producer_commit() {
        const size_t head = _head.load(std::memory_order_relaxed);
        _head.store(head + 1, std::memory_order_release);
    }

    template <typename U> bool try_push(U&& value) {
        T* slot = producer_slot();
        if (slot == nullptr) {
            return false;
        }
        *slot = std::forward<U>(value);
        producer_commit();
        return true;
    }

    T* consumer_slot() {
        if (_slots.empty()) {
            return nullptr;
        }
        const size_t tail = _tail.load(std::memory_order_relaxed);
        const size_t head = _head.load(std::memory_order_acquire);
        if (tail == head) {
            return nullptr;
        }
        return &_slots[tail % _slots.size()];
    }

    void consumer_pop() {
        const size_t tail = _tail.load(std::memory_order_relaxed);
        _tail.store(tail + 1, std::memory_order_release);
    }

    bool try_pop(T& out) {
        T* slot = consumer_slot();
        if (slot == nullptr) {
            return false;
        }
        out = std::move(*slot);
        consumer_pop();
        return true;
    }

    void clear() { _tail.store(_head.load(std::memory_order_acquire), std::memory_order_release); }

private:
    std::vector<T> _slots;
    std::atomic<size_t> _head{0};
    std::atomic<size_t> _tail{0};
};

#endif // BUFFER_POOL_HPP
