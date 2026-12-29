#ifndef OPENISAC_TRANSPORT_PUBLISHERS_HPP
#define OPENISAC_TRANSPORT_PUBLISHERS_HPP

#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include "BufferPool.hpp"
#include "ErtmDebugFrame.hpp"
#include "ZmqTransport.hpp"
#include "runtime/ThreadRuntime.hpp"

/**
 * @brief ZeroMQ PUB sender for Backend->Frontend visualization streams.
 *
 * Backend binds a TCP PUB endpoint and frontend scripts connect with SUB.
 * This is intentionally separate from UdpSender because it does not use UDP.
 */
class ZmqPubSender {
protected:
    std::shared_ptr<zmq_transport::SharedPubSocket> pub_;
    std::atomic<uint64_t> _send_drop_count{0};

    void _warn_send_drop(const char* kind, size_t part_count, size_t size_bytes) {
        const uint64_t dropped = _send_drop_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (dropped <= 20 || (dropped % 100) == 0) {
            LOG_G_WARN_M(Config) << "ZeroMQ PUB " << kind
                                 << " failed; dropping outbound frame: parts=" << part_count
                                 << ", bytes=" << size_bytes << ", dropped=" << dropped;
        }
    }

public:
    ZmqPubSender(const std::string& ip, uint16_t port) {
        pub_ = zmq_transport::bind_pub(zmq_transport::make_tcp_endpoint(ip, port));
    }

    virtual ~ZmqPubSender() = default;

    template <typename T> bool send_raw(const T* data, size_t size_bytes) {
        if (!pub_->send_single(static_cast<const void*>(data), size_bytes)) {
            _warn_send_drop("single-part send", 1, size_bytes);
            return false;
        }
        return true;
    }

    bool send_frame(const std::vector<zmq_transport::MsgPart>& parts) {
        if (!pub_->send_multipart(parts)) {
            size_t size_bytes = 0;
            for (const auto& part : parts) {
                size_bytes += part.size;
            }
            _warn_send_drop("multipart send", parts.size(), size_bytes);
            return false;
        }
        return true;
    }
};

/**
 * @brief ZeroMQ PUB sender for byte-array debug streams.
 */
class ZmqByteSender : public ZmqPubSender {
public:
    ZmqByteSender(const std::string& ip, uint16_t port) : ZmqPubSender(ip, port) {}

    template <typename T> void send(const T* data, size_t size_bytes) { send_raw(data, size_bytes); }

    template <typename Container> void send_container(const Container& data) {
        send(data.data(), data.size() * sizeof(typename Container::value_type));
    }
};

inline std::vector<zmq_transport::MsgPart> make_ertm_debug_msg_parts(const ErtmDebugFrameData& frame) {
    return {
        {frame.header.data(), frame.header.size()},
        {frame.uplink_delay.data(), frame.uplink_delay.size() * sizeof(std::complex<float>)},
        {frame.downlink_delay.data(), frame.downlink_delay.size() * sizeof(std::complex<float>)},
        {frame.correlation.data(), frame.correlation.size() * sizeof(float)},
        {frame.corrected_uplink_delay.data(),
         frame.corrected_uplink_delay.size() * sizeof(std::complex<float>)},
        {frame.corrected_downlink_delay.data(),
         frame.corrected_downlink_delay.size() * sizeof(std::complex<float>)},
    };
}

namespace ocxo_debug_protocol {

inline constexpr std::array<uint8_t, 8> kMagic{{'O', 'C', 'X', 'O', 'D', 'B', 'G', '3'}};
inline constexpr uint32_t kVersion = 3;
inline constexpr size_t kChannelCount = 16;
inline constexpr size_t kHeaderSize = 32;
inline constexpr size_t kDiagnosticSize = 2 * sizeof(double) + 3 * sizeof(int64_t) + 2 * sizeof(double);
inline constexpr size_t kPacketSize = kHeaderSize + kChannelCount * sizeof(float) + kDiagnosticSize;
using Channels = std::array<float, kChannelCount>;
using Packet = std::array<uint8_t, kPacketSize>;

struct Diagnostics {
    double r_bs_samples = std::numeric_limits<double>::quiet_NaN();
    double r_ue_samples = std::numeric_limits<double>::quiet_NaN();
    int64_t bs_last_pps_ticks = -1;
    int64_t bs_t0_to_pps_ticks = -1;
    int64_t ue_last_pps_ns = -1;
    double bs_tick_rate = std::numeric_limits<double>::quiet_NaN();
    double sample_rate = std::numeric_limits<double>::quiet_NaN();
};

inline void store_u32_le(uint8_t* dst, uint32_t value) {
    for (size_t i = 0; i < sizeof(value); ++i) {
        dst[i] = static_cast<uint8_t>((value >> (8 * i)) & 0xffU);
    }
}

inline void store_u64_le(uint8_t* dst, uint64_t value) {
    for (size_t i = 0; i < sizeof(value); ++i) {
        dst[i] = static_cast<uint8_t>((value >> (8 * i)) & 0xffU);
    }
}

inline void store_i64_le(uint8_t* dst, int64_t value) {
    store_u64_le(dst, static_cast<uint64_t>(value));
}

inline void store_f32_le(uint8_t* dst, float value) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value), "float must be IEEE-754 binary32");
    std::memcpy(&bits, &value, sizeof(bits));
    store_u32_le(dst, bits);
}

inline void store_f64_le(uint8_t* dst, double value) {
    uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value), "double must be IEEE-754 binary64");
    std::memcpy(&bits, &value, sizeof(bits));
    store_u64_le(dst, bits);
}

inline Packet make_packet(const Channels& channels, const Diagnostics& diagnostics, uint64_t sequence,
                          uint64_t timestamp_ns) {
    Packet packet{};
    std::copy(kMagic.begin(), kMagic.end(), packet.begin());
    store_u32_le(packet.data() + 8, kVersion);
    store_u32_le(packet.data() + 12, static_cast<uint32_t>(kChannelCount));
    store_u64_le(packet.data() + 16, sequence);
    store_u64_le(packet.data() + 24, timestamp_ns);
    for (size_t i = 0; i < channels.size(); ++i) {
        store_f32_le(packet.data() + kHeaderSize + i * sizeof(float), channels[i]);
    }
    size_t off = kHeaderSize + kChannelCount * sizeof(float);
    store_f64_le(packet.data() + off, diagnostics.r_bs_samples);
    off += sizeof(double);
    store_f64_le(packet.data() + off, diagnostics.r_ue_samples);
    off += sizeof(double);
    store_i64_le(packet.data() + off, diagnostics.bs_last_pps_ticks);
    off += sizeof(int64_t);
    store_i64_le(packet.data() + off, diagnostics.bs_t0_to_pps_ticks);
    off += sizeof(int64_t);
    store_i64_le(packet.data() + off, diagnostics.ue_last_pps_ns);
    off += sizeof(int64_t);
    store_f64_le(packet.data() + off, diagnostics.bs_tick_rate);
    off += sizeof(double);
    store_f64_le(packet.data() + off, diagnostics.sample_rate);
    return packet;
}

inline Packet make_packet(const Channels& channels, uint64_t sequence, uint64_t timestamp_ns) {
    return make_packet(channels, Diagnostics{}, sequence, timestamp_ns);
}

} // namespace ocxo_debug_protocol

/**
 * @brief Versioned ZeroMQ publisher for the fixed 16-channel OCXO debug stream.
 * Channel 7 remains the active Phase-loop error: legacy TO_clock
 * setpoint error for auto/phase, or UE-minus-BS PPS error for pps_phase.
 * Protocol v3 keeps those channel indices and appends exact PPS diagnostics.
 */
class OcxoDebugSender : public ZmqPubSender {
public:
    OcxoDebugSender(const std::string& ip, uint16_t port, size_t interval_frames = 64)
        : ZmqPubSender(ip, port), interval_frames_(std::max<size_t>(interval_frames, 1)) {}

    void send_channels(const ocxo_debug_protocol::Channels& channels, bool force = false) {
        send_channels(channels, ocxo_debug_protocol::Diagnostics{}, force);
    }

    void send_channels(const ocxo_debug_protocol::Channels& channels,
                       const ocxo_debug_protocol::Diagnostics& diagnostics, bool force = false) {
        if (!force && ++frame_counter_ < interval_frames_) {
            return;
        }
        frame_counter_ = 0;
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        const uint64_t timestamp_ns =
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
        const auto packet =
            ocxo_debug_protocol::make_packet(channels, diagnostics, sequence_++, timestamp_ns);
        send_raw(packet.data(), packet.size());
    }

    void reset_counter() { frame_counter_ = 0; }

private:
    size_t interval_frames_ = 64;
    size_t frame_counter_ = 0;
    uint64_t sequence_ = 0;
};

/**
 * @brief Generic Asynchronous Data Sender Manager.
 *
 * A template class that manages a queue of data packages and sends them at a fixed interval
 * using a background thread. Useful for sending periodic status updates or telemetry.
 */
template <typename DataType, typename Allocator = std::allocator<DataType>> class DataSender {
public:
    using DataPackage = std::vector<DataType, Allocator>;
    using SendFunction = std::function<void(const DataPackage&)>;
    enum class DeliveryMode { QueuedBlocking, LatestOnly };

    DataSender(size_t queue_size, SendFunction send_func, std::chrono::milliseconds interval,
               DeliveryMode mode = DeliveryMode::QueuedBlocking, std::string name = "DataSender")
        : queue_(queue_size), send_func_(std::move(send_func)), send_interval_(interval),
          delivery_mode_(mode), name_(std::move(name)), running_(false) {}

    ~DataSender() { stop(); }

    void add_data(DataPackage&& data) {
        if (!running_.load(std::memory_order_acquire))
            return;
        if (delivery_mode_ == DeliveryMode::LatestOnly) {
            // Display/telemetry path: never block the producer. If the queue is
            // full, drop the newest update and let the sender drain to the most
            // recent queued snapshot on its next scheduled wake-up.
            if (!queue_.try_push(std::move(data))) {
                if (!running_.load(std::memory_order_acquire)) {
                    return;
                }
                const uint64_t dropped = queue_full_drop_count_.fetch_add(1, std::memory_order_relaxed) + 1;
                if (dropped <= 20 || (dropped % 100) == 0) {
                    LOG_RT_DEBUG_M(Config)
                        << name_ << " queue full; dropping newest outbound update"
                        << ": queue=" << queue_.size() << "/" << queue_.capacity() << ", dropped=" << dropped;
                }
            }
            return;
        }
        spsc_wait_push(queue_, std::move(data),
                       [this]() { return !running_.load(std::memory_order_acquire); });
    }

    void start() {
        if (running_)
            return;
        running_.store(true);
        thread_ = std::thread(&DataSender::sender_thread, this);
    }

    void stop() {
        if (!running_)
            return;
        running_.store(false);
        if (thread_.joinable())
            thread_.join();
        queue_.clear();
    }

private:
    void sender_thread() {
        async_logger::LoggerThreadModeGuard log_mode_guard(async_logger::LoggerThreadMode::NonRealtime);
        auto next_send = std::chrono::steady_clock::now();

        while (running_.load()) {
            if (delivery_mode_ == DeliveryMode::LatestOnly) {
                std::this_thread::sleep_until(next_send);
                next_send += send_interval_;

                DataPackage latest;
                if (!queue_.try_pop(latest)) {
                    continue;
                }

                DataPackage newer;
                size_t superseded = 0;
                while (queue_.try_pop(newer)) {
                    latest = std::move(newer);
                    ++superseded;
                }
                if (superseded > 0) {
                    const uint64_t dropped =
                        superseded_drop_count_.fetch_add(superseded, std::memory_order_relaxed) + superseded;
                    if (dropped <= 20 || (dropped % 100) < superseded) {
                        LOG_G_DEBUG_M(Config) << name_ << " superseded queued updates with the latest frame"
                                              << ": dropped=" << dropped;
                    }
                }

                try {
                    send_func_(latest);
                } catch (const std::exception& e) {
                    LOG_G_WARN_M(Config) << name_ << " send failed; dropping outbound update: " << e.what();
                }
                continue;
            }

            DataPackage data;

            if (!spsc_wait_pop(queue_, data,
                               [this]() { return !running_.load(std::memory_order_acquire); })) {
                break;
            }

            // Send data if available
            try {
                send_func_(data);
            } catch (const std::exception& e) {
                LOG_G_WARN_M(Config) << name_ << " send failed; dropping outbound update: " << e.what();
            }

            // Update next send time
            next_send += send_interval_;
            const auto now = std::chrono::steady_clock::now();
            if (next_send < now) {
                next_send = now;
            }
            std::this_thread::sleep_until(next_send);
        }
    }

    SPSCRingBuffer<DataPackage> queue_;
    SendFunction send_func_;
    std::chrono::milliseconds send_interval_;
    DeliveryMode delivery_mode_;
    std::string name_;
    std::thread thread_;
    std::atomic<bool> running_;
    std::atomic<uint64_t> queue_full_drop_count_{0};
    std::atomic<uint64_t> superseded_drop_count_{0};
};

#endif // OPENISAC_TRANSPORT_PUBLISHERS_HPP
