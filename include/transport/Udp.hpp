#ifndef OPENISAC_TRANSPORT_UDP_HPP
#define OPENISAC_TRANSPORT_UDP_HPP

#include <iomanip>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <queue>
#include "runtime/ModuleProfile.hpp"
#include "BufferPool.hpp"
#include "runtime/ThreadRuntime.hpp"

struct UdpDatagramReceiveResult {
    ssize_t bytes = -1;
    bool truncated = false;
    bool has_kernel_drop_count = false;
    uint32_t kernel_drop_count = 0;
};

inline bool enable_udp_rx_overflow_reporting(int sockfd) {
#ifdef SO_RXQ_OVFL
    const int enabled = 1;
    return setsockopt(sockfd, SOL_SOCKET, SO_RXQ_OVFL, &enabled, sizeof(enabled)) == 0;
#else
    (void)sockfd;
    return false;
#endif
}

/**
 * @brief Receive one UDP datagram and expose kernel/truncation loss metadata.
 *
 * SO_RXQ_OVFL reports the cumulative number of datagrams dropped by the local
 * socket receive queue. MSG_TRUNC identifies an application buffer that was
 * too small for the datagram. The caller owns delta tracking and warning logs.
 */
inline UdpDatagramReceiveResult receive_udp_datagram(int sockfd, void* buffer, size_t buffer_size) {
    UdpDatagramReceiveResult result;
    iovec iov{};
    iov.iov_base = buffer;
    iov.iov_len = buffer_size;

    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(uint32_t))]{};
    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control;
    msg.msg_controllen = sizeof(control);

    result.bytes = recvmsg(sockfd, &msg, 0);
    if (result.bytes < 0) {
        return result;
    }
    result.truncated = (msg.msg_flags & MSG_TRUNC) != 0;
#ifdef SO_RXQ_OVFL
    for (cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SO_RXQ_OVFL &&
            cmsg->cmsg_len >= CMSG_LEN(sizeof(uint32_t))) {
            std::memcpy(&result.kernel_drop_count, CMSG_DATA(cmsg), sizeof(result.kernel_drop_count));
            result.has_kernel_drop_count = true;
            break;
        }
    }
#endif
    return result;
}

/**
 * @brief Base Class for UDP Senders.
 *
 * Provides common functionality for creating UDP sockets and sending raw data.
 * Handles socket creation, address configuration, and basic error checking.
 */
class UdpBaseSender {
protected:
    int sockfd_ = -1;
    struct sockaddr_in dest_addr_;

public:
    UdpBaseSender(const std::string& ip, uint16_t port) {
        // Create UDP socket
        sockfd_ = socket(AF_INET, SOCK_DGRAM, 0);
        if (sockfd_ < 0) {
            throw std::runtime_error("Failed to create UDP socket: " + std::string(strerror(errno)));
        }

        // Set destination address
        memset(&dest_addr_, 0, sizeof(dest_addr_));
        dest_addr_.sin_family = AF_INET;
        dest_addr_.sin_port = htons(port);

        // Convert and validate IP address
        if (inet_pton(AF_INET, ip.c_str(), &dest_addr_.sin_addr) <= 0) {
            close(sockfd_);
            sockfd_ = -1;
            throw std::runtime_error("Invalid IP address: " + ip);
        }

        // Increase send buffer size to avoid dropped packets
        int sendbuff = 4 * 1024 * 1024; // 4MB
        if (setsockopt(sockfd_, SOL_SOCKET, SO_SNDBUF, &sendbuff, sizeof(sendbuff)) < 0) {
            LOG_G_WARN_M(Config) << "Warning: Failed to set send buffer size";
        }
    }

    virtual ~UdpBaseSender() {
        if (sockfd_ != -1) {
            close(sockfd_);
            sockfd_ = -1;
        }
    }

    // Basic send method (usable by derived classes)
    template <typename T> void send_raw(const T* data, size_t size_bytes) {
        studio_profile::Scope profile_udp_output(studio_profile::Module::UdpOutput);
        ssize_t bytes_sent = sendto(sockfd_, data, size_bytes, 0,
                                    reinterpret_cast<struct sockaddr*>(&dest_addr_), sizeof(dest_addr_));

        // Complete error checking and handling
        if (bytes_sent < 0) {
            throw std::runtime_error("UDP send failed: " + std::string(strerror(errno)));
        } else if (static_cast<size_t>(bytes_sent) != size_bytes) {
            throw std::runtime_error("UDP send partial: " + std::to_string(bytes_sent) + " of " +
                                     std::to_string(size_bytes) + " bytes sent");
        }
    }
};

/**
 * @brief Simple UDP Data Sender.
 *
 * A general-purpose UDP sender that inherits from UdpBaseSender.
 * Provides template methods to send raw data or standard containers (e.g., std::vector).
 */
class UdpSender : public UdpBaseSender {
public:
    UdpSender(const std::string& ip, uint16_t port) : UdpBaseSender(ip, port) {}

    UdpSender(const std::string& ip, uint16_t port, const UdpEgressPacerConfig& pacer_cfg,
              bool pacer_stats_enabled = false)
        : UdpBaseSender(ip, port), pacer_cfg_(pacer_cfg), pacer_stats_enabled_(pacer_stats_enabled) {
        if (pacer_cfg_.enabled) {
            pacer_running_ = true;
            pacer_thread_ = std::thread(&UdpSender::pacer_loop, this);
            LOG_G_INFO_M(Config) << "UDP egress pacer enabled: target_mbps=" << pacer_cfg_.target_mbps
                                 << " (0=auto), queue_packets=" << pacer_cfg_.queue_packets
                                 << ", max_delay_ms=" << pacer_cfg_.max_delay_ms;
        }
    }

    ~UdpSender() override { stop_pacer(); }

    UdpSender(const UdpSender&) = delete;
    UdpSender& operator=(const UdpSender&) = delete;

    template <typename T> void send(const T* data, size_t size_bytes) {
        if (!pacer_cfg_.enabled) {
            send_raw(data, size_bytes);
            return;
        }
        enqueue_paced(data, size_bytes);
    }

    template <typename Container> void send_container(const Container& data) {
        send(data.data(), data.size() * sizeof(typename Container::value_type));
    }

private:
    using SteadyClock = std::chrono::steady_clock;

    struct PacerPacket {
        std::vector<uint8_t> bytes;
        SteadyClock::time_point enqueue_time;
    };

    UdpEgressPacerConfig pacer_cfg_;
    bool pacer_stats_enabled_ = false;
    std::mutex pacer_mutex_;
    std::condition_variable pacer_cv_;
    std::deque<PacerPacket> pacer_queue_;
    std::thread pacer_thread_;
    bool pacer_running_ = false;
    uint64_t pacer_dropped_oldest_ = 0;
    uint64_t pacer_dropped_stale_ = 0;
    uint64_t pacer_enqueued_packets_ = 0;
    uint64_t pacer_enqueued_bytes_ = 0;
    uint64_t pacer_sent_packets_ = 0;
    uint64_t pacer_sent_bytes_ = 0;
    uint64_t pacer_send_failed_ = 0;
    size_t pacer_max_queue_depth_ = 0;
    SteadyClock::time_point next_send_time_{};
    SteadyClock::time_point auto_rate_interval_start_{};
    SteadyClock::time_point pacer_stats_last_log_time_{};
    size_t auto_rate_interval_bytes_ = 0;
    double auto_rate_bytes_per_s_ = 0.0;
    uint64_t pacer_stats_last_enqueued_bytes_ = 0;
    uint64_t pacer_stats_last_sent_bytes_ = 0;
    uint64_t pacer_stats_last_dropped_oldest_ = 0;
    uint64_t pacer_stats_last_dropped_stale_ = 0;
    uint64_t pacer_stats_last_send_failed_ = 0;
    static constexpr double kAutoRateBootstrapMbps = 8.0;
    static constexpr double kPacerStatsIntervalS = 1.0;

    static double mbps_to_bytes_per_s(double mbps) { return (mbps * 1000.0 * 1000.0) / 8.0; }

    static double bytes_per_s_to_mbps(double bytes_per_s) { return (bytes_per_s * 8.0) / (1000.0 * 1000.0); }

    double current_rate_bytes_per_s_locked() const {
        if (pacer_cfg_.target_mbps > 0.0) {
            return mbps_to_bytes_per_s(pacer_cfg_.target_mbps);
        }
        if (auto_rate_bytes_per_s_ > 0.0) {
            return auto_rate_bytes_per_s_;
        }
        return mbps_to_bytes_per_s(kAutoRateBootstrapMbps);
    }

    void update_auto_rate_locked(size_t size_bytes, SteadyClock::time_point now) {
        if (pacer_cfg_.target_mbps > 0.0) {
            return;
        }
        if (auto_rate_interval_start_ == SteadyClock::time_point{}) {
            auto_rate_interval_start_ = now;
        }
        auto_rate_interval_bytes_ += size_bytes;

        const double elapsed_s = std::chrono::duration<double>(now - auto_rate_interval_start_).count();
        if (elapsed_s < 0.2) {
            return;
        }

        const double interval_rate = static_cast<double>(auto_rate_interval_bytes_) / elapsed_s;
        if (interval_rate > 0.0) {
            if (auto_rate_bytes_per_s_ <= 0.0) {
                auto_rate_bytes_per_s_ = interval_rate;
            } else {
                auto_rate_bytes_per_s_ = 0.85 * auto_rate_bytes_per_s_ + 0.15 * interval_rate;
            }
        }
        auto_rate_interval_start_ = now;
        auto_rate_interval_bytes_ = 0;
    }

    template <typename T> void enqueue_paced(const T* data, size_t size_bytes) {
        if (size_bytes == 0) {
            return;
        }
        PacerPacket packet;
        packet.bytes.resize(size_bytes);
        std::memcpy(packet.bytes.data(), data, size_bytes);
        packet.enqueue_time = SteadyClock::now();

        {
            std::lock_guard<std::mutex> lock(pacer_mutex_);
            update_auto_rate_locked(size_bytes, packet.enqueue_time);
            while (pacer_queue_.size() >= pacer_cfg_.queue_packets) {
                pacer_queue_.pop_front();
                ++pacer_dropped_oldest_;
                if (pacer_dropped_oldest_ <= 5 || (pacer_dropped_oldest_ % 100) == 0) {
                    LOG_G_WARN_M(Config) << "UDP egress pacer dropped oldest packet: queue full, dropped="
                                         << pacer_dropped_oldest_;
                }
            }
            pacer_queue_.push_back(std::move(packet));
            ++pacer_enqueued_packets_;
            pacer_enqueued_bytes_ += size_bytes;
            pacer_max_queue_depth_ = std::max(pacer_max_queue_depth_, pacer_queue_.size());
        }
        pacer_cv_.notify_one();
    }

    void stop_pacer() {
        if (!pacer_cfg_.enabled) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(pacer_mutex_);
            pacer_running_ = false;
            pacer_queue_.clear();
        }
        pacer_cv_.notify_one();
        if (pacer_thread_.joinable()) {
            pacer_thread_.join();
        }
    }

    bool wait_until_send_time(SteadyClock::time_point send_time) {
        std::unique_lock<std::mutex> lock(pacer_mutex_);
        return !pacer_cv_.wait_until(lock, send_time, [this]() { return !pacer_running_; });
    }

    bool packet_is_stale(const PacerPacket& packet, SteadyClock::time_point now) const {
        if (pacer_cfg_.max_delay_ms <= 0.0) {
            return false;
        }
        const double age_ms = std::chrono::duration<double, std::milli>(now - packet.enqueue_time).count();
        return age_ms > pacer_cfg_.max_delay_ms;
    }

    void log_pacer_stats(SteadyClock::time_point now) {
        if (!pacer_stats_enabled_) {
            return;
        }
        if (pacer_stats_last_log_time_ == SteadyClock::time_point{}) {
            std::lock_guard<std::mutex> lock(pacer_mutex_);
            pacer_stats_last_log_time_ = now;
            pacer_stats_last_enqueued_bytes_ = pacer_enqueued_bytes_;
            pacer_stats_last_sent_bytes_ = pacer_sent_bytes_;
            pacer_stats_last_dropped_oldest_ = pacer_dropped_oldest_;
            pacer_stats_last_dropped_stale_ = pacer_dropped_stale_;
            pacer_stats_last_send_failed_ = pacer_send_failed_;
            return;
        }

        const double elapsed_s = std::chrono::duration<double>(now - pacer_stats_last_log_time_).count();
        if (elapsed_s < kPacerStatsIntervalS) {
            return;
        }

        uint64_t enqueued_packets = 0;
        uint64_t enqueued_bytes = 0;
        uint64_t dropped_oldest = 0;
        size_t queue_depth = 0;
        size_t max_queue_depth = 0;
        double auto_rate_bytes_per_s = 0.0;
        {
            std::lock_guard<std::mutex> lock(pacer_mutex_);
            enqueued_packets = pacer_enqueued_packets_;
            enqueued_bytes = pacer_enqueued_bytes_;
            dropped_oldest = pacer_dropped_oldest_;
            queue_depth = pacer_queue_.size();
            max_queue_depth = pacer_max_queue_depth_;
            auto_rate_bytes_per_s = auto_rate_bytes_per_s_;
        }

        const uint64_t interval_enqueued_bytes = enqueued_bytes - pacer_stats_last_enqueued_bytes_;
        const uint64_t interval_sent_bytes = pacer_sent_bytes_ - pacer_stats_last_sent_bytes_;
        const uint64_t interval_dropped_oldest = dropped_oldest - pacer_stats_last_dropped_oldest_;
        const uint64_t interval_dropped_stale = pacer_dropped_stale_ - pacer_stats_last_dropped_stale_;
        const uint64_t interval_send_failed = pacer_send_failed_ - pacer_stats_last_send_failed_;
        const double enqueue_mbps =
            bytes_per_s_to_mbps(static_cast<double>(interval_enqueued_bytes) / elapsed_s);
        const double send_mbps = bytes_per_s_to_mbps(static_cast<double>(interval_sent_bytes) / elapsed_s);
        const double effective_rate_mbps = bytes_per_s_to_mbps(
            pacer_cfg_.target_mbps > 0.0
                ? mbps_to_bytes_per_s(pacer_cfg_.target_mbps)
                : (auto_rate_bytes_per_s > 0.0 ? auto_rate_bytes_per_s
                                               : mbps_to_bytes_per_s(kAutoRateBootstrapMbps)));

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << "UDP egress pacer stats: mode=" << (pacer_cfg_.target_mbps > 0.0 ? "fixed" : "auto")
            << ", effective_rate_mbps=" << effective_rate_mbps;
        if (pacer_cfg_.target_mbps <= 0.0) {
            oss << ", auto_rate_mbps=" << bytes_per_s_to_mbps(auto_rate_bytes_per_s);
        }
        oss << ", enqueue_mbps=" << enqueue_mbps << ", send_mbps=" << send_mbps << ", queue=" << queue_depth
            << "/" << pacer_cfg_.queue_packets << ", max_queue=" << max_queue_depth
            << ", enqueued_pkts=" << enqueued_packets << ", sent_pkts=" << pacer_sent_packets_
            << ", dropped_oldest=" << dropped_oldest;
        if (interval_dropped_oldest > 0) {
            oss << " (+" << interval_dropped_oldest << ")";
        }
        oss << ", dropped_stale=" << pacer_dropped_stale_;
        if (interval_dropped_stale > 0) {
            oss << " (+" << interval_dropped_stale << ")";
        }
        oss << ", send_failed=" << pacer_send_failed_;
        if (interval_send_failed > 0) {
            oss << " (+" << interval_send_failed << ")";
        }
        LOG_G_INFO_M(UdpEgressProfiling) << oss.str();

        pacer_stats_last_log_time_ = now;
        pacer_stats_last_enqueued_bytes_ = enqueued_bytes;
        pacer_stats_last_sent_bytes_ = pacer_sent_bytes_;
        pacer_stats_last_dropped_oldest_ = dropped_oldest;
        pacer_stats_last_dropped_stale_ = pacer_dropped_stale_;
        pacer_stats_last_send_failed_ = pacer_send_failed_;
    }

    void pacer_loop() {
        while (true) {
            PacerPacket packet;
            double rate_bytes_per_s = 0.0;
            {
                std::unique_lock<std::mutex> lock(pacer_mutex_);
                pacer_cv_.wait(lock, [this]() { return !pacer_running_ || !pacer_queue_.empty(); });
                if (!pacer_running_) {
                    break;
                }
                packet = std::move(pacer_queue_.front());
                pacer_queue_.pop_front();
                rate_bytes_per_s = current_rate_bytes_per_s_locked();
            }

            const auto now = SteadyClock::now();
            if (packet_is_stale(packet, now)) {
                ++pacer_dropped_stale_;
                if (pacer_dropped_stale_ <= 5 || (pacer_dropped_stale_ % 100) == 0) {
                    LOG_G_WARN_M(Config)
                        << "UDP egress pacer dropped stale packet: dropped=" << pacer_dropped_stale_;
                }
                log_pacer_stats(now);
                continue;
            }

            if (next_send_time_ == SteadyClock::time_point{} || now > next_send_time_) {
                next_send_time_ = now;
            }
            const auto send_time = next_send_time_;
            if (rate_bytes_per_s > 0.0) {
                const auto spacing = std::chrono::duration<double>(static_cast<double>(packet.bytes.size()) /
                                                                   rate_bytes_per_s);
                next_send_time_ += std::chrono::duration_cast<SteadyClock::duration>(spacing);
            }

            if (send_time > now && !wait_until_send_time(send_time)) {
                break;
            }

            try {
                send_raw(packet.bytes.data(), packet.bytes.size());
                ++pacer_sent_packets_;
                pacer_sent_bytes_ += packet.bytes.size();
            } catch (const std::exception& e) {
                ++pacer_send_failed_;
                LOG_G_WARN_M(Config) << "UDP egress pacer send failed: " << e.what();
            }
            log_pacer_stats(SteadyClock::now());
        }
    }
};

#endif // OPENISAC_TRANSPORT_UDP_HPP
