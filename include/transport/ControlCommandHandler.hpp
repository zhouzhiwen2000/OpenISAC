#ifndef OPENISAC_TRANSPORT_CONTROLCOMMANDHANDLER_HPP
#define OPENISAC_TRANSPORT_CONTROLCOMMANDHANDLER_HPP

#include "transport/SensingProtocol.hpp"
#include <array>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <unordered_map>
#include "ZmqTransport.hpp"
#include "runtime/ThreadRuntime.hpp"

/** @brief Single-threaded ROUTER dispatch for runtime commands and parameter requests. */
class ControlCommandHandler {
public:
    using ControlPeer = zmq_transport::PeerId;
    using Callback = std::function<void(int32_t value)>;
    using RequestCallback = std::function<void(int32_t value, const ControlPeer& peer)>;

// Command structure definition
#pragma pack(push, 1)
    struct ControlCommand {
        char header[4];  // "CMD "
        char command[4]; // Command ID
        int32_t value;   // Parameter value
    };
#pragma pack(pop)

    static_assert(sizeof(ControlCommand) == 12, "ControlCommand size mismatch");

    ControlCommandHandler(int port) : ControlCommandHandler("0.0.0.0", port) {}

    ControlCommandHandler(const std::string& bind_ip, int port) : _port(port), _running(false) {
        _router =
            std::make_unique<zmq_transport::ControlRouter>(zmq_transport::make_tcp_endpoint(bind_ip, _port));
    }

    /** @brief Bind viewer control to the sensing interface and advertise its configured ports. */
    ControlCommandHandler(const Config& cfg, bool bistatic)
        : ControlCommandHandler(bistatic ? cfg.network_output.bi_sensing_ip
                                         : cfg.network_output.mono_sensing_ip,
                                cfg.network_output.control_port) {
        _ports.data =
            htons(bistatic ? cfg.network_output.bi_sensing_port : cfg.network_output.mono_sensing_port);
        if (!bistatic && cfg.sensing.rx_channel_count && cfg.sensing.output_mode == "dense") {
            _ports.capture = htons(cfg.sensing.capture_port);
            const auto& ip = cfg.sensing.capture_bind;
            if (ip.compare(0, 4, "127.") == 0 || ip == "localhost" || ip == "::1")
                _ports.local_capture = 1;
        }
        _ports.bistatic = bistatic;
    }

    ~ControlCommandHandler() { stop(); }

    void start() {
        if (_running)
            return;
        _running = true;
        _thread = std::thread(&ControlCommandHandler::_run, this);
    }

    void stop() {
        if (!_running)
            return;
        _running = false;
        if (_thread.joinable()) {
            _thread.join();
        }
    }

    // Register command handler
    void register_command(const std::string& command, Callback callback) {
        std::lock_guard<std::mutex> lock(_mutex);
        _handlers[command] = std::move(callback);
    }

    void register_request(const std::string& command, Callback callback) {
        std::lock_guard<std::mutex> lock(_mutex);
        _request_handlers[command] = [callback = std::move(callback)](int32_t value, const ControlPeer&) {
            callback(value);
        };
    }

    void register_request(const std::string& command, RequestCallback callback) {
        std::lock_guard<std::mutex> lock(_mutex);
        _request_handlers[command] = std::move(callback);
    }

    // Send a readiness/heartbeat ("RDY ") packet. With ZMQ the TCP link is
    // persistent (no NAT mapping to keep alive), but the RDY signal still tells
    // connected viewers the backend is up.
    void send_heartbeat() { broadcast_heartbeat(); }

    void broadcast_heartbeat() {
        const ControlCommand hb = _make_heartbeat();
        _broadcast(&hb, sizeof(hb));
    }

    bool send_heartbeat_to_last_peer() {
        ControlPeer peer;
        if (!_get_last_control_peer(peer)) {
            return false;
        }
        const ControlCommand hb = _make_heartbeat();
        _send_to(peer, &hb, sizeof(hb));
        return true;
    }

    void send_sensing_viewer_params(const std::string& /*dest_ip*/, int /*dest_port*/,
                                    const SensingViewerParamsPacket& packet) {
        _broadcast(&packet, sizeof(packet));
    }

    void send_sensing_viewer_params(const ControlPeer& peer, const SensingViewerParamsPacket& packet) {
        _send_to(peer, &packet, sizeof(packet));
    }

    void send_control_status(const ControlPeer& peer, const std::string& command, int32_t value) {
        if (command.size() != 4) {
            LOG_G_WARN_M(Config) << "Control status command id must be exactly 4 bytes";
            return;
        }
        ControlCommand reply;
        std::memcpy(reply.header, "CTRL", 4);
        std::memcpy(reply.command, command.data(), 4);
        reply.value = htonl(value);
        _send_to(peer, &reply, sizeof(reply));
    }

private:
    // REQ PARM with the value "PORT" opts into this unicast reply ahead of
    // the unchanged PARM packet. Legacy viewers receive only their original reply.
    struct ViewerPorts {
        char command[8] = {'C', 'T', 'R', 'L', 'P', 'O', 'R', 'T'};
        uint16_t data = 0;
        uint16_t capture = 0;
        uint8_t local_capture = 0;
        uint8_t bistatic = 0;
    } _ports;
    static_assert(sizeof(ViewerPorts) == 14);

    bool _get_last_control_peer(ControlPeer& peer) const {
        std::lock_guard<std::mutex> lock(_mutex);
        const auto now = std::chrono::steady_clock::now();
        _prune_peers_locked(now);
        if (!_has_last_control_peer) {
            return false;
        }
        peer = _last_control_peer;
        return true;
    }

    ControlCommand _make_heartbeat() const {
        ControlCommand hb;
        std::memcpy(hb.header, "CTRL", 4);
        std::memcpy(hb.command, "RDY ", 4);
        hb.value = 0;
        return hb;
    }

    // Queue an outbound message to every recently active control peer.
    void _broadcast(const void* data, size_t size) {
        std::vector<ControlPeer> peers;
        {
            std::lock_guard<std::mutex> lock(_mutex);
            const auto now = std::chrono::steady_clock::now();
            _prune_peers_locked(now);
            peers.reserve(_peers.size());
            for (const auto& item : _peers) {
                peers.push_back(item.first);
            }
        }
        for (const auto& peer : peers) {
            if (!_router->post_send(peer, data, size)) {
                const uint64_t dropped =
                    _control_outbound_drop_count.fetch_add(1, std::memory_order_relaxed) + 1;
                LOG_G_WARN_M(Config) << "Control outbound queue evicted or rejected a reply"
                                     << ": dropped=" << dropped;
            }
        }
    }

    void _send_to(const ControlPeer& peer, const void* data, size_t size) {
        if (!_router->post_send(peer, data, size)) {
            const uint64_t dropped = _control_outbound_drop_count.fetch_add(1, std::memory_order_relaxed) + 1;
            LOG_G_WARN_M(Config) << "Control outbound queue evicted or rejected a reply"
                                 << ": dropped=" << dropped;
        }
    }

    void _run() {
        async_logger::LoggerThreadModeGuard log_mode_guard(async_logger::LoggerThreadMode::NonRealtime);
        ControlPeer identity;
        std::vector<uint8_t> payload;

        while (_running) {
            if (_router->recv(identity, payload)) {
                _dispatch(identity, payload);
            }
            // Flush replies/heartbeats queued by other threads (the ROUTER
            // socket is only ever touched on this thread).
            const size_t failed = _router->flush();
            if (_running.load(std::memory_order_acquire) && failed > 0) {
                const uint64_t dropped =
                    _control_send_drop_count.fetch_add(failed, std::memory_order_relaxed) + failed;
                LOG_G_WARN_M(Config) << "Control ROUTER failed to deliver " << failed
                                     << " queued replies: dropped=" << dropped;
            }
        }
        _router->flush();
    }

    void _dispatch(const ControlPeer& identity, const std::vector<uint8_t>& payload) {
        if (payload.size() != sizeof(ControlCommand)) {
            LOG_G_WARN_M(Config) << "Received malformed control command (" << payload.size() << " bytes)";
            return;
        }
        ControlCommand cmd;
        std::memcpy(&cmd, payload.data(), sizeof(cmd));

        const std::string header_str(cmd.header, 4);
        const int32_t value = ntohl(cmd.value); // Network to host byte order
        const std::string command_str(cmd.command, 4);

        {
            std::lock_guard<std::mutex> lock(_mutex);
            _record_peer_locked(identity, std::chrono::steady_clock::now());
        }

        if (header_str == "CMD ") {
            Callback callback;
            {
                std::lock_guard<std::mutex> lock(_mutex);
                auto it = _handlers.find(command_str);
                if (it != _handlers.end()) {
                    callback = it->second;
                }
            }
            if (!callback) {
                LOG_G_WARN_M(Config) << "Unknown command: " << command_str;
                return;
            }
            try {
                callback(value);
            } catch (const std::exception& e) {
                LOG_G_WARN_M(Config) << "Error processing command '" << command_str << "': " << e.what();
            }
        } else if (header_str == "REQ ") {
            RequestCallback callback;
            {
                std::lock_guard<std::mutex> lock(_mutex);
                auto it = _request_handlers.find(command_str);
                if (it != _request_handlers.end()) {
                    callback = it->second;
                }
            }
            if (!callback) {
                LOG_G_WARN_M(Config) << "Unknown command: " << command_str;
                return;
            }
            try {
                if (command_str == "PARM" && value == 0x504f5254 && _ports.data)
                    _send_to(identity, &_ports, sizeof(_ports));
                callback(value, identity);
            } catch (const std::exception& e) {
                LOG_G_WARN_M(Config) << "Error processing command '" << command_str << "': " << e.what();
            }
        } else {
            LOG_G_WARN_M(Config) << "Invalid command header received";
        }
    }

    void _record_peer_locked(const ControlPeer& identity, std::chrono::steady_clock::time_point now) {
        if (identity.empty()) {
            return;
        }
        _peers[identity] = now;
        _last_control_peer = identity;
        _has_last_control_peer = true;
        _prune_peers_locked(now);
    }

    void _prune_peers_locked(std::chrono::steady_clock::time_point now) const {
        for (auto it = _peers.begin(); it != _peers.end();) {
            if (now - it->second > kControlPeerTtl) {
                it = _peers.erase(it);
            } else {
                ++it;
            }
        }

        while (_peers.size() > kMaxControlPeers) {
            auto oldest = _peers.begin();
            for (auto it = std::next(_peers.begin()); it != _peers.end(); ++it) {
                if (it->second < oldest->second) {
                    oldest = it;
                }
            }
            _peers.erase(oldest);
        }

        if (_has_last_control_peer && _peers.find(_last_control_peer) == _peers.end()) {
            _has_last_control_peer = false;
            if (!_peers.empty()) {
                auto newest = _peers.begin();
                for (auto it = std::next(_peers.begin()); it != _peers.end(); ++it) {
                    if (it->second > newest->second) {
                        newest = it;
                    }
                }
                _last_control_peer = newest->first;
                _has_last_control_peer = true;
            }
        }
    }

    int _port;
    std::unique_ptr<zmq_transport::ControlRouter> _router;
    std::atomic<bool> _running{false};
    std::thread _thread;
    std::atomic<uint64_t> _control_outbound_drop_count{0};
    std::atomic<uint64_t> _control_send_drop_count{0};
    mutable std::mutex _mutex;
    std::unordered_map<std::string, Callback> _handlers;
    std::unordered_map<std::string, RequestCallback> _request_handlers;
    static constexpr size_t kMaxControlPeers = 64;
    static constexpr std::chrono::seconds kControlPeerTtl{30};
    mutable bool _has_last_control_peer = false;
    mutable ControlPeer _last_control_peer;
    mutable std::unordered_map<ControlPeer, std::chrono::steady_clock::time_point> _peers;
};

#endif // OPENISAC_TRANSPORT_CONTROLCOMMANDHANDLER_HPP
