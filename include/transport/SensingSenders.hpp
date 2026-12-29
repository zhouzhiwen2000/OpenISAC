#ifndef OPENISAC_TRANSPORT_SENSINGSENDERS_HPP
#define OPENISAC_TRANSPORT_SENSINGSENDERS_HPP

#include "transport/Publishers.hpp"
#include "sensing/SensingPayload.hpp"

/**
 * @brief Lock-free SPSC ZeroMQ PUB sender for sensing data.
 *
 * Specialized sender for high-throughput sensing data. A single producer thread
 * enqueues payloads into a bounded lock-free ring, and a background consumer
 * thread serializes frames into ZMQ messages asynchronously.
 */
class SensingDataSender : public ZmqPubSender {
public:
    SensingDataSender(const std::string& ip, int port, bool enabled = true,
                      SensingOnWireFormat wire_data_format = SensingOnWireFormat::ComplexFloat32)
        : ZmqPubSender(ip, port), _enabled(enabled), _wire_data_format(wire_data_format), _data_queue(64) {}

    ~SensingDataSender() { stop(); }

    void start() {
        if (!_enabled)
            return;
        if (_running.load())
            return;
        _running.store(true);
        _send_thread = std::thread(&SensingDataSender::run, this);
    }

    void stop() {
        if (!_running.exchange(false))
            return;
        if (_send_thread.joinable()) {
            _send_thread.join();
        }
        _data_queue.clear();
    }

    void push_data(const AlignedVector& data) { push_data(data, 0); }

    void push_data(const AlignedVector& data, uint64_t first_symbol_index) {
        push_data(data, first_symbol_index, {});
    }

    void push_data(const AlignedVector& data, uint64_t first_symbol_index, std::vector<uint8_t> metadata) {
        if (!_accepting_frames())
            return;

        SensingOutputFrame frame_data;
        frame_data.data = data;
        frame_data.first_symbol_index = first_symbol_index;
        frame_data.metadata = std::move(metadata);
        _queue_frame(std::move(frame_data));
    }

    void push_data(AlignedVector&& data) { push_data(std::move(data), 0); }

    void push_data(AlignedVector&& data, uint64_t first_symbol_index) {
        push_data(std::move(data), first_symbol_index, {});
    }

    void push_data(AlignedVector&& data, uint64_t first_symbol_index, std::vector<uint8_t> metadata) {
        if (!_accepting_frames())
            return;

        SensingOutputFrame frame_data;
        frame_data.data = std::move(data);
        frame_data.first_symbol_index = first_symbol_index;
        frame_data.metadata = std::move(metadata);
        _queue_frame(std::move(frame_data));
    }

    void push_compact_data(const AlignedVector& data, uint32_t mask_hash, uint64_t frame_start_symbol_index) {
        if (!_accepting_frames())
            return;

        SensingOutputFrame frame_data;
        frame_data.data = data;
        frame_data.first_symbol_index = frame_start_symbol_index;
        frame_data.format = SensingPayloadFormat::CompactMask;
        frame_data.mask_hash = mask_hash;
        _queue_frame(std::move(frame_data));
    }

    void push_compact_data(AlignedVector&& data, uint32_t mask_hash, uint64_t frame_start_symbol_index) {
        if (!_accepting_frames())
            return;

        SensingOutputFrame frame_data;
        frame_data.data = std::move(data);
        frame_data.first_symbol_index = frame_start_symbol_index;
        frame_data.format = SensingPayloadFormat::CompactMask;
        frame_data.mask_hash = mask_hash;
        _queue_frame(std::move(frame_data));
    }

    void push_external(std::shared_ptr<const void> owner, const std::complex<float>* data, size_t count,
                       uint64_t first_symbol_index) {
        push_external(std::move(owner), data, count, first_symbol_index, {});
    }

    void push_external(std::shared_ptr<const void> owner, const std::complex<float>* data, size_t count,
                       uint64_t first_symbol_index, std::vector<uint8_t> metadata) {
        if (!_accepting_frames())
            return;

        SensingOutputFrame frame_data;
        frame_data.owner = std::move(owner);
        frame_data.external_data = data;
        frame_data.external_size = count;
        frame_data.first_symbol_index = first_symbol_index;
        frame_data.metadata = std::move(metadata);
        _queue_frame(std::move(frame_data));
    }

    void push_compact_external(std::shared_ptr<const void> owner, const std::complex<float>* data,
                               size_t count, uint32_t mask_hash, uint64_t frame_start_symbol_index) {
        if (!_accepting_frames())
            return;

        SensingOutputFrame frame_data;
        frame_data.owner = std::move(owner);
        frame_data.external_data = data;
        frame_data.external_size = count;
        frame_data.first_symbol_index = frame_start_symbol_index;
        frame_data.format = SensingPayloadFormat::CompactMask;
        frame_data.mask_hash = mask_hash;
        _queue_frame(std::move(frame_data));
    }

private:
    bool _enabled = true;
    SensingOnWireFormat _wire_data_format = SensingOnWireFormat::ComplexFloat32;

    bool _accepting_frames() { return _enabled && _running.load(std::memory_order_acquire); }

    void _queue_frame(SensingOutputFrame&& frame_data) {
        if (_data_queue.try_push(std::move(frame_data))) {
            return;
        }
        if (!_running.load(std::memory_order_acquire)) {
            return;
        }
        const uint64_t dropped = _queue_full_drop_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (dropped <= 20 || (dropped % 100) == 0) {
            LOG_RT_WARN_M(Sensing) << "Sensing sender queue full; dropping newest frame"
                                   << ": queue=" << _data_queue.size() << "/" << _data_queue.capacity()
                                   << ", dropped=" << dropped;
        }
    }

    void run() {
        async_logger::LoggerThreadModeGuard log_mode_guard(async_logger::LoggerThreadMode::NonRealtime);
        radio::set_thread_priority();

        while (_running.load(std::memory_order_acquire)) {
            SensingOutputFrame frame_data;

            if (!spsc_wait_pop(_data_queue, frame_data,
                               [this]() { return !_running.load(std::memory_order_acquire); })) {
                break;
            }

            _send_frame(frame_data);
        }
    }

    // Emit one frame as a single ZMQ (multipart) message:
    //   part 0 = data payload (may be empty)
    //   part 1 = metadata sidecar (only when present)
    // The previous 60 KB UDP chunking and the !III reassembly header are gone:
    // ZMQ delivers arbitrarily large multipart messages atomically.
    void _send_frame(const SensingOutputFrame& frame_data) {
        const bool has_inline = !frame_data.data.empty();
        const bool has_external = frame_data.external_data != nullptr && frame_data.external_size > 0;

        std::vector<uint8_t> data_payload;
        if (has_inline || has_external) {
            data_payload.reserve(sensing_wire::payload_bytes(frame_data, _wire_data_format));
            sensing_wire::append_payload(data_payload, frame_data, _wire_data_format);
        }

        const bool has_metadata = !frame_data.metadata.empty();
        if (data_payload.empty() && !has_metadata) {
            return;
        }

        std::vector<zmq_transport::MsgPart> parts;
        parts.push_back({data_payload.data(), data_payload.size()});
        if (has_metadata) {
            parts.push_back({frame_data.metadata.data(), frame_data.metadata.size()});
        }
        send_frame(parts);
    }

    std::atomic<bool> _running{false};
    std::atomic<uint64_t> _queue_full_drop_count{0};
    SPSCRingBuffer<SensingOutputFrame> _data_queue;
    std::thread _send_thread;
};

/**
 * @brief Aggregates per-channel sensing frames and emits a single ZeroMQ stream.
 *
 * Each channel owns one SPSC queue into this sender. The background thread
 * waits for matching `first_symbol_index` values across all enabled channels,
 * serializes the per-channel payloads in logical-channel order, and sends a
 * single aggregated ZMQ message stream to the viewer.
 */
class AggregatedSensingDataSender : public ZmqPubSender {
public:
    AggregatedSensingDataSender(const std::string& ip, int port, std::vector<uint32_t> channel_ids,
                                bool enabled = true, size_t per_channel_queue_size = 8,
                                SensingOnWireFormat wire_data_format = SensingOnWireFormat::ComplexFloat32)
        : ZmqPubSender(ip, static_cast<uint16_t>(port)), _enabled(enabled && !channel_ids.empty()),
          _wire_data_format(wire_data_format), _channel_ids(std::move(channel_ids)),
          _channel_queues(_channel_ids.size()) {
        uint32_t max_channel_id = 0;
        for (uint32_t channel_id : _channel_ids) {
            max_channel_id = std::max(max_channel_id, channel_id);
            if (channel_id < 32) {
                _channel_mask |= (1u << channel_id);
            }
        }
        _channel_index_by_id.assign(static_cast<size_t>(max_channel_id) + 1, -1);
        for (size_t i = 0; i < _channel_ids.size(); ++i) {
            _channel_queues[i].reset(per_channel_queue_size, []() { return SensingOutputFrame{}; });
            _channel_index_by_id[_channel_ids[i]] = static_cast<int32_t>(i);
        }
    }

    ~AggregatedSensingDataSender() { stop(); }

    void start() {
        if (!_enabled)
            return;
        if (_running.exchange(true, std::memory_order_acq_rel))
            return;
        _send_thread = std::thread(&AggregatedSensingDataSender::run, this);
    }

    void stop() {
        if (!_running.exchange(false, std::memory_order_acq_rel))
            return;
        if (_send_thread.joinable()) {
            _send_thread.join();
        }
        // clear() only advances the ring cursor and would retain GPU slot owners.
        for (auto& queue : _channel_queues) {
            SensingOutputFrame discarded;
            while (queue.try_pop(discarded)) {
            }
        }
    }

    uint32_t channel_count() const { return static_cast<uint32_t>(_channel_ids.size()); }

    uint32_t channel_mask() const { return _channel_mask; }

    void push_data(uint32_t channel_id, const AlignedVector& data, uint64_t first_symbol_index) {
        push_data(channel_id, data, first_symbol_index, {});
    }

    void push_data(uint32_t channel_id, const AlignedVector& data, uint64_t first_symbol_index,
                   std::vector<uint8_t> metadata) {
        if (!_accepting_frames())
            return;
        SensingOutputFrame frame_data;
        frame_data.data = data;
        frame_data.first_symbol_index = first_symbol_index;
        frame_data.metadata = std::move(metadata);
        _queue_frame(channel_id, std::move(frame_data));
    }

    void push_data(uint32_t channel_id, AlignedVector&& data, uint64_t first_symbol_index) {
        push_data(channel_id, std::move(data), first_symbol_index, {});
    }

    void push_data(uint32_t channel_id, AlignedVector&& data, uint64_t first_symbol_index,
                   std::vector<uint8_t> metadata) {
        if (!_accepting_frames())
            return;
        SensingOutputFrame frame_data;
        frame_data.data = std::move(data);
        frame_data.first_symbol_index = first_symbol_index;
        frame_data.metadata = std::move(metadata);
        _queue_frame(channel_id, std::move(frame_data));
    }

    void push_compact_data(uint32_t channel_id, const AlignedVector& data, uint32_t mask_hash,
                           uint64_t frame_start_symbol_index) {
        if (!_accepting_frames())
            return;
        SensingOutputFrame frame_data;
        frame_data.data = data;
        frame_data.first_symbol_index = frame_start_symbol_index;
        frame_data.format = SensingPayloadFormat::CompactMask;
        frame_data.mask_hash = mask_hash;
        _queue_frame(channel_id, std::move(frame_data));
    }

    void push_compact_data(uint32_t channel_id, AlignedVector&& data, uint32_t mask_hash,
                           uint64_t frame_start_symbol_index) {
        if (!_accepting_frames())
            return;
        SensingOutputFrame frame_data;
        frame_data.data = std::move(data);
        frame_data.first_symbol_index = frame_start_symbol_index;
        frame_data.format = SensingPayloadFormat::CompactMask;
        frame_data.mask_hash = mask_hash;
        _queue_frame(channel_id, std::move(frame_data));
    }

    void push_external(uint32_t channel_id, std::shared_ptr<const void> owner,
                       const std::complex<float>* data, size_t count, uint64_t first_symbol_index) {
        push_external(channel_id, std::move(owner), data, count, first_symbol_index, {});
    }

    void push_external(uint32_t channel_id, std::shared_ptr<const void> owner,
                       const std::complex<float>* data, size_t count, uint64_t first_symbol_index,
                       std::vector<uint8_t> metadata) {
        if (!_accepting_frames())
            return;
        SensingOutputFrame frame_data;
        frame_data.owner = std::move(owner);
        frame_data.external_data = data;
        frame_data.external_size = count;
        frame_data.first_symbol_index = first_symbol_index;
        frame_data.metadata = std::move(metadata);
        _queue_frame(channel_id, std::move(frame_data));
    }

    void push_compact_external(uint32_t channel_id, std::shared_ptr<const void> owner,
                               const std::complex<float>* data, size_t count, uint32_t mask_hash,
                               uint64_t frame_start_symbol_index) {
        if (!_accepting_frames())
            return;
        SensingOutputFrame frame_data;
        frame_data.owner = std::move(owner);
        frame_data.external_data = data;
        frame_data.external_size = count;
        frame_data.first_symbol_index = frame_start_symbol_index;
        frame_data.format = SensingPayloadFormat::CompactMask;
        frame_data.mask_hash = mask_hash;
        _queue_frame(channel_id, std::move(frame_data));
    }

private:
    struct PendingAggregateFrame {
        std::vector<SensingOutputFrame> frames;
        std::vector<uint8_t> present;
        size_t received_channels = 0;
        PendingAggregateFrame() = default;
        explicit PendingAggregateFrame(size_t channel_count)
            : frames(channel_count), present(channel_count, 0) {}
    };

    static constexpr size_t kMaxPendingAggregateFrames = 4;

    bool _accepting_frames() { return _enabled && _running.load(std::memory_order_acquire); }

    int32_t _channel_index(uint32_t channel_id) const {
        if (channel_id >= _channel_index_by_id.size()) {
            return -1;
        }
        return _channel_index_by_id[channel_id];
    }

    void _queue_frame(uint32_t channel_id, SensingOutputFrame&& frame_data) {
        const int32_t channel_index = _channel_index(channel_id);
        if (channel_index < 0) {
            LOG_G_WARN_M(Sensing) << "Ignoring aggregated sensing frame for unknown channel id="
                                  << channel_id;
            return;
        }
        auto& queue = _channel_queues[static_cast<size_t>(channel_index)];
        if (queue.try_push(std::move(frame_data))) {
            return;
        }
        if (!_running.load(std::memory_order_acquire)) {
            return;
        }
        const uint64_t dropped = _queue_full_drop_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (dropped <= 20 || (dropped % 100) == 0) {
            LOG_RT_WARN_M(SensingAggregate) << "Aggregated sensing channel queue full; dropping newest frame"
                                            << ": channel_id=" << channel_id << ", queue=" << queue.size()
                                            << "/" << queue.capacity() << ", dropped=" << dropped;
        }
    }

    void _drop_oldest_pending_frame() {
        if (_pending_frames.empty()) {
            return;
        }
        const auto it = _pending_frames.begin();
        LOG_RT_WARN_HZ_M(SensingAggregate, 5)
            << "[Sensing Aggregate] dropping incomplete frame start_symbol=" << it->first
            << " after collecting " << it->second.received_channels << "/" << _channel_ids.size()
            << " channels";
        _pending_frames.erase(it);
    }

    void _send_pending_frame(uint64_t frame_start_symbol_index, const PendingAggregateFrame& pending) {
        if (pending.frames.empty()) {
            return;
        }

        const size_t channel_count = _channel_ids.size();
        const size_t channel_payload_bytes =
            sensing_wire::payload_bytes(pending.frames.front(), _wire_data_format);
        std::vector<uint8_t> payload;
        payload.reserve(sizeof(AggregatedSensingFrameHeader) + channel_count * channel_payload_bytes);

        sensing_wire::append_aggregate_header(payload, channel_count, channel_payload_bytes, _channel_mask,
                                              frame_start_symbol_index);

        for (size_t i = 0; i < channel_count; ++i) {
            const size_t payload_bytes = sensing_wire::payload_bytes(pending.frames[i], _wire_data_format);
            if (payload_bytes != channel_payload_bytes) {
                LOG_G_WARN_M(SensingAggregate)
                    << "[Sensing Aggregate] channel payload size mismatch for frame "
                    << frame_start_symbol_index << ": expected " << channel_payload_bytes << " bytes, got "
                    << payload_bytes << " bytes on channel " << _channel_ids[i];
                return;
            }
            sensing_wire::append_payload(payload, pending.frames[i], _wire_data_format);
        }

        auto metadata_payload =
            sensing_wire::aggregate_metadata(pending.frames, _channel_mask, frame_start_symbol_index);
        if (metadata_payload.empty() &&
            std::any_of(pending.frames.begin(), pending.frames.end(),
                        [](const auto& frame) { return !frame.metadata.empty(); })) {
            LOG_G_WARN_M(SensingAggregate)
                << "[Sensing Aggregate] dropping metadata sidecar for frame " << frame_start_symbol_index
                << " because not all channels provided metadata";
        }

        std::vector<zmq_transport::MsgPart> parts;
        parts.push_back({payload.data(), payload.size()});
        if (!metadata_payload.empty()) {
            parts.push_back({metadata_payload.data(), metadata_payload.size()});
        }
        send_frame(parts);
    }

    void run() {
        async_logger::LoggerThreadModeGuard log_mode_guard(async_logger::LoggerThreadMode::NonRealtime);
        radio::set_thread_priority();
        SPSCBackoff backoff;

        while (_running.load(std::memory_order_acquire)) {
            bool did_work = false;
            for (size_t channel_index = 0; channel_index < _channel_queues.size(); ++channel_index) {
                SensingOutputFrame frame_data;
                if (!_channel_queues[channel_index].try_pop(frame_data)) {
                    continue;
                }

                did_work = true;
                const uint64_t frame_start_symbol_index = frame_data.first_symbol_index;
                // A missing peer can leave a frame pending longer than the GPU slot rotation.
                // Retain only the newest external slot per channel, including when the new
                // frame completes immediately. An on-time group never needs this copy.
                for (auto& [symbol, prior] : _pending_frames) {
                    if (symbol != frame_start_symbol_index && prior.present[channel_index])
                        prior.frames[channel_index].detach_external();
                }
                auto [it, inserted] =
                    _pending_frames.try_emplace(frame_start_symbol_index, _channel_queues.size());
                auto& pending = it->second;
                if (!pending.present[channel_index]) {
                    pending.present[channel_index] = 1;
                    pending.received_channels++;
                } else {
                    const uint64_t dropped =
                        _duplicate_channel_drop_count.fetch_add(1, std::memory_order_relaxed) + 1;
                    LOG_G_WARN_M(SensingAggregate)
                        << "Aggregated sensing received a duplicate channel frame; replacing older data"
                        << ": channel_id=" << _channel_ids[channel_index]
                        << ", frame_start_symbol_index=" << frame_start_symbol_index
                        << ", dropped=" << dropped;
                }
                pending.frames[channel_index] = std::move(frame_data);

                if (pending.received_channels == _channel_queues.size()) {
                    _send_pending_frame(frame_start_symbol_index, pending);
                    _pending_frames.erase(it);
                }
            }

            while (_pending_frames.size() > kMaxPendingAggregateFrames) {
                _drop_oldest_pending_frame();
            }

            if (!did_work) {
                backoff.pause();
            } else {
                backoff.reset();
            }
        }

        _pending_frames.clear();
    }

    bool _enabled = true;
    SensingOnWireFormat _wire_data_format = SensingOnWireFormat::ComplexFloat32;
    std::vector<uint32_t> _channel_ids;
    std::vector<int32_t> _channel_index_by_id;
    uint32_t _channel_mask = 0;
    std::vector<SPSCRingBuffer<SensingOutputFrame>> _channel_queues;
    std::map<uint64_t, PendingAggregateFrame> _pending_frames;
    std::atomic<bool> _running{false};
    std::atomic<uint64_t> _queue_full_drop_count{0};
    std::atomic<uint64_t> _duplicate_channel_drop_count{0};
    std::thread _send_thread;
};

class SensingOutputDispatcher {
public:
    SensingOutputDispatcher(const std::string& ip, int port, bool enabled, uint32_t channel_id = 0,
                            std::shared_ptr<AggregatedSensingDataSender> aggregated_sender = nullptr,
                            SensingOnWireFormat wire_data_format = SensingOnWireFormat::ComplexFloat32)
        : _enabled(enabled), _channel_id(channel_id), _aggregated_sender(std::move(aggregated_sender)) {
        if (_enabled && _aggregated_sender == nullptr) {
            _direct_sender = std::make_unique<SensingDataSender>(ip, port, enabled, wire_data_format);
        }
    }

    void start() {
        if (_direct_sender) {
            _direct_sender->start();
        }
    }

    void stop() {
        if (_direct_sender) {
            _direct_sender->stop();
        }
    }

    void push_data(const AlignedVector& data, uint64_t first_symbol_index) {
        push_data(data, first_symbol_index, {});
    }

    void push_data(const AlignedVector& data, uint64_t first_symbol_index, std::vector<uint8_t> metadata) {
        if (!_enabled)
            return;
        if (_aggregated_sender) {
            _aggregated_sender->push_data(_channel_id, data, first_symbol_index, std::move(metadata));
            return;
        }
        _direct_sender->push_data(data, first_symbol_index, std::move(metadata));
    }

    void push_data(AlignedVector&& data, uint64_t first_symbol_index) {
        push_data(std::move(data), first_symbol_index, {});
    }

    void push_data(AlignedVector&& data, uint64_t first_symbol_index, std::vector<uint8_t> metadata) {
        if (!_enabled)
            return;
        if (_aggregated_sender) {
            _aggregated_sender->push_data(_channel_id, std::move(data), first_symbol_index,
                                          std::move(metadata));
            return;
        }
        _direct_sender->push_data(std::move(data), first_symbol_index, std::move(metadata));
    }

    void push_compact_data(const AlignedVector& data, uint32_t mask_hash, uint64_t frame_start_symbol_index) {
        if (!_enabled)
            return;
        if (_aggregated_sender) {
            _aggregated_sender->push_compact_data(_channel_id, data, mask_hash, frame_start_symbol_index);
            return;
        }
        _direct_sender->push_compact_data(data, mask_hash, frame_start_symbol_index);
    }

    void push_compact_data(AlignedVector&& data, uint32_t mask_hash, uint64_t frame_start_symbol_index) {
        if (!_enabled)
            return;
        if (_aggregated_sender) {
            _aggregated_sender->push_compact_data(_channel_id, std::move(data), mask_hash,
                                                  frame_start_symbol_index);
            return;
        }
        _direct_sender->push_compact_data(std::move(data), mask_hash, frame_start_symbol_index);
    }

    void push_external(std::shared_ptr<const void> owner, const std::complex<float>* data, size_t count,
                       uint64_t first_symbol_index) {
        push_external(std::move(owner), data, count, first_symbol_index, {});
    }

    void push_external(std::shared_ptr<const void> owner, const std::complex<float>* data, size_t count,
                       uint64_t first_symbol_index, std::vector<uint8_t> metadata) {
        if (!_enabled)
            return;
        if (_aggregated_sender) {
            _aggregated_sender->push_external(_channel_id, std::move(owner), data, count, first_symbol_index,
                                              std::move(metadata));
            return;
        }
        _direct_sender->push_external(std::move(owner), data, count, first_symbol_index, std::move(metadata));
    }

    void push_compact_external(std::shared_ptr<const void> owner, const std::complex<float>* data,
                               size_t count, uint32_t mask_hash, uint64_t frame_start_symbol_index) {
        if (!_enabled)
            return;
        if (_aggregated_sender) {
            _aggregated_sender->push_compact_external(_channel_id, std::move(owner), data, count, mask_hash,
                                                      frame_start_symbol_index);
            return;
        }
        _direct_sender->push_compact_external(std::move(owner), data, count, mask_hash,
                                              frame_start_symbol_index);
    }

private:
    bool _enabled = true;
    uint32_t _channel_id = 0;
    std::shared_ptr<AggregatedSensingDataSender> _aggregated_sender;
    std::unique_ptr<SensingDataSender> _direct_sender;
};

#endif // OPENISAC_TRANSPORT_SENSINGSENDERS_HPP
