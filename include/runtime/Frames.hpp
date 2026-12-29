#ifndef OPENISAC_RUNTIME_FRAMES_HPP
#define OPENISAC_RUNTIME_FRAMES_HPP

#include <atomic>
#include <cstring>
#include <memory>
#include "AirFrameClock.hpp"
#include "AlignedVector.hpp"

/**
 * @brief Zero-copy view over frequency-domain TX symbols for sensing.
 *
 * Supports two storage backends:
 *   1. Flat contiguous buffer (CUDA pinned memory path):
 *      Symbols are stored as [num_symbols × fft_size] complex<float> in a
 *      single contiguous allocation.  operator[] extracts a copy of the
 *      requested symbol on demand — only the ~5 symbols per frame actually
 *      sampled by the sensing channel are ever copied.
 *   2. SymbolVector (CPU path):
 *      Wraps an existing shared_ptr<const SymbolVector> with zero overhead.
 *
 * The class is cheap to copy (shared_ptr semantics) and keeps the
 * underlying memory alive until the last reference is released.
 */
class TxSymbolView {
public:
    TxSymbolView() = default;

    /** Construct from flat contiguous buffer (CUDA pinned memory path). */
    TxSymbolView(std::shared_ptr<const void> owner, const std::complex<float>* flat_data, size_t num_symbols,
                 size_t fft_size)
        : _owner(std::move(owner)), _flat_data(flat_data), _num_symbols(num_symbols), _fft_size(fft_size) {}

    /** Construct from existing SymbolVector (CPU path — zero overhead). */
    explicit TxSymbolView(std::shared_ptr<const SymbolVector> sv)
        : _sv(std::move(sv)), _num_symbols(_sv ? _sv->size() : 0),
          _fft_size((_sv && !_sv->empty()) ? (*_sv)[0].size() : 0) {}

    /** Number of OFDM symbols in this frame. */
    size_t size() const { return _num_symbols; }

    /** @brief Borrow one frequency-domain row while this view retains its owner. */
    const std::complex<float>* row_data(size_t i) const {
        return _sv ? (*_sv)[i].data() : _flat_data + i * _fft_size;
    }

    /** Extract symbol @p i as AlignedVector (copies fft_size complex<float>). */
    AlignedVector operator[](size_t i) const {
        if (_sv) {
            // CPU path — direct reference, copied by caller via push_back
            return (*_sv)[i];
        }
        // Flat buffer path — construct AlignedVector from contiguous slice
        const auto* src = _flat_data + i * _fft_size;
        return AlignedVector(src, src + _fft_size);
    }

private:
    std::shared_ptr<const void> _owner; // Prevents deallocation (pinned mem / pool)
    const std::complex<float>* _flat_data = nullptr;
    std::shared_ptr<const SymbolVector> _sv; // CPU path (nullptr for flat buffer path)
    size_t _num_symbols = 0;
    size_t _fft_size = 0;
};

/**
 * @brief Lock-free "latest value" publisher for a fixed-size complex buffer.
 *
 * One writer thread calls store() (e.g. once per received frame); any number
 * of reader threads call load() to snapshot the most recent value. The complex
 * samples are stored as atomic 64-bit slots so readers never race ordinary
 * memory while the seqlock detects overlapping snapshots. resize() must be
 * called once (before any store()/load()) and never again.
 */
class SeqlockedChannelEstimate {
public:
    void resize(size_t n) {
        _size = n;
        _buf = std::make_unique<std::atomic<uint64_t>[]>(n);
        const uint64_t zero = pack_complex(std::complex<float>(0.0f, 0.0f));
        for (size_t i = 0; i < n; ++i) {
            _buf[i].store(zero, std::memory_order_relaxed);
        }
        _seq.store(0, std::memory_order_relaxed);
    }

    // Single-writer only. `value.size()` must equal the size passed to resize().
    void store(const AlignedVector& value) {
        if (!_buf || value.size() != _size) {
            return;
        }
        const uint32_t s = _seq.load(std::memory_order_relaxed);
        _seq.store(s + 1, std::memory_order_release);
        for (size_t i = 0; i < _size; ++i) {
            _buf[i].store(pack_complex(value[i]), std::memory_order_relaxed);
        }
        _seq.store(s + 2, std::memory_order_release);
    }

    // Safe for any number of concurrent readers. Returns false (leaving `out`
    // untouched) if nothing has been published yet.
    bool load(AlignedVector& out) const {
        for (;;) {
            const uint32_t s1 = _seq.load(std::memory_order_acquire);
            if (s1 & 1u) {
                continue; // writer in progress; spin
            }
            if (s1 == 0) {
                return false; // never published
            }
            if (!_buf) {
                return false;
            }
            if (out.size() != _size) {
                out.resize(_size);
            }
            for (size_t i = 0; i < _size; ++i) {
                out[i] = unpack_complex(_buf[i].load(std::memory_order_relaxed));
            }
            const uint32_t s2 = _seq.load(std::memory_order_acquire);
            if (s1 == s2) {
                return true;
            }
            // A store overlapped the copy; retry.
        }
    }

private:
    static uint64_t pack_complex(const std::complex<float>& value) {
        uint32_t re_bits = 0;
        uint32_t im_bits = 0;
        const float re = value.real();
        const float im = value.imag();
        std::memcpy(&re_bits, &re, sizeof(re_bits));
        std::memcpy(&im_bits, &im, sizeof(im_bits));
        return static_cast<uint64_t>(re_bits) | (static_cast<uint64_t>(im_bits) << 32);
    }

    static std::complex<float> unpack_complex(uint64_t bits) {
        const uint32_t re_bits = static_cast<uint32_t>(bits & 0xffffffffu);
        const uint32_t im_bits = static_cast<uint32_t>(bits >> 32);
        float re = 0.0f;
        float im = 0.0f;
        std::memcpy(&re, &re_bits, sizeof(re));
        std::memcpy(&im, &im_bits, sizeof(im));
        return std::complex<float>(re, im);
    }

    std::atomic<uint32_t> _seq{0};
    size_t _size = 0;
    std::unique_ptr<std::atomic<uint64_t>[]> _buf;
};

/**
 * @brief BS-side eRTM UL measurement bound to one absolute air frame.
 *
 * Published only after UL Identity SIB MATCH so (epoch, frame_seq) describe the
 * UE period that actually produced the waveform in the BS UL-RX window.
 */
struct ErtmUlMeasurement {
    uint32_t timeline_epoch = 0;
    uint64_t frame_seq = 0;
    uint64_t ul_rx_generation = 0;
    int32_t applied_duti_samples = 0;
    AlignedVector channel_freq;
};

/**
 * @brief Seqlocked latest-value snapshot of a full ErtmUlMeasurement.
 *
 * One writer publishes channel + metadata under a single seqlock so readers never
 * pair DUTI/frame identity from one measurement with the channel of another.
 */
class SeqlockedErtmUlMeasurement {
public:
    void resize(size_t n) {
        _size = n;
        _buf = std::make_unique<std::atomic<uint64_t>[]>(n);
        const uint64_t zero = pack_complex(std::complex<float>(0.0f, 0.0f));
        for (size_t i = 0; i < n; ++i) {
            _buf[i].store(zero, std::memory_order_relaxed);
        }
        _timeline_epoch.store(0, std::memory_order_relaxed);
        _frame_seq.store(0, std::memory_order_relaxed);
        _ul_rx_generation.store(0, std::memory_order_relaxed);
        _applied_duti_samples.store(0, std::memory_order_relaxed);
        _seq.store(0, std::memory_order_relaxed);
    }

    void clear() {
        if (!_buf) {
            return;
        }
        const uint32_t s = _seq.load(std::memory_order_relaxed);
        _seq.store(s + 1, std::memory_order_release);
        const uint64_t zero = pack_complex(std::complex<float>(0.0f, 0.0f));
        for (size_t i = 0; i < _size; ++i) {
            _buf[i].store(zero, std::memory_order_relaxed);
        }
        _timeline_epoch.store(0, std::memory_order_relaxed);
        _frame_seq.store(0, std::memory_order_relaxed);
        _ul_rx_generation.store(0, std::memory_order_relaxed);
        _applied_duti_samples.store(0, std::memory_order_relaxed);
        // Leave seq odd->even at 0 to mark "never published" for load().
        _seq.store(0, std::memory_order_release);
    }

    // Single-writer only. `channel_freq.size()` must equal resize() size.
    void store(uint32_t timeline_epoch, uint64_t frame_seq, uint64_t ul_rx_generation,
               int32_t applied_duti_samples, const AlignedVector& channel_freq) {
        if (!_buf || channel_freq.size() != _size) {
            return;
        }
        const uint32_t s = _seq.load(std::memory_order_relaxed);
        _seq.store(s + 1, std::memory_order_release);
        _timeline_epoch.store(timeline_epoch, std::memory_order_relaxed);
        _frame_seq.store(frame_seq, std::memory_order_relaxed);
        _ul_rx_generation.store(ul_rx_generation, std::memory_order_relaxed);
        _applied_duti_samples.store(applied_duti_samples, std::memory_order_relaxed);
        for (size_t i = 0; i < _size; ++i) {
            _buf[i].store(pack_complex(channel_freq[i]), std::memory_order_relaxed);
        }
        _seq.store(s + 2, std::memory_order_release);
    }

    bool load(ErtmUlMeasurement& out) const {
        for (;;) {
            const uint32_t s1 = _seq.load(std::memory_order_acquire);
            if (s1 & 1u) {
                continue;
            }
            if (s1 == 0) {
                return false;
            }
            if (!_buf) {
                return false;
            }
            if (out.channel_freq.size() != _size) {
                out.channel_freq.resize(_size);
            }
            out.timeline_epoch = _timeline_epoch.load(std::memory_order_relaxed);
            out.frame_seq = _frame_seq.load(std::memory_order_relaxed);
            out.ul_rx_generation = _ul_rx_generation.load(std::memory_order_relaxed);
            out.applied_duti_samples = _applied_duti_samples.load(std::memory_order_relaxed);
            for (size_t i = 0; i < _size; ++i) {
                out.channel_freq[i] = unpack_complex(_buf[i].load(std::memory_order_relaxed));
            }
            const uint32_t s2 = _seq.load(std::memory_order_acquire);
            if (s1 == s2) {
                return true;
            }
        }
    }

private:
    static uint64_t pack_complex(const std::complex<float>& value) {
        uint32_t re_bits = 0;
        uint32_t im_bits = 0;
        const float re = value.real();
        const float im = value.imag();
        std::memcpy(&re_bits, &re, sizeof(re_bits));
        std::memcpy(&im_bits, &im, sizeof(im_bits));
        return static_cast<uint64_t>(re_bits) | (static_cast<uint64_t>(im_bits) << 32);
    }

    static std::complex<float> unpack_complex(uint64_t bits) {
        const uint32_t re_bits = static_cast<uint32_t>(bits & 0xffffffffu);
        const uint32_t im_bits = static_cast<uint32_t>(bits >> 32);
        float re = 0.0f;
        float im = 0.0f;
        std::memcpy(&re, &re_bits, sizeof(re));
        std::memcpy(&im, &im_bits, sizeof(im));
        return std::complex<float>(re, im);
    }

    std::atomic<uint32_t> _seq{0};
    size_t _size = 0;
    std::unique_ptr<std::atomic<uint64_t>[]> _buf;
    std::atomic<uint32_t> _timeline_epoch{0};
    std::atomic<uint64_t> _frame_seq{0};
    std::atomic<uint64_t> _ul_rx_generation{0};
    std::atomic<int32_t> _applied_duti_samples{0};
};

/**
 * @brief UE UL-TX timing state at an absolute air-frame boundary.
 *
 * Records the state actually used at period start (not when a control command
 * was accepted). Queried as state_at(epoch, M) for eRTM stale-UL compensation.
 */
struct UlTxTimingStateEntry {
    uint32_t timeline_epoch = 0;
    uint64_t effective_from_frame = 0;
    uint64_t period_generation = 0;
    int32_t tadv_samples = 0;
    int32_t rx_alignment_shift_samples = 0;
};

/**
 * @brief Resolve when a sampled UL-TX timing state becomes physically effective.
 *
 * A continuous burst needs one frame of deferral only when its aggregate sample
 * shift changes the next transmitted boundary. Component-only changes whose
 * TADV and Alignment deltas cancel are effective for the current frame.
 */
inline uint64_t ul_tx_timing_effective_from_frame(uint64_t current_frame_seq, bool continuous_stream,
                                                  bool boundary_shift_pending) {
    return (continuous_stream && boundary_shift_pending) ? (current_frame_seq + 1) : current_frame_seq;
}

/**
 * @brief Synchronization search batch with source USRP timestamp.
 */
struct SyncBatch {
    AlignedVector data;
    int64_t usrp_time_ns = -1;
    uint64_t generation = 0;
};

inline int64_t time_spec_to_ns(const radio::TimeSpec& time_spec) {
    return static_cast<int64_t>(std::llround(time_spec.get_real_secs() * 1e9));
}

inline int64_t metadata_time_to_ns(const radio::RxMetadata& md) {
    if (!md.has_time_spec) {
        return -1;
    }
    return time_spec_to_ns(md.time_spec);
}

/**
 * @brief Received Data Frame Structure.
 *
 * Contains the raw time-domain samples of a received OFDM frame and alignment information.
 */
struct RxFrame {
    AlignedVector frame_data; // Received symbol collection
    int Alignment;
    int64_t usrp_time_ns = -1;        // USRP timestamp of the frame start sample
    int64_t host_enqueue_time_ns = 0; // Host timestamp after full-frame RX, before queue push
    uint64_t generation = 0;          // Sync generation used to drop stale frames after a hard resync
    AirFrameIdentity identity; // Absolute BS air-frame identity (set after Identity SIB decode / free-run)
    /// Cumulative UL-TX mirror Alignment frozen at RX enqueue (same-frame as samples).
    int32_t ertm_rx_alignment_shift_samples = 0;
};

/**
 * @brief Sensing Frame Structure.
 *
 * Holds processed frequency-domain symbols for sensing applications (Radar/ISAC).
 * Includes both received symbols and (estimated) transmitted symbols for channel estimation.
 */
struct SensingFrame {
    std::vector<AlignedVector> rx_symbols; // Received symbol collection
    std::vector<AlignedVector> tx_symbols; // Corresponding transmitted symbol collection
    // The local downlink estimate produced from the same received frame.  eRTM
    // consumes it on the sensing thread so the TO measurement and the sensing
    // correction share one downlink-frame coordinate system.
    AlignedVector ertm_downlink_channel_freq;
    float CFO;
    float SFO;
    float delay_offset;
    float user_delay_offset = 0.0f; // Known display shift included in delay_offset
    int alignment_samples = 0;
    /// Cumulative UL-TX mirror of RX Alignment at DL frame N (not a live atomic).
    int32_t ertm_rx_alignment_shift_samples = 0;
    bool force_ertm_remeasure = false;
    uint64_t generation = 0;
    AirFrameIdentity identity; ///< Absolute air-frame id + UE boundary time for this frame
};

#endif // OPENISAC_RUNTIME_FRAMES_HPP
