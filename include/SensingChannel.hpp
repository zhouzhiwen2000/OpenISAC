#ifndef SENSING_CHANNEL_HPP
#define SENSING_CHANNEL_HPP

#include <fftw3.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "Common.hpp"
#include "SensingFrameDecimator.hpp"
#include "OFDMCore.hpp"
#include "PpsTimeAlignment.hpp"
#include "RadioBackend.hpp"
#include "TimedStreamRestart.hpp"

struct SharedSensingRuntime {
    size_t sensing_symbol_stride = 20;
    uint32_t frame_decimation = 1;
    bool enable_mti = true;
    bool skip_sensing_fft = true;
    bool cfar_enabled = false;
    int cfar_train_doppler = 20;
    int cfar_train_range = 20;
    int cfar_guard_doppler = 10;
    int cfar_guard_range = 10;
    float cfar_alpha_db = 16.989700f;
    int cfar_min_range_bin = 0;
    int cfar_dc_exclusion_bins = 0;
    float cfar_min_power_db = 0.0f;
    float cfar_os_rank_percent = 75.0f;
    int cfar_os_suppress_doppler = 2;
    int cfar_os_suppress_range = 2;
    bool micro_doppler_enabled = true;
    int micro_doppler_range_bin = 0;
    uint64_t generation = 1;
    uint64_t apply_symbol_index = 0;
};

class SensingChannel {
public:
    enum class SensingRole {
        Monostatic,
        Bistatic,
    };

    using HeartbeatCallback = std::function<void(const std::string&, int)>;
    using CoreResolver = std::function<std::optional<size_t>(size_t)>;
    using BatchResetRequester = std::function<void()>;

    SensingChannel(const Config& cfg, const SensingRxChannelConfig& channel_cfg, SensingRole role,
                   const std::string& output_ip, int output_port, uint32_t logical_id,
                   std::atomic<bool>& running_ref,
                   std::shared_ptr<AggregatedSensingDataSender> aggregated_sender,
                   std::shared_ptr<std::atomic<uint64_t>> batch_reset_symbol,
                   BatchResetRequester batch_reset_requester, HeartbeatCallback heartbeat_sender,
                   CoreResolver core_resolver);

    ~SensingChannel();

    void start(const radio::TimeSpec& start_time);
    void stop();
    void join();
    void start_bistatic();
    void stop_bistatic();
    uint64_t request_reacquire(const radio::TimeSpec& start_time, uint64_t frame_seq);
    TimedStreamRestartStatus reacquire_status(uint64_t request_id) const noexcept;

    bool enqueue_tx_symbols(const std::shared_ptr<const SymbolVector>& symbols,
                            uint64_t frame_start_symbol_index, uint64_t frame_seq);
    void process_bistatic_frame(const SensingFrame& frame, uint64_t frame_start_symbol_index);

    void set_target_alignment(int32_t samples);
    void set_alignment(int32_t samples);
    bool set_rx_gain(double requested_gain_db, double* applied_gain_db = nullptr);
    void apply_shared_cfg(const SharedSensingRuntime& snapshot);
    void request_system_response_calibration(size_t target_symbols = 0);

    uint32_t logical_id() const;
    int32_t target_alignment() const;
    const SensingRxChannelConfig& channel_cfg() const;

    // Initialize every sensing channel's RX path and align device clocks, backend
    // independently. For the real radio it resolves/dedups RX devices (sharing the
    // BS TX device when args match), tunes/gains them and runs PPS time-sync; for
    // the simulator it attaches each channel to the hub's "rx.sens<logical_id>"
    // shared-memory ring. `tx_device` is the BS TX device (shared candidate);
    // `tx_device_args` is its registry key.
    static void
    initialize_rx_and_sync(const Config& cfg, const radio::TuneRequest& tune_req, radio::IDevicePtr tx_device,
                           const std::string& tx_device_args,
                           std::vector<std::unique_ptr<SensingChannel>>& channels,
                           const std::vector<radio::PpsTimeAlignmentTarget>& additional_sync_devices = {});

    SensingChannel(const SensingChannel&) = delete;
    SensingChannel& operator=(const SensingChannel&) = delete;
    SensingChannel(SensingChannel&&) = delete;
    SensingChannel& operator=(SensingChannel&&) = delete;

private:
    enum class RxState { ALIGNMENT, NORMAL };

    struct TxSymbolsFrame {
        std::shared_ptr<const SymbolVector> symbols;
        uint64_t frame_start_symbol_index = 0;
        uint64_t frame_seq = 0;
        uint64_t generation = 1;
    };

    struct RxSymbolsFrame {
        AlignedVector samples;
        uint64_t frame_seq = 0;
        uint64_t generation = 1;
    };

    struct SystemResponseCalibrationState {
        std::string file_path;
        AlignedVector response;
        AlignedVector inverse_response;
        AlignedVector accumulator;
        float min_valid_power = 0.0f;
        size_t target_symbols = 0;
        size_t captured_symbols = 0;
        bool loaded = false;
        bool capture_active = false;
    };

public:
    struct BackendZoomContext {
        bool range_enabled = false;
        bool doppler_enabled = false;
        size_t range_view_bins = 0;
        size_t doppler_view_bins = 0;
        size_t doppler_head_bins = 0;
        size_t doppler_tail_bins = 0;
        std::unique_ptr<ZoomFFTProcessor> range_plan;
        std::unique_ptr<ZoomFFTProcessor> doppler_head_plan;
        std::unique_ptr<ZoomFFTProcessor> doppler_tail_plan;
        AlignedVector range_output_buffer;

        bool has_range_plan() const { return range_enabled && static_cast<bool>(range_plan); }
        bool has_doppler_plan() const {
            return doppler_enabled && ((doppler_head_bins == 0 || static_cast<bool>(doppler_head_plan)) &&
                                       (doppler_tail_bins == 0 || static_cast<bool>(doppler_tail_plan)));
        }
    };

private:
    class PairedFrameQueue;

    struct RxIoContext {
        uint32_t logical_id = 0;
        SensingRxChannelConfig channel_cfg;
        radio::IDevicePtr rx_device;
        radio::IRxStreamPtr rx_stream;
        radio::TimeSpec stream_start_time{0.0};
        double rx_sample_rate = 0.0;
        double rx_tick_rate = 0.0;
        ObjectPool<AlignedVector> rx_frame_pool;
        std::unique_ptr<PairedFrameQueue> paired_queue;
        std::mutex restart_mutex;
        radio::TimeSpec pending_restart_time{0.0};
        uint64_t pending_restart_frame_seq = 0;
        uint64_t pending_restart_request_id = 0;
        std::atomic<bool> restart_requested{false};
        TimedStreamRestartAck restart_ack;
        std::atomic<uint64_t> pairing_generation{1};
        std::atomic<bool> compute_reset_requested{false};
        std::atomic<RxState> rx_state{RxState::ALIGNMENT};
        std::atomic<int32_t> target_alignment{0};
        std::atomic<int32_t> discard_samples{0};
        uint64_t rx_frame_seq_base = 0;
        uint64_t next_rx_frame_seq = 0;
        std::thread rx_thread;

        RxIoContext(const Config& cfg, const SensingRxChannelConfig& c, uint32_t logical_id);
        ~RxIoContext();

        RxIoContext(const RxIoContext&) = delete;
        RxIoContext& operator=(const RxIoContext&) = delete;
        RxIoContext(RxIoContext&&) = delete;
        RxIoContext& operator=(RxIoContext&&) = delete;
    };

    struct SensingComputeContext {
        std::vector<AlignedVector> accumulated_rx_symbols;
        std::vector<AlignedVector> accumulated_tx_symbols;
        SensingMaskLayout sensing_mask_layout;
        CompactSensingMaskAnalysis compact_mask_analysis;
        AlignedVector compact_channel_output;
        std::vector<AlignedVector> compact_selected_tx_symbols;
        uint64_t next_symbol_to_sample = 0;
        uint64_t last_bistatic_frame_start_symbol = 0;
        uint64_t current_batch_first_symbol = 0;
        bool batch_has_first_symbol = false;
        bool bistatic_active = false;

        size_t active_stride = 20;
        bool active_enable_mti = true;
        bool active_skip_sensing_fft = true;
        bool delay_estimation_enabled = false;
        uint64_t next_delay_estimation_frame_seq = 0;
        bool sensing_pipeline_disabled_by_mode = false;
        bool compact_mask_local_delay_doppler_supported = false;
        uint64_t applied_generation = 0;
        std::unique_ptr<SyncProcessor> system_delay_sync;
        size_t system_delay_symbol_len = 0;
        size_t system_delay_expected_sync_pos = 0;

        AlignedVector demod_fft_in;
        AlignedVector demod_fft_out;
        fftwf_plan demod_fft_plan = nullptr;
        SensingProcessor sensing_core;
        SensingPhaseReference phase_reference;
        float phase_reference_user_delay = 0.0f;
        std::unique_ptr<SensingProcessor> compact_sensing_core;
        SensingOutputDispatcher sensing_sender;
        AlignedFloatVector range_window;
        AlignedFloatVector compact_range_window;
        AlignedFloatVector doppler_window;
        AlignedFloatVector compact_doppler_window;
        size_t backend_view_range_bins = 0;
        size_t backend_view_doppler_bins = 0;
        bool backend_range_view_limited = false;
        bool backend_doppler_view_limited = false;
        BackendZoomContext backend_zoom;
        BackendZoomContext compact_backend_zoom;
        AlignedVector backend_view_buffer;
        AlignedVector backend_output_buffer;
        fftwf_plan backend_view_doppler_fft_plan = nullptr;
        std::vector<int> actual_subcarrier_indices;
        std::vector<int> compact_shifted_subcarrier_indices;
        std::vector<float> subcarrier_phases_unit_delay;
        SensingCfarParams cfar_params;
        MicroDopplerState micro_doppler_state;
        bool micro_doppler_enabled = true;
        size_t micro_doppler_range_bin = 0;
        AlignedVector micro_doppler_trace;
        AlignedFloatVector rd_magnitude_db;
        std::vector<uint8_t> metadata_bytes;
        std::chrono::steady_clock::time_point next_hb_time;
        double pending_batch_gather_us = 0.0;
        double prof_gather_total_us = 0.0;
        double prof_prep_total_us = 0.0;
        double prof_chest_shift_total_us = 0.0;
        double prof_mti_total_us = 0.0;
        double prof_windows_fft_total_us = 0.0;
        double prof_send_total_us = 0.0;
        uint64_t prof_batch_count = 0;
        std::thread sensing_thread;

        SensingComputeContext(const Config& cfg, const SensingRxChannelConfig& c, uint32_t logical_id,
                              std::shared_ptr<AggregatedSensingDataSender> aggregated_sender,
                              const std::string& output_ip, int output_port);
        ~SensingComputeContext();

        SensingComputeContext(const SensingComputeContext&) = delete;
        SensingComputeContext& operator=(const SensingComputeContext&) = delete;
        SensingComputeContext(SensingComputeContext&&) = delete;
        SensingComputeContext& operator=(SensingComputeContext&&) = delete;
    };

    std::optional<size_t> _resolve_core(size_t hint) const;
    void _rx_loop(const radio::TimeSpec& start_time);
    void _handle_alignment();
    void _handle_normal_rx();
    void _sensing_loop();
    void _reset_monostatic_accumulators();
    void _send_heartbeat_if_due(const std::chrono::steady_clock::time_point& now);
    void _estimate_system_delay(const AlignedVector& rx_frame_data, uint64_t frame_seq);
    void _process_compact_monostatic_frame(const AlignedVector& rx_frame_data,
                                           const TxSymbolsFrame& tx_frame);
    void _process_compact_bistatic_frame(const SensingFrame& frame, uint64_t frame_start_symbol_index);
    void _process_regular_compact_monostatic_frame(const AlignedVector& rx_frame_data,
                                                   const TxSymbolsFrame& tx_frame);
    void _process_regular_compact_bistatic_frame(const SensingFrame& frame,
                                                 uint64_t frame_start_symbol_index);
    void _process_regular_compact_buffer(const std::vector<AlignedVector>& tx_symbols,
                                         uint64_t frame_start_symbol_index);
    void _sensing_process(const SensingFrame& frame, uint64_t first_symbol_index, double gather_us);
    void _sensing_process_freq(const SensingFrame& frame, uint64_t first_symbol_index, double gather_us);
    void _reset_dense_bistatic_history();
    void _sensing_process_finalize(const std::vector<AlignedVector>& tx_symbols, uint64_t first_symbol_index,
                                   double gather_us, double prep_us, size_t symbol_count);
    void _prepare_backend_processing_state(SharedSensingRuntime& snapshot, bool& clear_micro_doppler);
    std::vector<uint8_t> _build_backend_metadata(const std::complex<float>* rd_data, size_t rows, size_t cols,
                                                 uint64_t frame_start_symbol_index);
    void _apply_shared_sensing_if_due(uint64_t symbol_index);
    void _request_shared_batch_reset();
    void _apply_batch_reset_if_due(uint64_t frame_start_symbol_index);
    void _reset_bistatic_timeline(uint64_t frame_start_symbol_index);
    std::string _system_response_calibration_file_path() const;
    bool _can_capture_full_band_system_response() const;
    void _load_system_response_calibration();
    void _accumulate_system_response_calibration(const AlignedVector& channel_buf, size_t range_stride,
                                                 size_t symbol_count, size_t fft_size);
    void _apply_system_response_calibration(AlignedVector& channel_buf, size_t range_stride,
                                            size_t symbol_count, size_t fft_size);
    void _apply_regular_compact_system_response_calibration(AlignedVector& channel_buf, size_t range_stride,
                                                            size_t symbol_count,
                                                            const std::vector<int>& raw_subcarrier_indices);
    void _apply_sparse_compact_system_response_calibration(AlignedVector& compact_output,
                                                           const std::vector<int>& raw_subcarrier_indices);

    const Config& _cfg;
    SensingRole _role = SensingRole::Monostatic;
    std::atomic<bool>& _running_ref;
    std::string _output_ip;
    int _output_port = 0;
    std::shared_ptr<std::atomic<uint64_t>> _shared_batch_reset_symbol;
    BatchResetRequester _batch_reset_requester;
    HeartbeatCallback _heartbeat_sender;
    CoreResolver _core_resolver;
    uint64_t _applied_batch_reset_symbol = 0;

    RxIoContext _rx_io;
    SensingComputeContext _compute;

    std::mutex _shared_cfg_mutex;
    bool _keep_sensing_frame(uint64_t first_symbol, uint64_t span);
    SensingFrameDecimator _frame_decimator;
    SharedSensingRuntime _pending_shared_cfg;
    bool _has_pending_shared_cfg = false;
    std::mutex _system_response_mutex;
    SystemResponseCalibrationState _system_response_calibration;
    std::atomic<bool> _stop_requested{false};
};

#endif
