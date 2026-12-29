#ifndef OPENISAC_RADIO_HARDWARESYNCCONTROLLER_HPP
#define OPENISAC_RADIO_HARDWARESYNCCONTROLLER_HPP

#include <iomanip>
#include <sstream>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include "OCXOActuator.hpp"

/**
 * @brief Hardware OCXO actuator (serial DAC).
 *
 * Pure plant interface for an external precision OCXO (e.g. MV197). Loop logic
 * lives in OCXODiscipliner; this class only maps ppm <-> DAC word, applies a
 * hard slew limit, and sends SF commands over the serial link.
 */
class HardwareSyncController : public OCXOActuator {
public:
    enum class PpsPhaseAdjustStatus : uint8_t { Idle, Queued, InFlight, Succeeded, Failed };

    enum class PpsPhaseAdjustQueueResult : uint8_t { Queued, Busy };

    explicit HardwareSyncController(const std::string& device_path);

    ~HardwareSyncController() override;

    /**
     * @brief Configure calibrated DAC plant model and hard slew limit.
     */
    void configure_plant(double ppm_per_lsb, int32_t zero_word, double max_abs_ppm, double max_slew_ppm_per_s,
                         const std::string& state_file);

    /**
     * @brief Set the total wall-clock budget for one AP transaction.
     *
     * The budget includes all JAMSYNCING retries. Once it expires, the worker
     * marks the request Failed and never sends another copy of that AP.
     */
    void configure_pps_phase_adjust_timeout(double timeout_s);

    int32_t current_word() const { return hw_freq_word_; }
    double current_offset_ppm() const override { return commanded_ppm_; }

    PpsPhaseAdjustStatus pps_phase_adjust_status() const;

    /**
     * @brief Queue the one-shot PPSOUT phase adjustment (AP command).
     *
     * Positive nanoseconds follow PPSDO protocol semantics and delay PPSOUT.
     * The command is never coalesced with SF updates and is accepted only while
     * the AP transport is Idle. The aligner controls bounded retry/new-epoch
     * rearming through rearm_pps_phase_adjust().
     * @return Queued when accepted, or Busy while an earlier AP is pending.
     */
    PpsPhaseAdjustQueueResult request_pps_phase_adjust_ns(int64_t adjustment_ns);

    /**
     * @brief Cancel a queued AP or rearm after the current in-flight AP ends.
     *
     * A hard synchronization reset creates a new PPS alignment epoch. An AP
     * already on the serial wire cannot be cancelled, so its completion is
     * converted back to Idle instead of being exposed as the new epoch result.
     */
    void rearm_pps_phase_adjust();

    int32_t ppm_to_word(double ppm) const;

    double word_to_ppm(int32_t word) const;

    /**
     * @brief Apply a relative ppm step with the hard actuator slew limit.
     * @return Actually applied delta_ppm (after slew clamp).
     */
    double apply_delta_ppm(double desired_delta_ppm) override;

    /**
     * @brief Apply a relative ppm step at an explicit steady-clock time.
     *
     * This is equivalent to apply_delta_ppm() and allows deterministic slew
     * validation without sleeping.
     * @return Actually applied delta_ppm (after slew clamp).
     */
    double apply_delta_ppm_at(double desired_delta_ppm, std::chrono::steady_clock::time_point now);

    /**
     * @brief Drive absolute offset ppm (relative to calibrated zero word).
     * @return Applied delta_ppm.
     */
    double set_offset_ppm_absolute(double absolute_ppm);

    /**
     * @brief Rebase slew timing at the next nonzero DAC correction.
     *
     * The deferred rebase excludes any following synchronization-search gap
     * from the first correction's slew budget without changing the DAC word.
     */
    void rebase_frequency_control_slew();

private:
    std::string device_path_;
    int serial_fd_;
    std::thread* worker_thread_;
    std::atomic<bool> terminate_flag_;

    enum class SerialCommandType : uint8_t { Frequency, PpsPhaseAdjust };

    struct SerialCommand {
        SerialCommandType type = SerialCommandType::Frequency;
        std::string wire;
        int32_t frequency_word = -1;
        size_t retry_count = 0;
        std::chrono::steady_clock::time_point deadline{};
    };

    enum class SendCommandResult : uint8_t { Succeeded, Retryable, Failed };

    enum class FrequencyStateLoadResult : uint8_t { Disabled, Missing, Restored, Invalid };

    std::deque<SerialCommand> command_queue_;
    std::mutex queue_mutex_;
    std::condition_variable condition_;
    std::atomic<PpsPhaseAdjustStatus> pps_phase_adjust_status_{PpsPhaseAdjustStatus::Idle};
    bool pps_phase_rearm_pending_ = false; // Protected by queue_mutex_.
    std::atomic<double> pps_phase_command_timeout_s_{3.0};

    // 20-bit DAC
    static constexpr int32_t MAX_DAC_VALUE = (1 << 20) - 1;
    // Defaults match docs/OCXO_PPM_MAPPING.md linear fit.
    double ppm_per_lsb_ = 9.708797e-7;
    int32_t zero_word_ = 493367;
    double max_abs_ppm_ = 0.45;
    double max_slew_ppm_per_s_ = 0.001;
    int32_t hw_freq_word_ = 0;
    double commanded_ppm_ = 0.0;
    bool plant_ready_ = false;
    std::string state_file_;
    bool state_write_enabled_ = false;
    std::atomic<int32_t> last_acknowledged_word_{-1};
    std::chrono::steady_clock::time_point last_apply_time_{};
    bool has_apply_time_ = false;
    bool frequency_control_rebase_pending_ = true;
    static constexpr size_t OCXO_APPLY_LOG_INTERVAL = 64;
    size_t apply_log_counter_ = 0;

    static std::string append_checksum(const std::string& payload) {
        char checksum = 0;
        for (char c : payload) {
            checksum ^= c;
        }
        std::ostringstream command;
        command << payload << '*' << std::setw(3) << std::setfill('0')
                << static_cast<int>(static_cast<unsigned char>(checksum)) << '\n';
        return command.str();
    }

    static const char* frequency_state_name(FrequencyStateLoadResult result) {
        switch (result) {
        case FrequencyStateLoadResult::Disabled:
            return "disabled";
        case FrequencyStateLoadResult::Missing:
            return "zero_initialized";
        case FrequencyStateLoadResult::Restored:
            return "restored";
        case FrequencyStateLoadResult::Invalid:
            return "invalid_quarantined";
        }
        return "unknown";
    }

    FrequencyStateLoadResult load_persisted_frequency_word(int32_t& word) const;

    bool persist_frequency_word(int32_t word) const;

    // Non-blocking DAC write; coalesces only queued SF commands. AP is retained.
    void set_frequency_control_word(int32_t control_value);

    void worker_thread_func();

    // Send command and handle response (executed in background thread)
    SendCommandResult
    send_command_and_handle_response(const std::string& command,
                                     std::chrono::steady_clock::time_point transaction_deadline);
};

#endif // OPENISAC_RADIO_HARDWARESYNCCONTROLLER_HPP
