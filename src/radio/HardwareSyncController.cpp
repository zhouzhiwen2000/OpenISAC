#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>
#include "AsyncLogger.hpp"
#include "radio/HardwareSyncController.hpp"

HardwareSyncController::HardwareSyncController(const std::string& device_path)
    : device_path_(device_path), serial_fd_(-1), worker_thread_(nullptr), terminate_flag_(false) {
    serial_fd_ = open(device_path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (serial_fd_ == -1) {
        LOG_G_ERROR_M(Config) << "ERROR: Failed to open serial device: " << strerror(errno);
        throw std::runtime_error("Serial device open failed");
    }

    termios options;
    tcgetattr(serial_fd_, &options);
    cfsetispeed(&options, B57600);
    cfsetospeed(&options, B57600);
    options.c_cflag |= (CLOCAL | CREAD);
    options.c_cflag &= ~PARENB;
    options.c_cflag &= ~CSTOPB;
    options.c_cflag &= ~CSIZE;
    options.c_cflag |= CS8;
    options.c_lflag &= ~(ICANON | ECHO | ECHOE | ISIG);
    options.c_oflag &= ~OPOST;
    options.c_cc[VMIN] = 0;
    options.c_cc[VTIME] = 0;

    if (tcsetattr(serial_fd_, TCSANOW, &options) != 0) {
        LOG_G_ERROR_M(Config) << "ERROR: Failed to set serial attributes: " << strerror(errno);
        close(serial_fd_);
        throw std::runtime_error("Serial configuration failed");
    }

    worker_thread_ = new std::thread(&HardwareSyncController::worker_thread_func, this);
    // Do not send an SF command until configure_plant() — defaults may not
    // match the board's calibrated zero word.
    hw_freq_word_ = zero_word_;
    commanded_ppm_ = 0.0;
    plant_ready_ = false;
}
HardwareSyncController::~HardwareSyncController() {
    terminate_flag_ = true;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        condition_.notify_all();
    }
    if (worker_thread_ && worker_thread_->joinable()) {
        worker_thread_->join();
        delete worker_thread_;
    }
    const int32_t final_word = last_acknowledged_word_.load(std::memory_order_acquire);
    if (final_word >= 0 && persist_frequency_word(final_word)) {
        LOG_G_INFO_M(Ocxo) << "Saved final acknowledged OCXO DAC word on shutdown"
                           << " word=" << final_word << " ppm=" << word_to_ppm(final_word)
                           << " state_file=" << state_file_;
    }
    if (serial_fd_ != -1)
        close(serial_fd_);
}
void HardwareSyncController::configure_plant(double ppm_per_lsb, int32_t zero_word, double max_abs_ppm,
                                             double max_slew_ppm_per_s, const std::string& state_file) {
    ppm_per_lsb_ = std::max(ppm_per_lsb, 1e-12);
    zero_word_ = std::clamp(zero_word, 0, MAX_DAC_VALUE);
    max_abs_ppm_ = std::max(max_abs_ppm, 0.0);
    max_slew_ppm_per_s_ = std::max(max_slew_ppm_per_s, 0.0);
    state_file_ = state_file;
    int32_t initial_word = zero_word_;
    const FrequencyStateLoadResult load_result = load_persisted_frequency_word(initial_word);
    const bool restored = load_result == FrequencyStateLoadResult::Restored;
    state_write_enabled_ = load_result == FrequencyStateLoadResult::Missing || restored;
    if (load_result == FrequencyStateLoadResult::Missing) {
        LOG_G_WARN_M(Ocxo) << "No retained OCXO DAC state at " << state_file_
                           << "; initializing the calibrated zero word once";
    } else if (load_result == FrequencyStateLoadResult::Invalid) {
        LOG_G_WARN_M(Ocxo) << "Invalid OCXO DAC state is preserved at " << state_file_
                           << "; persistence is disabled for this process run";
    }
    hw_freq_word_ = initial_word;
    commanded_ppm_ = word_to_ppm(hw_freq_word_);
    last_acknowledged_word_.store(restored ? hw_freq_word_ : -1, std::memory_order_release);
    // Reassert the retained absolute word. Writing the same word is
    // physically continuous when the external DAC survives a UE restart.
    set_frequency_control_word(hw_freq_word_);
    last_apply_time_ = std::chrono::steady_clock::now();
    has_apply_time_ = true;
    frequency_control_rebase_pending_ = true;
    plant_ready_ = true;
    LOG_G_INFO_M(Ocxo) << "Configured OCXO plant: ppm_per_lsb=" << ppm_per_lsb_
                       << ", zero_word=" << zero_word_ << ", max_abs_ppm=" << max_abs_ppm_
                       << ", max_slew_ppm_per_s=" << max_slew_ppm_per_s_ << ", initial_word=" << hw_freq_word_
                       << ", initial_ppm=" << commanded_ppm_
                       << ", state=" << frequency_state_name(load_result)
                       << ", state_file=" << (state_file_.empty() ? "disabled" : state_file_);
}
void HardwareSyncController::configure_pps_phase_adjust_timeout(double timeout_s) {
    pps_phase_command_timeout_s_.store(std::max(timeout_s, 0.1), std::memory_order_release);
}
HardwareSyncController::PpsPhaseAdjustStatus HardwareSyncController::pps_phase_adjust_status() const {
    return pps_phase_adjust_status_.load(std::memory_order_acquire);
}
HardwareSyncController::PpsPhaseAdjustQueueResult
HardwareSyncController::request_pps_phase_adjust_ns(int64_t adjustment_ns) {
    constexpr int64_t kMaxAdjustmentNs = 500'000'000LL;
    adjustment_ns = std::clamp(adjustment_ns, -kMaxAdjustmentNs, kMaxAdjustmentNs);
    std::ostringstream payload;
    payload << "AP" << (adjustment_ns >= 0 ? '+' : '-') << std::setw(9) << std::setfill('0')
            << std::llabs(adjustment_ns);
    SerialCommand command;
    command.type = SerialCommandType::PpsPhaseAdjust;
    command.wire = append_checksum(payload.str());
    command.deadline =
        std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(pps_phase_command_timeout_s_.load(std::memory_order_acquire)));
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (pps_phase_adjust_status_.load(std::memory_order_relaxed) != PpsPhaseAdjustStatus::Idle) {
        return PpsPhaseAdjustQueueResult::Busy;
    }
    pps_phase_adjust_status_.store(PpsPhaseAdjustStatus::Queued, std::memory_order_release);
    command_queue_.push_back(std::move(command));
    condition_.notify_one();
    return PpsPhaseAdjustQueueResult::Queued;
}
void HardwareSyncController::rearm_pps_phase_adjust() {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    command_queue_.erase(std::remove_if(command_queue_.begin(), command_queue_.end(),
                                        [](const SerialCommand& command) {
                                            return command.type == SerialCommandType::PpsPhaseAdjust;
                                        }),
                         command_queue_.end());
    if (pps_phase_adjust_status_.load(std::memory_order_relaxed) == PpsPhaseAdjustStatus::InFlight) {
        pps_phase_rearm_pending_ = true;
    } else {
        pps_phase_rearm_pending_ = false;
        pps_phase_adjust_status_.store(PpsPhaseAdjustStatus::Idle, std::memory_order_release);
    }
}
int32_t HardwareSyncController::ppm_to_word(double ppm) const {
    const double clamped = std::clamp(ppm, -max_abs_ppm_, max_abs_ppm_);
    const double word = static_cast<double>(zero_word_) + clamped / ppm_per_lsb_;
    return std::clamp(static_cast<int32_t>(std::llround(word)), 0, MAX_DAC_VALUE);
}
double HardwareSyncController::word_to_ppm(int32_t word) const {
    return (static_cast<double>(word) - static_cast<double>(zero_word_)) * ppm_per_lsb_;
}
double HardwareSyncController::apply_delta_ppm(double desired_delta_ppm) {
    return apply_delta_ppm_at(desired_delta_ppm, std::chrono::steady_clock::now());
}
double HardwareSyncController::apply_delta_ppm_at(double desired_delta_ppm,
                                                  std::chrono::steady_clock::time_point now) {
    if (!plant_ready_) {
        LOG_RT_WARN_HZ_M(Ocxo, 1) << "OCXO apply_delta_ppm ignored: configure_plant() not called";
        return 0.0;
    }
    if (!std::isfinite(desired_delta_ppm)) {
        return 0.0;
    }
    const bool use_rebased_time = frequency_control_rebase_pending_ && std::abs(desired_delta_ppm) > 1e-15;
    if (use_rebased_time) {
        // Search/reacquisition time is not actuator control time. Start the
        // slew interval at the first real post-rebase correction.
        last_apply_time_ = now;
        has_apply_time_ = true;
    }
    double dt = 0.0;
    if (has_apply_time_) {
        dt = std::chrono::duration<double>(now - last_apply_time_).count();
    }
    if (dt < 0.0) {
        dt = 0.0;
    }
    double delta = desired_delta_ppm;
    if (has_apply_time_ && max_slew_ppm_per_s_ > 0.0) {
        const double max_step = max_slew_ppm_per_s_ * std::max(dt, 1e-3);
        delta = std::clamp(delta, -max_step, max_step);
    }
    const double target = std::clamp(commanded_ppm_ + delta, -max_abs_ppm_, max_abs_ppm_);
    const double applied = target - commanded_ppm_;
    if (std::abs(applied) <= 1e-15) {
        last_apply_time_ = now;
        has_apply_time_ = true;
        return 0.0;
    }
    frequency_control_rebase_pending_ = false;
    commanded_ppm_ = target;
    hw_freq_word_ = ppm_to_word(commanded_ppm_);
    set_frequency_control_word(hw_freq_word_);
    last_apply_time_ = now;
    has_apply_time_ = true;

    ++apply_log_counter_;
    if (apply_log_counter_ % OCXO_APPLY_LOG_INTERVAL == 0) {
        LOG_RT_INFO_M(Ocxo) << "OCXO actuator: desired_delta_ppm=" << desired_delta_ppm
                            << ", applied_delta_ppm=" << applied << ", command_ppm=" << commanded_ppm_
                            << ", word=" << hw_freq_word_;
    }
    return applied;
}
double HardwareSyncController::set_offset_ppm_absolute(double absolute_ppm) {
    if (!std::isfinite(absolute_ppm)) {
        return 0.0;
    }
    return apply_delta_ppm(absolute_ppm - commanded_ppm_);
}
void HardwareSyncController::rebase_frequency_control_slew() {
    if (!plant_ready_) {
        return;
    }
    frequency_control_rebase_pending_ = true;
}
HardwareSyncController::FrequencyStateLoadResult
HardwareSyncController::load_persisted_frequency_word(int32_t& word) const {
    if (state_file_.empty()) {
        return FrequencyStateLoadResult::Disabled;
    }
    errno = 0;
    if (::access(state_file_.c_str(), F_OK) != 0) {
        if (errno == ENOENT) {
            return FrequencyStateLoadResult::Missing;
        }
        LOG_G_WARN_M(Ocxo) << "Cannot inspect OCXO DAC state file " << state_file_ << ": " << strerror(errno);
        return FrequencyStateLoadResult::Invalid;
    }
    try {
        const YAML::Node state = YAML::LoadFile(state_file_);
        if (!state["version"] || state["version"].as<int>() != 1 || !state["device"] ||
            state["device"].as<std::string>() != device_path_ || !state["word"] || !state["zero_word"] ||
            !state["ppm_per_lsb"]) {
            throw std::runtime_error("state metadata mismatch");
        }
        const int64_t retained_zero_word = state["zero_word"].as<int64_t>();
        if (retained_zero_word != zero_word_) {
            throw std::runtime_error("calibrated zero_word mismatch");
        }
        const double retained_ppm_per_lsb = state["ppm_per_lsb"].as<double>();
        const double gain_tolerance = std::max(1e-15, std::abs(ppm_per_lsb_) * 1e-9);
        if (!std::isfinite(retained_ppm_per_lsb) ||
            std::abs(retained_ppm_per_lsb - ppm_per_lsb_) > gain_tolerance) {
            throw std::runtime_error("calibrated ppm_per_lsb mismatch");
        }
        const int64_t candidate = state["word"].as<int64_t>();
        if (candidate < 0 || candidate > MAX_DAC_VALUE) {
            throw std::runtime_error("DAC word is outside the 20-bit range");
        }
        const int32_t candidate_word = static_cast<int32_t>(candidate);
        const double candidate_ppm = word_to_ppm(candidate_word);
        if (!std::isfinite(candidate_ppm) || std::abs(candidate_ppm) > max_abs_ppm_ + ppm_per_lsb_) {
            throw std::runtime_error("DAC word exceeds the configured ppm clamp");
        }
        word = candidate_word;
        return FrequencyStateLoadResult::Restored;
    } catch (const std::exception& ex) {
        LOG_G_WARN_M(Ocxo) << "Rejecting invalid OCXO DAC state file " << state_file_ << ": " << ex.what();
        return FrequencyStateLoadResult::Invalid;
    }
}
bool HardwareSyncController::persist_frequency_word(int32_t word) const {
    if (state_file_.empty() || !state_write_enabled_) {
        return false;
    }
    YAML::Emitter state;
    state << YAML::BeginMap << YAML::Key << "version" << YAML::Value << 1 << YAML::Key << "device"
          << YAML::Value << device_path_ << YAML::Key << "word" << YAML::Value << word << YAML::Key
          << "zero_word" << YAML::Value << zero_word_ << YAML::Key << "ppm_per_lsb" << YAML::Value
          << ppm_per_lsb_ << YAML::EndMap;
    const std::string payload = std::string(state.c_str()) + '\n';
    const std::string temporary = state_file_ + ".tmp." + std::to_string(::getpid());
    const int temp_fd = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (temp_fd < 0) {
        LOG_G_ERROR_M(Ocxo) << "Failed to open OCXO DAC state temp file " << temporary << ": "
                            << strerror(errno);
        return false;
    }

    size_t written_total = 0;
    bool write_ok = true;
    int operation_errno = 0;
    while (written_total < payload.size()) {
        const ssize_t written =
            ::write(temp_fd, payload.data() + written_total, payload.size() - written_total);
        if (written > 0) {
            written_total += static_cast<size_t>(written);
        } else if (written < 0 && errno == EINTR) {
            continue;
        } else {
            write_ok = false;
            operation_errno = errno;
            break;
        }
    }
    if (write_ok && ::fsync(temp_fd) != 0) {
        write_ok = false;
        operation_errno = errno;
    }
    if (::close(temp_fd) != 0 && write_ok) {
        write_ok = false;
        operation_errno = errno;
    }
    if (!write_ok) {
        LOG_G_ERROR_M(Ocxo) << "Failed to durably write OCXO DAC state temp file " << temporary << ": "
                            << strerror(operation_errno);
        ::unlink(temporary.c_str());
        return false;
    }

    std::error_code rename_error;
    std::filesystem::rename(temporary, state_file_, rename_error);
    if (rename_error) {
        LOG_G_ERROR_M(Ocxo) << "Failed to publish OCXO DAC state file " << state_file_ << ": "
                            << rename_error.message();
        ::unlink(temporary.c_str());
        return false;
    }

    std::filesystem::path parent = std::filesystem::path(state_file_).parent_path();
    if (parent.empty()) {
        parent = ".";
    }
    const int directory_fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (directory_fd < 0 || ::fsync(directory_fd) != 0) {
        const int directory_errno = errno;
        if (directory_fd >= 0) {
            ::close(directory_fd);
        }
        LOG_G_ERROR_M(Ocxo) << "Failed to sync OCXO DAC state directory " << parent.string() << ": "
                            << strerror(directory_errno);
        return false;
    }
    if (::close(directory_fd) != 0) {
        LOG_G_ERROR_M(Ocxo) << "Failed to close OCXO DAC state directory " << parent.string() << ": "
                            << strerror(errno);
        return false;
    }
    return true;
}
void HardwareSyncController::set_frequency_control_word(int32_t control_value) {
    control_value = std::clamp(control_value, 0, MAX_DAC_VALUE);
    hw_freq_word_ = control_value;
    std::ostringstream payload;
    payload << "SF" << std::setw(7) << std::setfill('0') << control_value;
    SerialCommand command;
    command.type = SerialCommandType::Frequency;
    command.wire = append_checksum(payload.str());
    command.frequency_word = control_value;

    std::lock_guard<std::mutex> lock(queue_mutex_);
    command_queue_.erase(std::remove_if(command_queue_.begin(), command_queue_.end(),
                                        [](const SerialCommand& queued) {
                                            return queued.type == SerialCommandType::Frequency;
                                        }),
                         command_queue_.end());
    command_queue_.push_back(std::move(command));
    condition_.notify_one();
}
void HardwareSyncController::worker_thread_func() {
    async_logger::LoggerThreadModeGuard log_mode_guard(async_logger::LoggerThreadMode::NonRealtime);
    while (!terminate_flag_) {
        SerialCommand command;

        // Wait for command in queue
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            condition_.wait(lock, [this] { return !command_queue_.empty() || terminate_flag_; });

            if (terminate_flag_)
                break;

            if (!command_queue_.empty()) {
                command = std::move(command_queue_.front());
                command_queue_.pop_front();
                if (command.type == SerialCommandType::PpsPhaseAdjust) {
                    pps_phase_adjust_status_.store(PpsPhaseAdjustStatus::InFlight, std::memory_order_release);
                }
            }
        }

        // Send command and handle response
        if (!command.wire.empty()) {
            const auto transaction_deadline =
                command.type == SerialCommandType::PpsPhaseAdjust
                    ? command.deadline
                    : std::chrono::steady_clock::now() + std::chrono::seconds(1);
            const SendCommandResult result =
                send_command_and_handle_response(command.wire, transaction_deadline);
            if (command.type == SerialCommandType::PpsPhaseAdjust) {
                constexpr size_t kMaxJamSyncRetries = 8;
                const bool retry_has_time =
                    std::chrono::steady_clock::now() + std::chrono::milliseconds(250) < command.deadline;
                const bool retry_command = result == SendCommandResult::Retryable &&
                                           command.retry_count < kMaxJamSyncRetries && retry_has_time;
                if (result == SendCommandResult::Retryable && !retry_command) {
                    LOG_G_ERROR_M(Ocxo) << "PPS AP JAMSYNCING retry budget exhausted; "
                                           "marking transaction failed";
                }
                if (retry_command) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(250));
                }
                std::lock_guard<std::mutex> lock(queue_mutex_);
                if (pps_phase_rearm_pending_) {
                    pps_phase_rearm_pending_ = false;
                    pps_phase_adjust_status_.store(PpsPhaseAdjustStatus::Idle, std::memory_order_release);
                } else if (retry_command) {
                    ++command.retry_count;
                    const size_t retry_attempt = command.retry_count;
                    pps_phase_adjust_status_.store(PpsPhaseAdjustStatus::Queued, std::memory_order_release);
                    command_queue_.push_front(std::move(command));
                    condition_.notify_one();
                    LOG_G_WARN_M(Ocxo) << "PPS AP returned JAMSYNCING; retrying same command"
                                       << " (attempt=" << retry_attempt << ')';
                } else {
                    pps_phase_adjust_status_.store(result == SendCommandResult::Succeeded
                                                       ? PpsPhaseAdjustStatus::Succeeded
                                                       : PpsPhaseAdjustStatus::Failed,
                                                   std::memory_order_release);
                }
            } else {
                if (result == SendCommandResult::Succeeded && command.frequency_word >= 0) {
                    last_acknowledged_word_.store(command.frequency_word, std::memory_order_release);
                    persist_frequency_word(command.frequency_word);
                } else if (result == SendCommandResult::Retryable) {
                    LOG_G_ERROR_M(Config) << "Unexpected JAMSYNCING response for SF command";
                }
            }
        }
    }
}
HardwareSyncController::SendCommandResult HardwareSyncController::send_command_and_handle_response(
    const std::string& command, std::chrono::steady_clock::time_point transaction_deadline) {
    if (std::chrono::steady_clock::now() >= transaction_deadline) {
        LOG_G_ERROR_M(Config) << "ERROR: Serial transaction deadline expired before send";
        return SendCommandResult::Failed;
    }
    // 1. Send command (with retry)
    ssize_t bytes_written = 0;
    const char* data = command.c_str();
    size_t remaining = command.size();
    const auto write_deadline =
        std::min(transaction_deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(100));

    while (remaining > 0 && std::chrono::steady_clock::now() < write_deadline) {
        ssize_t result = write(serial_fd_, data + bytes_written, remaining);

        if (result > 0) {
            bytes_written += result;
            remaining -= result;
        } else if (result == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        } else {
            if (errno != EAGAIN && errno != EWOULDBLOCK) {
                LOG_G_ERROR_M(Config)
                    << "ERROR: Serial write error: " << strerror(errno) << " [command: " << command << "]";
                return SendCommandResult::Failed;
            }
            // Wait for buffer availability
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    if (remaining > 0) {
        LOG_G_ERROR_M(Config) << "ERROR: Failed to send full command before deadline: " << command;
        return SendCommandResult::Failed;
    }

    // 2. Wait for response
    char response[32] = {0};
    int total_read = 0;
    const auto response_deadline =
        std::min(transaction_deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(500));

    while (true) {
        if (std::chrono::steady_clock::now() >= response_deadline) {
            LOG_G_ERROR_M(Config) << "ERROR: Response timeout for command: " << command;
            tcflush(serial_fd_, TCIFLUSH);
            return SendCommandResult::Failed;
        }

        // Attempt to read response
        ssize_t n = read(serial_fd_, response + total_read, sizeof(response) - 1 - total_read);
        if (n > 0) {
            total_read += n;
            response[total_read] = '\0';

            // Check if full response received
            if (strchr(response, '\n') != nullptr) {
                break;
            }
        } else if (n == 0) {
            // No data, wait briefly
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        } else {
            if (errno != EAGAIN && errno != EWOULDBLOCK) {
                LOG_G_ERROR_M(Config) << "ERROR: Serial read error: " << strerror(errno);
                return SendCommandResult::Failed;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    // 3. Handle response
    if (strncmp(response, "OK", 2) == 0) {
        return SendCommandResult::Succeeded;
    } else if (strncmp(response, "JAMSYNCING", 10) == 0) {
        return SendCommandResult::Retryable;
    } else if (strncmp(response, "BAD DATA", 8) == 0) {
        LOG_G_ERROR_M(Config) << "ERROR: Device rejected command - BAD DATA: " << command;
    } else if (strncmp(response, "BAD CMD", 7) == 0) {
        LOG_G_ERROR_M(Config) << "ERROR: Device rejected command - BAD CMD: " << command;
    } else if (strncmp(response, "TIMEOUT", 7) == 0) {
        LOG_G_ERROR_M(Config) << "ERROR: Device operation timed out for command: " << command;
    } else {
        LOG_G_ERROR_M(Config) << "ERROR: Unexpected device response: " << response
                              << " for command: " << command;
    }
    return SendCommandResult::Failed;
}