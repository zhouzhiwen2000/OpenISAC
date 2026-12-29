#ifndef RADIO_BACKEND_HPP
#define RADIO_BACKEND_HPP

// Radio hardware abstraction layer (HAL).
//
// IDevice / ITxStream / IRxStream are the backend-independent interfaces the
// engines drive. Backends:
//   - OmniSdrBackend — OmniCore SDR USB3 via the native OmniCore Host library.
//   - UhdBackend  (include/UhdBackend.hpp, src/UhdBackend.cpp) — real USRP via UHD.
//   - SimBackend  (include/SimBackend.hpp, src/SimBackend.cpp) — shared-memory
//                  channel simulator, ZERO dependency on UHD.
//   - Xr1710gBackend — receive-only consumer of an external host IQ stream.
// A new backend is an IDevice/I*Stream implementation registered with
// make_device(). Engines never name a concrete backend or a uhd:: symbol; they
// hold IDevicePtr / I*StreamPtr and query supports(Capability) where behavior
// differs between backends.

#include <memory>
#include <stdexcept>
#include <string>

#include "RadioTypes.hpp"
#include "ThreadScheduling.hpp"
#include "Xr1710gConfig.hpp"

namespace radio {

// ---------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------

class ITxStream {
public:
    virtual ~ITxStream() = default;

    virtual size_t num_channels() const = 0;
    virtual size_t max_num_samps() const = 0;

    /** @brief Latest RX end on this device, or read the device clock when forced or before RX starts. */
    virtual TimeSpec burst_time(bool /*force_device*/) const {
        throw std::logic_error("TX backend has no burst pacing clock");
    }

    // Single-channel hot path. `buff` may be null when `nsamps == 0` (e.g. an
    // end-of-burst marker).
    virtual size_t send(const sample_t* buff, size_t nsamps, const TxMetadata& metadata, double timeout) = 0;

    // Native SC16 hot path. Backends that support an "sc16" CPU stream format
    // override this; the default keeps existing FC32-only backends explicit.
    virtual size_t send(const sc16_t* /*buff*/, size_t /*nsamps*/, const TxMetadata& /*metadata*/,
                        double /*timeout*/) {
        throw std::logic_error("TX backend does not support native SC16 samples");
    }

    // Only a single-lane stream may fall back to the scalar receive path.
    virtual size_t send(const sample_t* const* buffs, size_t nsamps, const TxMetadata& metadata,
                        double timeout) {
        return send(buffs[0], nsamps, metadata, timeout);
    }

    virtual bool recv_async_msg(AsyncMetadata& metadata, double timeout) = 0;

    /** @brief Send nsamps per channel, in StreamArgs::channels order, from native SC16 buffers. */
    virtual size_t send(const sc16_t* const* buffs, size_t nsamps, const TxMetadata& metadata,
                        double timeout) {
        if (num_channels() != 1)
            throw std::logic_error("TX backend does not support multi-channel SC16");
        return send(buffs ? buffs[0] : nullptr, nsamps, metadata, timeout);
    }
};

class IRxStream {
public:
    virtual ~IRxStream() = default;

    virtual size_t num_channels() const = 0;
    virtual size_t max_num_samps() const = 0;

    // Single-channel hot path. Default timeout mirrors uhd::rx_streamer::recv.
    virtual size_t recv(sample_t* buff, size_t nsamps, RxMetadata& metadata, double timeout = 0.1,
                        bool one_packet = false) = 0;

    // Only a single-lane stream may fall back to the scalar receive path.
    virtual size_t recv(sample_t* const* buffs, size_t nsamps, RxMetadata& metadata, double timeout,
                        bool one_packet = false) {
        if (num_channels() != 1)
            throw std::logic_error("RX backend does not support multi-channel reception");
        return recv(buffs[0], nsamps, metadata, timeout, one_packet);
    }

    virtual void issue_stream_cmd(const StreamCmd& cmd) = 0;
};

using ITxStreamPtr = std::shared_ptr<ITxStream>;
using IRxStreamPtr = std::shared_ptr<IRxStream>;

// ---------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------

// Backend feature flags. Engines branch on these instead of testing the concrete
// backend, so every "is this the simulator?" check becomes a capability query.
enum class Capability {
    TimedTx,          // honors tx_metadata time_spec / timed bursts (real radio)
    FreeRunningClock, // device time advances independently of streamed samples
    AsyncTxEvents,    // produces TX async messages (underflow / seq error / ...)
    StreamRestart,    // RX stream can be stopped + restarted (timed when TimedTx is supported)
    HardwareGain,     // set_*_gain / get_*_gain_range act on real hardware
    RfDspTune,        // supports manual RF/DSP split retuning
    PpsTimeSync,      // supports PPS-based multi-device time alignment
};

struct PpsTimeAlignmentTarget;

class IDevice {
public:
    virtual ~IDevice() = default;

    virtual bool supports(Capability cap) const = 0;

    // Reference / timing sources.
    virtual void set_clock_source(const std::string& /*source*/) {}
    virtual void set_time_source(const std::string& /*source*/) {}
    virtual TimeSpec time_now() const = 0;
    virtual void set_time_now(const TimeSpec& /*t*/) {}
    virtual void set_time_next_pps(const TimeSpec& /*t*/) {}
    virtual TimeSpec time_last_pps() const { return TimeSpec(0.0); }
    virtual double master_clock_rate() const = 0;

    /** @brief Apply optional backend group timing before streaming, with the TX device first.
     * @return true if the backend established group time, false to use the common PPS path.
     */
    virtual bool synchronize_group(const std::vector<PpsTimeAlignmentTarget>&) { return false; }

    // Rates / bandwidth.
    virtual void set_tx_rate(double /*rate*/) {}
    virtual void set_rx_rate(double /*rate*/) {}
    virtual double get_tx_rate(size_t chan = 0) const = 0;
    virtual double get_rx_rate(size_t chan = 0) const { return get_tx_rate(chan); }
    virtual void set_tx_bandwidth(double /*bw*/, size_t /*chan*/ = 0) {}
    virtual void set_rx_bandwidth(double /*bw*/, size_t /*chan*/ = 0) {}
    virtual size_t get_tx_num_channels() const { return 1; }
    virtual size_t get_rx_num_channels() const { return 1; }

    // Gain. No-ops on backends without HardwareGain.
    virtual void set_tx_gain(double /*gain*/, size_t /*chan*/ = 0) {}
    virtual void set_rx_gain(double /*gain*/, size_t /*chan*/ = 0) {}
    virtual GainRange get_tx_gain_range(size_t /*chan*/ = 0) const { return GainRange{}; }
    virtual GainRange get_rx_gain_range(size_t /*chan*/ = 0) const { return GainRange{}; }
    virtual void set_rx_antenna(const std::string& /*ant*/, size_t /*chan*/ = 0) {}

    // Tuning.
    virtual TuneResult set_tx_freq(const TuneRequest& req, size_t chan = 0) = 0;
    virtual TuneResult set_rx_freq(const TuneRequest& req, size_t chan = 0) = 0;
    // Backend-specific total RX correction (simulator and XR1710G). UHD uses
    // set_rx_freq instead. XR1710G reports the applied PLL grid or software NCO.
    virtual void set_rx_freq_correction(double /*hz*/) {}
    virtual double rx_freq_correction() const { return 0.0; }

    // Streamers.
    virtual ITxStreamPtr get_tx_stream(const StreamArgs& args) = 0;
    virtual IRxStreamPtr get_rx_stream(const StreamArgs& args) = 0;

    // Liveness — real hardware is always "running"; the simulator reflects the
    // hub's running flag so engines can detect a paused/stopped hub.
    virtual bool running() const { return true; }
};

using IDevicePtr = std::shared_ptr<IDevice>;

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------

// Everything a backend needs to materialize one device. Callers (BS/UE/sensing)
// populate the fields relevant to the selected backend; the rest are ignored.
struct DeviceConfig {
    std::string backend = "uhd"; // "uhd" | "sim" | "omnisdr" | "xr1710g"

    // --- UHD ---
    std::string device_args;  // multi_usrp::make() args (also the cache key)
    std::string clock_source; // applied if non-empty
    std::string time_source;  // applied if non-empty

    // --- SIM ---
    std::string sim_session;           // ChannelSimulator session name
    double sim_tick_rate = 0.0;        // sample rate (Hz) reported as the radio clock
    double sim_center_freq = 0.0;      // center freq used to synthesize tune results
    bool sim_predictive_delay = false; // validate simulator CFO/SRO consistency for UE prediction

    // --- XR1710G (receive-only, external stream controller) ---
    Xr1710gConfig xr1710g;
};

// Create (or return a shared, cached) device for the given config. Devices are
// deduplicated per process by backend + key (device_args for UHD, session for
// SIM) so a TX device shared with uplink-RX / sensing-RX is the same object
// (pointer identity preserved). XR1710G consumers have independent read cursors.
// Throws on backend errors / clock-source conflict.
IDevicePtr make_device(const DeviceConfig& cfg);

} // namespace radio

#endif // RADIO_BACKEND_HPP
