#ifndef OPENISAC_RADIO_BSRADIOSETUP_HPP
#define OPENISAC_RADIO_BSRADIOSETUP_HPP

#include <memory>
#include <vector>
#include "PpsTimeAlignment.hpp"
#include "sensing/JointRxWorkers.hpp"
#include "config/FrameLayout.hpp"

namespace radio {
/** @brief Radio resources bound to one sensing lane before any worker starts. */
struct SensingRxEndpoint {
    uint32_t logical_id;
    const SensingRxChannelConfig& channel_cfg;
    IDevicePtr rx_device;
    IRxStreamPtr rx_stream;
    double rx_sample_rate = 0;
    double rx_tick_rate = 0;
    std::string device_args;
    std::string time_source;
    SensingRxEndpoint(uint32_t id, const SensingRxChannelConfig& settings)
        : logical_id(id), channel_cfg(settings) {}
};

/** @brief Tune the sensing receivers and acquire their individual streams or SIM rings. */
void prepare_sensing_receivers(const Config& cfg, const TuneRequest& tune_req, const IDevicePtr& tx_device,
                               std::vector<SensingRxEndpoint>& channels);

/** @brief Align distinct BS devices, including the dedicated uplink when sensing is disabled. */
void synchronize_bs_radios(const Config& cfg, const IDevicePtr& tx_device, const std::string& tx_device_args,
                           const std::vector<SensingRxEndpoint>& channels,
                           const std::vector<PpsTimeAlignmentTarget>& additional_sync_devices);

/** @brief Acquire RX resources, create joint streams and only then establish the time reference. */
template <class Channel>
void initialize_bs_radios(const Config& cfg, const TuneRequest& tune_req, const IDevicePtr& tx_device,
                          const std::string& tx_device_args,
                          const std::vector<std::unique_ptr<Channel>>& channels,
                          const std::vector<PpsTimeAlignmentTarget>& additional_sync_devices,
                          JointRxWorkers& workers) {
    std::vector<SensingRxEndpoint> endpoints;
    endpoints.reserve(channels.size());
    for (const auto& ch : channels)
        endpoints.emplace_back(ch->logical_id(), ch->channel_cfg());
    prepare_sensing_receivers(cfg, tune_req, tx_device, endpoints);
    for (size_t i = 0; i < channels.size(); ++i)
        channels[i]->bind_receiver(endpoints[i]);
    if (cfg.sensing.joint_rx && !radio_is_sim(cfg))
        Channel::connect_joint_receivers(cfg, channels, workers);
    synchronize_bs_radios(cfg, tx_device, tx_device_args, endpoints, additional_sync_devices);
}
} // namespace radio

#endif // OPENISAC_RADIO_BSRADIOSETUP_HPP
