#ifndef OMNI_SDR_BACKEND_HPP
#define OMNI_SDR_BACKEND_HPP

#include "RadioBackend.hpp"

namespace radio {

/** @brief Open an OmniCore SDR USB radio using its omnicore SoapySDR driver. */
IDevicePtr make_omnisdr_device(const DeviceConfig& cfg);

} // namespace radio
#endif // OMNI_SDR_BACKEND_HPP
