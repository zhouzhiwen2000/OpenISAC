#ifndef OMNI_SDR_BACKEND_HPP
#define OMNI_SDR_BACKEND_HPP

#include "PpsTimeAlignment.hpp"

namespace radio {

/** @brief Open an OmniCore SDR USB radio using the native OmniCore Host library. */
IDevicePtr make_omnisdr_device(const DeviceConfig& cfg);

/** @brief Run the optional native group synchronization before the BS starts its streams.
 * @param targets Distinct BS devices, with the TX board first.
 * @return true when OCH has set the group time, false for the normal PPS path.
 */
bool synchronize_omnisdr_group(const std::vector<PpsTimeAlignmentTarget>& targets);

} // namespace radio
#endif // OMNI_SDR_BACKEND_HPP
