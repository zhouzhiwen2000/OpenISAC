#ifndef OPENISAC_RADIO_COMMUNICATION_RX_HPP
#define OPENISAC_RADIO_COMMUNICATION_RX_HPP

#include "RadioBackend.hpp"

struct Config;

namespace radio {
/** @brief Apply TDD switching-offset rejection to a single UHD communication receiver.
 *  Other streams pass through unchanged. Never wrap a sensing receiver.
 */
IRxStreamPtr communication_rx(const Config& cfg, IRxStreamPtr stream);
} // namespace radio

#endif // OPENISAC_RADIO_COMMUNICATION_RX_HPP
