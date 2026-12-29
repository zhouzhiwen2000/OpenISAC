#ifndef OPENISAC_CONFIG_CONFIGLOADER_HPP
#define OPENISAC_CONFIG_CONFIGLOADER_HPP

#include "config/Config.hpp"

namespace YAML {
class Node;
}
/** @brief Read simulation parameters and radio backend selection. */
void load_simulation_config(const YAML::Node& config, Config& cfg);
/** @brief Apply BS settings from a YAML file. */
bool load_bs_config_from_yaml(Config& cfg, const std::string& filepath);
/** @brief Apply UE settings from a YAML file. */
bool load_ue_config_from_yaml(Config& cfg, const std::string& filepath);

#endif // OPENISAC_CONFIG_CONFIGLOADER_HPP
