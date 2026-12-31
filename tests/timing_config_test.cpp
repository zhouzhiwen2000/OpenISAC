#include <yaml-cpp/yaml.h>
#include "config/ConfigDefaults.hpp"
#include "config/ConfigLoader.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void check(bool value, const std::string& message) {
    if (!value)
        throw std::runtime_error(message);
}
} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 3, "expected repository root and scratch directory");
        const auto presets = std::filesystem::path(argv[1]) / "config";
        const auto scratch = std::filesystem::path(argv[2]);
        std::filesystem::create_directories(scratch);
        const auto path = scratch / "timing.yaml";
        auto load = [&](const YAML::Node& node, bool bs, bool valid = true) {
            std::ofstream out(path);
            out << node << '\n';
            out.close();
            check(out.good(), "failed to write timing config");
            Config cfg = bs ? make_default_bs_config() : make_default_ue_config();
            const bool ok = bs ? load_bs_config_from_yaml(cfg, path.string())
                               : load_ue_config_from_yaml(cfg, path.string());
            if (ok != valid)
                throw std::runtime_error(std::string(valid ? "rejected " : "accepted ") + YAML::Dump(node));
            return cfg;
        };

        auto bs = YAML::LoadFile((presets / "BS_Sim_eRTM.yaml").string());
        bs["uplink"].remove("rx_antenna");
        check(load(bs, true).uplink.rx_antenna.empty(), "missing BS antenna should use device default");
        bs["uplink"]["rx_antenna"] = "TX/RX";
        check(load(bs, true).uplink.rx_antenna == "TX/RX", "wrong BS uplink antenna");
        bs["uplink"]["rx_antenna"] = "";
        check(load(bs, true).uplink.rx_antenna.empty(), "empty BS antenna should use device default");
        bs["uplink"].remove("bs_fft_advance_samples");
        check(load(bs, true).uplink.bs_fft_advance_samples == 0, "missing BS FFT advance default");
        bs["ofdm_frame"]["cp_length"] = 64;
        for (int advance : {0, 7, 64}) {
            bs["uplink"]["bs_fft_advance_samples"] = advance;
            check(load(bs, true).uplink.bs_fft_advance_samples == advance, "wrong BS FFT advance");
        }
        for (const auto* bad : {"-1", "65", "1.5", "2147483648", "null"}) {
            bs["uplink"]["bs_fft_advance_samples"] = YAML::Load(bad);
            load(bs, true, false);
        }

        auto ue = YAML::LoadFile((presets / "UE_Sim_eRTM.yaml").string());
        ue["sync_tracking"].remove("sfo_physical_frames");
        check(load(ue, false).sync_tracking.sfo_physical_frames, "missing physical SFO default");
        ue["sync_tracking"]["sfo_physical_frames"] = false;
        check(!load(ue, false).sync_tracking.sfo_physical_frames, "wrong SFO fit");
        ue["sync_tracking"]["sfo_physical_frames"] = "invalid";
        load(ue, false, false);
        ue["sync_tracking"]["sfo_physical_frames"] = true;

        ue["sensing"].remove("ertm_clock_compensate");
        check(load(ue, false).sensing.ertm_clock_compensate, "missing eRTM clock default");
        ue["sensing"]["ertm_clock_compensate"] = false;
        check(!load(ue, false).sensing.ertm_clock_compensate, "wrong eRTM clock setting");
        ue["sensing"]["ertm_clock_compensate"] = "invalid";
        load(ue, false, false);

        // Clock compensation is inert in LoS mode. Only absolute correction requires eRTM.
        ue["sensing"]["ertm_clock_compensate"] = true;
        ue["uplink"]["ertm_to_enable"] = false;
        load(ue, false, false);
        ue["sensing"]["sensing_delay_correction_mode"] = "los_tracking";
        check(load(ue, false).sensing.ertm_clock_compensate, "clock compensation changed in LoS mode");

        ue["sensing"].remove("los_limit_samples");
        check(load(ue, false).sensing.los_limit_samples == -1, "missing LoS threshold default");
        for (double limit : {-1.0, 0.0, 0.25, 8.0}) {
            ue["sensing"]["los_limit_samples"] = limit;
            check(load(ue, false).sensing.los_limit_samples == limit, "wrong LoS threshold");
        }
        for (const auto* bad : {"-2", "-0.25", ".nan", ".inf", "-.inf", "null", "off"}) {
            ue["sensing"]["los_limit_samples"] = YAML::Load(bad);
            load(ue, false, false);
        }
        std::cout << "Timing configuration passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
