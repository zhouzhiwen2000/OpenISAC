#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include "sensing/SensingCommands.hpp"
#include "sensing/SensingDsp.hpp"

namespace {
struct Commands {
    std::map<std::string, std::function<void(int32_t)>> callbacks;
    void register_command(const std::string& name, std::function<void(int32_t)> fn) {
        if (!callbacks.emplace(name, std::move(fn)).second)
            throw std::runtime_error("duplicate command");
    }
};
void check(bool ok) {
    if (!ok)
        throw std::runtime_error("invalid sensing control update");
}
} // namespace
int main() {
    Commands mono;
    SharedSensingRuntime rd;
    register_rd_commands(mono, [&](auto apply) { apply(rd); });
    mono.callbacks.at("MTFC")(1000);
    mono.callbacks.at("MTFC")(-1);
    mono.callbacks.at("MTFC")(524287);
    check(rd.mti_cutoff_decihz == 1000);
    Config radio;
    radio.rf_sampling.sample_rate = 122880000;
    radio.ofdm.fft_size = 1024;
    radio.ofdm.cp_length = 128;
    check(rd.valid_mti(radio));
    rd.sensing_symbol_stride = 600;
    check(!rd.valid_mti(radio));
    mono.callbacks.at("MTFC")(0);
    check(rd.valid_mti(radio));
    // Compare measured steady-state amplitudes with the Butterworth response.
    for (const double fs : {5333.333333, 106666.666667}) {
        for (const double ratio : {0.5, 1.0, 2.0}) {
            MTIFilter filter(1);
            filter.configure(RdMti::design(1000, fs));
            AlignedVector samples(static_cast<size_t>(fs));
            for (size_t i = 0; i < samples.size(); ++i)
                samples[i] = std::polar(1.0, 2 * M_PI * 100 * ratio * i / fs);
            filter.apply(samples, 1, samples.size());
            const double response =
                1 /
                std::sqrt(1 + std::pow(std::tan(M_PI * 100 / fs) / std::tan(M_PI * 100 * ratio / fs), 30));
            check(std::abs(std::abs(samples.back()) - response) < 0.0005);
        }
    }
    for (int value : {9, -1, 16}) {
        mono.callbacks.at("WIND")(value);
        check(rd.windows == 9);
    }
    for (size_t n : {1, 2, 3, 5, 100, 1024}) {
        AlignedFloatVector bank;
        WindowGenerator::generate_bank(bank, n);
        for (unsigned k = 0; k < 4; ++k) {
            double sum = 0;
            for (size_t j = 0; j < n; ++j) {
                float w = bank[k * n + j];
                check(std::abs(w - bank[(k + 1) * n - 1 - j]) < 1e-5);
                sum += w;
            }
            check(std::abs(sum - (n == 1 ? 1.0 : n == 2 ? 0.16 : 0.54 * n - 0.46)) < 1e-5 * n);
        }
    }
    check(mono.callbacks.count("CFEN") && !mono.callbacks.count("MDEN") && !mono.callbacks.count("MDRB") &&
          !mono.callbacks.count("MDFT"));
    Commands commands;
    SharedSensingRuntime cfg;
    int scheduled = 0;
    register_bistatic_sensing_commands(commands, [&](auto apply) {
        ++scheduled;
        apply(cfg);
    });
    auto send = [&](const char* name, int value) { commands.callbacks.at(name)(value); };
    send("FDEC", 0);
    send("FDEC", 1001);
    check(scheduled == 0);
    send("FDEC", 1000);
    check(scheduled == 1 && cfg.frame_decimation == 1000);
    send("FDEC", 1);
    send("CFEN", -1);
    send("MDEN", 0);
    check(cfg.frame_decimation == 1 && cfg.cfar_enabled && !cfg.micro_doppler_enabled);
    send("MTFC", 235);
    check(cfg.mti_cutoff_decihz == 235 && cfg.enable_mti);
    send("CFAL", -125);
    send("CFMP", -9050);
    check(cfg.cfar_alpha_db == -1.25f && cfg.cfar_min_power_db == -90.5f);
    send("CFRK", 10500);
    check(cfg.cfar_os_rank_percent == 100.f);
    send("CFRK", -5);
    check(cfg.cfar_os_rank_percent == 0.f);
    send("CFRK", 7525);
    check(cfg.cfar_os_rank_percent == 75.25f);
    const std::map<std::string, int SharedSensingRuntime::*> fields = {
        {"CFTD", &SharedSensingRuntime::cfar_train_doppler},
        {"CFTR", &SharedSensingRuntime::cfar_train_range},
        {"CFGD", &SharedSensingRuntime::cfar_guard_doppler},
        {"CFGR", &SharedSensingRuntime::cfar_guard_range},
        {"CFMR", &SharedSensingRuntime::cfar_min_range_bin},
        {"CFDC", &SharedSensingRuntime::cfar_dc_exclusion_bins},
        {"CFSD", &SharedSensingRuntime::cfar_os_suppress_doppler},
        {"CFSR", &SharedSensingRuntime::cfar_os_suppress_range},
        {"MDRB", &SharedSensingRuntime::micro_doppler_range_bin}};
    for (const auto& [name, field] : fields) {
        send(name.c_str(), 5);
        check(cfg.*field == 5);
        send(name.c_str(), -1);
        check(cfg.*field == 0);
    }
    check(scheduled == 28 && cfg.generation == 1 && cfg.apply_symbol_index == 0);

    for (int n : {0, 128, 257, 768, 4096})
        send("MDFT", n);
    check(scheduled == 28 && cfg.micro_doppler_fft_size == 256);
    MicroDopplerState state;
    AlignedVector tone(512);
    for (size_t i = 0; i < tone.size(); ++i)
        tone[i] = std::polar(1.f, static_cast<float>(i % 8) * 0.7853981634f);
    state.append_samples(tone.data(), tone.size());
    std::vector<float> spectrum;
    std::array<float, 4> extent{};
    uint32_t rows, cols;
    float level = 0;
    for (int n : {256, 512, 1024, 2048, 256}) {
        send("MDFT", n);
        state.set_fft_size(cfg.micro_doppler_fft_size);
        check(state.compute_spectrum(spectrum, rows, cols, extent));
        check(rows == static_cast<unsigned>(n) && cols == 5 && state.size() == 512);
        const auto peak = std::max_element(spectrum.begin(), spectrum.end());
        check((peak - spectrum.begin()) / cols == 5 * n / 8);
        if (level == 0)
            level = *peak;
        check(std::abs(*peak - level) < 0.001f && extent[3] == 0.5f - 1.f / n);
    }
}
