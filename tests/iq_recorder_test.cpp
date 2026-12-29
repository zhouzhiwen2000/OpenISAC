#include <filesystem>
#include <fstream>
#include <thread>
#include <stdexcept>
#include <unistd.h>
#include <yaml-cpp/yaml.h>
#include "config/Config.hpp"
#include "config/ConfigLoader.hpp"
#include "sensing/IqRecorder.hpp"
#include "sensing/DdProcessing.hpp"

namespace fs = std::filesystem;
void check(bool pass) {
    if (!pass)
        throw std::runtime_error("Unexpected IQ capture");
}
int main() {
    const auto cwd = fs::current_path();
    auto dir = fs::temp_directory_path() / ("iq-test-" + std::to_string(getpid()));
    check(fs::create_directory(dir));
    fs::current_path(dir);
    for (auto load : {load_bs_config_from_yaml, load_ue_config_from_yaml}) {
        Config test{};
        auto parse = [&](const char* mti) {
            std::ofstream("mti.yaml") << "sensing:\n  enable_mti: false\n  mti: " << mti << "\n";
            return load(test, "mti.yaml");
        };
        check(parse("{mode: tunable, cutoff_hz: 25.5}"));
        check(!test.sensing.enable_mti && test.sensing.rd_mti.decihz == 255);
        check(parse("{mode: custom, sos: [[1,-1,0,2,-1,0]]}"));
        const auto& filter = test.sensing.rd_mti;
        check(filter.custom && filter.sos[0][0] == .5f && filter.sos[0][4] == -.5f && filter.sos[1][0] == 1);
        for (auto invalid : {"{mode: unknown}", "{mode: custom}", "{mode: custom, sos: [[1,2,3]]}",
                             "{mode: custom, sos: [[1,0,0,0,0,0]]}", "{mode: custom, sos: [[1,0,0,1,-1,0]]}",
                             "{mode: custom, sos: [[.nan,0,0,1,0,0]]}", "{cutoff_hz: -1}", "{cutoff_hz: bad}",
                             "{cutoff_hz: 0.01}"})
            check(!parse(invalid));
        std::ofstream("mti.yaml") << "{}\n";
        check(load(test, "mti.yaml") && !filter.custom && filter.decihz == 0);
    }
    Config cfg{};
    cfg.rf_sampling.sample_rate = 1000 * (cfg.ofdm.fft_size + cfg.ofdm.cp_length);
    auto profile = cfg.sensing.dd;
    check(profile.burst.stride == 2 && profile.rolling.stride == 4 && profile.mti &&
          profile.domain == "range_gate");
    check(profile.frontend_output == "range_gate");
    profile.update(YAML::Load("{dd: {burst: {symbol_stride: 4}, frontend_output: csi}}"));
    check(profile.burst.stride == 4 && profile.rolling.stride == 4 && cfg.sensing.symbol_stride == 20);
    profile.update(YAML::Load("{dd: {mti: {enabled: false, domain: csi}}}"));
    check(!profile.mti && profile.domain == "csi" && profile.frontend_output == "csi");
    profile.update(YAML::Load("{symbol_stride: 20}"));
    check(profile.burst.stride == 4 && !profile.mti);
    profile = cfg.sensing.dd;
    dd::HighPass history, reference;
    history.reset(3, 2000, 30);
    reference.reset(2, 2000, 30);
    for (int i = 0; i < 300; i++) {
        dd::IQ row[3] = {{1, 1}, {2, 1}, {3, 2}};
        dd::IQ middle[2] = {row[1], row[2]};
        history.apply(row, 3);
        reference.apply(middle, 2);
    }
    check(!history.move_gates(3, 4, 3));
    dd::IQ moved[3] = {{2, 1}, {3, 2}, {}};
    dd::IQ same[2] = {moved[0], moved[1]};
    reference.apply(same, 2);
    history.apply(moved, 3);
    check(std::abs(moved[0] - same[0]) < 1e-6 && std::abs(moved[1] - same[1]) < 1e-6 && moved[2] == dd::IQ{});
    check(history.move_gates(4, 5, 1));
    // The idle interval contributes to MTI, but never to either STFT window.
    {
        DdConfig burst;
        burst.burst = {1, 100, 16, 8, 32};
        burst.bin = 1;
        dd::Processor processor;
        processor.reset(burst, 32, 32, 2000);
        dd::HighPass continuous;
        continuous.reset(3, 2000, burst.cutoff_hz);
        std::vector<float> spectra;
        for (int i = 0; i < 80; ++i) {
            if (i == 32) {
                check(spectra.size() == 3 * 32);
                spectra.clear();
                processor.next_burst();
            }
            dd::IQ input[3] = {{1, 2}, {float(i % 7), 1}, {2, 3}};
            dd::IQ expected[3] = {input[0], input[1], input[2]}, post[3];
            continuous.apply(expected, 3);
            processor.process_gates(burst, input, post, i < 32 || i >= 48, spectra);
            for (size_t j = 0; j < 3; ++j)
                check(post[j] == expected[j]);
            if (i == 62)
                check(spectra.empty());
        }
        check(spectra.size() == 3 * 32);
    }
    IqRecordingConfig settings;
    IqRecorder::IQ data[8] = {{1, 2}, {3, 4}, {5, 6}, {7, 8}};
    int calls = 0;
    {
        IqRecorder sink(cfg, 0);
        auto disabled = [&] { OPENISAC_IQ_TAP(&sink, IqPoint::RdCsi, ++calls, 1, data, 1, 1); };
        disabled();
        settings.update(YAML::Load("{enabled: true, mode: triggered, duration_ms: 10, dd_gate: true}"));
        sink.configure(settings, profile);
        sink.tick(10);
        OPENISAC_IQ_TAP(&sink, IqPoint::DdGate, ++calls, 1, data, 1, 1);
        sink.configure(settings, profile, true);
        disabled();
        check(calls == 0);
        sink.tick(100);
        check(!sink.points_in(98, 100) && sink.points_in(99, 101) == settings.points &&
              !sink.points_in(110, 112));
        OPENISAC_IQ_TAP(&sink, IqPoint::DdGate, 98, 2, data, 3, 1);
        profile.bin = 4;
        sink.configure(settings, profile);
        sink.tick(106);
        OPENISAC_IQ_TAP(&sink, IqPoint::DdGate, 106, 2, data, 4, 1);
    }
    int files = 0;
    for (auto& f : fs::directory_iterator("capture")) {
        if (f.path().extension() != ".c64")
            continue;
        auto meta = YAML::LoadFile(f.path().string() + ".yaml");
        check(meta["trigger_symbol"].as<int>() == 100 && f.file_size() == 2 * sizeof(data[0]));
        auto second = meta["first_symbol"].as<int>() == 106;
        if (second)
            check(meta["gap_symbols"].as<int>() == 2);
        IqRecorder::IQ samples[2];
        std::ifstream(f.path(), std::ios::binary).read(reinterpret_cast<char*>(samples), sizeof(samples));
        check(samples[0] == data[!second] && samples[1] == data[1 + !second]);
        files += second ? 10 : 1;
    }
    check(files == 11);
    // A trigger reset can split adjacent files, and a long acquisition pause must remain visible.
    fs::create_directory("resume");
    fs::current_path("resume");
    {
        IqRecorder sink(cfg, 0);
        settings.mode = "continuous";
        auto push = [&](uint64_t first) {
            sink.configure(settings, profile);
            sink.tick(first);
            OPENISAC_IQ_TAP(&sink, IqPoint::DdGate, first, 2, data, 2, 1);
        };
        push(100);
        profile.bin++;
        push(104);
        settings.enabled = false;
        sink.configure(settings, profile);
        OPENISAC_IQ_TAP(&sink, IqPoint::DdGate, ++calls, 2, data, 2, 1);
        check(!calls);
        settings.enabled = true;
        push(1000108);
    }
    int segments = 0;
    for (auto& f : fs::directory_iterator("capture")) {
        if (f.path().extension() != ".c64")
            continue;
        auto meta = YAML::LoadFile(f.path().string() + ".yaml");
        check(f.file_size() == 2 * sizeof(data[0]));
        switch (meta["first_symbol"].as<int>()) {
        case 100:
            segments |= 1;
            break;
        case 104:
            check(meta["gap_symbols"].as<int>() == 0);
            segments |= 2;
            break;
        case 1000108:
            check(meta["gap_symbols"].as<int>() == 1000000);
            segments |= 4;
            break;
        default:
            check(false);
        }
    }
    check(segments == 7);
    fs::create_directory("multipoint");
    fs::current_path("multipoint");
    {
        IqRecorder sink(cfg, 0);
        settings.update(YAML::Load(
            "{rd_csi: true, dd_rx: true, dd_csi: true, dd_range: true, dd_gate: true, dd_mti: true}"));
        settings.mode = "triggered";
        settings.duration_ms = 100;
        sink.configure(settings, profile);
        check(!sink.selected(IqPoint::RdCsi));
        sink.configure(settings, profile, true);
        check(sink.selected(IqPoint::RdCsi));
        sink.tick(0);
        sink.submit(IqPoint::RdCsi, 0, 1, data, 1, 1);
        for (size_t i = 0; i < 16; ++i)
            for (auto point :
                 {IqPoint::DdRx, IqPoint::DdCsi, IqPoint::DdRange, IqPoint::DdGate, IqPoint::DdMti})
                sink.submit(point, 4 * i, 2, data, 2, 4);
        YAML::Node status;
        sink.status(status);
        check(status["iq_drops"].as<int>() == 0);
    }
    files = 0;
    for (const auto& f : fs::directory_iterator("capture")) {
        if (f.path().extension() != ".c64")
            continue;
        check(f.file_size() ==
              (f.path().filename().string().find("dd_") == 0 ? 16 * sizeof(data) : sizeof(data[0])));
        ++files;
    }
    check(files == 6);
    fs::create_directory("group");
    fs::current_path("group");
    {
        IqRecorder a(cfg, 0), b(cfg, 1), other(cfg, 2);
        IqRecordingConfig group;
        group.update(YAML::Load("{enabled: true, mode: triggered, duration_ms: 10, dd_gate: true}"));
        for (auto* sink : {&a, &b, &other}) {
            sink->configure(group, profile);
            sink->tick(100);
        }
        b.tick(200);
        auto reject = [&](std::vector<uint32_t> ids, uint64_t target) {
            try {
                a.start_group(ids, target);
            } catch (const std::invalid_argument&) {
                return;
            }
            check(false);
        };
        reject({0, 1}, 200);
        reject({0, 1}, 301);
        reject({0, 1, 3}, 400);
        reject({0, 0}, 400);
        reject({1}, 400);
        group.duration_ms = 20;
        b.configure(group, profile);
        reject({0, 1}, 400);
        check(!a.selected(IqPoint::DdGate) && !b.selected(IqPoint::DdGate));
        group.duration_ms = 10;
        b.configure(group, profile);
        check(a.start_group({1, 0}) == 400);
        reject({0, 1}, 500);
        check(!other.selected(IqPoint::DdGate));
        for (auto* sink : {&b, &a}) {
            YAML::Node status;
            sink->status(status);
            check(status["iq_state"].as<std::string>() == "scheduled");
            check(!sink->points_in(300, 400));
            sink->tick(400);
            sink->submit(IqPoint::DdGate, 398, 2, data, 4, 1);
            sink->tick(500);
        }
    }
    files = 0;
    for (const auto& f : fs::directory_iterator("capture")) {
        if (f.path().extension() != ".c64")
            continue;
        auto meta = YAML::LoadFile(f.path().string() + ".yaml");
        check(meta["first_symbol"].as<int>() == 400 && meta["trigger_symbol"].as<int>() == 400);
        check(f.file_size() == 3 * sizeof(data[0]));
        ++files;
    }
    check(files == 2);
    for (auto mode : {"periodic", "continuous", "single"}) {
        IqRecorder a(cfg, 0), b(cfg, 1);
        IqRecordingConfig group;
        group.update(YAML::Load("{enabled: true, duration_ms: 10, period_ms: 20, dd_gate: true}"));
        group.mode = mode;
        for (auto* sink : {&a, &b}) {
            sink->configure(group, profile);
            sink->tick(100);
        }
        check(b.start_group({0, 1}, 600) == 600);
        for (auto* sink : {&a, &b}) {
            check(!sink->points_in(500, 600));
            sink->tick(600);
            check(sink->points_in(600, 610));
            check(bool(sink->points_in(610, 620)) == (group.mode == "continuous"));
            check(bool(sink->points_in(620, 630)) == (group.mode != "single"));
        }
    }
    // A trigger spans two frames, even with DD disabled and a non-unit burst stride.
    fs::create_directory("raw");
    fs::current_path("raw");
    cfg.ofdm.fft_size = 4;
    cfg.ofdm.cp_length = 2;
    cfg.rf_sampling.sample_rate = 6000;
    profile.enabled = false;
    profile.burst.stride = 4;
    IqRecordingConfig raw;
    raw.update(YAML::Load("{enabled: true, mode: triggered, duration_ms: 5, dd_rx: true}"));
    std::vector<IqRecorder::IQ> input(36), expected;
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = {float(i), -float(i)};
        if (i < 30 && i % 6 >= 2)
            expected.push_back(input[i]);
    }
    {
        IqRecorder sink(cfg, 0);
        sink.configure(raw, profile);
        sink.receive_frame(97, input.data(), 18, 3);
        sink.configure(raw, profile, true);
        sink.receive_frame(100, input.data(), 18, 3);
        sink.receive_frame(103, input.data() + 18, 18, 3);
        YAML::Node status;
#ifdef __linux__
        for (int k = 0; k < 1000; ++k) {
            sink.status(status);
            if (status["iq_rx_buffered_bytes"].as<size_t>() == expected.size() * sizeof(data[0]))
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check(status["iq_rx_buffered_bytes"].as<size_t>() == expected.size() * sizeof(data[0]));
        check(!fs::exists("capture"));
#endif
        sink.tick(106);
        for (int k = 0; k < 1000; ++k) {
            sink.status(status);
            if (status["iq_state"].as<std::string>() == "complete")
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check(status["iq_state"].as<std::string>() == "complete");
        check(status["iq_drops"].as<int>() == 0 && status["iq_rx_buffered_bytes"].as<int>() == 0);
    }
    files = 0;
    for (const auto& f : fs::directory_iterator("capture")) {
        if (f.path().extension() != ".c64")
            continue;
        const auto meta = YAML::LoadFile(f.path().string() + ".yaml");
        check(meta["first_symbol"].as<int>() == 100 && meta["stride"].as<int>() == 1);
        check(f.file_size() == expected.size() * sizeof(data[0]));
        std::vector<IqRecorder::IQ> actual(expected.size());
        std::ifstream(f.path(), std::ios::binary).read(reinterpret_cast<char*>(actual.data()), f.file_size());
        check(actual == expected);
        ++files;
    }
    check(files == 1);
    for (bool paired : {false, true}) {
        fs::remove_all("capture");
        raw.update(YAML::Load(paired ? "{dd_tx: true, dd_rx: true}" : "{dd_tx: true, dd_rx: false}"));
        IqRecorder::TxSource tx;
        tx.context = input.data();
        tx.row = [](const void* ctx, size_t i) { return static_cast<const IqRecorder::IQ*>(ctx) + i * 4; };
        {
            IqRecorder sink(cfg, 0);
            sink.configure(raw, profile, true);
            sink.receive_frame(100, input.data(), 12, 2, &tx);
            sink.receive_frame(103, input.data() + 18, 18, 3, &tx);
        }
        files = 0;
        for (const auto& f : fs::directory_iterator("capture")) {
            if (f.path().extension() != ".c64")
                continue;
            const auto meta = YAML::LoadFile(f.path().string() + ".yaml");
            const auto start = meta["first_symbol"].as<int>();
            check(start == 100 || start == 103);
            check(f.file_size() == 8 * sizeof(data[0]));
            const bool freq = meta["point"].as<std::string>() == "dd_tx";
            check(freq || paired);
            if (freq)
                check(!meta["fftshift"].as<bool>() && meta["domain"].as<std::string>() == "frequency");
            std::vector<IqRecorder::IQ> actual(8);
            std::ifstream(f.path(), std::ios::binary)
                .read(reinterpret_cast<char*>(actual.data()), f.file_size());
            check(std::equal(actual.begin(), actual.end(),
                             freq ? input.begin() : expected.begin() + (start - 100) * 4));
            ++files;
        }
        check(files == (paired ? 4 : 2));
    }
    fs::current_path(cwd);
    fs::remove_all(dir);
}
