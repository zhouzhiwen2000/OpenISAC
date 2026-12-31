"""Exercise the C++ probes with multiple local workers and no Studio process."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ProfileTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "C++17 compiler")
    def test_worker_sampling_and_toggle(self):
        root = Path(__file__).resolve().parents[1]
        source = """
#include <cassert>
#include <thread>
#include "runtime/ModuleProfile.hpp"
using namespace studio_profile;

void worker() {
    for (int i=0;i<1024;++i) {
        Scope packet(Module::UdpInput);
        Scope disabled(Module::OfdmMod);
        Scope failed(Module::SensingRx);
        failed.finish(false);
    }
}
int main() {
    worker();
    assert(next_lane == 0);
    constexpr auto udp = size_t(Module::UdpInput);
    constexpr auto sensing = size_t(Module::SensingRx);
    constexpr auto mod = size_t(Module::OfdmMod);
    controls[udp].sample_mask = 255;
    controls[udp].window = 1;
    controls[udp].generation = 1;
    controls[sensing].generation = 1;
    std::thread thread(worker);
    worker();
    thread.join();
    assert(next_lane == 2);
    for (int lane = 0; lane < 2; ++lane) {
        const auto& slot = counters[lane][udp];
        assert(slot.calls == 1024 && slot.samples > 0 && slot.samples < 1024);
        assert(slot.sequence == 2 * slot.samples);
        assert(counters[lane][mod].calls == 0 && counters[lane][sensing].calls == 0);
    }
    controls[mod].generation = 1;
    Scope in_flight(Module::OfdmMod);
    controls[mod].generation = 2;
    in_flight.finish();
    controls[mod].window = 2;
    { Scope next(Module::OfdmMod); }
    assert(counters[0][mod].calls + counters[1][mod].calls == 1);
    assert(counters[0][mod].samples + counters[1][mod].samples == 1);
}
"""
        (root / "build").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root / "build") as folder:
            program = Path(folder) / "worker"
            subprocess.run(
                [
                    "c++",
                    "-O3",
                    "-pthread",
                    "-std=c++17",
                    "-I",
                    root / "include",
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    program,
                ],
                input=source,
                text=True,
                check=True,
            )
            subprocess.run([program], check=True, timeout=5)
