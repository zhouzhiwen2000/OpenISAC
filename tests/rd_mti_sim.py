"""Exercise main-spectrum cutoff readback and IQ against SciPy on a SIM BS."""

import argparse
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import uuid

import numpy as np
from scipy.signal import butter, sosfilt
import yaml
import zmq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sensing_runtime_protocol import build_control_command, build_params_request, parse_params_packet  # noqa: E402


def run(build, binary, backend, custom):
    cfg = yaml.safe_load((ROOT / "config/BS_Sim.yaml").read_text())
    cfg["simulation"].update(session="rd" + uuid.uuid4().hex[:10], enable_comm_rx=False, control_port=23610)
    cfg["rf_sampling"].update(sample_rate=10000000, bandwidth=10000000)
    cfg["network_output"].update(control_port=23611, mono_sensing_port=23612, mono_sensing_ip="127.0.0.1")
    s = cfg["sensing"]
    s.update(
        rx_channel_count=1,
        rx_channels=s["rx_channels"][:1],
        backend_processing_enabled=backend,
        capture_port=23613,
        symbol_stride=4,
        enable_mti=True,
    )
    s["mti"] = (
        dict(mode="custom", sos=[[1, -1, 0, 2, -1, 0]]) if custom else dict(mode="tunable", cutoff_hz=40)
    )
    cfg["iq_recording"].update(enabled=True, mode="triggered", duration_ms=450, rd_csi=True, rd_mti=True)
    with (
        tempfile.TemporaryDirectory(dir=build) as tmp,
        zmq.Context() as ctx,
        ctx.socket(zmq.DEALER) as ctrl,
        ctx.socket(zmq.REQ) as iq,
    ):
        work = Path(tmp)
        (work / "BS.yaml").write_text(yaml.safe_dump(cfg))
        iq.linger = ctrl.linger = 0
        ctrl.connect("tcp://127.0.0.1:23611")
        iq.connect("tcp://127.0.0.1:23613")

        def params():
            ctrl.send(build_params_request())
            while ctrl.poll(8000):
                msg = ctrl.recv()
                if msg[:8] == b"CTRLPARM":
                    return parse_params_packet(msg)
            raise TimeoutError("Missing viewer params")

        def command(action):
            iq.send_json(dict(action=action))
            assert iq.poll(6000)
            return yaml.safe_load(iq.recv())

        procs = []
        try:
            for args in (["ChannelSimulator", "BS.yaml"], [binary]):
                procs.append(subprocess.Popen([build / args[0], *args[1:]], cwd=work))
                time.sleep(0.5)
            start = params()
            assert start.rd_mti_custom() == custom and start.backend_processing() == backend, start
            if not custom:
                assert start.rd_mti_cutoff()[0] == 40
            ctrl.send(build_control_command(b"MTFC", 1000))
            ctrl.send(build_control_command(b"STRD", 2))
            now = params()
            assert now.sensing_symbol_stride == 2
            if custom:
                assert now.rd_mti_custom() and now.rd_mti_cutoff() is None
            else:
                assert now.rd_mti_cutoff()[0] == 100
                ctrl.send(build_control_command(b"MTFC", 30000))
                assert params().rd_mti_cutoff()[0] == 100
            time.sleep(0.55)
            command("trigger_iq")
            for _ in range(60):
                time.sleep(0.1)
                status = command("get")
                if status["iq_state"] == "complete":
                    break
            assert status["iq_state"] == "complete" and not status["iq_drops"], status
        finally:
            for proc in reversed(procs):
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()

        def read(point):
            files = sorted((work / "capture").glob(point + "_ch0_*.c64"))
            return np.concatenate([np.fromfile(f, np.complex64).reshape(-1, 1024)[:, :32] for f in files])

        csi = read("rd_csi")
        actual = read("rd_mti")
        sos = (
            np.array([[0.5, -0.5, 0, 1, -0.5, 0]])
            if custom
            else butter(15, 100, "highpass", fs=1e7 / 1152 / 2, output="sos")
        )
        expected = sosfilt(sos, csi, axis=0)
        error = np.linalg.norm(actual[900:] - expected[900:]) / np.linalg.norm(expected[900:])
        print(
            binary,
            "backend",
            backend,
            "custom",
            custom,
            "rows",
            len(actual),
            "relative error",
            error,
            flush=True,
        )
        assert np.isfinite(error) and error < 0.001


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("binary", choices=["BS"])
    args = parser.parse_args()
    for backend in (False, True):
        for custom in (False, True):
            run(args.build.resolve(), args.binary, backend, custom)
