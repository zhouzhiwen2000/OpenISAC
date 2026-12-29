"""Run with python3 tests/iq_capture_sim.py build BS."""

from __future__ import annotations

import argparse
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import yaml
import zmq
from scipy.signal import butter, sosfilt

POINTS = "rd_rx rd_csi rd_mti rd_range rd_map dd_rx dd_tx dd_csi dd_range dd_gate dd_mti".split()


def verify(directory: Path) -> None:
    indices = {}

    def read(point):
        blocks, stamps = [], []
        for path in sorted(directory.glob(point + "_ch*.c64")):
            meta = yaml.safe_load(Path(str(path) + ".yaml").read_text())
            blocks.append(np.fromfile(path, np.complex64).reshape(-1, meta["width"]))
            stamps.append(meta["first_symbol"] + np.arange(len(blocks[-1])) * meta["stride"])
        indices[point] = np.concatenate(stamps)
        samples = np.vstack(blocks)
        assert np.isfinite(samples).all() and np.any(samples), point
        return samples

    data = {point: read(point) for point in POINTS}
    assert len(indices["dd_rx"]) == 4341 and np.all(np.diff(indices["dd_rx"]) == 1)
    np.testing.assert_array_equal(indices["dd_rx"], indices["dd_tx"])
    _, i, j = np.intersect1d(indices["dd_tx"], indices["dd_csi"], return_indices=True)
    assert len(i) > 100
    estimate = np.fft.fftshift(np.fft.fft(data["dd_rx"][i], axis=-1) / data["dd_tx"][i], axes=-1)
    error = np.linalg.norm(estimate - data["dd_csi"][j]) / np.linalg.norm(data["dd_csi"][j])
    assert error < 2e-5, error
    print(f"{len(i)} matched TX rows, relative CSI error {error:.3g}")
    for point in ["rx", "csi"]:
        rd, dd = "rd_" + point, "dd_" + point
        matches, i, j = np.intersect1d(indices[rd], indices[dd], return_indices=True)
        assert len(matches) > 100
        if point == "rx":
            np.testing.assert_array_equal(data[rd][i], data[dd][j])
        else:
            relative = np.linalg.norm(data[rd][i] - data[dd][j]) / np.linalg.norm(data[rd][i])
            assert relative < 2e-5, relative
    gate = data["dd_gate"]
    np.testing.assert_array_equal(data["dd_range"][:, 3:6], gate)
    sos = butter(4, 30, btype="highpass", fs=1e7 / 1152 / 4, output="sos")
    # The live IIR was running before the trigger. Discard the offline filter's startup transient.
    expected = sosfilt(sos, gate, axis=0)[600:]
    assert len(expected) > 0
    relative = np.linalg.norm(expected - data["dd_mti"][600:]) / np.linalg.norm(expected)
    assert relative < 1e-5, relative
    print(f"{len(data)} points, {len(gate)} gate samples, relative MTI error {relative:.3g}")


def verify_burst(directory: Path) -> None:
    segments = {}
    for path in sorted(directory.glob("dd_*_ch*.c64")):
        meta = yaml.safe_load(Path(str(path) + ".yaml").read_text())
        rows = path.stat().st_size // (8 * meta["width"])
        point = meta["point"]
        if point in ("dd_rx", "dd_tx"):
            assert meta["stride"] == 1 and meta["first_symbol"] == meta["trigger_symbol"]
            assert rows == 4341
        else:
            assert meta["stride"] == 2
        segments.setdefault(point, {})[meta["capture_id"]] = (meta["first_symbol"], rows)
    assert segments["dd_tx"] == segments["dd_rx"]
    assert len(segments["dd_rx"]) == 1
    assert segments["dd_csi"] == segments["dd_range"] == segments["dd_gate"]
    assert len(segments["dd_mti"]) >= 2
    # Recording starts after MTI has settled. No new warm-up occurs at a burst boundary.
    assert segments["dd_gate"] == segments["dd_mti"]
    starts = [first for first, rows in segments["dd_gate"].values() if rows == 435]
    assert len(starts) >= 2 and np.all(np.diff(sorted(starts)) == 1564), segments
    print("Continuous DD RX and no repeated burst warm-up")


def run(build: Path, binary: str, port: int, directory: Path, burst=False) -> None:
    template = Path(__file__).resolve().parents[1] / "config/BS_Sim.yaml"
    cfg = yaml.safe_load(template.read_text())
    cfg["radio"]["radio_backend"] = "sim"
    cfg["simulation"].update(session="iq" + uuid.uuid4().hex[:10], enable_comm_rx=False)
    sensing = cfg["sensing"]
    sensing.update(
        rx_channel_count=1,
        rx_channels=sensing["rx_channels"][:1],
        backend_processing_enabled=True,
        capture_port=port,
    )
    cfg["rf_sampling"].update(sample_rate=10000000, bandwidth=10000000)
    (directory / "BS.yaml").write_text(yaml.safe_dump(cfg))
    processes = []
    with zmq.Context() as context, context.socket(zmq.REQ) as request:
        request.linger = 0
        request.connect(f"tcp://127.0.0.1:{port}")

        def command(action, **settings):
            request.send_json(dict(action=action, settings=settings))
            if not request.poll(10000):
                raise TimeoutError("No reply from SIM BS")
            reply = yaml.safe_load(request.recv())
            assert not (reply.get("rejected") or reply["error"] or reply["iq_error"]), reply
            return reply

        try:
            for args in (["ChannelSimulator", "BS.yaml"], [binary]):
                processes.append(subprocess.Popen([build / args[0], *args[1:]], cwd=directory))
                time.sleep(0.5)
            command(
                "set",
                dd=dict(
                    enabled=True,
                    mode="burst" if burst else "rolling",
                    range_gate=dict(bin=4),
                    burst=dict(symbol_stride=2, capture_duration_ms=100, period_ms=180),
                ),
                iq_recording=dict(
                    enabled=True, mode="triggered", duration_ms=500, **dict.fromkeys(POINTS, True)
                ),
            )
            time.sleep(0.6)
            assert not (directory / "capture").exists()
            command("trigger_iq")
            time.sleep(1.4)
            result = command("get")
            assert result["reused_rows" if binary == "BS" else "gpu_rows"] > 0, result
            assert result["iq_state"] == "complete" and not result["iq_drops"] and not result["dd_drops"], (
                result
            )
        finally:
            for proc in reversed(processes):
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    (verify_burst if burst else verify)(directory / "capture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("binary", choices=["BS"])
    parser.add_argument("--port", type=int, default=21500)
    args = parser.parse_args()
    for burst in (False, True):
        with tempfile.TemporaryDirectory() as root:
            run(args.build.resolve(), args.binary, args.port, Path(root), burst)
