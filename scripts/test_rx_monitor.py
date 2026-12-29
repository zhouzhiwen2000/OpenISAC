from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtWidgets

from plot_channel import ChannelWindow
from plot_const import ConstellationWindow
from plot_pdf import PdfWindow
from plot_rx_monitor import (
    SCHEMES,
    RxMonitor,
    channel_traces,
    decision_metrics,
    decode_snapshot,
    parse_args,
    reference_points,
)
from rx_viewer_config import load_rx_config


class RxMonitorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "UE.yaml"
        self.cfg = {
            "ofdm_frame": {"fft_size": 64, "pilot_positions": [0, 9], "num_symbols": 8},
            "rf_sampling": {"sample_rate": 16000000},
            "network_output": {"channel_port": 42011, "constellation_port": 42012},
            "modulation": {"scheme": "16QAM"},
        }
        self.path.write_text(yaml.safe_dump(self.cfg))

    def test_decisions(self):
        for scheme, order in zip(SCHEMES, (2, 4, 8, 16, 32, 64)):
            with self.subTest(scheme=scheme):
                points = reference_points(scheme)
                self.assertEqual(len(np.unique(points)), order)
                self.assertAlmostEqual(np.mean(abs(points) ** 2), 1)
                evm, mer = decision_metrics(0.9 * points, points)
                self.assertAlmostEqual(evm, 10)
                self.assertAlmostEqual(mer, 20)
                self.assertIsNone(decision_metrics(np.zeros(3), points))

    def test_delay_and_magnitude(self):
        tone = 0.25 * np.exp(2j * np.pi * 3 * np.arange(64) / 64)
        magnitude, profile = channel_traces(tone)
        np.testing.assert_allclose(magnitude, 20 * np.log10(0.25))
        self.assertEqual(profile.argmax(), 32 - 3)
        self.assertEqual(profile.max(), 0)
        signal = np.zeros(64)
        signal[[0, 1]] = [1, 0.5]
        self.assertAlmostEqual(channel_traces(np.fft.fft(signal))[1][33], -6.020599913)
        self.assertTrue(np.isfinite(channel_traces(np.zeros(32))[1]).all())

    def test_snapshot_validation(self):
        data = np.ones(64, dtype=np.complex64).tobytes()
        self.assertEqual(len(decode_snapshot([b"{}", data, data], True, 64)), 2)
        self.assertEqual(len(decode_snapshot([data], False, None)), 1)
        for parts in ([data], [data, data], [b"", data, data[:-1]], [b"", data, b""]):
            self.assertIsNone(decode_snapshot(parts, True, 64))
        self.assertIsNone(decode_snapshot([data], False, 128))
        self.assertIsNone(decode_snapshot([np.full(64, np.nan, dtype=np.complex64).tobytes()], False, 64))

    def test_resource_mask(self):
        self.cfg["resource_preview"] = {
            "data_resource_blocks": [
                dict(kind=kind, subcarrier_start=k, subcarrier_count=n, symbol_start=s, symbol_count=length)
                for kind, k, n, s, length in (("payload", 1, 10, 0, 8), ("sensing_pilot", 4, 1, 2, 1))
            ]
        }
        self.path.write_text(yaml.safe_dump(self.cfg))
        self.assertIn(4, load_rx_config(self.path, 2).excluded)
        self.assertNotIn(4, load_rx_config(self.path, 1).excluded)
        self.assertIn(11, load_rx_config(self.path).excluded)
        self.cfg["ofdm_frame"]["pilot_positions"] = [64]
        self.path.write_text(yaml.safe_dump(self.cfg))
        with self.assertRaises(ValueError):
            load_rx_config(self.path)

    def test_legacy_viewers(self):
        cfg = load_rx_config(self.path)
        with patch("qt_debug_plot_common.save_endpoint"):
            for cls, option in ((ConstellationWindow, cfg), (ChannelWindow, 64), (PdfWindow, 64)):
                viewer = cls("127.0.0.1", 42013, 50, option)
                self.addCleanup(viewer.close)
                viewer.handle_message(np.ones(64, dtype=np.complex64).tobytes())
                self.assertEqual(viewer.fft_size, 64)
                if cls is ConstellationWindow:
                    self.assertEqual(len(viewer.data_bins), 62)
                    np.testing.assert_equal(viewer.pilots, [0, 9])

    def test_viewer_uses_yaml(self):
        args = parse_args(["--config", str(self.path), "--channel-port", "42014"])
        self.assertEqual(args.endpoints["channel"], "tcp://127.0.0.1:42014")
        self.assertEqual(args.endpoints["constellation"], "tcp://127.0.0.1:42012")
        viewer = RxMonitor(args)
        self.addCleanup(viewer.close)
        data = np.resize(reference_points("16QAM"), 64) * 0.9
        data[[0, 9]] = 25
        viewer.set_constellation(data)
        self.assertIn("10.00%", viewer.evm.text())
        self.assertIn("20.00 dB", viewer.mer.text())
        viewer.set_channel(np.exp(-2j * np.pi * 2 * np.arange(64) / 64))
        self.assertIn("+125.00 ns", viewer.peak.text())
        viewer.toggle_delay()
        np.testing.assert_allclose(viewer.pdp.viewRange()[0], [-2, 2])
        viewer.set_channel(np.zeros(64))
        self.assertIn("—", viewer.peak.text())


if __name__ == "__main__":
    unittest.main()
