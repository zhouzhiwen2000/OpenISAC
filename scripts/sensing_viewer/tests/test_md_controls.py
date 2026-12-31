"""Offscreen coverage for the independent micro-Doppler display."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pyqtgraph as pg
from PyQt6 import QtWidgets
from PyQt6.QtTest import QTest

from sensing_plot_axes import SensingPlotAxes
from sensing_runtime_protocol import ViewerPorts
from sensing_viewer.dd_panel import MicroDopplerControls
from sensing_viewer.dd_processing import Spectrum


class MicroDopplerControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.plot = pg.PlotWidget()
        self.image = pg.ImageItem(axisOrder="row-major")
        self.plot.addItem(self.image)
        self.controls = MicroDopplerControls(self.plot, self.image, SensingPlotAxes(), "localhost", 0)
        self.addCleanup(self.plot.close)
        self.addCleanup(self.controls.close)
        self.addCleanup(self.controls.panel.disconnect_capture)

    def test_defer_capture_until_focus_moves(self):
        panel = self.controls.panel
        iq = panel.recorder
        with (
            patch("sensing_viewer.dd_panel.CaptureClient.start"),
            patch("sensing_viewer.iq_panel.IqClient.start"),
        ):
            panel.connect_capture(ViewerPorts(8888, 19640))
        iq.set_collapsed(False)
        iq.iq_editor.setEnabled(True)
        panel.editor.setEnabled(True)
        self.controls.show()
        self.controls.activateWindow()
        self.app.processEvents()
        gate = panel.inputs["dd.range_gate.bin"]
        duration = iq.inputs["iq_recording.duration_ms"]
        gate.setFocus()
        gate.setValue(7)
        gate.setValue(8)
        QTest.qWait(260)
        self.assertFalse(panel.sending)
        self.assertEqual(panel.pending, {})
        duration.setFocus()
        self.assertEqual(panel.pending, {"dd": {"range_gate": {"bin": 8}}})
        duration.setValue(300)
        duration.setValue(500)
        QTest.qWait(260)
        self.assertTrue(duration.hasFocus())
        self.assertEqual(iq.pending, {})
        self.controls.span.setFocus()
        self.assertEqual(iq.pending, {"duration_ms": 500})
        QTest.qWait(240)
        self.assertTrue(self.controls.span.hasFocus())
        self.assertTrue(iq.iq_editor.isEnabled())

    def test_capture_uses_discovered_backend_and_channel(self):
        controls = self.controls
        panel = controls.panel
        self.assertFalse(hasattr(panel, "host"))
        self.assertFalse(hasattr(panel, "port"))
        with (
            patch("sensing_viewer.dd_panel.CaptureClient.start"),
            patch("sensing_viewer.iq_panel.IqClient.start"),
        ):
            controls.follow("bs-a", 1, ViewerPorts(9111, 21000))
            self.assertEqual((panel.client.host, panel.client.port), ("bs-a", 21002))
            first = panel.recorder.client
            self.assertEqual((first.host, first.port), ("bs-a", 21000))
            controls.follow("bs-b", 2, ViewerPorts(9000, 23110))
            self.assertEqual((panel.client.host, panel.client.port), ("bs-b", 23114))
            self.assertIsNot(first, panel.recorder.client)
            self.assertEqual(panel.recorder.client.host, "bs-b")
            self.assertEqual(panel.recorder.client.port, 23110)
            self.assertFalse(panel.recorder.iq_editor.isEnabled())
            controls.follow("bs-b", 2, ViewerPorts(9000, 65534))
            self.assertIsNone(panel.client)
            self.assertFalse(panel.editor.isEnabled())
            self.assertIn("out of range", panel.summary.text())
            self.assertEqual(panel.recorder.selected, (0,))
            for ports, message in [
                (None, "Waiting"),
                (ViewerPorts(9000, 0), "unavailable"),
                (ViewerPorts(9000, 23240, local_capture=True), "local only"),
            ]:
                controls.follow("bs-b", 0, ports)
                self.assertIsNone(panel.client)
                self.assertIsNone(panel.recorder.client)
                self.assertIn(message, panel.summary.text())
                self.assertIn(message, panel.recorder.iq_status.text())

    def test_iq_selection_is_independent_and_commands_are_scoped(self):
        panel = self.controls.panel
        iq = panel.recorder
        with (
            patch("sensing_viewer.dd_panel.CaptureClient.start"),
            patch("sensing_viewer.iq_panel.IqClient.start"),
        ):
            iq.set_channel_count(4)
            panel.connect_capture(ViewerPorts(8888, 19640))
            client = iq.client
            self.assertEqual(iq.selected, (0,))
            client.commands.get_nowait()
            iq.select_all(False)
            self.assertEqual(iq.selected, ())
            self.assertFalse(iq.iq_editor.isEnabled())
            iq.channels[1].click()
            iq.channels[3].click()
            self.assertEqual(iq.selected, (1, 3))
            for _ in range(2):
                self.assertEqual(client.commands.get_nowait()[2], {"action": "get"})
            iq.edit("iq_recording.rd_csi", True)
            self.controls.follow("localhost", 2, ViewerPorts(8888, 19640))
            self.assertIs(client, iq.client)
            self.assertEqual(iq.selected, (1, 3))
            iq.delay.stop()
            iq.apply()
            _, ids, cmd = client.commands.get_nowait()
            self.assertEqual(ids, (1, 3))
            self.assertEqual(cmd, {"action": "set", "settings": {"iq_recording": {"rd_csi": True}}})
            iq.trigger()
            _, ids, cmd = client.commands.get_nowait()
            self.assertEqual(ids, (1,))
            self.assertEqual(cmd, {"action": "start_iq_group", "channels": [1, 3], "symbol": 0})
            iq.set_channel_count(3)
            self.assertEqual(iq.selected, (1,))
            iq.set_channel_count(4)
            self.assertEqual(iq.selected, (1,))

    def test_mixed_iq_profiles_and_stale_reply(self):
        iq = self.controls.panel.recorder
        with patch("sensing_viewer.iq_panel.IqClient.start"):
            iq.set_channel_count(2)
            iq.connect_endpoint("localhost", 19640)
        stale = iq.revision
        iq.select_all(True)
        cfg = {key: False for key in iq.iq_points}
        cfg.update(enabled=False, mode="triggered", duration_ms=100, period_ms=2000)
        replies = {0: dict(iq_recording=cfg), 1: dict(iq_recording=dict(cfg, enabled=True, rd_rx=True))}
        iq.client.result.emit(stale, replies)
        self.assertFalse(iq.iq_editor.isEnabled())
        iq.client.result.emit(iq.revision, replies)
        self.assertTrue(iq.iq_editor.isEnabled())
        self.assertFalse(iq.copy_settings.isHidden())
        self.assertFalse(iq.enable_remaining.isHidden())
        self.assertNotIn("enabled", iq.profile_values)
        iq.client.result.emit(iq.revision, {0: replies[0], 1: {"error": "No reply"}})
        self.assertFalse(iq.iq_editor.isEnabled())
        self.assertIn("CH2 · No reply", iq.iq_status.text())

    def test_fixed_gate_compensation_ignores_stronger_neighbors(self):
        panel = self.controls.panel
        with patch("sensing_viewer.dd_panel.CaptureClient.start"):
            panel.connect_capture(ViewerPorts(8888, 19640))
        panel.editor.setEnabled(True)
        panel.nyquist = 1000
        panel.inputs["dd.enabled"].setChecked(True)
        panel.inputs["dd.cancel_center"].setChecked(True)
        gate = panel.inputs["dd.range_gate.bin"]
        gate.setMaximum(1023)
        gate.setValue(5)
        panel.delay.stop()
        panel.pending.clear()
        rd = np.full((11, 40), -90.0)
        rd[3, 20] = -25
        rd[7, 21] = 0
        params = SimpleNamespace(sensing_subcarrier_stride=1)
        panel.track_target(rd, [], True, params, 4096, 1, lambda row: (row - 5) * 100)
        self.assertEqual(panel.client.commands.get_nowait(), dict(action="track", bin=5, hz=-200))
        self.assertEqual(gate.value(), 5)

    def test_band_and_channel_follow_capture(self):
        controls = self.controls
        controls.span.setValue(500)
        with patch("sensing_viewer.dd_panel.CaptureClient.start"):
            controls.panel.connect_capture(ViewerPorts(8888, 19640))
            self.assertFalse(controls.panel.isWindow())
            self.assertFalse(controls.findChildren(pg.PlotWidget))
            self.assertEqual(controls.panel.client.port, 19640)
            data = np.arange(24, dtype=np.float32).reshape(8, 3)
            pic = Spectrum(data, -0.02, 0.01, 250, 1, 19)
            controls.panel.client.images.put(pic)
            controls.panel.display()
            np.testing.assert_array_equal(self.image.image, data)
            np.testing.assert_allclose(self.plot.viewRange()[1], [-500, 500])
            controls.span.setValue(2500)
            np.testing.assert_allclose(self.plot.viewRange()[1], [-1000, 1000])
            controls.follow("localhost", 1, ViewerPorts(8888, 19640))
            self.assertEqual(controls.panel.client.port, 19642)
            self.assertIsNone(self.image.image)
            self.assertIsNone(controls.data)
            controls.panel.disconnect_capture()
            self.assertIsNone(controls.panel.client)
