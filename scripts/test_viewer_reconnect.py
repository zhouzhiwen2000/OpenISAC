"""Exercise the fast viewer's actual control loop across a ZeroMQ server restart."""

from __future__ import annotations

import time
import unittest
from unittest.mock import Mock, patch

import zmq

from sensing_runtime_protocol import (
    PARAMS_PACKET_STRUCT,
    PORTS_PACKET_STRUCT,
    ViewerPorts,
    parse_viewer_ports,
    READY_COMMAND,
    ViewerRuntimeParams,
    build_control_command,
)
from sensing_viewer import fast_viewer as viewer


class ViewerReconnectTest(unittest.TestCase):
    def setUp(self):
        self.router = zmq.Context.instance().socket(zmq.ROUTER)
        port = self.router.bind_to_random_port("tcp://127.0.0.1")
        self.endpoint = f"tcp://127.0.0.1:{port}"
        self.session = viewer.configure_session(
            ["--host", "127.0.0.1", "--control-port", str(port), "--channels", "1"], persist=False
        )
        self.channel = viewer.CHANNELS[0]
        self.channel.last_frame_id = 123
        self.port_reply = None
        self.controls = []
        self.last_peer = None

    def start_receiver(self):
        self.session.start(viewer.control_receiver)
        viewer.request_viewer_params()

    def pump_until(self, predicate, timeout=5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.router is not None and self.router.poll(10):
                parts = self.router.recv_multipart()
                self.last_peer, payload = parts[0], parts[-1]
                if payload[:4] == b"REQ ":
                    self.assertEqual(payload, b"REQ PARMPORT")
                    if self.port_reply is not None:
                        self.router.send_multipart([self.last_peer, self.port_reply])
                    packet = PARAMS_PACKET_STRUCT.pack(
                        b"CTRL",
                        b"PARM",
                        10,
                        16,
                        0,
                        100,
                        1024,
                        100,
                        1024,
                        100,
                        1024,
                        100,
                        0,
                        0,
                        1,
                        1,
                        7500,
                        2,
                        2,
                        31000000,
                        1000000,
                        0,
                        1024,
                        128,
                        100,
                        1,
                        1,
                    )
                    self.router.send_multipart([self.last_peer, packet])
                elif payload[:4] == b"CMD ":
                    self.controls.append((payload[4:8], int.from_bytes(payload[8:12], "big", signed=True)))
            else:
                time.sleep(0.005)
            if predicate():
                return
        self.fail("control loop did not reach expected state")

    def apply_saved_controls(self):
        token = self.session.startup_sync_queue.get_nowait()
        self.assertEqual(token, (self.session.connection_generation, self.session.backend_session_generation))
        viewer.send_startup_backend_sync("100", False)

    def test_rd_mti_readback(self):
        def packet(code, stride=20):
            return ViewerRuntimeParams(
                flags=(code << 13) | 0x1FFF,
                sample_rate_hz=122880000,
                ofdm_fft_size=1024,
                cp_length=128,
                sensing_symbol_stride=stride,
                frame_decimation=20,
            )

        self.assertIsNone(packet(0).rd_mti_cutoff())
        self.assertEqual(packet(1).rd_mti_cutoff(), (0, 2666.6))
        self.assertEqual(packet(1001, 40).rd_mti_cutoff(), (100, 1333.3))
        self.assertTrue(packet(0x7FFFF).rd_mti_custom())
        self.assertIsNone(packet(0x7FFFF).rd_mti_cutoff())

    def test_backend_launcher_explains_raw_stream(self):
        with patch.object(viewer.args, "backend", True):
            self.start_receiver()
            self.pump_until(lambda: not self.session.radio_params_queue.empty())
            message = self.session.radio_params_queue.get_nowait()["stream_mismatch"]
            self.assertIn("plot_sensing_fast.py", message)
            self.assertIn("backend_processing_enabled", message)
            self.assertTrue(self.session.startup_sync_queue.empty())
            self.assertFalse(self.controls)

    def test_discovery_replaces_saved_ports_and_refreshes_after_restart(self):
        self.port_reply = PORTS_PACKET_STRUCT.pack(b"CTRL", b"PORT", 53320, 42000, 0, 0)
        self.start_receiver()
        self.pump_until(lambda: self.session.ports == ViewerPorts(53320, 42000))
        self.assertEqual(self.channel.udp_port, 53320)
        self.router.close(0)
        self.router = None
        self.pump_until(lambda: self.session.ports is None)
        self.router = zmq.Context.instance().socket(zmq.ROUTER)
        self.router.bind(self.endpoint)
        self.port_reply = PORTS_PACKET_STRUCT.pack(b"CTRL", b"PORT", 11111, 0, 0, 0)
        self.pump_until(lambda: self.session.ports == ViewerPorts(11111, 0))
        self.assertEqual(self.channel.udp_port, 11111)

    def test_invalid_port_announcements(self):
        for packet in [
            b"CTRLPORT",
            PORTS_PACKET_STRUCT.pack(b"CTRL", b"PORT", 0, 123, 0, 0),
            PORTS_PACKET_STRUCT.pack(b"CTRL", b"PORT", 8888, 65535, 0, 0),
            PORTS_PACKET_STRUCT.pack(b"CTRL", b"PORT", 8888, 19640, 0, 1),
        ]:
            with self.assertRaises(ValueError):
                parse_viewer_ports(packet)

    def test_repeated_connect_refreshes_status_even_without_a_stream_gap(self):
        self.start_receiver()
        self.pump_until(lambda: self.last_peer is not None)
        peer = self.last_peer
        window = Mock(md_controls=None)
        window.txt_backend_host.text.return_value = "127.0.0.1"
        window.main_port.value.return_value = viewer.args.control_port
        window._last_stream_update = time.monotonic()
        update = viewer.MainWindow._update_stream_status
        viewer.MainWindow.connect_backend(window)
        self.pump_until(lambda: self.last_peer != peer)
        window._set_status_label_text.assert_called_with(
            window.lbl_status, "Status: Connecting to 127.0.0.1..."
        )
        update(window, True)
        window._set_status_label_text.assert_called_with(
            window.lbl_status, "Status: Receiving sensing frames"
        )
        viewer.MainWindow.connect_backend(window)
        window._connecting_since -= 2.1
        update(window, False)
        window._set_status_label_text.assert_called_with(
            window.lbl_status, "Status: Waiting for backend stream..."
        )
        update(window, True)
        window._set_status_label_text.assert_called_with(
            window.lbl_status, "Status: Receiving sensing frames"
        )

    def test_mono_connection_only_reads_settings(self):
        self.start_receiver()
        self.pump_until(lambda: self.channel.viewer_params.version == 10)
        self.assertTrue(self.session.startup_sync_queue.empty())
        self.assertFalse(self.controls)
        self.assertFalse(hasattr(self.channel, "micro_doppler_buffer"))
        self.assertEqual(self.session.ports, ViewerPorts(viewer.UDP_PORT, 19640))

    @patch.object(viewer, "IS_BI_MODE", True)
    def test_restart_replays_saved_controls_once_and_refreshes_params(self):
        self.channel = viewer.CHANNELS[0] = viewer.ChannelRuntime(
            0, viewer.UDP_PORT, viewer.args.control_port
        )
        self.channel.last_frame_id = 123
        self.channel.sender_ip = viewer.HOST
        self.channel.micro_doppler_buffer.append(1)
        self.start_receiver()
        self.pump_until(lambda: not self.session.startup_sync_queue.empty())
        self.apply_saved_controls()
        self.pump_until(lambda: len(self.controls) == 3)
        self.assertEqual(self.controls, [(b"SKIP", 1), (b"MTI ", 0), (b"STRD", 100)])
        self.router.close(0)
        self.router = None
        self.pump_until(lambda: self.session.backend_session_generation == 1)
        self.assertEqual(self.channel.viewer_params.version, 0)
        self.assertIsNone(self.channel.last_frame_id)
        self.assertFalse(self.channel.micro_doppler_buffer)
        self.router = zmq.Context.instance().socket(zmq.ROUTER)
        self.router.bind(self.endpoint)
        self.controls = []
        self.pump_until(lambda: not self.session.startup_sync_queue.empty())
        self.apply_saved_controls()
        self.pump_until(lambda: len(self.controls) == 3)
        self.assertEqual(self.channel.viewer_params.version, 10)
        self.assertEqual(self.controls, [(b"SKIP", 1), (b"MTI ", 0), (b"STRD", 100)])
        for _ in range(5):
            self.router.send_multipart([self.last_peer, b"CTRL" + READY_COMMAND])
            time.sleep(0.025)
        self.assertTrue(self.session.startup_sync_queue.empty())

    def test_full_startup_queue_can_retry_and_disconnect_drops_old_controls(self):
        for _ in range(8):
            self.session.startup_sync_queue.put_nowait("stale")
        viewer.queue_startup_backend_sync()
        self.assertIsNone(self.session.startup_sync_queued_generation)
        self.session.startup_sync_queue.get_nowait()
        viewer.queue_startup_backend_sync()
        self.assertEqual(self.session.startup_sync_queued_generation, (0, 0))
        viewer._send_control_packet(build_control_command(b"MTI ", 1), self.endpoint, "test")
        viewer._invalidate_backend_session()
        self.assertTrue(self.session.control_tx_queue.empty())
        self.assertTrue(self.session.startup_sync_queue.empty())
        viewer.queue_startup_backend_sync()
        self.assertEqual(self.session.startup_sync_queue.get_nowait(), (0, 1))

    def test_explicit_start_and_stop(self):
        self.assertIsNone(self.session.control_socket)
        self.session.start(viewer.control_receiver, viewer.data_receiver, viewer.dsp_worker)
        self.assertTrue(self.session.running)
        with self.assertRaises(RuntimeError):
            self.session.start(viewer.control_receiver)
        self.session.close()
        self.assertFalse(self.session.running)
        self.assertTrue(self.session.control_socket.closed)

    def tearDown(self):
        self.session.close()
        if self.router is not None:
            self.router.close(0)


if __name__ == "__main__":
    unittest.main()
