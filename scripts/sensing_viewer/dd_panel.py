"""Nonblocking DD acquisition controls shared by both monostatic viewers."""

from __future__ import annotations

import json
import queue
import time

import numpy as np
import yaml
import zmq
from PyQt6 import QtCore, QtWidgets

from viewer_panel_utils import CollapsibleSection
from .windows import WINDOWS
from .dd_processing import CaptureStream
from .capture_fields import CaptureFields
from .parameter_edit import is_editing, on_blur
from .iq_panel import IqPanel
from .estimation import fit_rd_peak


class CaptureClient(QtCore.QThread):
    status = QtCore.pyqtSignal(object)
    notice = QtCore.pyqtSignal(str)

    def __init__(self, host, port):
        super().__init__()
        self.host = host
        self.port = port
        self.commands = queue.SimpleQueue()
        self.images = queue.Queue(maxsize=1)

    def run(self):
        ctx = zmq.Context.instance()
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.rcvhwm = 128
        sub.connect(f"tcp://{self.host}:{self.port + 1}")
        stream = CaptureStream()
        deadline = refresh = 0
        interval = 0.05
        request = None
        epoch = 0
        next_poll = 0
        try:
            while not self.isInterruptionRequested():
                now = time.monotonic()
                if request is None and (now >= next_poll or not self.commands.empty()):
                    request = ctx.socket(zmq.REQ)
                    request.connect(f"tcp://{self.host}:{self.port}")
                    command = self.commands.get() if not self.commands.empty() else {"action": "get"}
                    request.send_json(command)
                    deadline = now + 1
                if request is not None and request.poll(0):
                    reply = yaml.safe_load(request.recv())
                    request.close(0)
                    request = None
                    if command["action"] != "track":
                        next_poll = now + 0.35
                    interval = reply["settings"]["dd"]["rolling"]["refresh_interval_ms"] / 1000
                    epoch = reply["epoch"]
                    reply["network_gaps"] = stream.gaps
                    reply["action"] = command["action"]
                    self.status.emit(reply)
                if request is not None and now > deadline:
                    request.close(0)
                    request = None
                    self.notice.emit("No reply. Check capture host, port and channel.")
                if sub.poll(8):
                    try:
                        header, payload = sub.recv_multipart(copy=False)
                        h = json.loads(header.bytes)
                        # A control reply can overtake queued IQ from the previous STFT grid.
                        # Feed that IQ through the filter, but only display current spectra.
                        stream.ingest(h, payload)
                        if h["epoch"] < epoch:
                            continue
                        if h["done"] or (not h["burst"] and now >= refresh):
                            image = stream.snapshot()
                            if image is not None:
                                if self.images.full():
                                    try:
                                        self.images.get_nowait()
                                    except queue.Empty:
                                        pass
                                self.images.put_nowait(image)
                                refresh = now + interval
                    except (ValueError, KeyError, TypeError) as exc:
                        self.notice.emit(f"Invalid capture chunk: {exc}")
                        stream = CaptureStream()
        except Exception as exc:
            self.notice.emit(str(exc))
        finally:
            if request is not None:
                request.close(0)
            sub.close(0)


def nested(mapping, path):
    for part in path.split("."):
        mapping = mapping[part]
    return mapping


class CapturePanel(QtWidgets.QWidget, CaptureFields):
    spectrum = QtCore.pyqtSignal(object)

    def __init__(self, parent, host, channel=0):
        super().__init__(parent)
        self.client = None
        self.inputs = {}
        self.pending = {}
        self.sending = False
        self.picture = None
        self.last_error = ""
        controls = QtWidgets.QVBoxLayout(self)
        controls.setContentsMargins(0, 0, 0, 0)
        self.backend_host = host
        self.channel = channel
        self._build_connection()
        self.editor = QtWidgets.QWidget()
        controls.addWidget(self.editor)
        fields = QtWidgets.QFormLayout(self.editor)
        fields.setContentsMargins(0, 0, 0, 0)

        add = self.add
        add(fields, "dd.enabled", "Enable acquisition")
        self.window_buttons = {}
        for key, label in (("dd.range_window", "Range window"), ("dd.stft_window", "STFT window")):
            button = self.window_buttons[key] = QtWidgets.QPushButton(label, checkable=True)
            combo = self.inputs[key] = QtWidgets.QComboBox()
            combo.addItems(["Hamming", "Hann (Hanning)", "Blackman"])
            fields.addRow(button, combo)
            button.clicked.connect(lambda checked, k=key: self.edit_window(k))
            on_blur(combo, lambda k=key: self.edit_window(k))
        add(fields, "dd.track_strongest", "Track strongest target")
        add(fields, "dd.cancel_center", "Cancel center Doppler")
        self.inputs["dd.track_strongest"].setToolTip(
            "Follow the strongest detection or visible RD peak on the displayed channel. Include the target in the RD view and its Nyquist band."
        )
        self.inputs["dd.cancel_center"].setToolTip(
            "Shift the strongest peak in the selected gate to 0 Hz while keeping its amplitude. With tracking, follow the target gate. MTI acts before the shift."
        )
        self.tracking = QtWidgets.QLabel()
        self.tracking.setWordWrap(True)
        fields.addRow(self.tracking)
        add(fields, "dd.mode", "Mode", ["burst", "rolling"])
        add(fields, "dd.accelerator", "BS compute", ["auto", "cpu", "gpu"])
        add(fields, "dd.frontend_output", "Frontend input", ["range_gate", "csi"])
        add(fields, "dd.range_gate.bin", "Range bin", (0, 1000000))
        self.pick_gate = QtWidgets.QPushButton("Pick gate on RD")
        self.pick_gate.setCheckable(True)
        self.pick_gate.setToolTip(
            "With acquisition enabled, click once on the RD image to set a fixed delay and stop automatic tracking."
        )
        self.pick_gate.toggled.connect(
            lambda active: self.pick_gate.setText("Click RD image · Cancel" if active else "Pick gate on RD")
        )
        fields.addRow(self.pick_gate)
        add(fields, "dd.range_gate.bin_count", "Gate count", (1, 65))
        add(fields, "dd.mti.enabled", "MTI")
        add(fields, "dd.mti.domain", "MTI domain", ["range_gate", "csi"])
        add(fields, "dd.mti.cutoff_hz", "Cutoff (Hz)", (0.01, 100000))
        self.profiles = QtWidgets.QStackedWidget()
        fields.addRow(self.profiles)
        for mode in ["burst", "rolling"]:
            page = QtWidgets.QGroupBox(mode.title())
            self.profiles.addWidget(page)
            group = QtWidgets.QFormLayout(page)
            prefix = f"dd.{mode}."
            add(group, prefix + "symbol_stride", "Symbol stride", (1, 4096))
            if mode == "burst":
                add(group, prefix + "capture_duration_ms", "Span (ms)", (1, 60000))
                add(group, prefix + "period_ms", "Period (ms)", (1, 3600000))
                add(group, prefix + "trigger", "Trigger", ["auto", "single", "external"])
            else:
                add(group, prefix + "history_duration_ms", "History (ms)", (1, 60000))
                add(group, prefix + "refresh_interval_ms", "Refresh (ms)", (10, 5000))
            add(group, prefix + "stft.window_length", "Window", (4, 8192))
            add(group, prefix + "stft.hop_length", "Hop", (1, 8192))
            add(group, prefix + "stft.fft_size", "FFT size", (4, 8192))
        self.trigger = QtWidgets.QPushButton("Trigger burst")
        self.trigger.clicked.connect(lambda: self.apply("fire"))
        fields.addRow(self.trigger)
        self.recorder = IqPanel(self)
        self.summary = QtWidgets.QLabel("Connecting…")
        self.summary.setWordWrap(True)
        controls.insertWidget(0, self.summary)
        self.progress = QtWidgets.QProgressBar()
        controls.insertWidget(1, self.progress)
        save = QtWidgets.QPushButton("Save spectrum (.npz)…")
        save.clicked.connect(self.save)
        controls.addWidget(save)
        self.message = QtWidgets.QLabel()
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        controls.addWidget(self.message)
        self.delay = QtCore.QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.timeout.connect(self.apply)
        self.display_timer = QtCore.QTimer(self)
        self.display_timer.timeout.connect(self.display)
        self.display_timer.setInterval(20)

    def _build_connection(self):
        self.connection = CollapsibleSection("Capture connection", parent=self, collapsed=True)
        form = QtWidgets.QFormLayout()
        self.connection.content_layout().addLayout(form)
        self.host = QtWidgets.QLineEdit()
        self.host.setPlaceholderText(self.backend_host)
        self.host.setClearButtonEnabled(True)
        self.host.setToolTip(
            "Leave blank to follow the main backend. Set a separate host only for an external capture service."
        )
        self.port = QtWidgets.QSpinBox()
        self.port.setRange(1, 65534)
        self.port.setValue(19640)
        self.endpoint = QtWidgets.QLabel()
        self.endpoint.setWordWrap(True)
        connect = QtWidgets.QPushButton("Reconnect capture")
        connect.clicked.connect(self.connect_capture)
        self.host.returnPressed.connect(self.connect_capture)
        form.addRow("Host override", self.host)
        form.addRow("Base port", self.port)
        form.addRow(self.endpoint)
        form.addRow(connect)

    def save(self):
        if self.picture is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save spectrum", "spectrum.npz", "NumPy (*.npz)"
        )
        if path:
            np.savez(path, **vars(self.picture))

    def disconnect_capture(self):
        self.recorder.stop()
        self._disconnect_stream()

    def _disconnect_stream(self):
        self.pick_gate.setChecked(False)
        self.delay.stop()
        self.display_timer.stop()
        self.picture = None
        self.spectrum.emit(None)
        if self.client:
            self.client.requestInterruption()
            self.client.wait()
            self.client = None

    def connect_capture(self):
        self._disconnect_stream()
        self.message.clear()
        self.last_error = ""
        self.summary.setText("Connecting…")
        self.progress.reset()
        self.pending.clear()
        self.sending = self.track_busy = False
        self.reference = self.candidate = None
        self.next_track = 0
        self.tracking.clear()
        self.pick_gate.setChecked(False)
        self.editor.setEnabled(False)
        host = self.host.text().strip() or self.backend_host
        self.recorder.connect_endpoint(host, self.port.value())
        port = self.port.value() + 2 * self.channel
        if port > 65534:
            self.endpoint.setText("Channel port out of range")
            self.summary.setText("Channel port out of range")
            return
        self.endpoint.setText(f"CH{self.channel + 1} · {host} · Control {port} · Data {port + 1}")
        self.client = CaptureClient(host, port)
        self.client.status.connect(self.sync)
        self.client.notice.connect(self.notice)
        self.client.start()
        self.display_timer.start()

    def notice(self, text):
        if self.sender() is not self.client:
            return
        self.summary.setText("Disconnected")
        if self.picture is not None:
            self.picture = None
            self.spectrum.emit(None)
        self.message.setText(text)
        self.sending = self.track_busy = False
        self.reference = self.candidate = None
        self.next_track = 0
        self.tracking.clear()
        self.pick_gate.setChecked(False)
        self.editor.setEnabled(False)

    def sync(self, reply):
        if self.sender() is not self.client:
            return
        if reply["action"] == "track":
            self.track_busy = False
            if reply.get("rejected"):
                self.tracking.setText(reply["rejected"])
                self.reference = None
            return
        if reply["action"] != "get":
            self.reference = None
            self.sending = False
            self.last_error = reply.get("rejected", "")
        self.editor.setEnabled(True)
        if not self.pending and not self.sending:
            for key, item in self.inputs.items():
                if is_editing(item) and not isinstance(item, QtWidgets.QPushButton):
                    continue
                if key in self.window_buttons:
                    button = self.window_buttons[key]
                    value = reply["settings"]["dd"].get(key.split(".")[1])
                    button.setEnabled(value is not None)
                    item.setEnabled(value is not None)
                    button.setChecked(value != "rectangular")
                    if button.isChecked():
                        item.setCurrentIndex(
                            WINDOWS.index("hann" if value == "hanning" else value or "hamming")
                        )
                    continue
                if key in ("dd.track_strongest", "dd.cancel_center"):
                    item.setEnabled(key.split(".")[1] in reply["settings"]["dd"])
                    if not item.isEnabled():
                        with QtCore.QSignalBlocker(item):
                            item.setChecked(False)
                        continue
                val = nested(reply["settings"], key)
                with QtCore.QSignalBlocker(item):
                    if isinstance(item, QtWidgets.QComboBox):
                        item.setCurrentText(val)
                    elif isinstance(item, QtWidgets.QPushButton):
                        item.setChecked(val)
                    else:
                        if key == "dd.range_gate.bin":
                            item.setMaximum(reply["bins"] - 1)
                        item.setValue(val)
            self.profile()
        dd = reply["settings"]["dd"]
        if not dd["enabled"] and self.picture is not None:
            self.picture = None
            self.spectrum.emit(None)
        p = dd[dd["mode"]]
        fs = reply["symbol_rate"] / p["symbol_stride"]
        self.nyquist = fs / 2
        stft = p["stft"]
        state = "Active" if reply["armed"] else ("Waiting" if dd["enabled"] else "Off")
        self._show_field("dd.frontend_output", not reply["backend"])
        self.inputs["dd.accelerator"].setEnabled(reply.get("gpu_available", False))
        path = "BS STFT" if reply["backend"] else "Python STFT"
        if reply["armed"]:
            path += " · BS GPU" if reply.get("gpu_active") else " · BS CPU"
        self.summary.setText(
            f"{path} · {state} · Capture {reply['id']} · Revision {reply['epoch']}\n"
            f"{fs:,.1f} samples/s   |   ±{fs / 2:,.1f} Hz   |   Hop {1000 * stft['hop_length'] / fs:.3f} ms   |   FFT bin {fs / stft['fft_size']:.2f} Hz"
        )
        self.progress.setRange(0, reply["target"])
        self.progress.setValue(min(reply["target"], reply["samples"]))
        self.message.setText(
            self.last_error
            or reply["error"]
            or f"Drops {reply['dd_drops']} · Gaps {reply['gaps']} · Stream gaps {reply['network_gaps']}"
        )

    def _gate_for_delay(self, column, params, range_fft, step):
        """Map a displayed delay to the full-band grid used by DD capture."""
        stride = params.sensing_subcarrier_stride
        if stride <= 0:
            return None
        bins = self.inputs["dd.range_gate.bin"].maximum() + 1
        gate = round(float(column) * step * bins / (range_fft * stride))
        return gate if 0 <= gate < bins else None

    def pick_delay(self, channel, column, params, range_fft, step):
        """Commit a one-shot manual gate and tracking change in the same settings request."""
        if not self.pick_gate.isChecked() or not self.pick_gate.isEnabled() or channel != self.channel:
            return
        gate = self._gate_for_delay(column, params, range_fft, step)
        if gate is None:
            self.last_error = "Cannot map this delay to a capture gate. Check the subcarrier grid."
            self.message.setText(self.last_error)
            return
        self.pick_gate.setChecked(False)
        self.inputs["dd.track_strongest"].setChecked(False)
        self.inputs["dd.range_gate.bin"].setValue(gate)
        # A tracking update may already be in flight even when the spin box shows this gate.
        self.edit("dd.range_gate.bin", gate)

    def track_target(self, rd, clusters, detector, params, range_fft, step, to_hz):
        """Update the Doppler reference at a fixed or automatically tracked gate."""
        tracking = self.inputs["dd.track_strongest"].isChecked()
        if (
            not self.client
            or not self.editor.isEnabled()
            or self.pending
            or self.sending
            or self.track_busy
            or self.inputs["dd.range_gate.bin"].hasFocus()
            or not (tracking or self.inputs["dd.cancel_center"].isChecked())
            or not self.inputs["dd.enabled"].isChecked()
            or time.monotonic() < self.next_track
        ):
            return
        self.next_track = time.monotonic() + 0.05
        if params.sensing_subcarrier_stride <= 0:
            self.tracking.setText("Nonuniform delay grid · holding")
            return
        if not tracking:
            gate_input = self.inputs["dd.range_gate.bin"]
            gate = gate_input.value()
            col = round(
                gate * range_fft * params.sensing_subcarrier_stride / ((gate_input.maximum() + 1) * step)
            )
            if not 0 <= col < rd.shape[1]:
                self.tracking.setText("Gate outside RD view · holding")
                return
            # Fit only along Doppler. Neighboring delays may contain a stronger target.
            line = rd[:, col : col + 1]
            row = int(np.argmax(line))
            if not np.isfinite(line[row, 0]) or line[row, 0] == line.min():
                self.tracking.setText("No gate peak · holding")
                return
            d, _ = fit_rd_peak(line, row, 0)
        elif detector:
            if not clusters:
                self.tracking.setText("No detection · holding")
                return
            row, col = int(clusters[0]["peak_doppler_idx"]), int(clusters[0]["peak_range_idx"])
        else:
            row, col = np.unravel_index(np.argmax(rd), rd.shape)
            if not np.isfinite(rd[row, col]) or rd[row, col] == rd.min():
                self.tracking.setText("No RD peak · holding")
                return
        if tracking:
            d, r = fit_rd_peak(rd, row, col)
            gate = self._gate_for_delay(r, params, range_fft, step)
        hz = float(to_hz(d))
        if gate is None or not abs(hz) < self.nyquist:
            self.tracking.setText("Outside MD band · holding")
            return
        # Debounce gate changes to avoid restarting FFT overlap on a noisy peak.
        if tracking and self.reference and gate != self.reference[0] and gate != self.candidate:
            self.candidate = gate
            return
        self.candidate = None
        source = ("Target" if detector else "RD peak") if tracking else "Gate peak"
        self.tracking.setText(f"{source} · bin {gate} · {hz:+.1f} Hz")
        if self.reference and gate == self.reference[0] and abs(hz - self.reference[1]) < 0.5:
            return
        self.reference = gate, hz
        self.track_busy = True
        self.client.commands.put(dict(action="track", bin=gate, hz=hz))

    def profile(self):
        self.pick_gate.setEnabled(self.inputs["dd.enabled"].isChecked())
        if not self.inputs["dd.enabled"].isChecked():
            self.pick_gate.setChecked(False)
        tracking = self.inputs["dd.track_strongest"].isChecked()
        self.inputs["dd.range_gate.bin"].setEnabled(not tracking)
        show_reference = self.inputs["dd.enabled"].isChecked() and (
            tracking or self.inputs["dd.cancel_center"].isChecked()
        )
        self.tracking.setVisible(show_reference)
        if not show_reference:
            self.tracking.clear()
        burst = self.inputs["dd.mode"].currentText() == "burst"
        self.profiles.setCurrentIndex(0 if burst else 1)
        self.trigger.setVisible(burst)
        self.trigger.setEnabled(self.inputs["dd.enabled"].isChecked())
        self.progress.setVisible(burst)
        for key in ("dd.mti.cutoff_hz", "dd.mti.domain"):
            self._show_field(key, self.inputs["dd.mti.enabled"].isChecked())

    def edit_window(self, key):
        enabled = self.window_buttons[key].isChecked()
        self.edit(key, WINDOWS[self.inputs[key].currentIndex()] if enabled else "rectangular")

    def edit(self, key, value):
        self.profile()
        target = self.pending
        *parts, last = key.split(".")
        for part in parts:
            target = target.setdefault(part, {})
        target[last] = value
        self.delay.start(220)

    def apply(self, action="set"):
        self.delay.stop()
        self.client.commands.put({"action": action, "settings": self.pending})
        self.pending = {}
        self.sending = True

    def display(self):
        if not self.client:
            return
        try:
            pic = self.client.images.get_nowait()
        except queue.Empty:
            return
        self.picture = pic
        self.spectrum.emit(pic)


class MicroDopplerControls(QtWidgets.QWidget):
    """Render independent capture snapshots on the existing micro-Doppler axes."""

    picture_changed = QtCore.pyqtSignal()
    span_committed = QtCore.pyqtSignal(float)

    def __init__(self, plot, image, axes, host, channel):
        super().__init__()
        self.plot, self.image = plot, image
        self._rate = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        form = QtWidgets.QFormLayout()
        layout.addLayout(form)
        self.span = QtWidgets.QDoubleSpinBox()
        self.span.setRange(0, 1e7)
        self.span.setDecimals(2)
        self.span.setSpecialValueText("Auto")
        self.span.setKeyboardTracking(False)
        self.span.setSuffix(" Hz")
        form.addRow("Doppler view ±", self.span)
        self.band = QtWidgets.QLabel()
        self.band.setWordWrap(True)
        layout.addWidget(self.band)
        self.panel = CapturePanel(self, host, channel)
        layout.addWidget(self.panel)
        self.panel.spectrum.connect(self._display)
        on_blur(self.span, self._commit_span)
        self.span.valueChanged.connect(self._restore_span)

        self._span_hz = self.span.value()
        axes.micro_doppler.set_mapping(1.0)
        axes.time.set_mapping(1.0)
        plot.setLabel("bottom", "Time (s)")

    def _restore_span(self):
        if not is_editing(self.span):
            self._span_hz = self.span.value()
            self._update_limits()

    def _commit_span(self):
        self._span_hz = self.span.value()
        self._update_limits()
        self.span_committed.emit(self.span.value())

    @property
    def data(self):
        pic = self.panel.picture
        return None if pic is None else pic.db

    def follow(self, host, channel, *, reconnect=False):
        if not reconnect and host == self.panel.backend_host and channel == self.panel.channel:
            return
        self.panel.backend_host = host
        self.panel.host.setPlaceholderText(host)
        self.panel.channel = channel
        self.panel.connect_capture()

    def _update_limits(self):
        if not self._rate:
            return
        nyquist = self._rate / 2
        requested = self._span_hz or nyquist
        bound = min(requested, nyquist)
        self.plot.setLimits(yMin=-bound, yMax=bound)
        self.plot.setYRange(-bound, bound, padding=0)
        hint = " · Reduce symbol stride for wider bandwidth" if requested > nyquist else ""
        self.band.setText(f"View ±{bound:,.2f} Hz · Nyquist ±{nyquist:,.2f} Hz{hint}")

    def _display(self, pic):
        if pic is None:
            self._rate = None
            self.plot.enableAutoRange(axis="x")
            self.band.clear()
            self.image.clear()
        else:
            rows, cols = pic.db.shape
            self.image.setImage(pic.db, autoLevels=False)
            self.image.setRect(
                QtCore.QRectF(
                    pic.time_start - pic.time_step / 2,
                    -(rows // 2 + 0.5) * pic.frequency_step,
                    cols * pic.time_step,
                    rows * pic.frequency_step,
                )
            )
            rate = rows * pic.frequency_step
            if self._rate != rate:
                self._rate = rate
                self._update_limits()
        self.picture_changed.emit()
