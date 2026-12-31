"""IQ recording controls independent of the displayed spectrum and its subscription."""

from __future__ import annotations

import queue
import time

import yaml
import zmq
from PyQt6 import QtCore, QtWidgets

from sensing_runtime_protocol import make_tcp_endpoint
from viewer_panel_utils import CollapsibleSection
from .capture_fields import CaptureFields
from .parameter_edit import is_editing


class IqClient(QtCore.QThread):
    """Use control sockets only. All channels in a batch share one timeout."""

    result = QtCore.pyqtSignal(int, object)

    def __init__(self, host, port):
        super().__init__()
        self.host, self.port = host, port
        self.commands = queue.SimpleQueue()

    def request(self, ids, command):
        ctx = zmq.Context.instance()
        poller = zmq.Poller()
        sockets = {}
        replies = {}
        try:
            for channel in ids:
                port = self.port + 2 * channel
                if port > 65534:
                    replies[channel] = {"error": "Channel port out of range"}
                    continue
                sock = ctx.socket(zmq.REQ)
                sockets[sock] = channel
                sock.connect(make_tcp_endpoint(self.host, port))
                sock.send_json(command)
                poller.register(sock, zmq.POLLIN)
            deadline = time.monotonic() + 1
            while (
                len(replies) < len(ids) and time.monotonic() < deadline and not self.isInterruptionRequested()
            ):
                for sock, _ in poller.poll(40):
                    poller.unregister(sock)
                    reply = yaml.safe_load(sock.recv())
                    if not isinstance(reply, dict) or not isinstance(reply.get("iq_recording"), dict):
                        reply = {"error": "Invalid IQ control reply"}
                    replies[sockets[sock]] = reply
        except (zmq.ZMQError, yaml.YAMLError, ValueError) as exc:
            for channel in ids:
                replies.setdefault(channel, {"error": str(exc)})
        finally:
            for sock in sockets:
                sock.close(0)
        return {i: replies.get(i, {"error": "No reply"}) for i in ids}

    def run(self):
        while not self.isInterruptionRequested():
            task = self.commands.get()
            if task is None:
                return
            revision, ids, command = task
            self.result.emit(revision, self.request(ids, command))


class IqPanel(CollapsibleSection, CaptureFields):
    """Bind edits and triggers to an explicit selection of logical BS channels."""

    def __init__(self, parent):
        super().__init__("IQ Recorder", parent=parent, collapsed=True)
        self.client = None
        self.inputs = {}
        self.channels = []
        self.pending = {}
        self.revision = 0
        self.active = {}
        self.last_error = ""
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)
        self.delay = QtCore.QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.timeout.connect(self.apply)
        self.recording_indicator = QtWidgets.QLabel(self)
        self.recording_indicator.hide()
        self.selector = QtWidgets.QWidget()
        selector = QtWidgets.QVBoxLayout(self.selector)
        selector.setContentsMargins(0, 0, 0, 0)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Recording channels"))
        bar.addStretch()
        for name, select in (("All", True), ("Clear", False)):
            btn = QtWidgets.QPushButton(name)
            btn.clicked.connect(lambda _, checked=select: self.select_all(checked))
            bar.addWidget(btn)
        selector.addLayout(bar)
        self.grid = QtWidgets.QGridLayout()
        selector.addLayout(self.grid)
        self.content_layout().addWidget(self.selector)
        self.selector.setToolTip(
            "Edits apply to the selected channels. Changing this selection or the displayed channel leaves running recordings unchanged."
        )
        self.iq_status = QtWidgets.QLabel("Connecting…")
        self.iq_status.setWordWrap(True)
        self.content_layout().addWidget(self.iq_status)
        self.iq_editor = QtWidgets.QWidget()
        self.content_layout().addWidget(self.iq_editor)
        iq = QtWidgets.QFormLayout(self.iq_editor)
        iq.setContentsMargins(0, 0, 0, 0)
        self.copy_settings = QtWidgets.QPushButton()
        self.copy_settings.clicked.connect(self.copy_profile)
        iq.addRow(self.copy_settings)
        add = self.add
        add(iq, "iq_recording.enabled", "Enable recording")
        self.enable_remaining = QtWidgets.QPushButton("Enable remaining selected channels")
        self.enable_remaining.clicked.connect(lambda: self.edit("iq_recording.enabled", True))
        self.enable_remaining.hide()
        iq.addRow(self.enable_remaining)
        add(iq, "iq_recording.mode", "Mode", ["continuous", "single", "triggered", "periodic"])
        add(iq, "iq_recording.duration_ms", "Duration (ms)", (1, 3600000))
        add(iq, "iq_recording.period_ms", "Period (ms)", (1, 86400000))
        self.iq_points = {
            "rd_rx": "RX after CP removal",
            "rd_csi": "Calibrated CSI",
            "rd_mti": "CSI after MTI",
            "rd_range": "Range IQ (backend FFT)",
            "rd_map": "Complex map (backend FFT)",
            "dd_rx": "RX after CP removal (every symbol)",
            "dd_tx": "TX Reference (frequency domain, every symbol)",
            "dd_csi": "Unfiltered CSI",
            "dd_range": "Full range IQ",
            "dd_gate": "Range gate IQ before MTI",
            "dd_mti": "Range gate IQ after MTI",
        }
        for prefix, title in (("rd_", "Delay-Doppler"), ("dd_", "Micro-Doppler")):
            points = QtWidgets.QGroupBox(title)
            rows = QtWidgets.QFormLayout(points)
            iq.addRow(points)
            for key, label in self.iq_points.items():
                if key.startswith(prefix):
                    add(rows, "iq_recording." + key, label)
        self.inputs["iq_recording.dd_gate"].setToolTip(
            "Record complex IQ for all selected micro-Doppler range bins before clutter filtering."
        )
        self.inputs["iq_recording.dd_mti"].setToolTip(
            "Record complex IQ for all selected range bins after MTI, before Doppler compensation and STFT. Requires micro-Doppler acquisition and MTI."
        )
        hint = QtWidgets.QLabel(
            "DD RX and TX Reference record every symbol independently of micro-Doppler acquisition. Other DD points follow acquisition. Wait for Complete before copying a triggered file."
        )
        hint.setWordWrap(True)
        iq.addRow(hint)
        self.fire_iq = QtWidgets.QPushButton("Trigger IQ recording")
        self.fire_iq.clicked.connect(self.trigger)
        iq.addRow(self.fire_iq)
        self.group_symbol = QtWidgets.QLineEdit()
        self.group_symbol.setPlaceholderText("Auto (+50 ms or more)")
        self.group_clock = QtWidgets.QLabel()
        self.group_button = QtWidgets.QPushButton("Start IQ group")
        self.group_button.clicked.connect(self.start_group)
        self.group_button.setToolTip(
            "Configure each channel first. Restarts the selected recordings at one frame boundary."
        )
        self.group_section = CollapsibleSection("Synchronized IQ trigger", collapsed=True)
        iq.addRow(self.group_section)
        group = QtWidgets.QFormLayout()
        self.group_section.content_layout().addLayout(group)
        group.addRow("Start symbol", self.group_symbol)
        group.addRow(self.group_clock)
        group.addRow(self.group_button)
        self.file_list = QtWidgets.QPlainTextEdit()
        self.file_list.setReadOnly(True)
        self.file_list.setMaximumHeight(110)
        iq.addRow(self.file_list)

        self.iq_editor.setEnabled(False)
        self.copy_settings.hide()
        self.set_channel_count(1)

    @property
    def selected(self):
        return tuple(i for i, button in enumerate(self.channels) if button.isChecked())

    def set_channel_count(self, count):
        count = max(0, min(count, 64))
        if len(self.channels) == count:
            return
        for button in self.channels[count:]:
            self.grid.removeWidget(button)
            button.hide()
            button.deleteLater()
        del self.channels[count:]
        for i in range(len(self.channels), count):
            button = QtWidgets.QPushButton(f"CH{i + 1}", checkable=True)
            button.setChecked(i == 0)
            button.clicked.connect(self.selection_changed)
            self.channels.append(button)
            self.grid.addWidget(button, i // 4, i % 4)
        self.active = {i: v for i, v in self.active.items() if i < count}
        self.selection_changed()

    def select_all(self, checked):
        for button in self.channels:
            button.setChecked(checked)
        self.selection_changed()

    def selection_changed(self):
        self.timer.stop()
        self.delay.stop()
        self.pending.clear()
        self.selector.setEnabled(True)
        self.revision += 1
        self.last_error = ""
        self.iq_editor.setEnabled(False)
        self.file_list.clear()
        self.file_list.hide()
        self.group_clock.clear()
        self.iq_status.setText("Reading selected channels…" if self.selected else "Select recording channels")
        self.refresh()

    def connect_endpoint(self, host, port):
        if self.client and (self.client.host, self.client.port) == (host, port):
            return
        self.stop()
        self.active.clear()
        self.recording_indicator.hide()
        self.client = IqClient(host, port)
        self.client.result.connect(self.sync)
        self.client.start()
        self.selection_changed()

    def unavailable(self, reason):
        self.stop()
        self.active.clear()
        self.recording_indicator.hide()
        self.selection_changed()
        self.iq_status.setText(reason)

    def stop(self):
        self.timer.stop()
        self.delay.stop()
        if self.client:
            self.client.requestInterruption()
            self.client.commands.put(None)
            self.client.wait()
            self.client = None

    def refresh(self):
        ids = tuple(sorted(set(self.selected).union(self.active)))
        if self.client and ids:
            self.client.commands.put((self.revision, ids, {"action": "get"}))

    def submit(self, command):
        ids = self.selected
        if not ids or not self.client:
            return
        self.timer.stop()
        self.revision += 1
        self.last_error = ""
        if command["action"] != "set":
            self.iq_editor.setEnabled(False)
        self.selector.setEnabled(False)
        self.iq_status.setText("Applying…")
        # The BS coordinates the whole group through one member.
        targets = ids[:1] if command["action"] == "start_iq_group" else ids
        self.client.commands.put((self.revision, targets, command))

    def edit(self, key, value):
        self.timer.stop()
        self.revision += 1
        self.selector.setEnabled(False)
        self.copy_settings.setEnabled(False)
        self.enable_remaining.setEnabled(False)
        self.fire_iq.setEnabled(False)
        self.group_button.setEnabled(False)
        self.pending[key.split(".")[-1]] = value
        self.delay.start(180)
        self.update_mode()

    def update_mode(self):
        mode = self.inputs["iq_recording.mode"].currentText()
        self._show_field("iq_recording.duration_ms", mode != "continuous")
        self._show_field("iq_recording.period_ms", mode == "periodic")
        self.fire_iq.setVisible(mode == "triggered")

    def apply(self):
        patch, self.pending = self.pending, {}
        self.submit({"action": "set", "settings": {"iq_recording": patch}})

    def copy_profile(self):
        self.submit({"action": "set", "settings": {"iq_recording": self.profile_values}})

    def trigger(self):
        if len(self.selected) > 1:
            self.start_group()
        else:
            self.submit({"action": "trigger_iq"})

    def start_group(self):
        try:
            symbol = int(self.group_symbol.text().strip() or 0)
            if not 0 <= symbol < 2**64:
                raise ValueError
        except ValueError:
            self.last_error = "Enter a nonnegative start symbol."
            self.iq_status.setText(self.last_error)
            return
        self.submit({"action": "start_iq_group", "channels": list(self.selected), "symbol": symbol})

    def sync(self, revision, replies):
        if self.sender() is not self.client or revision != self.revision:
            return
        self.selector.setEnabled(True)
        ids = self.selected
        errors = []
        states = []
        paths = []
        for i, r in replies.items():
            tag = f"CH{i + 1}"
            if "iq_recording" not in r:
                if i in self.active:
                    self.active[i] = f"{tag} unavailable"
                errors.append(f"{tag} · {r['error']}")
                continue
            if r.get("rejected"):
                self.last_error += f"{tag} · {r['rejected']}\n"
            # YAML 1.1 parses an unquoted off as False.
            state = str(r.get("iq_state") or "off").capitalize()

            if r["iq_recording"]["enabled"]:
                self.active[i] = f"{tag} {state}"
            else:
                self.active.pop(i, None)
            if i not in ids:
                continue
            states.append(f"{tag} · {state} · Drops {r.get('iq_drops', 0)}")
            if r.get("iq_error"):
                errors.append(f"{tag} · {r['iq_error']}")
            paths.extend(f"{tag} · {path}" for path in r.get("files", {}).values())
        self.recording_indicator.setWordWrap(True)
        self.recording_indicator.setText("IQ Recorder · " + " · ".join(self.active.values()))
        self.recording_indicator.setVisible(bool(self.active))
        self.iq_status.setText("\n".join(filter(None, [self.last_error.strip(), *errors, *states])))
        self.timer.start(500)
        if not ids:
            self.iq_status.setText("Select recording channels")
            return
        if not set(ids).issubset(replies):
            self.timer.start(0)
            return
        replies = {i: replies[i] for i in ids}
        if any("iq_recording" not in r for r in replies.values()):
            self.iq_editor.setEnabled(False)
            return
        self.iq_editor.setEnabled(True)
        text = "\n".join(paths)
        if self.file_list.toPlainText() != text:
            self.file_list.setPlainText(text)
            self.file_list.setVisible(bool(text))
        self.group_clock.setText(
            "\n".join(
                f"CH{i + 1} · Now {r.get('iq_now_symbol', '–')} · Start {r.get('iq_trigger_symbol', '–')}"
                for i, r in replies.items()
            )
        )
        configs = [r["iq_recording"] for r in replies.values()]
        first = configs[0]
        self.profile_values = {k: v for k, v in first.items() if k != "enabled"}
        mixed = any(any(c.get(k) != v for k, v in self.profile_values.items()) for c in configs[1:])
        self.enable_remaining.setEnabled(True)
        self.enable_remaining.setVisible(
            any(c["enabled"] for c in configs) and not all(c["enabled"] for c in configs)
        )
        self.copy_settings.setEnabled(True)
        self.copy_settings.setVisible(mixed)
        self.copy_settings.setText(f"Copy CH{ids[0] + 1} settings to selection (except enable)")
        if mixed:
            self.iq_status.setText(self.iq_status.text() + f"\nDifferent settings · showing CH{ids[0] + 1}")
        for key, item in self.inputs.items():
            name = key.split(".")[-1]
            value = first[name]
            with QtCore.QSignalBlocker(item):
                if isinstance(item, QtWidgets.QPushButton):
                    if name == "enabled":
                        value = any(c["enabled"] for c in configs)
                        item.setText(
                            "Stop selected recordings"
                            if value and not all(c["enabled"] for c in configs)
                            else "Enable recording"
                        )
                    item.setChecked(value)
                elif not is_editing(item):
                    if isinstance(item, QtWidgets.QComboBox):
                        item.setCurrentText(value)
                    else:
                        item.setValue(value)
        self.update_mode()
        ready = all(c["enabled"] for c in configs)
        self.fire_iq.setText("Trigger selected channels together" if len(ids) > 1 else "Trigger IQ recording")
        self.fire_iq.setEnabled(ready and all(c["mode"] == "triggered" for c in configs))
        self.group_button.setEnabled(ready and all("iq_frame_symbols" in r for r in replies.values()))
