#!/usr/bin/env python3
"""Live constellation, channel magnitude and power delay profile.

Run python scripts/plot_rx_monitor.py --config build/UE.yaml for the usual
independent complex64 streams. With --paired-port use one multipart message
(metadata, channel, equalized symbol) per snapshot. Both arrays are in native
FFT order. The metadata is opaque and never supplies the displayed metrics.

EVM and MER use nearest constellation decisions without fitting a gain or phase.
Use --exclude-bins for nulls, guards or other non-payload bins in the selected
symbol. Mixed constellations require a mask for the chosen modulation.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets
import zmq

if __package__:
    from .rx_viewer_config import load_rx_config
    from .qt_debug_plot_common import make_sub_socket, normalize_endpoint
else:
    from rx_viewer_config import load_rx_config
    from qt_debug_plot_common import make_sub_socket, normalize_endpoint


SCHEMES = ("BPSK", "QPSK", "8PSK", "16QAM", "32QAM", "64QAM")
TEAL, BLUE, AMBER = "#4adccc", "#80bcff", "#ffc17b"
BACKGROUND = "#101e2e"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config", type=Path, help="Read sampling, FFT, pilots, modulation and ports from YAML"
    )
    parser.add_argument("--symbol", type=int, help="Zero-based symbol for a time-varying resource map")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--paired-port", type=int)
    parser.add_argument("--channel-port", type=int)
    parser.add_argument("--constellation-port", type=int)
    parser.add_argument("--sample-rate", type=float, help="Hz. Without a rate, axes use bins and samples.")
    parser.add_argument("--modulation", type=str.upper, choices=SCHEMES)
    parser.add_argument("--pilots", type=int, nargs="*", help="Comb pilot indices in natural FFT order")
    parser.add_argument("--exclude-bins", type=int, nargs="*", default=[])
    args = parser.parse_args(argv)
    try:
        cfg = load_rx_config(args.config, args.symbol)
        args.size = cfg.size if cfg else None
        if cfg and args.sample_rate is None:
            args.sample_rate = cfg.sample_rate
        if args.sample_rate is not None and not (0 < args.sample_rate < math.inf):
            raise ValueError("Expected a positive, finite sample rate")
        args.modulation = args.modulation or (cfg.modulation if cfg else "QPSK")
        if args.modulation not in SCHEMES:
            raise ValueError("Unsupported modulation")
        if args.pilots is None:
            args.pilots = list(cfg.pilots) if cfg else []
        if cfg:
            args.exclude_bins.extend(set(cfg.excluded) - set(args.pilots))
        if any(k < 0 or (args.size is not None and k >= args.size) for k in args.pilots + args.exclude_bins):
            raise ValueError("Subcarrier index outside the FFT")
        ports = {}
        if args.paired_port is not None:
            if args.channel_port is not None or args.constellation_port is not None:
                raise ValueError("Choose paired or independent inputs")
            ports["pair"] = args.paired_port
        else:
            for kind, default in (("channel", 12348), ("constellation", 12346)):
                key = kind + "_port"
                port = getattr(args, key)
                if cfg:
                    default = cfg.ports.get(kind, default)
                ports[kind] = default if port is None else port
        args.endpoints = {kind: normalize_endpoint(args.host, port)[0] for kind, port in ports.items()}
        if len(set(args.endpoints.values())) != len(ports):
            raise ValueError("Independent inputs require different ports")
    except ValueError as error:
        parser.error(str(error))
    return args


def reference_points(scheme: str) -> np.ndarray:
    """Unit energy on average, including rectangular 8 by 4 QAM."""
    if scheme == "8PSK":
        return np.exp(1j * np.arange(8) * np.pi / 4)
    bits = SCHEMES.index(scheme) + 1
    ni, nq = 1 << ((bits + 1) // 2), 1 << (bits // 2)
    i = np.arange(1 - ni, ni, 2)
    q = np.arange(1 - nq, nq, 2)
    return (i[:, None] + 1j * q).ravel() / np.sqrt((ni**2 + nq**2 - 2) / 3)


def decision_metrics(data: np.ndarray, points: np.ndarray) -> tuple[float, float] | None:
    """Decision-directed RMS EVM in percent and MER in dB over payload bins."""
    if not data.size or not np.any(data):
        return None
    nearest = points[np.abs(data[:, None] - points).argmin(axis=1)]
    ratio = np.linalg.norm(data - nearest) / np.linalg.norm(nearest)
    return 100 * ratio, -20 * math.log10(ratio) if ratio else math.inf


def channel_traces(channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centered magnitude relative to unity and delay power relative to its maximum."""
    magnitude = 20 * np.log10(np.maximum(np.abs(np.fft.fftshift(channel)), 1e-10))
    power = np.abs(np.fft.fftshift(np.fft.ifft(channel))) ** 2
    if power.max() > 0:
        power /= power.max()
    return magnitude, 10 * np.log10(np.maximum(power, 1e-12))


def decode_snapshot(parts: list[bytes], paired: bool, size: int | None) -> tuple[np.ndarray, ...] | None:
    if len(parts) != (3 if paired else 1):
        return None
    payloads = parts[1:] if paired else parts
    count, remainder = divmod(len(payloads[0]), np.dtype(np.complex64).itemsize)
    if remainder or count < 2 or (size is not None and count != size):
        return None
    if any(len(p) != len(payloads[0]) for p in payloads):
        return None
    arrays = tuple(np.frombuffer(p, np.complex64) for p in payloads)
    return arrays if all(np.isfinite(a).all() for a in arrays) else None


def label(text: str, color: str = "#e7f1ff", size: int = 14) -> QtWidgets.QLabel:
    widget = QtWidgets.QLabel(text)
    widget.setStyleSheet(f"font-size: {size}px; color: {color}; font-weight: 550")
    return widget


def chart(
    parent: QtWidgets.QBoxLayout, title: str, x: str, y: str
) -> tuple[pg.PlotWidget, QtWidgets.QHBoxLayout]:
    box = QtWidgets.QFrame()
    box.setObjectName("chart")
    parent.addWidget(box, 1)
    layout = QtWidgets.QVBoxLayout(box)
    layout.setContentsMargins(16, 12, 16, 12)
    header = QtWidgets.QHBoxLayout()
    header.setSpacing(16)
    header.addWidget(label(title, size=19))
    header.addStretch()
    layout.addLayout(header)
    plot = pg.PlotWidget(background=BACKGROUND)
    plot.hideButtons()
    plot.setMenuEnabled(False)
    plot.setMouseEnabled(x=False, y=False)
    plot.showGrid(x=True, y=True, alpha=0.22)
    plot.setLabel("left", y)
    plot.setLabel("bottom", x)
    for side in ("bottom", "left"):
        axis = plot.getAxis(side)
        axis.setPen("#38516c")
        axis.setTextPen("#a0b5cd")
        axis.enableAutoSIPrefix(False)
    layout.addWidget(plot, 1)
    return plot, header


class RxMonitor(QtWidgets.QWidget):
    def __init__(self, args: argparse.Namespace):
        super().__init__()
        self.args = args
        self.points = reference_points(args.modulation)
        self.inputs = {name: make_sub_socket(ep, conflate=True) for name, ep in args.endpoints.items()}
        self.last: dict[str, float] = {}
        self.fft_size = args.size
        self.sample_rate = args.sample_rate
        self.pilots = np.setdiff1d(np.asarray(args.pilots, dtype=int), args.exclude_bins)
        self.data_bins = None
        self.zoom = True
        self.span = 0.0
        self.setWindowTitle("接收监视")
        self.setStyleSheet("""
            QWidget {background:#091320;color:#e7f1ff;}
            QFrame#chart {background:#101e2e;border:1px solid #213750;border-radius:12px;}
            QLabel {background:transparent;border:none;}
            QPushButton {color:#d5e8f8;background:#192d43;border:1px solid #35516b;
                         border-radius:6px;padding:5px 12px;font-size:14px;}
            QPushButton:hover {background:#264665;}
        """)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)
        left, right = QtWidgets.QVBoxLayout(), QtWidgets.QVBoxLayout()
        layout.addLayout(left, 10)
        layout.addLayout(right, 12)
        right.setSpacing(14)
        self.iq, header = chart(left, "均衡星座图", "同相分量 I", "正交分量 Q")
        header.addWidget(label("●  数据", TEAL))
        if self.pilots.size:
            header.addWidget(label("×  导频", AMBER))
        self.pause = QtWidgets.QPushButton("暂停")
        self.pause.setCheckable(True)
        self.pause.setEnabled(False)
        self.pause.toggled.connect(self.on_pause)
        header.addWidget(self.pause)
        metrics = QtWidgets.QHBoxLayout()
        self.evm = label("EVM   —", TEAL, 22)
        self.mer = label("MER   —", BLUE, 22)
        metrics.addStretch()
        metrics.addWidget(self.evm)
        metrics.addSpacing(34)
        metrics.addWidget(self.mer)
        metrics.addStretch()
        self.iq.parentWidget().layout().insertLayout(1, metrics)
        self.iq.setAspectLocked(True)
        self.iq.addLine(x=0, pen="#38516c")
        self.iq.addLine(y=0, pen="#38516c")
        self.data = pg.ScatterPlotItem(size=6, pen=None, brush=pg.mkBrush(74, 220, 204, 155))
        self.pilot = pg.ScatterPlotItem(size=10, symbol="x", pen=pg.mkPen(AMBER, width=1.5), brush=AMBER)
        self.iq.addItem(self.data)
        self.iq.addItem(self.pilot)
        self.mag, _ = chart(
            right, "信道幅度", "相对中心频率 (MHz)" if self.sample_rate else "子载波", "幅度 (dB)"
        )
        self.response = self.mag.plot(pen=pg.mkPen(BLUE, width=1.6))
        self.pdp, header = chart(
            right,
            "时延功率谱",
            "相对时延 (μs)" if self.sample_rate else "相对时延 (采样点)",
            "相对功率 (dB)",
        )
        self.peak = label("峰值时延   —", TEAL)
        header.addWidget(self.peak)
        self.toggle = QtWidgets.QPushButton("全范围")
        self.toggle.clicked.connect(self.toggle_delay)
        header.addWidget(self.toggle)
        self.profile = self.pdp.plot(
            pen=pg.mkPen(TEAL, width=1.6), fillLevel=-80, brush=pg.mkBrush(74, 220, 204, 25)
        )
        self.marker = pg.ScatterPlotItem(size=8, brush=AMBER, pen=None)
        self.pdp.addItem(self.marker)
        self.pdp.setYRange(-80, 5, padding=0)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(30)
        screen = self.screen().availableGeometry()
        self.resize(min(1460, screen.width()), min(830, screen.height()))
        self.move(screen.center() - self.rect().center())

    def on_pause(self, paused: bool) -> None:
        self.pause.setText("继续" if paused else "暂停")

    def toggle_delay(self) -> None:
        self.zoom = not self.zoom
        self.toggle.setText("全范围" if self.zoom else "局部")
        if self.fft_size is not None and self.profile.xData is not None:
            self.set_delay_range()

    def set_delay_range(self) -> None:
        limit = self.fft_size * self.step / 2
        if self.zoom:
            limit = min(limit, max(1 if self.sample_rate else 64, abs(self.peak_time) + 4 * self.step))
        self.pdp.setXRange(-limit, limit, padding=0)

    def set_channel(self, channel: np.ndarray) -> None:
        mag, pdp = channel_traces(channel)
        n = channel.size
        axis = np.arange(n) - n // 2
        self.response.setData(axis * (self.sample_rate / n / 1e6 if self.sample_rate else 1), mag)
        self.step = 1e6 / self.sample_rate if self.sample_rate else 1
        self.profile.setData(axis * self.step, pdp)
        self.peak_time = axis[pdp.argmax()] * self.step if np.any(channel) else 0
        self.set_delay_range()
        if np.any(channel):
            duration = f"{self.peak_time * 1000:+.2f} ns" if self.sample_rate else f"{self.peak_time:+.0f} 点"
            self.peak.setText("峰值时延   " + duration)
            self.marker.setData([self.peak_time], [0])
        else:
            self.peak.setText("峰值时延   —")
            self.marker.clear()

    def set_constellation(self, symbol: np.ndarray) -> None:
        if self.data_bins is None:
            self.data_bins = np.setdiff1d(np.arange(symbol.size), self.args.pilots + self.args.exclude_bins)
        data = symbol[self.data_bins]
        pilots = symbol[self.pilots]
        self.data.setData(data.real, data.imag)
        self.pilot.setData(pilots.real, pilots.imag)
        metrics = decision_metrics(data, self.points)
        if metrics is None:
            self.evm.setText("EVM   —")
            self.mer.setText("MER   —")
            return
        evm, mer = metrics
        self.evm.setText(f"EVM   {evm:.2f}%")
        self.mer.setText(f"MER   {mer:.2f} dB")
        span = max(0.05, float(np.sqrt(np.mean(np.abs(data) ** 2))) * 1.55)
        if span > 1.35 * self.span or span < 0.65 * self.span:
            self.span = span
            self.iq.setRange(xRange=(-span, span), yRange=(-span, span), padding=0)

    def poll(self) -> None:
        now = time.monotonic()
        for kind, sock in self.inputs.items():
            latest = None
            for _ in range(32):
                try:
                    latest = sock.recv_multipart(zmq.NOBLOCK)
                except zmq.Again:
                    break
            if self.pause.isChecked():
                continue
            arrays = decode_snapshot(latest, kind == "pair", self.fft_size) if latest else None
            if arrays is not None:
                if self.fft_size is None:
                    if max(self.args.pilots + self.args.exclude_bins, default=-1) >= arrays[0].size:
                        continue
                    self.fft_size = arrays[0].size
                if kind != "constellation":
                    self.set_channel(arrays[0])
                if kind != "channel":
                    self.set_constellation(arrays[-1])
                self.last[kind] = now
                self.pause.setEnabled(True)
            elif kind in self.last and now - self.last[kind] > 2:
                del self.last[kind]
                if kind != "constellation":
                    self.response.clear()
                    self.profile.clear()
                    self.marker.clear()
                    self.peak.setText("峰值时延   —")
                if kind != "channel":
                    self.data.clear()
                    self.pilot.clear()
                    self.evm.setText("EVM   —")
                    self.mer.setText("MER   —")

    def closeEvent(self, event) -> None:  # noqa: N802
        self.timer.stop()
        for sock in self.inputs.values():
            sock.close(0)
        super().closeEvent(event)


def main() -> None:
    args = parse_args()
    app = QtWidgets.QApplication([])
    app.setStyle("Fusion")
    app.setFont(QtGui.QFont("Noto Sans CJK SC", 11))
    window = RxMonitor(args)
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
