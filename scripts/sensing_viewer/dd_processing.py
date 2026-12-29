"""Incremental time-frequency processing for an independent monostatic DD stream."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft, signal

from .windows import symmetric_window


@dataclass(frozen=True)
class Spectrum:
    db: np.ndarray
    time_start: float
    time_step: float
    frequency_step: float
    capture: int
    bin: int
    shift_hz: float = 0.0
    cancel_center: bool = False


class CaptureStream:
    """Carry SOS delays across continuous bursts. Keep FFT overlap within each burst."""

    def __init__(self):
        self.key = None
        self.gaps = 0
        self.complete = False
        self.dirty = False
        self.valid = False

    def _start(self, header):
        # Apply the same allocation limits as the BS before reserving rolling history.
        if not (
            1 <= header["hop"] <= header["window"] <= header["fft"] <= 8192
            and header["window"] <= header["target"] <= 2_000_000
            and header["target"] * header["fft"] <= 16_000_000 * header["hop"]
        ):
            raise ValueError("Invalid DD spectrum dimensions")
        # A continuous retune starts a new IQ window, but completed spectrum
        # columns still share the same rolling display grid on both paths.
        adjacent = (
            header.get("carry")
            and self.valid
            and self.key
            and self.expected == header["first"]
            and header["seq"] == 0
            and self.header["id"] + 1 == header["id"]
            and header["burst"] == self.header["burst"]
            and (not header["burst"] or all(self.header.get(k) == header.get(k) for k in ("bin", "gates")))
            and all(
                self.header.get(k) == header.get(k)
                for k in (
                    "channel",
                    "backend",
                    "stride",
                    "fs",
                    "n",
                    "bins",
                    "mti",
                    "cutoff",
                    "csi_mti",
                    "gate_filtered",
                    "gate_iq",
                    "range_window",
                )
            )
        )
        keep_history = (
            adjacent
            and not header["burst"]
            and all(
                self.header.get(k) == header.get(k)
                for k in ("target", "window", "hop", "fft", "cancel_center", "stft_window")
            )
        )
        carry = adjacent and not header["backend"] and header["mti"] and not header.get("gate_filtered")
        if carry:
            prior = self.delay
            old_left = 0 if self.header["csi_mti"] else self.left
        h = self.header = header
        self.key = (h["epoch"], h["id"])
        self.sequence = h["seq"]
        self.expected = self.origin = h["first"]
        # Even a partial burst must feed the filter so that the next one can be valid.
        self.continuous = bool(
            h["burst"] and not h["backend"] and h["mti"] and not h.get("gate_filtered") and "idle" in h
        )
        self.valid = not h["burst"] or self.sequence == 0 or self.continuous
        self.complete = self.dirty = False
        self.recovery = self.recovery if carry else 0
        self.count = 0
        self.tail = np.empty(0, np.complex64)
        if not keep_history:
            self.columns = self.cursor = 0
            self.max_columns = 1 + (h["target"] - h["window"]) // h["hop"]
            self.history = np.empty((self.max_columns, h["fft"]), np.float32)
        if h["backend"]:
            return
        self.range_win = symmetric_window(h["n"], h.get("range_window", "hamming")).astype(np.float32)
        self.win = symmetric_window(h["window"], h.get("stft_window", "hamming")).astype(np.float32)
        self.norm = self.range_win.sum() * self.win.sum()
        self.left = min(max(0, h["bin"] - h["gates"] // 2), h["bins"] - h["gates"])
        if h.get("gate_iq") and h["gate_start"] != self.left:
            raise ValueError("Inconsistent DD gate coordinates")
        if h["mti"] and not h.get("gate_filtered"):
            self.sos = signal.butter(4, h["cutoff"], "highpass", fs=h["fs"], output="sos")
            width = h["n"] if h["csi_mti"] else h["gates"]
            self.delay = np.zeros((2, 2, width), np.complex128)
            # The BS cannot mark warm-up for a late subscriber or a gap on the network.
            # Use the same slowest-pole decay threshold as the DD high-pass on the BS.
            if not carry and (h["seq"] or h.get("carry")):
                radius = np.sqrt(np.max(self.sos[:, 5]))
                self.recovery = int(np.ceil(np.log(1e-3) / np.log(radius)))
            if carry:
                left = 0 if h["csi_mti"] else self.left
                start = max(left, old_left)
                end = min(left + width, old_left + prior.shape[-1])
                if end > start:
                    self.delay[:, :, start - left : end - left] = prior[
                        :, :, start - old_left : end - old_left
                    ]

    def _filter(self, data):
        values, self.delay = signal.sosfilt(self.sos, data, axis=0, zi=self.delay)
        return values.astype(np.complex64)

    def _frontend(self, h, payload):
        if h.get("gate_iq"):
            gates = np.frombuffer(payload, np.complex64).reshape(h["rows"], h["gates"])
        else:
            csi = np.frombuffer(payload, np.complex64).reshape(h["rows"], h["n"])
            if h["mti"] and h["csi_mti"]:
                csi = self._filter(csi)
            ranges = fft.ifft(csi * self.range_win, n=h["bins"], axis=1, norm="forward", overwrite_x=True)
            gates = ranges[:, self.left : self.left + h["gates"]]
        if h["mti"] and not h["csi_mti"] and not h.get("gate_filtered"):
            gates = self._filter(gates)
        skip = max(h["skip"], min(self.recovery, h["rows"]))
        self.recovery = max(0, self.recovery - h["rows"])
        if skip == h["rows"]:
            return None
        series = np.concatenate((self.tail, gates[skip:, h["bin"] - self.left]))
        if len(series) < h["window"]:
            self.tail = series
            return None
        windows = np.lib.stride_tricks.sliding_window_view(series, h["window"])[:: h["hop"]]
        self.tail = series[len(windows) * h["hop"] :].copy()
        weighted = windows * self.win
        if h.get("cancel_center"):
            hz = h.get("shift_hz", 0)
            if hz:
                weighted *= np.exp(-2j * np.pi * hz / h["fs"] * np.arange(h["window"])).astype(np.complex64)
        spectrum = fft.fftshift(fft.fft(weighted, n=h["fft"], axis=1), axes=1)
        return 20 * np.log10(np.abs(spectrum) / self.norm + 1e-12)

    def ingest(self, h, payload):
        if h["version"] != 1:
            raise ValueError("Unsupported capture version")
        if self.key != (h["epoch"], h["id"]):
            if (
                self.key
                and self.header["burst"]
                and h["epoch"] == self.header["epoch"]
                and not self.header["done"]
                and not self.complete
                and self.valid
                and self.count
            ):
                self.gaps += 1
            self._start(h)
            if not self.valid:
                self.gaps += 1
        if not self.valid or self.complete:
            return
        if h["seq"] != self.sequence or h["first"] != self.expected:
            self.gaps += 1
            if h["burst"] and not self.continuous:
                self.valid = False
                return
            self._start(h)
        self.header = h
        self.sequence += 1
        self.expected = h["first"] + h["rows"] * h["stride"]
        self.count += h["rows"] - h["skip"]
        if h["backend"]:
            cols = np.frombuffer(payload, np.float32).reshape(-1, h["fft"])
        else:
            cols = self._frontend(h, payload)
        if cols is not None and len(cols):
            # A ring avoids walking thousands of Python objects on every rolling refresh.
            cols = cols[-self.max_columns :]
            first = min(len(cols), self.max_columns - self.cursor)
            self.history[self.cursor : self.cursor + first] = cols[:first]
            self.history[: len(cols) - first] = cols[first:]
            self.cursor = (self.cursor + len(cols)) % self.max_columns
            self.columns = min(self.columns + len(cols), self.max_columns)
            self.dirty = True
        if h["done"]:
            self.complete = self.count == h["target"] and self.columns == self.max_columns
            if not self.complete:
                self.gaps += 1
                self.valid = self.continuous

    def snapshot(self):
        if not self.valid or not self.dirty or (self.header["burst"] and not self.complete):
            return None
        h = self.header
        self.dirty = False
        dt = h["hop"] / h["fs"]
        # Window-center timestamps for bursts. Rolling shows time relative to the last column.
        start = (h["window"] - 1) / (2 * h["fs"]) if h["burst"] else -(self.columns - 1) * dt
        # The GUI owns a stable snapshot while the worker writes the next column.
        if self.columns < self.max_columns or not self.cursor:
            data = self.history[: self.columns].copy()
        else:
            data = np.concatenate((self.history[self.cursor :], self.history[: self.cursor]))
        return Spectrum(
            data.T,
            start,
            dt,
            h["fs"] / h["fft"],
            h["id"],
            h["bin"],
            h.get("shift_hz", 0),
            bool(h.get("cancel_center")),
        )
