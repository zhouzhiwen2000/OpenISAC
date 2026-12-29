from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from config_web_editor import ConfigEditorApp
from sensing_viewer.dd_processing import CaptureStream


class CaptureTest(unittest.TestCase):
    def test_editor(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "BS.yaml"
            path.write_text("sensing:\n  dd:\n    burst: {symbol_stride: 3}\n")
            editor = ConfigEditorApp(Path(__file__).resolve().parents[1], path.parent)
            selections = dict(enabled="true", mode="triggered", dd_gate="true", rd_rx="true", rd_map="false")
            editor.save_config("bs", {"scalars": {"iq_recording." + k: v for k, v in selections.items()}})
            result = yaml.safe_load(path.read_text())
            self.assertEqual(result["iq_recording"], {k: yaml.safe_load(v) for k, v in selections.items()})
            self.assertEqual(result["sensing"]["dd"]["burst"]["symbol_stride"], 3)

    def test_frontend_transport_and_mti(self):
        rng = np.random.default_rng(21)
        csi = (rng.standard_normal((128, 32)) + 1j * rng.standard_normal((128, 32))).astype(np.complex64)
        h = dict(
            version=1,
            epoch=1,
            id=1,
            seq=0,
            first=0,
            stride=2,
            rows=128,
            skip=16,
            target=112,
            window=32,
            hop=8,
            fft=64,
            fs=2000,
            bin=5,
            n=32,
            bins=64,
            gates=3,
            gate_start=4,
            backend=False,
            burst=True,
            done=True,
            cutoff=30,
        )
        # Follow the frontend unnormalized inverse FFT and select only the three requested bins.
        raw = np.fft.ifft(csi * np.hamming(32), n=64, axis=1, norm="forward")[:, 4:7].astype(np.complex64)

        def spectrum(data, **opts):
            stream = CaptureStream()
            stream.ingest(dict(h, **opts), data.tobytes())
            return stream.snapshot().db

        filtered = spectrum(csi, mti=True, csi_mti=False)
        np.testing.assert_allclose(spectrum(csi, mti=True, csi_mti=True), filtered, atol=0.002)
        np.testing.assert_allclose(spectrum(raw, mti=True, csi_mti=False, gate_iq=True), filtered, atol=0.002)
        # Already filtered gates must not be processed a second time.
        np.testing.assert_array_equal(
            spectrum(raw, mti=True, csi_mti=True, gate_iq=True, gate_filtered=True),
            spectrum(raw, mti=False, csi_mti=False, gate_iq=True),
        )

    def test_rotor_sidebands_and_clutter(self):
        # A stationary return and two weaker tones at exact DFT frequencies, one in each direction.
        fs, fft_size, warm = 50e6 / 1152 / 2, 2048, 6144
        t = np.arange(warm + fft_size * 4)
        tones = np.array([-421, 649])
        amplitudes = np.array([0.2, 0.08])
        carrier = np.exp(2j * np.pi * t[:, None] * tones / fft_size)
        x = (10 + carrier @ amplitudes).astype(np.complex64)[:, None]
        h = dict(
            version=1,
            epoch=1,
            id=1,
            seq=0,
            first=0,
            stride=2,
            rows=len(t),
            skip=warm,
            target=len(t) - warm,
            window=fft_size,
            hop=fft_size,
            fft=fft_size,
            fs=fs,
            n=32,
            bins=32,
            bin=4,
            gates=1,
            gate_start=4,
            gate_iq=True,
            backend=False,
            burst=True,
            done=True,
            mti=True,
            csi_mti=False,
            cutoff=30,
        )
        stream = CaptureStream()
        stream.ingest(h, x.tobytes())
        picture = stream.snapshot()
        self.assertAlmostEqual(picture.time_step, fft_size / fs)
        self.assertAlmostEqual(picture.frequency_step, fs / fft_size)
        unfiltered = CaptureStream()
        unfiltered.ingest(dict(h, mti=False), x.tobytes())
        original = unfiltered.snapshot().db
        np.testing.assert_allclose(
            picture.db[tones + fft_size // 2], original[tones + fft_size // 2], atol=0.01
        )
        self.assertTrue((picture.db[fft_size // 2] < original[fft_size // 2] - 70).all())
        # A non-bin-centered body with known positive and negative relative sidebands.
        for shift in (0, -573.25, 1371.75):
            moving = x[:, 0] * np.exp(2j * np.pi * t * shift / fs)
            centered = CaptureStream()
            centered.ingest(
                dict(h, mti=False, cancel_center=True, shift_hz=shift), moving.astype(np.complex64).tobytes()
            )
            pic = centered.snapshot()
            self.assertEqual(pic.shift_hz, shift)
            self.assertTrue(pic.cancel_center)
            np.testing.assert_allclose(pic.db[fft_size // 2], original[fft_size // 2], atol=0.001)
            np.testing.assert_allclose(
                pic.db[tones + fft_size // 2], original[tones + fft_size // 2], atol=0.01
            )
        with self.assertRaises(ValueError):
            stream.ingest(dict(h, id=2, target=2_000_001), b"")

    def test_rolling_overlap_and_wrap(self):
        h = dict(
            version=1,
            epoch=1,
            id=1,
            seq=0,
            first=0,
            stride=3,
            rows=32,
            skip=0,
            target=32,
            window=8,
            hop=4,
            fft=16,
            fs=2000,
            bin=4,
            n=32,
            bins=32,
            gates=3,
            gate_start=3,
            mti=True,
            csi_mti=False,
            gate_iq=True,
            backend=False,
            burst=False,
            done=False,
            cutoff=30,
        )
        stream = CaptureStream()
        stream.ingest(h, np.ones((32, 3), np.complex64).tobytes())
        old = stream.delay.copy()
        stream._start(dict(h, id=2, carry=True, first=96, bin=5, gate_start=4))
        np.testing.assert_array_equal(stream.delay[:, :, :2], old[:, :, 1:])
        np.testing.assert_array_equal(stream.delay[:, :, 2], 0)
        stream._start(dict(h, id=3, carry=True, first=198))
        np.testing.assert_array_equal(stream.delay, 0)
        # Losing a block on the subscriber side leaves the BS running with skip=0.
        stream = CaptureStream()
        payload = np.ones((32, 3), np.complex64).tobytes()
        stream.ingest(h, payload)
        self.assertIsNotNone(stream.snapshot())
        stream.ingest(dict(h, seq=20, first=20 * 96), payload)
        self.assertEqual(stream.gaps, 1)
        self.assertIsNone(stream.snapshot())
        for i in range(21, 28):
            stream.ingest(dict(h, seq=i, first=i * 96), payload)
        self.assertIsNotNone(stream.snapshot())
        stream = CaptureStream()
        for i in range(4):
            part = np.full((3, 16), i, np.float32)
            stream.ingest(dict(h, backend=True, rows=12, seq=i, first=36 * i), part.tobytes())
        np.testing.assert_array_equal(stream.snapshot().db[0], [1, 2, 2, 2, 3, 3, 3])

    def test_rolling_retune_appends_completed_columns(self):
        h = dict(
            version=1,
            epoch=1,
            id=1,
            seq=0,
            first=0,
            stride=2,
            rows=12,
            skip=0,
            target=20,
            window=8,
            hop=4,
            fft=8,
            fs=2000,
            bin=4,
            n=32,
            bins=32,
            gates=1,
            gate_start=4,
            csi_mti=False,
            gate_iq=True,
            burst=False,
            done=False,
            cutoff=30,
        )
        for backend, mti in ((True, True), (True, False), (False, True), (False, False)):
            with self.subTest(backend=backend, mti=mti):
                stream = CaptureStream()

                def push(i, **changes):
                    hdr = dict(
                        h,
                        backend=backend,
                        mti=mti,
                        epoch=i,
                        id=i,
                        first=(i - 1) * 24,
                        carry=i > 1,
                        bin=i + 3,
                        gate_start=i + 3,
                    )
                    hdr.update(changes)
                    data = np.full((2, 8), i, np.float32) if backend else np.full(12, i, np.complex64)
                    stream.ingest(hdr, data.tobytes())
                    return stream.snapshot()

                first = push(1)
                ring = stream.history
                second = push(2, shift_hz=100)
                self.assertIs(stream.history, ring)
                # Each gate produces two complete windows. No cross-gate FFT or blank column.
                self.assertEqual(second.db.shape, (8, 4))
                np.testing.assert_array_equal(second.db[:, :2], first.db)
                self.assertEqual(second.bin, 5)
                third = push(3)
                np.testing.assert_array_equal(third.db[:, :2], second.db[:, 2:])
                self.assertEqual(third.time_start, -3 * third.time_step)
                self.assertEqual(stream.gaps, 0)
                self.assertEqual(push(4, carry=False).db.shape, (8, 2))

    def test_burst_filter_matches_continuous_reference(self):
        from scipy.signal import butter, sosfilt

        rng = np.random.default_rng(45)
        data = (rng.normal(size=(83, 3)) + 1j * rng.normal(size=(83, 3))).astype(np.complex64)
        stream = CaptureStream()
        h = dict(
            version=1,
            epoch=1,
            id=1,
            seq=0,
            first=0,
            stride=1,
            rows=32,
            skip=0,
            target=32,
            window=16,
            hop=8,
            fft=16,
            fs=2000,
            bin=4,
            n=32,
            bins=32,
            gates=3,
            gate_start=3,
            mti=True,
            csi_mti=False,
            gate_iq=True,
            backend=False,
            burst=True,
            done=True,
            cutoff=30,
            idle=False,
            carry=False,
        )
        stream.ingest(h, data[:32].tobytes())
        self.assertIsNotNone(stream.snapshot())
        stream.ingest(
            dict(h, id=2, first=32, rows=19, idle=True, skip=19, carry=True, done=False),
            data[32:51].tobytes(),
        )
        self.assertIsNone(stream.snapshot())
        stream.ingest(dict(h, id=2, seq=1, first=51), data[51:].tobytes())
        second = stream.snapshot()
        sos = butter(4, 30, "highpass", fs=2000, output="sos")
        filtered = sosfilt(sos, data, axis=0)[51:, 1]
        windows = np.lib.stride_tricks.sliding_window_view(filtered, 16)[::8]
        expected = np.fft.fftshift(np.fft.fft(windows * np.hamming(16), axis=1), axes=1)
        expected = 20 * np.log10(np.abs(expected) / (np.hamming(16).sum() * np.hamming(32).sum()) + 1e-12)
        np.testing.assert_allclose(second.db, expected.T, atol=0.001)
        self.assertEqual(stream.gaps, 0)

    def test_burst_late_join_recovers_across_short_bursts(self):
        stream = CaptureStream()
        h = dict(
            version=1,
            epoch=3,
            id=10,
            seq=0,
            first=0,
            stride=1,
            rows=64,
            skip=0,
            target=64,
            window=16,
            hop=8,
            fft=16,
            fs=2000,
            bin=4,
            n=32,
            bins=32,
            gates=3,
            gate_start=3,
            mti=True,
            csi_mti=False,
            gate_iq=True,
            backend=False,
            burst=True,
            done=True,
            cutoff=30,
            idle=False,
            carry=True,
        )
        payload = np.ones((64, 3), np.complex64).tobytes()
        for index in range(5):
            stream.ingest(dict(h, id=10 + index, first=64 * index), payload)
            image = stream.snapshot()
            if index < 3:
                self.assertIsNone(image)
            else:
                self.assertIsNotNone(image)
        # Missing IQ forces fresh local settling, even if the sender reports carry.
        stream.ingest(dict(h, id=15, first=330), payload)
        self.assertIsNone(stream.snapshot())
        self.assertGreater(stream.recovery, 0)

    def test_complete_burst_only(self):
        stream = CaptureStream()
        h = dict(
            version=1,
            epoch=1,
            id=1,
            seq=0,
            first=0,
            stride=2,
            rows=4,
            skip=0,
            target=8,
            window=4,
            hop=4,
            fft=4,
            fs=1000,
            bin=0,
            backend=True,
            burst=True,
            done=False,
        )
        block = np.ones(4, np.float32).tobytes()
        stream.ingest(h, block)
        self.assertIsNone(stream.snapshot())
        stream.ingest(dict(h, seq=1, first=10, done=True), block)
        self.assertIsNone(stream.snapshot())
        self.assertEqual(stream.gaps, 1)
        stream.ingest(dict(h, id=2), block)
        stream.ingest(dict(h, id=2, seq=1, first=8, done=True), block)
        self.assertEqual(stream.snapshot().db.shape, (4, 2))
        self.assertIsNone(stream.snapshot())
