from __future__ import annotations

import unittest

import numpy as np

from sensing_runtime_protocol import FRAME_FORMAT_DENSE_RANGE_DOPPLER, ViewerRuntimeParams

from sensing_viewer.array_backend import to_cpu_array
from sensing_viewer.config import default_config
from sensing_viewer.processing import (
    MicroDopplerBuffer,
    ProcessingOptions,
    process_range_doppler,
    process_range_doppler_batch,
)


class FastViewerConfigTest(unittest.TestCase):
    def test_default_configs(self):
        mono = default_config("mono")
        bi = default_config("bi")

        self.assertEqual(mono.default_port, 8888)
        self.assertEqual(mono.default_control_port, 9999)
        self.assertEqual(mono.default_channels, 2)
        self.assertEqual(mono.settings_key, "plot_sensing_fast")
        self.assertTrue(mono.supports_aggregate_stream)

        self.assertEqual(bi.default_port, 8889)
        self.assertEqual(bi.default_control_port, 10001)
        self.assertEqual(bi.default_channels, 1)
        self.assertEqual(bi.settings_key, "plot_bi_sensing_fast")
        self.assertFalse(bi.supports_aggregate_stream)
        self.assertTrue(bi.supports_os_cfar)
        self.assertFalse(bi.supports_phase_calibration)
        self.assertFalse(bi.supports_superresolution)


class ProcessingTest(unittest.TestCase):
    def test_window_axes_gain_and_padding(self):
        params = ViewerRuntimeParams(active_rows=8, active_cols=16, wire_rows=8, wire_cols=16)
        frame = np.ones((8, 16), dtype=np.complex64)
        windows = dict(hamming=np.hamming, hann=np.hanning, blackman=np.blackman, rectangular=np.ones)
        for r, wr in windows.items():
            for d, wd in windows.items():
                options = ProcessingOptions(
                    range_fft_size=32, doppler_fft_size=16, range_window=r, doppler_window=d
                )
                expected = np.fft.fftshift(np.fft.fft(wd(8), 16))[:, None] * np.fft.ifft(wr(16), 32) * 32
                for result in process_range_doppler_batch([(0, frame), (1, frame)], params, options).values():
                    np.testing.assert_allclose(to_cpu_array(result.rd_complex), expected, atol=2e-5)
                    self.assertAlmostEqual(float(to_cpu_array(result.magnitude_db)[8, 0]), 0, places=4)

    def test_monostatic_rd_does_not_export_range_history(self):
        params = ViewerRuntimeParams(active_rows=8, active_cols=16, wire_rows=8, wire_cols=16)
        signal = self._synthetic_frame(8, 16)
        opts = ProcessingOptions(range_fft_size=16, doppler_fft_size=8, return_range_time=False)
        for count in (1, 2):
            frames = process_range_doppler_batch([(i, signal) for i in range(count)], params, opts)
            for result in frames.values():
                self.assertIsNone(result.range_time)
                self.assertEqual(result.rd_complex.shape, (8, 16))

    def test_micro_gate_beyond_display_crop(self):
        params = ViewerRuntimeParams(active_rows=8, active_cols=16, wire_rows=8, wire_cols=16)
        signal = self._synthetic_frame(8, 16)
        full = process_range_doppler(signal, params, ProcessingOptions(range_fft_size=16, doppler_fft_size=8))
        opts = ProcessingOptions(range_fft_size=16, doppler_fft_size=8, display_range_bins=3, micro_bin=12)
        for count in (1, 2):
            frames = process_range_doppler_batch([(i, signal) for i in range(count)], params, opts)
            for result in frames.values():
                self.assertEqual(result.rd_complex.shape, (8, 3))
                np.testing.assert_allclose(
                    to_cpu_array(result.range_time), to_cpu_array(full.range_time)[:, 12:13], atol=1e-5
                )

    def test_dense_channel_buffer_processing(self):
        params = ViewerRuntimeParams(
            active_rows=8,
            active_cols=16,
            wire_rows=8,
            wire_cols=16,
            range_fft_size=16,
            doppler_fft_size=8,
        )
        frame = self._synthetic_frame(8, 16)
        opts = ProcessingOptions(
            range_fft_size=32,
            doppler_fft_size=16,
            display_range_bins=20,
            enable_range_window=False,
            enable_doppler_window=False,
        )

        result = process_range_doppler(frame, params, opts)
        padded = np.zeros((8, 32), dtype=np.complex64)
        padded[:, :16] = frame
        expected_range_time = np.fft.ifft(padded, axis=1) * 32

        self.assertEqual(result.magnitude_db.shape, (16, 20))
        self.assertEqual(result.magnitude_db.dtype, np.float32)
        self.assertEqual(result.range_time.shape, (8, 20))
        self.assertEqual(result.rd_complex.shape, (16, 20))
        self.assertTrue(np.all(np.isfinite(to_cpu_array(result.magnitude_db))))
        np.testing.assert_allclose(
            to_cpu_array(result.range_time), expected_range_time[:, :20], rtol=1e-6, atol=1e-6
        )

    def test_dense_range_doppler_passthrough(self):
        params = ViewerRuntimeParams(
            frame_format=FRAME_FORMAT_DENSE_RANGE_DOPPLER,
            wire_rows=6,
            wire_cols=10,
            active_rows=6,
            active_cols=10,
        )
        frame = self._synthetic_frame(6, 10)

        result = process_range_doppler(frame, params)

        self.assertEqual(result.magnitude_db.shape, (6, 10))
        self.assertIsNone(result.range_time)
        np.testing.assert_allclose(result.rd_complex, np.fft.fftshift(frame, axes=0).astype(np.complex64))

    def test_batch_and_single_against_numpy(self):
        rows, cols = 9, 13
        params = ViewerRuntimeParams(active_rows=rows, active_cols=cols, wire_rows=rows, wire_cols=cols)
        rng = np.random.default_rng(42)
        frames = [
            (i, (rng.normal(size=(rows, cols)) + 1j * rng.normal(size=(rows, cols))).astype(np.complex64))
            for i in (7, 2)
        ]
        for sim, fast, slow in [
            (False, False, False),
            (False, True, False),
            (False, False, True),
            (False, True, True),
            (True, True, True),
        ]:
            with self.subTest(simulation=sim, range_window=fast, doppler_window=slow):
                opts = ProcessingOptions(
                    range_fft_size=32,
                    doppler_fft_size=17,
                    display_range_bins=12,
                    enable_range_window=fast,
                    enable_doppler_window=slow,
                    simulation=sim,
                )
                batch = process_range_doppler_batch([*frames, (3, None)], params, opts)
                self.assertEqual(list(batch), [7, 2])
                window = np.blackman if sim else np.hamming
                wr = window(cols) if fast else np.ones(cols)
                wd = window(rows) if slow else np.ones(rows)
                for key, samples in frames:
                    delay = np.fft.ifft(samples * wr, n=32, axis=1, norm="forward")[:, :12]
                    rd = np.fft.fftshift(np.fft.fft(delay * wd[:, None], n=17, axis=0), axes=0)
                    db = 20 * np.log10(np.abs(rd) / (wr.sum() * wd.sum()) + 1e-12)
                    for result in [batch[key], process_range_doppler(samples, params, opts)]:
                        np.testing.assert_allclose(
                            to_cpu_array(result.range_time), delay, atol=3e-6, rtol=2e-6
                        )
                        np.testing.assert_allclose(to_cpu_array(result.rd_complex), rd, atol=1e-5, rtol=2e-6)
                        np.testing.assert_allclose(
                            to_cpu_array(result.magnitude_db), db, atol=3e-4, rtol=1e-5
                        )

    def test_coherent_amplitude_and_clean_window_override(self):
        params = ViewerRuntimeParams(active_rows=8, active_cols=16)
        frame = np.full((8, 16), 0.5, dtype=np.complex64)
        opts = ProcessingOptions(range_fft_size=16, doppler_fft_size=8)
        for clean in (True, False):
            result = process_range_doppler(frame, params, opts, local_clean_disables_windows=clean)
            self.assertAlmostEqual(
                float(to_cpu_array(result.magnitude_db)[4, 0]), 20 * np.log10(0.5), places=5
            )
            if clean:
                np.testing.assert_allclose(to_cpu_array(result.range_time)[:, 1:], 0, atol=1e-6)
        self.assertEqual(process_range_doppler_batch([(0, None)], params, opts), {})

    def test_micro_doppler_buffer(self):
        md = MicroDopplerBuffer()
        small = np.ones((16, 4), dtype=np.complex64)
        md.extend_range_bin(small, 1)
        self.assertIsNone(md.spectrum())

        enough = np.exp(1j * np.linspace(0, 8 * np.pi, 320, dtype=np.float32)).reshape(320, 1)
        md.extend_range_bin(enough.astype(np.complex64), 0)
        spectrum = md.spectrum()

        self.assertIsNotNone(spectrum)
        f, t, pxx = spectrum
        self.assertGreater(f.size, 0)
        self.assertGreater(t.size, 0)
        self.assertEqual(pxx.shape[0], f.size)
        self.assertEqual(pxx.shape[1], t.size)
        self.assertTrue(np.all(np.isfinite(pxx)))

    @staticmethod
    def _synthetic_frame(rows: int, cols: int) -> np.ndarray:
        rng = np.random.default_rng(1234 + rows + cols)
        real = rng.normal(size=(rows, cols)).astype(np.float32)
        imag = rng.normal(size=(rows, cols)).astype(np.float32)
        return (real + 1j * imag).astype(np.complex64)


if __name__ == "__main__":
    unittest.main()
