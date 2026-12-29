from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

import sensing_runtime_protocol as wire
from sensing_viewer.backend_frames import (
    CFAR_FIELDS,
    cfar_commands,
    decode_bundle,
    display_frame,
    fft_geometry,
)


class BackendFrameTest(unittest.TestCase):
    def setUp(self):
        self.params = wire.ViewerRuntimeParams(
            frame_format=wire.FRAME_FORMAT_DENSE_RANGE_DOPPLER,
            wire_rows=8,
            wire_cols=6,
            flags=wire.FLAG_SENSING_METADATA_SIDECAR
            | wire.FLAG_AGGREGATED_STREAM
            | wire.FLAG_BACKEND_SENSING_PROCESSING,
        )
        self.symbol = 2**33 + 10
        self.raw = np.ones((8, 6), np.complex64)
        self.raw[1, 2] = 3 + 4j
        self.payload = (
            wire.AGGREGATE_HEADER_STRUCT.pack(
                wire.AGGREGATE_MAGIC_VERSION, 1, self.raw.nbytes, 4, self.symbol
            )
            + self.raw.tobytes()
        )

    def sidecar(self, stamp, mask=4):
        points = np.array([(5, 2), (0, 1), (4, 5)], dtype="<i4")
        clusters = np.array([(5, 2, 14, 3, 5.1, 2.2), (0, 1, 11, 1, 0, 1)], dtype=wire.SENSING_CLUSTER_DTYPE)
        body = points.tobytes() + clusters.tobytes() + np.arange(6, dtype="<f4").tobytes()
        hdr = wire.SENSING_METADATA_HEADER_STRUCT
        meta = hdr.pack(
            b"SMD1", hdr.size + len(body), 3, 3, 2, 2, 3, 3, 3, 0, 0, 0, 0, 1, 2, 3, -20, 0, 2, -50, 50, stamp
        )
        return wire.AGGREGATE_METADATA_HEADER_STRUCT.pack(b"ASM1", 1, mask, 0, stamp) + meta + body

    def test_complex_phase_and_cropped_markers(self):
        stamp, bundle = decode_bundle(self.payload, self.sidecar(self.symbol), self.params)
        self.assertEqual(stamp, self.symbol)
        result = display_frame(bundle, stamp, 2, 4, 4)
        self.assertEqual(result["rd_complex"][3, 2], 3 + 4j)
        self.assertAlmostEqual(result["rd"][3, 2], 20 * np.log10(5), places=5)
        np.testing.assert_array_equal(result["cfar_points"], [[3, 2]])
        self.assertEqual(len(result["target_clusters"]), 1)
        peak = result["target_clusters"][0]
        self.assertEqual(peak["peak_doppler_idx"], 3)
        self.assertAlmostEqual(peak["centroid_doppler_idx"], 3.1, places=5)
        self.assertNotIn("md", result)
        self.assertNotIn("md_extent", result)
        self.assertEqual(result["cfar_stats"]["backend_flags"], 3)

    def test_dd_fft_preserves_phase_and_rescales_detections(self):
        params = replace(self.params, range_fft_size=6, doppler_fft_size=8)
        stamp, bundle = decode_bundle(self.payload, self.sidecar(self.symbol), params)
        result = display_frame(bundle, stamp, 2, 12, 16, (12, 16))
        np.testing.assert_allclose(
            result["rd_complex"][::2, ::2], np.fft.fftshift(self.raw, axes=0), atol=1e-6
        )
        self.assertEqual(result["target_clusters"][0]["peak_range_idx"], 4)
        self.assertEqual(result["target_clusters"][0]["peak_doppler_idx"], 10)
        self.assertNotIn("md", result)
        self.assertEqual(fft_geometry(params, (0, 0)), (6, 8))
        for requested in [(4, 8), (6, 7), (8192, 8192)]:
            with self.assertRaises(ValueError):
                fft_geometry(params, requested)
        with self.assertRaises(ValueError):
            fft_geometry(replace(params, wire_cols=4), (12, 8))

    def test_fractional_delay_zero_padding(self):
        params = replace(self.params, range_fft_size=6, doppler_fft_size=8)
        delay = 2.25
        tone = np.exp(-2j * np.pi * np.arange(6) * delay / 6 + 0.37j)
        profile = np.fft.ifft(tone, norm="forward").astype(np.complex64)
        raw = np.tile(profile, (8, 1))
        payload = self.payload[: wire.AGGREGATE_HEADER_STRUCT.size] + raw.tobytes()
        stamp, bundle = decode_bundle(payload, self.sidecar(self.symbol), params)
        rd = display_frame(bundle, stamp, 2, 24, 8, (24, 0))["rd_complex"]
        self.assertEqual(np.argmax(abs(rd[0])), 9)
        np.testing.assert_allclose(rd[0, 9], 6 * np.exp(0.37j), atol=1e-5)
        np.testing.assert_allclose(rd[0, ::4], profile, atol=1e-5)

    def test_bistatic_direct_matrix_uses_metadata_timestamp_and_spectrum(self):
        params = replace(
            self.params,
            flags=(self.params.flags & ~wire.FLAG_AGGREGATED_STREAM) | wire.FLAG_BISTATIC,
            range_fft_size=6,
            doppler_fft_size=8,
        )
        metadata = self.sidecar(self.symbol)[wire.AGGREGATE_METADATA_HEADER_STRUCT.size :]
        raw = self.raw.tobytes()
        stamp, bundle = decode_bundle(raw, metadata, params)
        self.assertEqual(stamp, self.symbol)
        result = display_frame(bundle, stamp, 0, 6, 8)
        np.testing.assert_array_equal(result["rd_complex"], np.fft.fftshift(self.raw, axes=0))
        np.testing.assert_array_equal(result["md"], np.arange(6).reshape(2, 3))
        self.assertEqual(result["md_extent"], [0, 2, -50, 50])
        self.assertEqual(result["cfar_hits"], 3)
        self.assertEqual(len(result["target_clusters"]), 2)
        for data, sidecar in (
            (raw, None),
            (raw, metadata[:-1]),
            (raw[:-1], metadata),
            (self.payload, metadata),
        ):
            with self.assertRaises(ValueError):
                decode_bundle(data, sidecar, params)

    def test_ue_native_rd_without_advertised_metadata(self):
        params = replace(self.params, flags=wire.FLAG_BISTATIC)
        stamp, bundle = decode_bundle(self.raw.tobytes(), None, params, frame_id_hint=42)
        self.assertEqual(stamp, 42)
        self.assertEqual(bundle.metadata, {})
        np.testing.assert_array_equal(bundle.frames[0], self.raw)

    def test_reject_unpaired_metadata(self):
        for sidecar in [None, self.sidecar(0), self.sidecar(self.symbol, 1), self.sidecar(self.symbol)[:-1]]:
            with self.assertRaises(ValueError):
                decode_bundle(self.payload, sidecar, self.params)

    def test_backend_controls(self):
        values = {k: "2" for k, _, _ in CFAR_FIELDS}
        values.update(alpha="16.99", rank="72.5", min_power="-90.25")
        commands = dict(cfar_commands(values))
        self.assertEqual(len(commands), 11)
        self.assertEqual(commands[b"CFAL"], 1699)
        self.assertEqual(commands[b"CFRK"], 7250)
        self.assertEqual(commands[b"CFMP"], -9025)
        for key, value in (("rank", "101"), ("alpha", "nan"), ("guard_d", "-1")):
            with self.assertRaises(ValueError):
                cfar_commands({**values, key: value})
