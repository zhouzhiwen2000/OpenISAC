"""Exercise the UE wire encoder against the viewer's version 3 binary layout."""

from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from plot_ertm_debug import HEADER_FORMAT_V3, parse_frame


class ErtmDebugWireTest(unittest.TestCase):
    def test_windowed_frame(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            exe = Path(temp) / "encode"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-I",
                    root / "include",
                    root / "tests/ertm_debug_frame_fixture.cpp",
                    "-o",
                    exe,
                ],
                check=True,
            )
            wire = subprocess.check_output([exe])
        header = struct.pack(
            HEADER_FORMAT_V3,
            b"ERTMDBG1",
            3,
            4,
            4,
            2,
            41,
            6,
            -2,
            -7,
            9,
            1.25e6,
            0.75,
            -0.5,
            1.5,
            2.5,
            3.5,
            4.5,
        )
        self.assertEqual(wire[: len(header)], header)
        parts = [header]
        offset = len(header)
        for length in (32, 32, 16, 32, 32):
            parts.append(wire[offset : offset + length])
            offset += length
        self.assertEqual(offset, len(wire))
        frame = parse_frame(parts)
        bins = [0, 1, 6, 7]
        for samples, bias in (
            (frame.uplink_delay, 0),
            (frame.downlink_delay, 10),
            (frame.corrected_uplink_delay, 20),
            (frame.corrected_downlink_delay, 30),
        ):
            self.assertEqual(samples.tolist(), [complex(i + bias, -i) for i in bins])
        self.assertEqual(frame.correlation.tolist(), [i + 40 for i in bins])
