"""Regression tests for offline and live UE channel selection."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import unittest
from uuid import uuid4

import numpy as np
import yaml
import zmq

from plan_downlink_grid import plan_grid, read_channel


class DownlinkGridTest(unittest.TestCase):
    def test_notches_and_guards(self) -> None:
        h = np.ones((5, 128), dtype=np.complex64)
        h[:, 20:45] = 0.001j
        h[0, 20:45] = 1000
        grid = plan_grid(h, bins=72, pilots=8, symbols=99, dc_guard=3, edge_guard=8)
        self.assertEqual(yaml.safe_load(yaml.safe_dump(grid)), grid)
        pilots = grid["ofdm_frame"]["pilot_positions"]
        signed = [(k + 64) % 128 - 64 for k in pilots]
        self.assertEqual([int((k + 64) / 16) for k in signed], list(range(8)))
        allocated = []
        for block in grid["resource_preview"]["data_resource_blocks"]:
            start = block["subcarrier_start"]
            self.assertEqual((block["symbol_start"], block["symbol_count"]), (0, 99))
            allocated.extend(range(start, start + block["subcarrier_count"]))
        self.assertEqual(len(allocated), 72)
        self.assertEqual(allocated, sorted(set(allocated)))
        self.assertTrue(set(allocated).isdisjoint(range(20, 45)))
        for k in allocated + pilots:
            self.assertTrue(3 <= min(k, 128 - k) <= 56)

    def test_pilots_avoid_a_faded_band(self) -> None:
        h = np.ones((4, 128), dtype=np.complex64)
        h[:, 12:36] = 0.001
        params = dict(bins=72, pilots=8, symbols=99, dc_guard=3, edge_guard=8)
        uniform = plan_grid(h, **params)
        grid = plan_grid(h, pilot_placement="payload", **params)
        self.assertEqual(grid["resource_preview"], uniform["resource_preview"])
        self.assertTrue(set(uniform["ofdm_frame"]["pilot_positions"]).intersection(range(16, 32)))
        carriers = []
        for block in grid["resource_preview"]["data_resource_blocks"]:
            start = block["subcarrier_start"]
            carriers.extend(range(start, start + block["subcarrier_count"]))
        carriers.sort(key=lambda k: (k + 64) % 128)
        pilots = grid["ofdm_frame"]["pilot_positions"]
        self.assertEqual(len(set(pilots)), 8)
        self.assertTrue(set(pilots).isdisjoint(range(12, 36)))
        for k, group in zip(pilots, np.array_split(carriers, 8), strict=True):
            self.assertIn(k, group)
        with self.assertRaises(ValueError):
            plan_grid(h, pilot_placement="payload", **{**params, "bins": 8})

    def test_bad_measurements(self) -> None:
        for h in (
            np.ones((1, 128)),
            np.zeros((1, 128), dtype=complex),
            np.full((1, 128), complex(np.nan, 0)),
            np.ones((1, 127), dtype=complex),
            np.ones((1, 32), dtype=complex),
        ):
            with self.subTest(shape=h.shape), self.assertRaises(ValueError):
                plan_grid(h, bins=64, pilots=8, symbols=100, dc_guard=3, edge_guard=4)

    def test_live_vectors_and_malformed_frame(self) -> None:
        with zmq.Context.instance().socket(zmq.XPUB) as pub, ThreadPoolExecutor(1) as worker:
            pub.setsockopt(zmq.LINGER, 0)
            endpoint = f"inproc://test-grid-{uuid4()}"
            pub.bind(endpoint)
            data = np.arange(128, dtype=np.complex64)
            future = worker.submit(read_channel, endpoint, 128, 2, 2)
            self.assertTrue(pub.poll(1500))
            self.assertEqual(pub.recv(), b"\x01")
            pub.send(data)
            pub.send(-data)
            np.testing.assert_array_equal(future.result(), [data, -data])
            future = worker.submit(read_channel, endpoint, 128, 1, 2)
            while pub.poll(1500):
                if pub.recv() == b"\x01":
                    break
            pub.send_multipart([b"header", data.tobytes()])
            with self.assertRaises(ValueError):
                future.result()


if __name__ == "__main__":
    unittest.main()
