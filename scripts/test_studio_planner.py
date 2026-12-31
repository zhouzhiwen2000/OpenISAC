"""CPU assignment behavior against sparse synthetic hosts."""

import unittest

from openisac_studio.planner import allocate, capabilities, isolation_reference
from openisac_studio.threads import thread_layout


def host():
    return {
        "cpus": [
            dict(
                id=i,
                allowed=i != 6,
                online=i != 7,
                siblings=[i],
                isolated=i in {2, 3},
                numa=int(i > 2),
                caches=[dict(level=3, shared=[0, 1, 2] if i < 3 else [3, 4, 5])],
            )
            for i in range(8)
        ],
        "groups": {k: {"effective": [0, 1, 5, 6]} for k in ("system.slice", "user.slice", "init.scope")},
        "irqs": [dict(effective=[1], delta={})],
        "pci": [dict(bdf="eth", numa=1)],
    }


class PlacementTest(unittest.TestCase):
    def test_demand_ignores_affinity_and_keeps_whole_cores_in_one_cache(self):
        h = host()
        h["cpus"] = [
            dict(
                id=i,
                online=True,
                allowed=False,
                siblings=[i % 12, i % 12 + 12],
                numa=0,
                caches=[dict(level=3, shared=[j for j in range(24) if (j % 12 < 4) == (i % 12 < 4)])],
            )
            for i in range(24)
        ]
        threads = thread_layout({"sensing": {"rx_channel_count": 1}}, side="bs")
        plan = isolation_reference(h, threads, {})
        self.assertEqual(plan["isolated_cpu_spec"], "4-7,16-19")
        self.assertEqual(plan["system_cpu_spec"], "0-3,8-15,20-23")
        self.assertEqual(plan["shortage"], 0)
        pinned = thread_layout({"downlink_cpu_cores": [0, 1, 2, 3], "main_cpu_core": 15}, side="bs")
        self.assertEqual(plan, isolation_reference(h, pinned, {"locks": {"bs.tx_proc": 10}}))
        both = isolation_reference(h, threads + thread_layout({}, side="ue"), {"irq": "16", "dpdk": "5"})
        self.assertGreater(len(both["demand"]), len(plan["demand"]))
        self.assertTrue(set(both["isolated_cpus"]).isdisjoint({0, 12, 4, 16, 5, 17}))

    def test_reference_shortage_and_joint_rx(self):
        h = host()
        threads = thread_layout({"sensing": {"rx_channel_count": 2, "joint_rx": True}}, side="bs")
        plan = isolation_reference(h, threads, {"system": "1-4", "levels": {"bs.main": 1}})
        self.assertEqual(
            [a["role"] for a in plan["demand"]], ["bs.tx_proc", "bs.sensing_rx[0]", "bs.modulation"]
        )
        self.assertEqual(plan["shortage"], 1)
        self.assertEqual(plan["isolated_cpus"], [5, 6])
        self.assertEqual(plan["demand"][-1]["cpus"], [])
        self.assertEqual(plan["process_cpu_spec"], "0-6")
        self.assertEqual(isolation_reference(h, threads, {"system": "0-6"})["isolated_cpus"], [])

    def test_rt_evidence(self):
        h = host()
        self.assertEqual([v["rt"] for v in capabilities(h).values()], [1, 1, 3, 3, 2, 1, None, None])
        h["irqs"][0]["effective"] = None
        self.assertEqual(capabilities(h)[3]["rt"], 3)
        self.assertEqual(capabilities(h)[3]["irq"], "unknown")
        h["irqs"][0]["effective"] = [0]
        h["cpus"][3]["siblings"] = [3, 5]
        self.assertEqual(capabilities(h)[3]["rt"], 2)
        h["cpus"][3]["isolated"] = False
        self.assertEqual(capabilities(h)[3]["rt"], 2)
        h["cpus"][1]["isolated"] = True
        self.assertEqual(capabilities(h)[1]["rt"], 2)

    def test_irq_ranking_is_independent_of_isolation(self):
        h = host()
        threads = thread_layout({}, side="bs")[:1]

        def target():
            return allocate(h, threads, {}, True)["threads"][0]["target"]

        h["irqs"] = [dict(effective=[2], delta={})]
        self.assertEqual(capabilities(h)[2]["irq"], "idle")
        self.assertEqual(capabilities(h)[3]["irq"], "unassigned")
        self.assertEqual(target(), 3)
        h["irqs"].append(dict(effective=[3], delta={"3": 8}))
        self.assertEqual(target(), 2)
        h["irqs"][0]["delta"] = {2: 5}
        h["irqs"].append(dict(effective=[2], delta={2: 7}))
        self.assertEqual(capabilities(h)[2]["irq_count"], 12)
        self.assertEqual(capabilities(h)[2]["irq"], "active")
        self.assertEqual(capabilities(h)[2]["rt"], 3)
        self.assertEqual(target(), 3)
        h["irqs"][0]["delta"] = None
        h["irqs"].pop()
        self.assertEqual(capabilities(h)[2]["irq"], "unknown")

    def test_slice_replaces_probe_affinity(self):
        h = host()
        h["groups"]["rt-workload.slice"] = {"effective": [6, 7]}
        threads = thread_layout(
            {"downlink_cpu_cores": [6, -1, -1, -1], "sensing": {"rx_channel_count": 0}}, side="bs"
        )
        self.assertIn("bs.tx_proc: CPU 6 unavailable", allocate(h, threads, {})["errors"])
        scoped = allocate(h, threads, {}, scope=True)
        self.assertTrue(scoped["scoped"])
        self.assertFalse(scoped["errors"])
        self.assertEqual([c["id"] for c in scoped["cores"] if c["rt"] is not None], [6])
        self.assertEqual(allocate(h, threads, {}, True, scope=True)["threads"][0]["target"], 6)
        self.assertTrue(allocate(h, threads, {"locks": {"bs.tx_proc": 1}}, scope=True)["errors"])
        self.assertFalse(h["cpus"][6]["allowed"])
        h["groups"]["rt-workload.slice"]["effective"] = []
        self.assertTrue(allocate(h, threads, {}, scope=True)["errors"])
        h["groups"]["rt-workload.slice"]["effective"] = None
        fallback = allocate(h, threads, {}, scope=True)
        self.assertFalse(fallback["scoped"])
        self.assertTrue(fallback["errors"])

    def test_reserved_and_locked(self):
        threads = thread_layout({"sensing": {"rx_channel_count": 0}, "downlink_cpu_cores": [1, 2]}, side="bs")
        opts = {"devices": {"bs": "eth"}, "locks": {"bs.main": 5}, "irq": "1", "dpdk": "4"}
        result = allocate(host(), threads, opts, True)
        self.assertEqual([r["target"] for r in result["threads"]], [3, 2, 3, 2, 5])
        self.assertFalse(result["errors"])
        self.assertIn("shared core", result["threads"][0]["issues"])
        for i in (0, 1, 4, 6, 7, 19):
            opts["locks"]["bs.main"] = i
            self.assertTrue(allocate(host(), threads, opts, True)["errors"])

    def test_shortage_preserves_locks(self):
        threads = thread_layout({"demod_worker_cpu_cores": [1, 2, 3]}, side="ue")
        opts = {"locks": {"ue.main": -1}, "levels": {"ue.rx_proc": 2}}
        result = allocate(host(), threads, opts, True)
        self.assertEqual(result["threads"][0]["need"], 2)
        self.assertEqual(result["threads"][-1]["target"], -1)
        self.assertTrue(any("unbound" in r["issues"] for r in result["threads"][:-1]))
        self.assertEqual(allocate(host(), threads, opts, True), result)
