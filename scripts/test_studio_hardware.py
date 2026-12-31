"""Synthetic sysfs and hwloc fixtures for the read-only topology API."""

from pathlib import Path
import tempfile
import unittest

from openisac_studio import hardware


class HardwareTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def put(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)

    def test_live_scheduling(self):
        self.put("proc/sys/kernel/sched_rt_runtime_us", "-1")
        self.put("proc/sys/kernel/sched_rr_timeslice_ms", "100")
        for i, gov in enumerate(["performance", "powersave"]):
            base = f"sys/devices/system/cpu/cpufreq/policy{i}/"
            self.put(base + "scaling_governor", gov)
            self.put(base + "scaling_available_governors", gov + " performance")
        live = hardware.scheduling(self.root)
        self.assertEqual(
            live,
            dict(
                rt_runtime="-1",
                sched_rr="100",
                governor=["performance", "powersave"],
                available=["performance"],
            ),
        )

    def test_sparse_restricted_offline_and_missing(self):
        base = "sys/devices/system/cpu/"
        self.put(base + "present", "0,3,7,11")
        self.put(base + "online", "0,3,7")
        self.put(base + "isolated", "7")
        self.put("proc/self/status", "Cpus_allowed_list:\t0,3\n")
        self.put(base + "cpu3/topology/thread_siblings_list", "3,7")
        self.put(base + "cpu3/cache/index3/shared_cpu_list", "0,3,7")
        self.put("proc/cmdline", "quiet isolcpus=7 unrelated=private")
        self.put("sys/fs/cgroup/user.slice/cpuset.cpus", "")
        self.put("sys/fs/cgroup/user.slice/cpuset.cpus.effective", "0,3")
        self.put("sys/fs/cgroup/rt.slice/rt-workload.slice/cpuset.cpus.effective", "7")
        s = hardware.snapshot(self.root, 0)
        self.assertEqual(s["groups"]["rt-workload.slice"]["effective"], [7])
        a, b, c, d = s["cpus"]
        self.assertEqual([x["id"] for x in s["cpus"]], [0, 3, 7, 11])
        self.assertEqual(b["siblings"], [3, 7])
        self.assertEqual(b["caches"][0]["shared"], [0, 3, 7])
        self.assertIsNone(a["core"])
        self.assertIsNone(a["kind"])
        self.assertTrue(c["isolated"])
        self.assertFalse(c["allowed"])
        self.assertFalse(d["online"])
        self.assertEqual(s["groups"]["user.slice"], dict(configured=[], effective=[0, 3]))
        self.assertEqual(s["boot"], ["isolcpus=7"])
        self.assertIsNone(s["default_irq"])
        self.assertEqual(s["irqs"], [])

    def test_hwloc_os_ids_and_hybrid(self):
        data = hardware.hwloc("""<topology>
        <object type="Package" os_index="1" cpuset="0x2,,0x1"/>
        <object type="NUMANode" os_index="3" cpuset="0x2,,0x0"/>
        <cpukind cpuset="0x2,,0x0"><info name="CoreType" value="IntelCore"/></cpukind>
        <cpukind cpuset="0x1"><info name="CoreType" value="IntelAtom"/></cpukind>
        </topology>""")
        self.assertEqual(data[65], dict(socket=1, numa=3, kind="IntelCore"))
        self.assertEqual(data[0]["kind"], "IntelAtom")
        self.assertFalse(hardware.hwloc("broken"))

    def test_labels_require_confirmed_mixed_cores_per_socket(self):
        base = "sys/devices/system/cpu/"
        self.put(base + "present", "0-3")
        self.put(base + "online", "0-2")

        def labels(kinds, sockets=(0, 0, 0, 0)):
            topology = {i: dict(socket=sockets[i], kind=k) for i, k in enumerate(kinds)}
            rows = hardware.processors(self.root, topology)
            self.assertEqual([r["kind"] for r in rows], kinds)
            return [r["core_class"] for r in rows]

        p, e = "IntelCore", "IntelAtom"
        for kinds in ([p] * 4, [e] * 4, [p, p, p, e], [p, e, None, e], ["Uniform"] * 4):
            self.assertEqual(labels(kinds), [None] * 4)
        self.assertEqual(labels([p, p, e, e], (0, 0, 1, 1)), [None] * 4)
        self.assertEqual(labels([p, p, e, e]), ["performance", "performance", "efficiency", None])
        self.put(base + "cpu0/topology/thread_siblings_list", "0,2")
        self.assertEqual(labels([p, p, e, e]), [None] * 4)
        self.put("sys/bus/event_source/devices/cpu_core/cpus", "0-2")
        self.assertEqual(labels([None] * 4), [None] * 4)

    def test_hybrid_classes(self):
        base = "sys/devices/system/cpu/"
        self.put(base + "present", "0-3")
        self.put(base + "online", "0-3")
        for i in range(4):
            p = base + f"cpu{i}/"
            self.put(p + "topology/physical_package_id", "0")
            self.put(p + "cache/index3/level", "3")
            self.put(p + "cache/index3/shared_cpu_list", f"{i % 2},{i % 2 + 2}")
            self.put(p + "cpufreq/amd_pstate_highest_perf", "125" if i % 2 else "196")

        def classes():
            return [c["core_class"] for c in hardware.processors(self.root, {})]

        self.assertEqual(classes(), ["performance", "compact"] * 2)
        self.put(base + "cpu0/cache/index3/shared_cpu_list", "0-3")
        self.assertEqual(classes(), [None] * 4)
        self.put("sys/bus/event_source/devices/cpu_core/cpus", "0,2")
        self.put("sys/bus/event_source/devices/cpu_atom/cpus", "1,3")
        self.assertEqual(classes(), ["performance", "efficiency"] * 2)

    def test_irq_identity_and_reset(self):
        self.put("proc/irq/10/smp_affinity_list", "0,7")
        self.put("proc/irq/10/effective_affinity_list", "7")
        before = hardware.interrupts(
            "CPU0 CPU7\n10: 1 2 MSI eth0\n11: 9 2 MSI eth1\n12: 2 2 MSI eth2\n13: 0 0 MSI eth3"
        )
        after = hardware.interrupts(
            "CPU0 CPU7\n10: 1 5 MSI eth0\n11: 1 2 MSI eth1\n12: 3 3 MSI other\n13: 0 0 MSI eth3"
        )
        rows = hardware.irq_rows(self.root, before, after)
        self.assertEqual(rows[0]["allowed"], [0, 7])
        self.assertEqual(rows[0]["effective"], [7])
        self.assertEqual([r["delta"] for r in rows], [{7: 3}, None, None, {}])
        self.assertIsNone(rows[3]["flags"])

    def test_unbound_port_retains_pci_identity(self):
        base = "sys/bus/pci/devices/0000:42:00.1/"
        self.put(base + "class", "0x020000")
        self.put(base + "numa_node", "-1")
        self.put(base + "msi_irqs/123", "msix")
        pci, ports = hardware.devices(self.root, {})
        self.assertFalse(ports)
        self.assertEqual(pci[0]["bdf"], "0000:42:00.1")
        self.assertIsNone(pci[0]["numa"])
        self.assertEqual(pci[0]["irqs"], [123])
