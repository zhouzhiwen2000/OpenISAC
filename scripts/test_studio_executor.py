"""Host changes are simulated using temporary state and injected system calls."""

from pathlib import Path
import tempfile
import json
import configparser
import unittest
from unittest.mock import patch

from openisac_studio import executor as ex, uhd


class TuningTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_consecutive_changes_and_failed_write(self):
        state = {"sched_rr": 100}
        path = self.root / "runtime.json"

        def write(k, v, *_):
            state[k] = v
            if v == 30:
                raise RuntimeError("write failed")

        def apply(v):
            request = dict(values={"sched_rr": str(v)})
            preview = ex.execute(dict(action="preview", **request))
            ex.execute(dict(action="apply", expected=preview, **request))

        with (
            patch.object(ex, "STATE", self.root),
            patch.object(ex, "current", side_effect=lambda k, *_: state[k]),
            patch.object(ex, "set_value", side_effect=write),
        ):
            apply(10)
            first = ex.execute(dict(action="status"))["defaults"]
            apply(20)
            apply(20)
            with self.assertRaisesRegex(RuntimeError, "Rollback"):
                apply(30)
            self.assertEqual(state["sched_rr"], 20)
            status = ex.execute(dict(action="status"))
            self.assertEqual(status["defaults"], first)
            with self.assertRaises(ValueError):
                ex.execute(dict(action="restore", expected="stale"))
            ex.execute(dict(action="restore", expected=status["revision"]))
            self.assertEqual(state["sched_rr"], 100)
            self.assertFalse(path.exists())

    def test_queue_renumber_and_restore(self):
        state = {"combined": 1, "irq": {"old": [0]}}

        def change(key, value, *_):
            state[key] = value
            if key == "combined":
                state["irq"] = {"new0": [0], "new1": [0]} if value == 2 else {"old": [0, 1]}

        plan = dict(
            iface="en0",
            bdf="0000:00:00.0",
            changes=[
                dict(key="combined", before=1, target=2),
                dict(key="irq", before=state["irq"], target=[1, 2]),
            ],
        )
        path = self.root / "state.json"
        with (
            patch.object(ex, "current", side_effect=lambda k, *_: state[k]),
            patch.object(ex, "set_value", side_effect=change),
            patch.object(ex, "affinity", side_effect=lambda *_: state["irq"]),
        ):
            ex.apply(plan, path)
            self.assertEqual(state["irq"], {"new0": [1], "new1": [2]})
            self.assertTrue(ex.restore(path)["restored"])
            self.assertEqual(state, {"combined": 1, "irq": {"old": [0]}})

    def test_failed_restore_retains_backup(self):
        path = self.root / "txn"
        plan = dict(
            iface="en0",
            bdf="0000:00:00.0",
            changes=[dict(key="driver", before="igc", target="vfio-pci")],
            network={"up": False},
        )
        with (
            patch.object(ex, "set_value", side_effect=RuntimeError("failed")),
            patch.object(ex, "switch_driver", side_effect=RuntimeError("restore failed")),
            patch.object(ex, "current", return_value="vfio-pci"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Rollback"):
                ex.apply(plan, path)
            self.assertTrue(path.exists())

    def test_restore_defaults_preserves_driver_and_separate_port_values(self):
        state = self.root / "runtime.json"
        driver = dict(bdf="pci0", iface="en0", changes=[dict(key="driver", before="ixgbe")])
        records = [driver]
        for port, mtu in [(1, 1500), (2, 9000), (1, 3000)]:
            records.append(dict(bdf=f"pci{port}", iface=f"en{port}", changes=[dict(key="mtu", before=mtu)]))
        ex.save_history(state, records)
        values = {"en1": 5000, "en2": 5000}
        with (
            patch.object(ex, "STATE", self.root),
            patch.object(ex, "protect_port", side_effect=lambda bdf, _: "en" + bdf[-1]),
            patch.object(ex, "current", side_effect=lambda k, bdf, iface: values[iface]),
            patch.object(ex, "set_value", side_effect=lambda k, v, bdf, iface: values.update({iface: v})),
        ):
            self.assertTrue(ex.execute(dict(action="restore", expected=ex.revision(state)))["restored"])
            self.assertEqual(values, {"en1": 1500, "en2": 9000})
            self.assertEqual(ex.history(state), [driver])

    def test_management_protection(self):
        dev = self.root / "0000:00:00.0"
        (dev / "net/en0").mkdir(parents=True)
        (dev / "class").write_text("0x020000")
        with patch.object(ex, "PCI", self.root), patch.object(ex, "run", return_value='[{"dev":"en0"}]'):
            with self.assertRaisesRegex(ValueError, "Protected"):
                ex.protect_port(dev.name)

    def test_driver_restore_requires_matching_port_and_preview(self):
        port = "0000:01:00.0"
        saved = {
            "bdf": port,
            "iface": "eth1",
            "changes": [dict(key="driver", before="igc", target="vfio-pci")],
        }
        state = self.root / "runtime.json"
        state.write_text(json.dumps(saved))
        with (
            patch.object(ex, "STATE", self.root),
            patch.object(ex, "driver", return_value="vfio-pci"),
            patch.object(ex, "restore") as restore,
        ):
            request = {"bdf": port, "action": "driver-restore-preview"}
            preview = ex.execute(request)
            self.assertEqual(preview, saved)
            request.update(action="driver-restore", expected=preview)
            with self.assertRaises(ValueError):
                ex.execute(dict(request, bdf="0000:03:00.0"))
            with self.assertRaises(ValueError):
                ex.execute(dict(request, expected={}))
            state.write_text(json.dumps(dict(saved, changes=[dict(key="mtu")])))
            with self.assertRaises(ValueError):
                ex.execute(request)
            restore.assert_not_called()
            state.write_text(json.dumps(saved))
            ex.execute(request)
            restore.assert_called_once_with(state)
            state.write_text(json.dumps([saved, dict(changes=[dict(key="sched_rr")])]))
            ex.execute(request)
            restore.assert_called_with(state, 0)

    def test_uhd_subnet_and_ring_depth(self):
        target = self.root / "studio-uhd.conf"
        target.write_text("[dpdk_mac=00:01:02:03:04:06]\ndpdk_num_desc=2048\n")
        data = dict(
            mac="00:01:02:03:04:05",
            addr="192.0.2.2",
            ipv4="192.0.2.1/24",
            main=0,
            worker=1,
            mbufs=8191,
            descriptors=1024,
        )
        with patch.object(uhd, "all_cpu_ids", return_value=[0, 1]):
            for patch_data in (
                dict(addr="192.0.2.1"),
                dict(addr="192.0.3.2"),
                dict(ipv4="192.0.2.1"),
                dict(descriptors=1234),
            ):
                with self.subTest(patch_data=patch_data), self.assertRaises(ValueError):
                    uhd.render(dict(data, **patch_data), self.root)
            _, text = uhd.render(data, self.root)
        conf = configparser.ConfigParser()
        conf.read_string(text)
        self.assertEqual(conf["dpdk_mac=00:01:02:03:04:05"]["dpdk_num_desc"], "1024")
        self.assertEqual(conf["dpdk_mac=00:01:02:03:04:06"]["dpdk_num_desc"], "2048")
        self.assertNotIn("dpdk_num_desc", conf["use_dpdk=1"])

    def test_grub_transition(self):
        drop = self.root / "drop.cfg"
        drop.write_text("# prior")
        with (
            patch.object(ex, "STATE", self.root),
            patch.object(ex, "GRUB", drop),
            patch.object(ex.shutil, "which", return_value="update-grub"),
            patch.object(ex, "run"),
            patch.object(ex, "boot_state", return_value={}) as boot,
            patch.object(ex, "cpulist"),
            patch.object(
                ex, "read", side_effect=lambda p: "0-3" if p.name == "online" else p.read_text().strip()
            ),
        ):
            self.assertTrue(ex.grub_action("grub-apply", {"nohz_full": "2"})["pending"])
            boot.return_value = {"nohz_full": "2"}
            self.assertFalse(ex.grub_action("grub-status", {})["pending"])
            ex.grub_action("grub-restore", {})
            self.assertEqual(drop.read_text(), "# prior")

    def test_uhd_allowlist_preserves_device_parameters(self):
        original = "0000:03:00.0,rx_vec_en=0;0000:07:00.0"
        f = self.root / "studio-uhd.conf"
        f.write_text("[use_dpdk=1]\ndpdk_pci_allowlist=" + original + "\n")
        data = dict(
            mac="00:01:02:03:04:05", ipv4="192.0.2.1/24", main=1, worker=2, mbufs=8191, descriptors=512
        )
        with patch.object(uhd, "all_cpu_ids", return_value=[0, 1, 2]):
            _, text = uhd.render(data, self.root, "0000:c1:00.0")
            self.assertIn(original + ";0000:c1:00.0", text)
            f.write_text(text)
            self.assertEqual(uhd.render(data, self.root, "0000:03:00.0")[1], text)

    def test_uhd_independent_config(self):
        f = self.root / "studio-uhd.conf"
        f.write_text("[other]\nkey=kept\n")
        with patch.object(uhd, "all_cpu_ids", return_value=[0, 1, 2]):
            _, text = uhd.render(
                dict(
                    mac="00:01:02:03:04:05",
                    ipv4="192.0.2.1/24",
                    main=1,
                    worker=2,
                    mbufs=8191,
                    descriptors=512,
                ),
                self.root,
            )
        self.assertIn("key=kept", text)
        self.assertIn("dpdk_lcore=2", text)
        self.assertNotIn("dpdk", f.read_text())
