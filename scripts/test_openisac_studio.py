"""Offline checks for the Studio configuration model and shared CPU planning."""

from __future__ import annotations

import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

import bench_bs_cpu
import bench_ue_cpu
import bench_utils
from config_web_editor import ConfigEditorApp
from openisac_studio import config, isolation
from openisac_studio.config import ConfigDocument, enabled_if_rule_satisfied_for_data
from openisac_studio.threads import thread_layout, uplink_active

ROOT = Path(__file__).resolve().parents[1]


class ThreadLayoutTest(unittest.TestCase):
    def test_indexed_and_wrapped_vectors(self):
        cfg = {
            "cpu_cores": {"downlink_cpu_cores": [8, -1], "uplink_cpu_cores": [9, 4]},
            "uplink": {"enabled": True},
            "sensing": {"rx_channel_count": 0, "bi_enabled": False},
        }
        bs = thread_layout(cfg, side="bs")
        self.assertEqual([t.core for t in bs], [8, -1, 8, -1, 9, 4, 9, -1])
        self.assertEqual(bs[2].yaml_path, "cpu_cores.downlink_cpu_cores[0]")
        ue = {t.role: t for t in thread_layout(cfg, side="ue")}
        self.assertEqual(ue["ue.bit_processing_proc"].core, -1)
        self.assertEqual(ue["ue.tx_send"].core, 9)
        self.assertEqual(ue["ue.tx_send"].yaml_path, "cpu_cores.uplink_cpu_cores[0]")
        self.assertEqual(isolation.extract_critical_cores(cfg, side="ue"), [8, 9])
        self.assertNotIn("ue.sensing_process_proc", ue)
        for worker in ("demod", "ldpc"):
            role = ue[f"ue.{worker}_worker[0]"]
            self.assertEqual(role.core, -1)
            self.assertIsNotNone(role.yaml_path)

    def test_ue_worker_counts_and_backend(self):
        cfg = {
            "downlink_cpu_cores": [8, 6, 2],
            "demod_worker_cpu_cores": [3, -1],
            "ldpc_worker_cpu_cores": [9, 9, 0],
            "sensing_cpu_cores": [5, 7],
        }
        cpu = thread_layout(cfg, side="ue")
        self.assertEqual([t.core for t in cpu if t.module.endswith("worker")], [3, -1, 9, 9, 0])
        self.assertEqual([t.core for t in cpu if t.module == "sensing"], [5])
        for backend in ("cuda",):
            with self.subTest(backend=backend):
                gpu = thread_layout(cfg, side="ue", backend=backend)
                self.assertEqual([t.core for t in gpu], [8, 6, -1, -1])
                self.assertIsNone(gpu[2].yaml_path)
                self.assertEqual(gpu[2].module, "ldpc_worker")
                inline = thread_layout(
                    {**cfg, "cuda_ldpc_decoder_backend": "cpu"}, side="ue", backend=backend
                )
                self.assertEqual([t.module for t in inline], ["radio_rx", "ofdm_demod", "main"])

    def test_legacy_worker_sources(self):
        cfg = {"downlink_cpu_cores": [2, 3, 4, -1, 5]}
        workers = [t for t in thread_layout(cfg, side="ue") if t.module == "demod_worker"]
        self.assertEqual([t.core for t in workers], [-1, 5])
        self.assertEqual(workers[1].yaml_path, "cpu_cores.downlink_cpu_cores[4]")
        with self.assertRaises(ValueError):
            thread_layout({**cfg, "demod_worker_cpu_cores": [7]}, side="ue")

    def test_joint_rx_device_fallback_and_channel_order(self):
        channels = [
            {"rx_cpu_core": 9, "processing_cpu_core": 3},
            {"rx_cpu_core": 2, "processing_cpu_core": 4, "device_args": "B"},
            {"rx_cpu_core": 1, "processing_cpu_core": 5, "device_args": "A"},
            {"rx_cpu_core": 7, "processing_cpu_core": 6},
        ]
        cfg = {"radio_device": {"device_args": "A"}, "sensing": {"rx_channels": channels, "joint_rx": True}}
        for backend in ("cpu", "cuda"):
            threads = thread_layout(cfg, side="bs", backend=backend)
            rx = [(t.core, t.channels) for t in threads if t.module == "sensing_rx"]
            self.assertEqual(rx, [(9, (0, 2, 3)), (2, (1,))])
            self.assertEqual([t.core for t in threads if t.module == "sensing"], [3, 4, 5, 6])
        self.assertEqual(isolation.extract_critical_cores(cfg, side="bs"), [2, 9])
        roles = bench_bs_cpu.build_mod_role_map(cfg, 222)
        self.assertEqual(roles[(222, "9")], "bs:sensing_rx_loop_ch0")
        self.assertEqual(roles[(222, "3")], "bs:sensing_process_loop_ch0")
        self.assertNotIn((222, "1"), roles)
        cfg["sensing"]["rx_device_args"] = "B"
        self.assertEqual(isolation.extract_critical_cores(cfg, side="bs"), [1, 9])
        cfg["sensing"].update(joint_rx=False, rx_channel_count=2)
        self.assertEqual(isolation.extract_critical_cores(cfg, side="bs"), [2, 9])
        cfg["sensing"]["rx_channel_count"] = 0
        self.assertFalse(isolation.extract_critical_cores(cfg, side="bs"))

    def test_disabled_or_clipped_uplink_and_measurement(self):
        cfg = {"simulation": {"enable_uplink": True}, "uplink": {"enabled": False}, "uplink_cpu_cores": [5]}
        self.assertFalse(isolation.extract_critical_cores(cfg, side="ue"))
        cfg["uplink"].update(enabled=True, symbol_start=98, symbol_count=9, guard_symbols=1)
        self.assertFalse(uplink_active(cfg))
        cfg["uplink"]["symbol_start"] = 97
        self.assertTrue(uplink_active(cfg))
        cfg["uplink"].update(duplex_mode="fdd", symbol_count=0)
        self.assertTrue(uplink_active(cfg))
        cfg["measurement"] = {"measurement_enable": True}
        self.assertNotIn("bs.udp_recv", [t.role for t in thread_layout(cfg, side="bs")])
        cfg["measurement"]["measurement_mode"] = "internal_prbs"
        self.assertNotIn("bs.udp_recv", [t.role for t in thread_layout(cfg, side="bs")])

    @patch.object(isolation, "all_cpu_ids", return_value=[0, 2, 6, 15])
    def test_sparse_ids_and_single_cpu_override(self, _):
        bs = {"main_cpu_core": 2}
        ue = {"downlink_cpu_cores": [6, 15, -1]}
        plan = isolation.build_cpu_plan(bs, peer_data=ue, override_isolate_spec="6")
        self.assertEqual(plan["default_isolated_cpus"], [2, 6])
        self.assertEqual(plan["isolated_cpus"], [6])
        self.assertEqual(plan["bound_cpus"], [2])
        self.assertEqual(plan["system_cpus"], [0, 2, 15])
        spec = isolation.isolation_cli_spec(plan)
        self.assertEqual(isolation.plan_from_manual_spec(spec).reserved, [6])
        self.assertEqual(isolation.plan_from_manual_spec("2").reserved, [0, 2])
        with self.assertRaises(ValueError):
            isolation.build_cpu_plan(bs, override_isolate_spec="1")
        with self.assertRaises(ValueError):
            isolation.build_cpu_plan(bs, override_isolate_spec="0-1000000000")
        with self.assertRaises(RuntimeError):
            isolation.isolation_cli_spec(isolation.build_cpu_plan({"main_cpu_core": 4}))
        with self.assertRaises(RuntimeError):
            isolation.isolation_cli_spec(isolation.build_cpu_plan(bs, override_isolate_spec="0,2,6,15"))

    def test_tdd_defaults_and_resource_clipping(self):
        data = {
            "uplink.enabled": True,
            "enable_cfo_training_sequence": True,
            "data_resource_blocks": [{"symbol_start": 89, "symbol_count": 4, "subcarrier_count": 8}],
            "sensing.mask_blocks": [{"symbol_start": 1, "symbol_count": 3, "subcarrier_count": 4}],
        }
        self.assertEqual(config.tdd_symbol_sets_for_data(data), ({90}, set(range(91, 100))))
        self.assertEqual(config.sanitize_resource_blocks_around_tdd(data)[0]["removed_re"], 24)
        self.assertEqual(data["data_resource_blocks"][0]["symbol_count"], 1)
        self.assertEqual(config.clip_sensing_mask_blocks_around_cfo(data)["removed_re"], 4)
        self.assertEqual([b["symbol_start"] for b in data["sensing.mask_blocks"]], [1, 3])
        data["duplex_mode"] = "fdd"
        self.assertEqual(config.tdd_symbol_sets_for_data(data), (set(), set()))
        self.assertTrue(uplink_active(data))


class StudioConfigTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.build = Path(directory.name)
        self.app = ConfigEditorApp(ROOT, self.build)

    def preset(self, stem):
        path = self.build / f"{stem[:2]}.yaml"
        path.write_bytes((ROOT / "config" / f"{stem}.yaml").read_bytes())
        return path

    def test_all_presets_preserve_untouched_fields(self):
        for preset in sorted((ROOT / "config").glob("*.yaml")):
            with self.subTest(preset=preset.name):
                path = self.preset(preset.stem)
                side = preset.name[:2].lower()
                doc = ConfigDocument.load(side, path)
                for backend in ("cpu", "cuda"):
                    self.assertEqual(
                        thread_layout(doc.sections, side=side, backend=backend),
                        thread_layout(doc.data, side=side, backend=backend),
                    )
                expected = yaml.safe_load(preset.read_text())
                expected.setdefault("cpu_cores", {})["main_cpu_core"] = 27
                draft = doc.preview({"scalars": {"main_cpu_core": "27"}})
                self.assertEqual(path.read_bytes(), preset.read_bytes())
                draft.save()
                self.assertEqual(yaml.safe_load(path.read_text()), expected)

    def test_timing_bounds_and_visibility(self):
        bs = self.preset("BS_Sim_eRTM")
        ue = self.preset("UE_Sim_eRTM")
        self.app.save_config("bs", {"scalars": {"cp_length": "64", "uplink.bs_fft_advance_samples": "64"}})
        self.assertEqual(yaml.safe_load(bs.read_text())["uplink"]["bs_fft_advance_samples"], 64)
        for side, path, key, invalid in (
            ("bs", bs, "uplink.bs_fft_advance_samples", [-1, 65, "1.5", True, None]),
            ("ue", ue, "sensing.los_limit_samples", [-0.1, "-2", "nan", "inf", True]),
            ("ue", ue, "sfo_physical_frames", ["invalid", None]),
            ("ue", ue, "sensing.ertm_clock_compensate", [2, "invalid"]),
        ):
            for value in invalid:
                with self.subTest(key=key, value=value):
                    before = path.read_bytes()
                    with self.assertRaises(RuntimeError):
                        self.app.save_config(side, {"scalars": {key: value}})
                    self.assertEqual(path.read_bytes(), before)
        self.app.save_config(
            "ue",
            {
                "scalars": {
                    "sfo_physical_frames": False,
                    "sensing.ertm_clock_compensate": False,
                    "sensing.los_limit_samples": "0.25",
                }
            },
        )
        saved = yaml.safe_load(ue.read_text())
        self.assertFalse(saved["sync_tracking"]["sfo_physical_frames"])
        self.assertFalse(saved["sensing"]["ertm_clock_compensate"])
        self.assertEqual(saved["sensing"]["los_limit_samples"], 0.25)
        self.app.save_config("ue", {"scalars": {"uplink.enabled": False}})
        sensing = yaml.safe_load(ue.read_text())["sensing"]
        self.assertNotIn("ertm_clock_compensate", sensing)
        self.assertNotIn("sensing_delay_correction_mode", sensing)
        self.assertEqual(sensing["los_limit_samples"], 0.25)

    def test_absent_timing_defaults(self):
        for side in ("bs", "ue"):
            (self.build / f"{side.upper()}.yaml").write_text("ofdm_frame: {cp_length: 128}\n")
            fields = {f["key"]: f for s in self.app.load_config(side)["sections"] for f in s["fields"]}
            if side == "bs":
                advance = fields["uplink.bs_fft_advance_samples"]
                self.assertEqual(advance["default_text"], "0")
                self.assertFalse(enabled_if_rule_satisfied_for_data({}, advance["enabled_if"]))
            else:
                self.assertTrue(fields["sfo_physical_frames"]["value"])
                self.assertTrue(fields["sensing.ertm_clock_compensate"]["value"])
                limit = fields["sensing.los_limit_samples"]
                self.assertEqual(float(limit["default_text"]), -1)
                self.assertTrue(enabled_if_rule_satisfied_for_data({}, limit["enabled_if"]))
                self.assertFalse(
                    enabled_if_rule_satisfied_for_data({"sensing.bi_enabled": False}, limit["enabled_if"])
                )

    def test_sparse_channel_patch_and_empty_arrays(self):
        bs = self.preset("BS_OmniSDR_1T2R")
        expected = yaml.safe_load(bs.read_text())
        expected["sensing"]["rx_channels"][1]["rx_gain"] = 40.25
        expected["sensing"]["rx_channels"][1]["enable_sensing_output"] = False
        bs.write_text(yaml.safe_dump(expected))
        model = ConfigDocument.load("bs", bs).form()
        items = next(
            f["items"] for s in model["sections"] for f in s["fields"] if f["key"] == "sensing.rx_channels"
        )
        items[1]["rx_cpu_core"] = "14"
        self.app.save_config("bs", {"mapping_lists": {"sensing.rx_channels": items}})
        expected["sensing"]["rx_channels"][1]["rx_cpu_core"] = 14
        self.assertEqual(yaml.safe_load(bs.read_text()), expected)
        ue = self.preset("UE_Sim")
        self.app.save_config(
            "ue", {"scalars": {"demod_worker_cpu_cores": "", "ldpc_worker_cpu_cores": "-1, 0, -1"}}
        )
        cpu = yaml.safe_load(ue.read_text())["cpu_cores"]
        self.assertEqual(cpu["demod_worker_cpu_cores"], [])
        self.assertEqual(cpu["ldpc_worker_cpu_cores"], [-1, 0, -1])
        with self.assertRaises(RuntimeError):
            self.app.save_config("ue", {"scalars": {"ldpc_worker_cpu_cores": "1,,2"}})

    def test_joint_preview_is_read_only(self):
        path = self.preset("BS_X310RTxRx")
        before = path.read_bytes()
        plan = self.app.preview_cpu_plan("bs", {"scalars": {"sensing.joint_rx": True}})
        self.assertEqual(plan["isolated_cpus"], [1, 4, 8])
        self.assertEqual(plan["bound_cpus"], [1, 2, 3, 4, 5, 7, 8])
        self.assertEqual(path.read_bytes(), before)

    def test_cli_and_web_agree(self):
        bs, ue = self.preset("BS_Sim_eRTM"), self.preset("UE_Sim_eRTM")
        host = list(range(32))
        with patch.object(isolation, "all_cpu_ids", return_value=host):
            web = self.app.cpu_plan_for_tab("bs", isolate_both=True)
            cli = isolation.plan_from_yaml_files([bs, ue])
        self.assertEqual(web["isolated_cpus"], cli.reserved)
        self.assertEqual(web["process_cpus"], cli.process)
        self.assertEqual(web["system_cpus"], cli.system)
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/isolate_cpus.py"),
                "--dry-run",
                "--smt-siblings",
                "share",
                "--nic-irq",
                "off",
                "0-0",
            ],
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Reserved:", result.stdout)

    def test_benchmark_presets_use_runtime_sections(self):
        for preset in sorted((ROOT / "scripts").glob("bench*template.yaml")):
            with self.subTest(preset=preset.name):
                side = "ue" if preset.name.endswith("_ue_template.yaml") else "bs"
                cfg = bench_utils.load_yaml(preset)
                bench = bench_ue_cpu if side == "ue" else bench_bs_cpu
                spec = bench.build_isolated_cpu_spec(cfg)
                bench_utils.apply_fft_sample_rate_sweep(cfg, cfg, 50e6, 512)
                target = self.build / f"{side.upper()}.yaml"
                snapshot = copy.deepcopy(cfg)
                bench_utils.save_yaml(target, cfg)
                self.assertEqual(cfg, snapshot)
                sections = yaml.safe_load(target.read_text())
                self.assertTrue(all(isinstance(value, dict) for value in sections.values()))
                self.assertEqual(sections["ofdm_frame"]["fft_size"], 512)
                self.assertEqual(sections["rf_sampling"]["sample_rate"], 50e6)
                self.assertEqual(spec, bench.build_isolated_cpu_spec(sections))
                self.assertIn("main_cpu_core", sections["cpu_cores"])


if __name__ == "__main__":
    unittest.main()
