from pathlib import Path
import tempfile
import unittest

import yaml

from config_web_editor import ConfigEditorApp, enabled_if_rule_satisfied_for_data


class RadioDeviceConfigTest(unittest.TestCase):
    def test_editor_migrates_device_settings_on_save(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            build = Path(temporary)
            app = ConfigEditorApp(root, build)
            for role in ("bs", "ue"):
                path = build / f"{role.upper()}.yaml"
                preset = yaml.safe_load((root / f"config/{role.upper()}_OmniSDR.yaml").read_text())
                legacy = preset.pop("radio_device")
                preset["usrp_device"] = legacy
                for device in ({}, {"device_args": "serial=override"}):
                    with self.subTest(role=role, device=device):
                        if device:
                            preset["radio_device"] = device
                        path.write_text(yaml.safe_dump(preset))
                        app.save_config(role, {})
                        saved = yaml.safe_load(path.read_text())
                        self.assertNotIn("usrp_device", saved)
                        self.assertEqual(saved["radio_device"], legacy | device)
                        self.assertEqual(saved["radio"]["radio_backend"], "omnisdr")

    def test_joint_sensing_rx(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            build = Path(temporary)
            app = ConfigEditorApp(root, build)
            path = build / "BS.yaml"
            path.write_bytes((root / "config/BS_X310RTxRx.yaml").read_bytes())
            fields = {
                field["key"]: field
                for section in app.load_config("bs")["sections"]
                for field in section["fields"]
            }
            self.assertEqual(
                fields["sensing.joint_rx"]["enabled_if"], {"key": "radio_backend", "value": "uhd"}
            )
            for enabled in (True, False):
                app.save_config("bs", {"scalars": {"sensing.joint_rx": enabled, "tx_ahead_frames": 4}})
                saved = yaml.safe_load(path.read_text())
                self.assertEqual(saved.get("radio", {}).get("tx_ahead_frames"), 4 if enabled else None)
                sensing = saved["sensing"]
                self.assertIs(sensing["joint_rx"], enabled)
                self.assertEqual([channel["usrp_channel"] for channel in sensing["rx_channels"]], [0, 1])

    def test_uhd_timed_burst(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            build = Path(temporary)
            app = ConfigEditorApp(root, build)
            for role in ("bs", "ue"):
                path = build / f"{role.upper()}.yaml"
                path.write_bytes((root / f"config/{role.upper()}_X310_Duplex.yaml").read_bytes())
                fields = {
                    field["key"]: field
                    for section in app.load_config(role)["sections"]
                    for field in section["fields"]
                }
                self.assertEqual(
                    fields["timed_burst"]["enabled_if"], {"key": "radio_backend", "value": "uhd"}
                )
                for burst in (False, True):
                    for joint in (False, True):
                        data = {"radio_backend": "uhd", "timed_burst": burst}
                        if role == "bs":
                            data["sensing.joint_rx"] = joint
                        for key in ("tx_ahead_frames", "tx_advance_samples"):
                            rule = fields[key]["enabled_if"]
                            expected = burst or (role == "bs" and joint and key == "tx_ahead_frames")
                            self.assertEqual(enabled_if_rule_satisfied_for_data(data, rule), expected)
                            self.assertFalse(
                                enabled_if_rule_satisfied_for_data({**data, "radio_backend": "sim"}, rule)
                            )
                settings = {"timed_burst": True, "tx_ahead_frames": 3, "tx_advance_samples": 160}
                app.save_config(role, {"scalars": settings})
                saved = yaml.safe_load(path.read_text())["radio"]
                self.assertEqual({key: saved[key] for key in settings}, settings)
                app.save_config(role, {"scalars": {"radio_backend": "sim"}})
                self.assertEqual(yaml.safe_load(path.read_text())["radio"], {"radio_backend": "sim"})
