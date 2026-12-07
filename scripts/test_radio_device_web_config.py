from pathlib import Path
import tempfile
import unittest

import yaml

from config_web_editor import ConfigEditorApp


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
