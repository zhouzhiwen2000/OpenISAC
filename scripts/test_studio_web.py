"""Exercise the shipped UI and HTTP configuration boundary offline."""

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import yaml

from config_web_editor import ConfigEditorApp
from openisac_studio.web import create_app

ROOT = Path(__file__).resolve().parents[1]


class StudioWebTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.build = Path(temp.name)
        self.app = create_app(ConfigEditorApp(ROOT, self.build))
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    def test_program_dir_keeps_build_as_working_directory(self):
        programs = self.build / "bin"
        programs.mkdir()
        binary = programs / "BS"
        binary.write_text("#!/bin/sh\npwd > launched-from\n")
        binary.chmod(0o700)
        (self.build / "BS.yaml").write_bytes((ROOT / "config/BS_Sim.yaml").read_bytes())
        with TestClient(create_app(ConfigEditorApp(ROOT, self.build), program_dir=programs)) as client:
            self.assertEqual(client.get("/api/runtime").json()["available"]["bs"], ["cpu"])
            response = client.post("/api/runtime", json=dict(action="start", side="bs", backend="cpu"))
            self.assertEqual(response.status_code, 200, response.text)
            for _ in range(100):
                if client.get("/api/runtime?brief=1").json()["programs"]["bs"]["code"] is not None:
                    break
                time.sleep(0.01)
            second = client.post("/api/runtime", json=dict(action="start", side="bs", backend="cpu"))
            self.assertEqual(second.status_code, 200, second.text)
            logs = client.get("/api/runtime").json()["programs"]["bs"]["logs"]
            self.assertEqual(logs, [f"BS · PID {second.json()['pid']}"])
        self.assertEqual(Path((self.build / "launched-from").read_text().strip()), self.build.resolve())
        self.assertFalse((programs / "BS.yaml").exists())

    def test_profile_selections(self):
        def profile(side="bs", module="ofdm_mod", enabled=True):
            return self.client.post(
                "/api/runtime", json=dict(action="profile", side=side, module=module, enabled=enabled)
            )

        r = profile()
        self.assertEqual(r.json()["profiling"], {"bs": ["ofdm_mod"], "ue": []})
        self.assertEqual(profile(module="bogus").status_code, 400)
        self.assertEqual(profile(enabled="false").status_code, 400)
        self.assertEqual(profile(side="bogus").status_code, 400)
        self.assertFalse(profile(enabled=False).json()["profiling"]["bs"])

    def test_assets_and_origin(self):
        self.assertIn('rel="icon" type="image/svg+xml" href="/icon.svg"', self.client.get("/").text)
        page = self.client.get("/").text
        self.assertIn('id="app"', page)
        for legacy in ("config_web_editor.js", "config_web_editor.css", "hardware.js"):
            self.assertNotIn(legacy, page)
            self.assertEqual(self.client.get("/" + legacy).status_code, 404)
        for path in ("/", "/static/studio.mjs", "/static/studio.css"):
            self.assertEqual(self.client.get(path).status_code, 200)
        self.assertEqual(
            self.client.post(
                "/api/config/save", headers={"Origin": "http://foreign"}, json={"name": "bs"}
            ).status_code,
            403,
        )
        self.assertFalse((self.build / "BS.yaml").exists())
        self.assertEqual(self.client.get("/api/config?name=ue&template=BS_Sim.yaml").status_code, 400)
        self.assertEqual(self.client.get("/api/config?name=bs&template=../BS.yaml").status_code, 400)

    @patch("openisac_studio.radios._run")
    def test_discovery_and_channel_probe(self, run):
        def scan(**payload):
            return self.client.post("/api/radios", json=payload)

        self.assertEqual(scan(backend="sim").status_code, 400)
        run.assert_not_called()
        entry = "Device Address:\n    addr: 192.0.2.2\n    serial: 123\n    product: X310"
        run.return_value = entry
        self.assertEqual(scan(backend="uhd", device="addr=192.0.2.3").status_code, 400)
        run.assert_called_once_with("uhd_find_devices")
        run.side_effect = [
            entry,
            "RX Frontend: 0\n Antennas: TX/RX, RX2, CAL\n TX Frontend: 0\n Antennas: TX/RX",
        ]
        radio = scan(backend="uhd", device="192.0.2.2").json()["devices"][0]
        run.assert_called_with("uhd_usrp_probe", "--args", "addr=192.0.2.2")
        self.assertEqual(radio["rx"], [["TX/RX", "RX2"]])
        self.assertEqual(radio["tx"], [["TX/RX"]])
        run.side_effect = None
        run.return_value = '[{"serial":"OC123","rx_channels":2,"tx_channels":1}]'
        radio = scan(backend="omnisdr").json()["devices"][0]
        run.assert_called_with("och", "find", "--json")
        self.assertEqual(radio["rx"], [["RX"], ["RX"]])
        self.assertEqual(radio["tx"], [[]])
        run.side_effect = FileNotFoundError()
        for backend in ("uhd", "omnisdr"):
            self.assertEqual(scan(backend=backend).json(), {"devices": []})

    def test_radio_data_route(self):
        with patch("openisac_studio.web.command", return_value='[{"dev":"data0"}]') as command:
            self.assertEqual(self.client.get("/api/radio-route?addr=bad").status_code, 400)
            command.assert_not_called()
            result = self.client.get("/api/radio-route?addr=192.0.2.2")
            self.assertEqual(result.json(), {"interface": "data0"})
            command.assert_called_once_with("ip", "-j", "route", "get", "192.0.2.2")
            command.return_value = ""
            self.assertIsNone(self.client.get("/api/radio-route?addr=192.0.2.2").json()["interface"])

    def test_all_templates_preview_and_save(self):
        for path in sorted((ROOT / "config").glob("*.yaml")):
            with self.subTest(preset=path.name):
                role = path.name[:2]
                dest = self.build / (role + ".yaml")
                dest.unlink(missing_ok=True)
                payload = dict(name=role.lower(), template=path.name)
                self.assertTrue(self.client.get("/api/config", params=payload).json()["sections"])
                payload["scalars"] = {"main_cpu_core": "27"}
                self.assertIn(27, self.client.post("/api/cpu-plan", json=payload).json()["bound_cpus"])
                self.assertFalse(dest.exists())
                result = self.client.post("/api/config/save", json=payload)
                self.assertEqual(result.status_code, 200)
                expected = yaml.safe_load(path.read_text())
                expected.setdefault("cpu_cores", {})["main_cpu_core"] = 27
                self.assertEqual(yaml.safe_load(dest.read_text()), expected)

    def test_https_sessions_and_logout(self):
        server = create_app(ConfigEditorApp(ROOT, self.build), secret="test-only")
        with TestClient(server, base_url="https://testserver") as client:
            self.assertIn('href="/icon.svg"', client.get("/").text)
            icon = client.get("/icon.svg")
            self.assertEqual(icon.headers["content-type"], "image/svg+xml")
            self.assertEqual(icon.content, (ROOT / "site/public/images/icon.svg").read_bytes())
            self.assertEqual(client.get("/api/hardware").status_code, 401)
            self.assertEqual(client.post("/api/login", json={"password": "bad"}).status_code, 401)
            token = client.post("/api/login", json={"password": "test-only"})
            self.assertIn("HttpOnly", token.headers["set-cookie"])
            self.assertIn("Secure", token.headers["set-cookie"])
            self.assertEqual(client.get("/api/runtime").status_code, 200)
            self.assertEqual(
                client.post(
                    "/api/runtime", json={"action": "start", "side": "../bin", "backend": "cpu"}
                ).status_code,
                400,
            )
            with client.websocket_connect(
                "wss://testserver/ws/runtime", headers={"Origin": "https://testserver"}
            ) as ws:
                self.assertIn("history", ws.receive_json())
                self.assertIn("programs", ws.receive_json())
            client.post("/api/logout", json={})
            self.assertEqual(client.get("/api/runtime").status_code, 401)

    def test_session_expiry(self):
        with TestClient(
            create_app(ConfigEditorApp(ROOT, self.build), secret="test", ttl=0), base_url="https://testserver"
        ) as client:
            client.post("/api/login", json={"password": "test"})
            self.assertEqual(client.get("/api/runtime").status_code, 401)
