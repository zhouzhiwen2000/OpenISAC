from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from openisac_studio import executor, service


class StudioServiceTests(TestCase):
    def test_units(self):
        with self.assertRaises(ValueError):
            service.unit_files(0)
        socket, unit = service.unit_files(1234).values()
        self.assertIn("SocketUser=1234", socket)
        self.assertIn("SocketMode=0600", socket)
        self.assertIn(f"ListenStream={executor.SOCKET}", socket)
        self.assertIn(f"-I -S {service.PROGRAM} --uid 1234 --systemd", unit)

    @patch.object(service, "authorize")
    @patch.object(executor, "call")
    def test_existing_service(self, call, authorize):
        call.return_value = {"transaction": None}
        self.assertTrue(service.ensure())
        authorize.assert_not_called()
        call.side_effect = PermissionError()
        self.assertFalse(service.ensure())
        authorize.assert_not_called()

    @patch.object(service.os, "getuid", return_value=1000)
    @patch.object(Path, "is_dir", return_value=True)
    @patch.object(Path, "exists", return_value=True)
    @patch.object(service, "authorize")
    @patch.object(executor, "call")
    def test_setup(self, call, authorize, *_):
        call.side_effect = [FileNotFoundError(), {"transaction": None}, ConnectionRefusedError()]
        authorize.side_effect = [True, False]
        self.assertTrue(service.ensure())
        self.assertFalse(service.ensure())
        self.assertEqual(call.call_count, 3)
