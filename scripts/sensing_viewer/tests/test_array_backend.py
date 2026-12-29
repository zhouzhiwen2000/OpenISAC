from __future__ import annotations

import json
import os
import signal
import subprocess
import unittest
from unittest import mock

_PREVIOUS_BACKEND = os.environ.get("OPENISAC_BACKEND")
os.environ["OPENISAC_BACKEND"] = "cpu"
try:
    from sensing_viewer import array_backend
finally:
    if _PREVIOUS_BACKEND is None:
        os.environ.pop("OPENISAC_BACKEND", None)
    else:
        os.environ["OPENISAC_BACKEND"] = _PREVIOUS_BACKEND


class IntelBackendProbeTest(unittest.TestCase):
    @staticmethod
    def _result(*, returncode=0, payload=None, stdout="", stderr=""):
        if payload is not None:
            stdout += f"{array_backend._INTEL_PROBE_MARKER}{json.dumps(payload)}\n"
        return subprocess.CompletedProcess(
            args=["python3", "-c", "probe"],
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
        )

    @mock.patch.object(array_backend.subprocess, "run")
    def test_success_returns_device_name(self, run_mock):
        run_mock.return_value = self._result(
            payload={"status": "ok", "device": "Intel Arc A770"},
        )

        available, detail = array_backend._probe_intel_backend()

        self.assertTrue(available)
        self.assertEqual(detail, "Intel Arc A770")

    @mock.patch.object(array_backend.subprocess, "run")
    def test_no_gpu_falls_back_cleanly(self, run_mock):
        run_mock.return_value = self._result(payload={"status": "no-gpu"})

        available, detail = array_backend._probe_intel_backend()

        self.assertFalse(available)
        self.assertEqual(detail, "No Intel GPU device was detected")

    @mock.patch.object(array_backend.subprocess, "run")
    def test_native_crash_is_reported_without_crashing_parent(self, run_mock):
        run_mock.return_value = self._result(returncode=-signal.SIGSEGV)

        available, detail = array_backend._probe_intel_backend()

        self.assertFalse(available)
        self.assertEqual(
            detail,
            "Intel GPU probe process terminated by SIGSEGV (11)",
        )

    @mock.patch.object(array_backend.subprocess, "run")
    def test_timeout_falls_back_cleanly(self, run_mock):
        run_mock.side_effect = subprocess.TimeoutExpired(
            cmd=["python3", "-c", "probe"],
            timeout=2.5,
        )

        available, detail = array_backend._probe_intel_backend(timeout_s=2.5)

        self.assertFalse(available)
        self.assertEqual(detail, "Intel GPU probe timed out after 2.5s")

    @mock.patch.object(array_backend.subprocess, "run")
    def test_malformed_result_falls_back_cleanly(self, run_mock):
        run_mock.return_value = self._result(
            stdout=f"{array_backend._INTEL_PROBE_MARKER}not-json\n",
        )

        available, detail = array_backend._probe_intel_backend()

        self.assertFalse(available)
        self.assertIn("returned an invalid result", detail)


if __name__ == "__main__":
    unittest.main()
