"""Studio only subscribes to the local status stream and selected profile topics."""

import json
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

from openisac_studio import status
from openisac_studio.runtime import Runtime

zmq = status.zmq


@unittest.skipUnless(zmq and sys.platform == "linux", "Linux ZeroMQ IPC")
class StatusTest(unittest.TestCase):
    def setUp(self):
        self.pid = os.getpid()
        self.pub = zmq.Context.instance().socket(zmq.XPUB)
        self.addCleanup(self.pub.close, 0)
        self.pub.rcvtimeo = 2000
        self.pub.bind(f"ipc://@openisac.studio.v1.{os.geteuid()}.{self.pid}")
        self.reader = status.Subscriber("bs", self.pid)
        self.addCleanup(self.reader.close)
        self.packet = dict(
            version=1, pid=self.pid, side="bs", metrics={}, sensing=dict(channels=0, rd=None, iq=[])
        )

    def send(self, **changes):
        self.pub.send(b"status " + json.dumps(self.packet | changes).encode())
        self.assertTrue(self.reader.socket.poll(2000))

    def test_subscriptions_and_disconnect(self):
        self.assertIsNone(self.reader.sample({"radio_tx"}))
        self.assertEqual({self.pub.recv(), self.pub.recv()}, {b"\x01status ", b"\x01profile/radio_tx"})
        self.send()
        self.assertEqual(self.reader.sample({"radio_tx"}), self.packet)
        self.reader.sample({"rd"})
        self.assertEqual({self.pub.recv(), self.pub.recv()}, {b"\x00profile/radio_tx", b"\x01profile/rd"})
        self.reader.close()
        self.assertEqual({self.pub.recv(), self.pub.recv()}, {b"\x00status ", b"\x00profile/rd"})

    def test_ignore_other_processes_and_expire_stale_status(self):
        self.reader.sample(set())
        self.assertEqual(self.pub.recv(), b"\x01status ")
        for change in (dict(pid=self.pid + 1), dict(side="ue"), dict(version=2)):
            self.send(**change)
            self.assertIsNone(self.reader.sample(set()))
        self.send()
        self.assertEqual(self.reader.sample(set()), self.packet)
        with patch.object(time, "monotonic", return_value=self.reader.updated + 4):
            self.assertIsNone(self.reader.sample(set()))

    def test_missing_dependency(self):
        with patch.object(status, "zmq", None):
            self.assertIsNone(self.reader.sample(set()))
            self.assertIsNone(self.reader.socket)

    def test_external_process_is_observed_only(self):
        rt = Runtime(Path.cwd())
        rt.external["bs"] = (self.pid, "cpu")
        rt.latest["bs"] = self.packet
        self.assertFalse(rt.status(True)["programs"]["bs"]["managed"])
        with patch("openisac_studio.runtime.os.kill") as kill:
            rt.stop("bs")
            rt.close()
            kill.assert_not_called()
        rt.latest["bs"] = self.packet | dict(pid=self.pid + 1)
        self.assertIsNone(rt.status(True)["programs"]["bs"]["sensing"])
