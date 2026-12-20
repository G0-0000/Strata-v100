"""STRATA_LAST_REQUEST_FILE: the newest accepted request is written to one file, overwritten each time."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service


class LastRequestFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="strata-last-request-")
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "last-request.json"
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "Hello.", max_context=4096), tok,
                           ChatTemplate(Path(__file__).parent / "chat_template.jinja"))

    def test_off_by_default(self):
        self.assertIsNone(self.svc.last_request_file)
        self.svc.begin_request("/v1/chat/completions", {"messages": [{"role": "user", "content": "secret"}]})
        self.assertFalse(self.path.exists())

    def test_writes_last_request_and_overwrites(self):
        self.svc.last_request_file = str(self.path)
        first = {"model": "m1", "stream": False, "messages": [{"role": "user", "content": "first prompt"}]}
        self.svc.begin_request("/v1/chat/completions", first)
        raw = self.path.read_text(encoding="utf-8")
        data = json.loads(raw)
        self.assertEqual(data["path"], "/v1/chat/completions")
        self.assertEqual(data["model"], "m1")
        self.assertFalse(data["stream"])
        self.assertIn("first prompt", data["input"])
        self.assertTrue(data["id"])
        self.assertTrue(data["started_at"])

        second = {"model": "m2", "stream": True, "messages": [{"role": "user", "content": "second prompt"}]}
        self.svc.begin_request("/v1/messages", second)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["path"], "/v1/messages")
        self.assertEqual(data["model"], "m2")
        self.assertTrue(data["stream"])
        self.assertIn("second prompt", data["input"])
        self.assertNotIn("first prompt", data["input"])

    def test_works_with_monitor_off(self):
        # independent of api_monitor: the file is written even when the in-memory monitor is disabled
        self.assertFalse(self.svc.api_monitor)
        self.svc.last_request_file = str(self.path)
        record = self.svc.begin_request("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]})
        self.assertIsNone(record)  # monitor still off
        self.assertTrue(self.path.exists())

    def test_env_sets_path(self):
        with mock.patch.dict(os.environ, {"STRATA_LAST_REQUEST_FILE": str(self.path)}):
            tok = ByteTokenizer()
            svc = Service(MockEngine(tok, "Hello.", max_context=4096), tok,
                          ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.assertEqual(svc.last_request_file, str(self.path))


if __name__ == "__main__":
    unittest.main()
