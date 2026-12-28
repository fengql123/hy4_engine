import contextlib
from dataclasses import replace
import io
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dev.tests.server import native_peer
from dev.tests.server.server_fixtures import FOREVER, FakeTokenizer, make_frontend
from server import protocol, server, serve_options
from server.dialects import anthropic, openai
from server.errors import APIError


class Hy4Tests(unittest.TestCase):
    def test_only_installed_weight(self):
        for args in (["elsewhere"], ["--served-model-name", "alias"], ["--draft", "x"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    server.parse_args(args)

    def test_cache_and_command(self):
        args = server.parse_args(["--max-cache-disk", "1G", "--persistent-cache",
                                  "--cache-dir", "/tmp/test", "--verify-rows", "all"])
        self.assertEqual(serve_options.engine_argv(args), [
            "auto", "auto", str(1 << 30), "--persistent-cache", "on",
            "--cache-dir", "/tmp/test", "--verify-rows", "all"])
        cmd = server._native_command(args, "/installed")
        self.assertEqual(cmd[:3], [str(server.ROOT / "build/hy4"), "serve-native", "/installed"])

    def test_expert_usage_has_a_count_for_every_expert(self):
        rows = [line.split() for line in server.EXPERT_USAGE.read_text().splitlines()]
        self.assertEqual({len(row) for row in rows}, {512})
        self.assertEqual(len(rows), 41)
        self.assertTrue(all(any(map(int, row)) for row in rows))

    def test_harness_ancestry_round_trip(self):
        frame = native_peer.request_frame(prompt_tokens=(101, 102))
        hints = replace(frame, expert_history=(10101, 4343))
        self.assertEqual(protocol.request_fingerprint(frame), protocol.request_fingerprint(hints))
        data = protocol.serialize_message(hints)
        self.assertEqual(native_peer.ClientFrameReader().feed(data)[0][0], hints)

    def test_dialect_routes_without_socket(self):
        app = make_frontend(FakeTokenizer(), None, "hy4", 128, 1, 2)
        exchange = SimpleNamespace(app=app)
        self.assertEqual(app.model_names, ("hy4",))
        messages = [{"role": "user", "content": "hello"}]
        for path, module, prompt in (
            ("/v1/completions", openai, {"prompt": "hello"}),
            ("/v1/chat/completions", openai, {"messages": messages}),
            ("/v1/messages", anthropic, {"messages": messages}),
        ):
            handler = server.ROUTES["POST", path].handler
            for stream in (True, False):
                body = dict(prompt, model="hy4", max_tokens=4, stream=stream)
                with self.subTest(path=path, stream=stream):
                    job, reply = handler(exchange, body, FOREVER)
                    self.assertEqual(job.max_new_tokens, 4)
                    self.assertIs(reply.func, module.stream if stream else module.complete)
                    with self.assertRaises(APIError) as exc:
                        handler(exchange, dict(body, model="other"), FOREVER)
                    self.assertEqual(exc.exception.status, 404)
