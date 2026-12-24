# Derived from Splash (Apache-2.0): dev/tests/server_fixtures.py at upstream commit d40c250f. Modified for the Hy4 engine.
import sys
"""What the server tests share: fakes of the native engine, its process, the
tokenizer and the grammar compiler; the harness that serves a frontend over
them; request bodies and response readers for each API; and the PDFs and
launcher arguments several tests build."""

import base64
import contextlib
import dataclasses
import http.client
import inspect
import io
import json
import math
import os
import signal
import subprocess
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from llguidance import LLTokenizer
from openai import OpenAI
from openai._streaming import SSEDecoder
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

from dev.tests.server import native_peer
from server import backend as backend_api
from server import diagnostics, serve_options
from server import errors as api_errors
from server import frontend as request_frontend
from server import protocol as wire
from server import runtime as engine_runtime
from server import server as api
from server.chat_format import HY4, HY4_ARGS
from server.chat_templates import ChatTemplates
from server.dialects import responses as responses_dialect
from server.lru import LRUCache
from server.origins import parse_allowed_origin
from server.thinking import ThinkingCodec

# The deadline of a request prepared directly, which never expires.
FOREVER = math.inf
# The targets' native window, the context a start serves without --max-context
# (Hy4TargetDimensions::nativeContextTokens).
NATIVE_CONTEXT = 262144

def engine_ready(context=131_072, *, concurrency=4, chat_format=HY4):
    """The Ready an engine of `chat_format`'s family serving `context` tokens
    announces, with the mask rows of a draft of eight."""
    vocabulary, stops = 131072, (120025,)
    return wire.ReadyEvent(concurrency, context, False, vocabulary, 9, stops)


READY = engine_ready()


def serve_context(app, tokens):
    """Have `app`'s engine serve `tokens` of context from now on, as a relaunch
    whose plan holds that much announces."""
    runtime = app.backend.runtime
    runtime.capabilities = dataclasses.replace(
        runtime.capabilities, max_context_tokens=tokens
    )


# The generation APIs: Chat Completions, Responses and Messages.
PATHS = ("/v1/chat/completions", "/v1/responses", "/v1/messages")
# The weights section of the status document an engine answers a release
# request with once it gave the weights back (NativeRuntime::handleRelease).
RELEASED_WEIGHTS = {
    "idle_release_seconds": 600,
    "released": True,
    "restoring": False,
    "restores": 0,
    "restore_failures": 0,
}


def stays_connected():
    """Whether the client of a request prepared directly has left: never."""
    return False


def reserve_unbounded(size):
    """Reserve `size` more input bytes for a request prepared directly, which
    no input budget bounds."""


def byte_alphabet():
    byte_values = [
        *range(ord("!"), ord("~") + 1),
        *range(0xA1, 0xAD),
        *range(0xAE, 0x100),
    ]
    codepoints = list(byte_values)
    offset = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            codepoints.append(256 + offset)
            offset += 1
    return dict(zip(byte_values, map(chr, codepoints), strict=True))


def byte_backend(fragments):
    alphabet = byte_alphabet()
    vocabulary = {}
    for token_id in range(max(fragments) + 1):
        value = fragments.get(token_id, f"<unused_{token_id}>")
        token = "".join(alphabet[byte] for byte in value.encode())
        vocabulary[token] = token_id
    vocabulary["[UNK]"] = len(vocabulary)
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.decoder = decoders.ByteLevel()
    return backend


def grammar_tokenizers():
    """A tokenizer with a token per byte, the call and thinking delimiters
    and <eos>, and its llguidance tokenizer, to compile and match grammars."""
    vocabulary = {char: token for token, char in byte_alphabet().items()}
    vocabulary["[UNK]"] = len(vocabulary)
    vocabulary["<eos>"] = len(vocabulary)
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            pre_tokenizers.Split(Regex(""), behavior="isolated"),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens([
        HY4_ARGS.call_tag, HY4_ARGS.call_close, *HY4_ARGS.calls_tags,
        HY4_ARGS.key_open, HY4_ARGS.key_close, HY4_ARGS.value_open, HY4_ARGS.value_close,
        HY4.think_close, "<eos>",
    ])
    guidance = LLTokenizer(tokenizer.to_str(), eos_token=tokenizer.token_to_id("<eos>"))
    return tokenizer, guidance


class FakeTokenizer:
    def __init__(self):
        self.fragments = {
            1: "because ",
            2: "</thi",
            3: "nk:opensource>answer\n",
            4: "plain answer\n",
            5: (
                "<tool_calls:opensource><tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>"
                "Paris</arg_value:opensource></tool_call:opensource></tool_calls:opensource>\n"
            ),
            7: "<tool_calls:opensource><tool_call:opensource>time</tool_call:opensource></tool_calls:opensource>",
            8: (
                "<tool_calls:opensource><tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>"
                "3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>"
            ),
            9: (
                "<tool_calls:opensource><tool_call:opensource>weather</tool_call:opensource>"
                "<tool_call:opensource>time</tool_call:opensource></tool_calls:opensource>"
            ),
            10: '{"x":3}',
            11: (
                "<tool_calls:opensource><tool_call:opensource>multi_agent_v1__spawn_agent"
                "<arg_key:opensource>message</arg_key:opensource><arg_value:opensource>inspect</arg_value:opensource>"
                "</tool_call:opensource></tool_calls:opensource>\n"
            ),
            12: '{"x":',
            13: ("<tool_calls:opensource><tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Par"),
            14: "first ",
            15: "second\n",
            16: ("<tool_calls:opensource><tool_call:opensource>time</tool_call:opensource></tool_calls:opensource>\n"),
            17: "\n<tool_",
            18: (
                "calls:opensource><tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>"
                "Paris</arg_value:opensource></tool_call:opensource></tool_calls:opensource>\n"
            ),
            19: "<tool_ca",
            20: " \nalpha \t",
            21: "<tool_",
            22: (
                "calls:opensource><tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>"
                "Paris</arg_value:opensource></tool_call:opensource></tool_calls:opensource>"
            ),
            23: "\n beta \t\n",
            24: ("answer <<tool_calls:opensource><tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Par"),
            25: "nk:opensource>",
            26: "</think:opensource>",
            27: "answer\n",
            28: (
                "<tool_calls:opensource><tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>"
                "3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>\n"
            ),
        }
        self.backend_tokenizer = byte_backend(self.fragments)
        self.templates = []

    # Requests render as their generation prompt alone, a fixed prefix; the
    # source only has to be a template ChatTemplates can probe at startup.
    chat_template = (
        "{%- for message in messages %}"
        "{{- '<｜hy_start:opensource｜>' + message.role + '\\n' + message.content + '<｜hy_end:opensource｜>\\n' }}"
        "{%- endfor %}"
        "{%- if add_generation_prompt %}{{- '<｜hy_start:opensource｜>assistant\\n' }}{%- endif %}"
    )

    def apply_chat_template(self, messages, **kwargs):
        self.templates.append((messages, kwargs))
        rendered = ""
        if kwargs.get("add_generation_prompt"):
            rendered = "<｜hy_start:opensource｜>assistant\n<think:opensource>\n"
            if not kwargs.get("enable_thinking", True):
                rendered += "\n</think:opensource>\n\n"
        return rendered if kwargs.get("tokenize") is False else [101, 102]

    def __call__(self, text, **kwargs):
        return {"input_ids": [101, 102]}

    def decode(self, token_ids, **kwargs):
        return "".join(self.fragments[token] for token in token_ids)

    def convert_tokens_to_ids(self, token):
        return 26 if token == "</think:opensource>" else None


class TemplateTokenizer(FakeTokenizer):
    """Render real HF/Jinja templates while keeping the test runtime's tokens."""

    def __init__(self, template):
        super().__init__()
        from transformers import PreTrainedTokenizerFast

        self.renderer = PreTrainedTokenizerFast(tokenizer_object=self.backend_tokenizer)
        self.renderer.chat_template = template

    @property
    def chat_template(self):
        return self.renderer.chat_template

    def apply_chat_template(self, messages, **kwargs):
        self.templates.append((messages, kwargs))
        return self.renderer.apply_chat_template(messages, **kwargs)


class CharTokenizer(FakeTokenizer):
    """One token per character, so single-letter answer slots are exact."""

    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text)}

    def encode(self, text, **kwargs):
        return [ord(char) for char in text]

    def decode(self, token_ids, **kwargs):
        return "".join(chr(token) for token in token_ids)


class PassthroughStreamer:
    def __init__(self, tokenizer, callback, *args):
        self.tokenizer = tokenizer
        self.callback = callback
        self.stop_sequence = None

    def put_tokens(self, token_ids):
        text = self.tokenizer.decode(token_ids)
        if text:
            self.callback(text)

    def end(self):
        pass

    @staticmethod
    def count_reasoning_tokens(_chat_format, _thinking, _tool_calls=False):
        return 0


class Plan:
    def __init__(
        self,
        batches=(),
        reason="stop",
        block=False,
        error=None,
        exception=None,
        delay=0,
        before_start=False,
        after_terminal=False,
        matched_tokens=1,
        logits=None,
        start=None,
    ):
        self.batches = list(batches)
        self.reason = reason
        self.error = error
        self.exception = exception
        self.delay = delay
        self.matched_tokens = matched_tokens
        self.logits = logits
        # What the start found beside matched_tokens: prefix tokens, state
        # source and lost state; by default the matched prefix, in RAM.
        self.start = start or (
            matched_tokens,
            wire.StateSource.MEMORY if matched_tokens else wire.StateSource.NONE,
            False,
        )
        self.started = threading.Event()
        self.release = threading.Event()
        if not block:
            self.release.set()
        # Set when the call ends early, by its cancel or stop; `stopped` says
        # which.
        self.ended = threading.Event()
        self.stopped = False
        self.start_release = threading.Event()
        self.terminal = threading.Event()
        self.terminal_release = threading.Event()
        if not before_start:
            self.start_release.set()
        if not after_terminal:
            self.terminal_release.set()


class FakeCall:
    """A RuntimeCall the fake engine runs by its plan or, without one, that
    the test drives through emit() and complete()."""

    def __init__(self, runtime, request_id, request, on_event, on_complete, plan):
        self.runtime = runtime
        self.request_id = request_id
        self.request = request
        self.on_event = on_event
        self.on_complete = on_complete
        self.plan = plan
        # Every event it emitted.
        self.events = []
        self.callback_error = None
        self.end_requested = False
        self._result = None
        self._error = None
        self._done = False
        self._lock = threading.Lock()

    @property
    def done(self):
        with self._lock:
            return self._done

    @property
    def started(self):
        return any(isinstance(event, wire.StartEvent) for event in self.events)

    def emit(self, event):
        self.events.append(event)
        if self.on_event is None:
            return
        try:
            self.on_event(self, event)
        except Exception as error:
            if self.callback_error is None:
                self.callback_error = error
            self.cancel()

    def complete(self, *, result=None, error=None):
        with self._lock:
            if self._done:
                return False
            self._result = result
            self._error = error
            self._done = True
        if self.on_complete is not None:
            self.on_complete(self)
        return True

    def result(self, timeout=None):
        with self._lock:
            if not self._done:
                raise TimeoutError("fake runtime call is not complete")
            if self._error is not None:
                raise self._error
            return self._result

    def cancel(self):
        return self._request_end(stopped=False)

    def stop(self):
        return self._request_end(stopped=True)

    def _request_end(self, stopped):
        """RuntimeCall's one latch for a cancel or a stop."""
        with self._lock:
            if self._done or self.end_requested:
                return False
            self.end_requested = True
        if stopped:
            self.runtime.stop_count += 1
        else:
            self.runtime.cancel_count += 1
        if self.plan is not None:
            self.plan.stopped = stopped
            self.plan.ended.set()
            self.plan.start_release.set()
            self.plan.release.set()
            self.plan.terminal_release.set()
        return True


class FakeRuntime:
    """MultiplexedRuntime's stand-in. Each call runs the next of `plans`, or
    Plan([[4]]) once they run out, on a thread of its own; with manual=True
    the test drives every call."""

    def __init__(self, *plans, manual=False):
        self.plans = list(plans)
        self.manual = manual
        self.requests = []
        self.calls = []
        self.cancel_count = 0
        self.stop_count = 0
        self.closed = False
        self.ready = True
        self.capabilities = READY
        self.pending_limit = 32
        self.restart_count = 0
        self.last_start_seconds = 0.0
        self.spawned_at = None
        self.last_crash_trace = None
        self.status_event = native_peer.status_event()
        self.release_event = native_peer.status_event(weights=RELEASED_WEIGHTS)
        self.release_calls = 0
        self.threads = []

    @property
    def pending_count(self):
        return sum(not call.done for call in self.calls)

    def start(self):
        # The fake starts no engine: wait_ready reads it as the test sets it.
        pass

    def wait_ready(self, timeout=None):
        # The fake starts no engine: it is as ready as the test sets it.
        return self.ready

    def status(self, timeout=5.0, *, fail_unanswered=False):
        if timeout <= 0:
            raise ValueError("status timeout must be positive")
        if not self.ready:
            raise engine_runtime.EngineUnhealthy("native process is not ready")
        return self.status_event

    def release_weights(self, timeout=5.0):
        self.release_calls += 1
        if not self.ready:
            raise engine_runtime.EngineUnhealthy("native process is not ready")
        return self.release_event

    def submit(self, request, *, on_event=None, on_complete=None):
        if self.pending_count >= self.pending_limit:
            raise engine_runtime.PendingLimitExceeded("fake runtime is full")
        plan = None
        if not self.manual:
            plan = self.plans.pop(0) if self.plans else Plan([[4]])
        call = FakeCall(
            self,
            len(self.calls) + 1,
            request,
            on_event,
            on_complete,
            plan,
        )
        self.calls.append(call)
        self.requests.append(request)
        if plan is not None:
            thread = threading.Thread(target=self._run, args=(call,), daemon=True)
            self.threads.append(thread)
            thread.start()
        return call

    def _run(self, call):
        plan = call.plan
        request = call.request
        plan.start_release.wait(2)
        if call.done:
            return
        call.emit(wire.StartEvent(call.request_id, 0, plan.matched_tokens, *plan.start))
        plan.started.set()
        plan.release.wait(2)
        if plan.exception:
            call.complete(error=plan.exception)
            return
        if plan.error:
            call.complete(error=api_errors.ConstraintError(plan.error))
            return
        completion = 0
        if not plan.ended.is_set():
            offset = 0
            for batch in plan.batches:
                if plan.ended.is_set():
                    break
                tokens = tuple(batch)
                call.emit(wire.TokensEvent(call.request_id, offset, tokens))
                offset += len(tokens)
                completion += len(tokens)
                plan.ended.wait(plan.delay)
        # As the engine does, a stop before any output cancels the request.
        reason = (
            wire.FinishReason.STOP
            if plan.stopped and completion
            else wire.FinishReason.CANCELLED
            if plan.ended.is_set()
            else {
                "stop": wire.FinishReason.STOP,
                "length": wire.FinishReason.LENGTH,
                "bounded": wire.FinishReason.LENGTH,
            }[plan.reason]
        )
        plan.terminal.set()
        plan.terminal_release.wait(2)
        if reason == wire.FinishReason.CANCELLED:
            completion = 0
        done = wire.DoneEvent(
            call.request_id,
            reason,
            len(request.frame.prompt_tokens),
            completion,
            1_000,
            2_000,
            3_000,
            tuple(plan.logits) if plan.logits is not None else (),
            bounded=reason == wire.FinishReason.LENGTH and plan.reason == "bounded",
        )
        call.complete(result=done)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.ready = False
        for call in self.calls:
            call.cancel()
        for thread in self.threads:
            thread.join(2)

    def kill(self):
        # The engine is gone; its calls end as the test ends them.
        self.ready = False


def console_written():
    """Wait for the console lines printed so far to be written
    (diagnostics.flush_console); a failure once 5 s pass first."""
    if not diagnostics.flush_console(5.0):
        raise AssertionError("the console did not write its lines within 5 s")


def full_pipe():
    """A pipe that takes nothing more, as one whose reader stalled: its read
    end, its write end, blocking, and the bytes it holds."""
    unread, written = os.pipe()
    os.set_blocking(written, False)
    held = 0
    try:
        while True:
            held += os.write(written, b"x" * 65536)
    except BlockingIOError:
        os.set_blocking(written, True)
    return unread, written, held


class StalledConsole(io.StringIO):
    """A console that stops draining, as a pipe whose reader stalled: each
    write waits until `drained` is set, or 10 s; `writing` is set once one
    began."""

    def __init__(self, drained):
        super().__init__()
        self.drained = drained
        self.writing = threading.Event()

    def write(self, text):
        self.writing.set()
        self.drained.wait(10.0)
        return super().write(text)


class FakeOutput:
    def __init__(self):
        self._condition = threading.Condition()
        self._buffer = bytearray()
        self._closed = False

    def feed(self, data):
        with self._condition:
            if self._closed:
                raise BrokenPipeError("fake stdout is closed")
            self._buffer.extend(data)
            self._condition.notify_all()

    def read1(self, size):
        with self._condition:
            while not self._buffer and not self._closed:
                self._condition.wait()
            if not self._buffer:
                return b""
            count = min(size, len(self._buffer))
            result = bytes(self._buffer[:count])
            del self._buffer[:count]
            return result

    read = read1

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()


class FakeInput:
    def __init__(self, process):
        self._process = process
        self._condition = threading.Condition()
        self._reader = native_peer.ClientFrameReader()
        self._closed = False
        self.records = []
        self._read_fd, self._write_fd = os.pipe()

    def fileno(self):
        return self._write_fd

    def write(self, data):
        with self._condition:
            if self._closed:
                raise BrokenPipeError("fake stdin is closed")
            records = self._reader.feed(data)
            self.records.extend(records)
            self._condition.notify_all()
        for message, _raw in records:
            handler = self._process.input_handler
            if handler:
                handler(self._process, message)
        return len(data)

    def flush(self):
        return None

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            os.close(self._write_fd)
            os.close(self._read_fd)
            self._condition.notify_all()

    def messages(self, message_type):
        with self._condition:
            return [
                message
                for message, _raw in self.records
                if isinstance(message, message_type)
            ]

    def records_of(self, message_type):
        with self._condition:
            return [
                record for record in self.records if isinstance(record[0], message_type)
            ]

    def wait_for(self, message_type, count=1, timeout=1.0):
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                matches = [
                    message
                    for message, _raw in self.records
                    if isinstance(message, message_type)
                ]
                if len(matches) >= count:
                    return matches
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"did not receive {count} {message_type.__name__} frames"
                    )
                self._condition.wait(remaining)


class FakeProcess:
    _pids = iter(range(50_000, 60_000))

    def __init__(self, input_handler=None, initial_output=None):
        self.pid = next(self._pids)
        self.input_handler = input_handler
        self.stdout = FakeOutput()
        self.stdin = FakeInput(self)
        # It writes nothing to its stderr.
        self.stderr = io.BytesIO()
        self._condition = threading.Condition()
        self._exit_code = None
        # The fault signal it is dying by (crash), which no other signal
        # changes.
        self._fault = None
        if initial_output is None:
            self.send(READY)
        elif initial_output:
            self.stdout.feed(initial_output)

    def send(self, event):
        self.stdout.feed(native_peer.serialize_event(event))

    def close_stdout(self):
        self.stdout.close()

    def crash(self, fault):
        """Dies by signal `fault` as a real engine does: its output ends
        first, and its exit status is there to read a moment later."""
        with self._condition:
            self._fault = fault
        self.stdout.close()
        exit_later = threading.Timer(0.05, self._exit, (-fault,))
        exit_later.daemon = True
        exit_later.start()

    def poll(self):
        with self._condition:
            return self._exit_code

    def terminate(self):
        # The engine stops on SIGTERM as on stdin's end, and exits with EX_OK.
        self._exit(0)

    def kill(self):
        self._exit(-9)

    def _exit(self, code):
        with self._condition:
            if self._exit_code is not None:
                return
            self._exit_code = code if self._fault is None else -self._fault
            self._condition.notify_all()
        self.stdin.close()
        self.stdout.close()

    def wait(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while self._exit_code is None:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise subprocess.TimeoutExpired("fake-native", timeout)
                self._condition.wait(remaining)
            return self._exit_code


class FakeFactory:
    def __init__(self, handler=None, initial_output=None):
        self.handler = handler
        self.initial_output = initial_output
        self.processes = []

    def __call__(self):
        process = FakeProcess(self.handler, self.initial_output)
        self.processes.append(process)
        return process


def request(
    token,
    *,
    prompt_tokens=None,
    logical_max_output_tokens=32,
    priority=wire.RequestPriority.NORMAL,
    deadline=45.0,
    sampling=None,
    seed=0,
    constraint=wire.ConstraintMode.NONE,
    mask_provider=None,
    return_progress=False,
    score_tokens=(),
    generation_prompt_tokens=0,
):
    """A request whose deadline is `deadline` seconds from now."""
    frame = native_peer.request_frame(
        request_id=0,
        priority=priority,
        absolute_deadline_unix_micros=0,
        remaining_deadline_micros=0,
        logical_max_output_tokens=logical_max_output_tokens,
        prompt_tokens=prompt_tokens or (token, token + 1),
        sampling=sampling or wire.SamplingParameters(),
        seed=seed,
        constraint=constraint,
        score_tokens=score_tokens,
        flags=wire.RequestFlag.RETURN_PROGRESS
        if return_progress
        else wire.RequestFlag(0),
        generation_prompt_tokens=generation_prompt_tokens,
    )
    return engine_runtime.GenerationRequest(
        frame,
        time.monotonic() + deadline,
        mask_provider,
        wire.request_fingerprint(frame),
    )


def written_frame(process, call):
    return next(
        frame
        for frame in process.stdin.messages(wire.RequestFrame)
        if frame.request_id == call.request_id
    )


def send_success(process, call, *, lane=0, tokens=(10, 11, 12)):
    process.send(wire.StartEvent(call.request_id, lane, 0))
    process.send(wire.TokensEvent(call.request_id, 0, tokens[:2]))
    if tokens[2:]:
        process.send(wire.TokensEvent(call.request_id, 2, tokens[2:]))
    process.send(
        wire.DoneEvent(
            call.request_id,
            wire.FinishReason.STOP,
            len(written_frame(process, call).prompt_tokens),
            len(tokens),
            100,
            200,
            350,
            (),
        )
    )


class FakeConstraintFactory:
    def __init__(self):
        self.grammars = []

    def create(self, grammar, *, timeout=None, prefixes=None):
        self.grammars.append(grammar)
        return SimpleNamespace(commit=lambda _tokens: None, finish=lambda: None)

    def stats(self):
        return {}


class PassThroughConstraintFactory:
    """Leaves generation unconstrained, for tests that do not check grammars."""

    def create(self, grammar, *, timeout=None, prefixes=None):
        return None

    def stats(self):
        return {}


# Templates whose probe found no close of thinking: the close alone ends it.
NO_THINKING_END = {"return_value.select.return_value.thinking_end": None}


def main_args(**overrides):
    args = api.parse_args([])
    vars(args).update(overrides)
    return args


def make_frontend(
    tokenizer,
    backend,
    model,
    max_context,
    request_timeout,
    capacity,
    *,
    constraint_factory=None,
    thinking_codec=None,
    chat_format=HY4,
    chat_templates=None,
    **options,
):
    """A frontend over the tokenizer, with its chat templates probed as
    startup probes them, serving what an engine of `capacity` lanes announces
    for the requested context."""
    if constraint_factory is None:
        constraint_factory = PassThroughConstraintFactory()
    if thinking_codec is None:
        thinking_codec = ThinkingCodec()
    capabilities = engine_ready(max_context, concurrency=capacity)
    backend = backend or SimpleNamespace()
    runtime = getattr(backend, "runtime", None)
    if runtime is None:
        backend.runtime = SimpleNamespace(capabilities=capabilities)
    elif not isinstance(runtime, engine_runtime.MultiplexedRuntime):
        # A runtime that runs engines serves what they announce.
        runtime.capabilities = capabilities
    if chat_templates is None:
        chat_templates = ChatTemplates(
            tokenizer,
            opens_own_message=chat_format.opens_own_message,
            template_efforts=chat_format.template_efforts,
        )
    return request_frontend.Frontend(
        tokenizer,
        backend,
        model,
        request_timeout,
        constraint_factory=constraint_factory,
        chat_templates=chat_templates,
        chat_format=chat_format,
        thinking_codec=thinking_codec,
        response_store=responses_dialect.ResponseStore(),
        **options,
    )


def no_signed_thinking(signature):
    """The thinking resolver for converted requests that carry no signature."""
    raise AssertionError(f"unexpected thinking signature {signature!r}")


def make_job(request_id=101, *, constraint=None, temperature=0.0):
    return backend_api.Job(
        request_id=request_id,
        prompt_tokens=[11, 12, 13, 14],
        max_new_tokens=37,
        seed=0x123456789ABCDEF0,
        sampling=wire.SamplingParameters(
            temperature,
            0.75,
            17,
            presence_penalty=1.5,
            frequency_penalty=-0.25,
            repetition_penalty=1.125,
            min_p=0.125,
        ),
        deadline=time.monotonic() + 10.0,
        priority=wire.RequestPriority.FOREGROUND,
        constraint=constraint,
    )


class Harness:
    def __init__(
        self,
        runtime,
        tokenizer=None,
        queue_size=4,
        timeout=2,
        max_context=128,
        model="hy4",
        request_logger=lambda _record: None,
        constraint_factory=None,
        io_timeout=None,
        thinking_codec=None,
        api_key=None,
        max_request_bytes=serve_options.DEFAULT_MAX_REQUEST_BYTES,
        host="127.0.0.1",
        allowed_hosts=(),
        allowed_origins=(),
        thinking_end=None,
        **frontend_options,
    ):
        if sys.platform != "darwin":
            raise unittest.SkipTest("macOS kqueue HTTP connection loop")
        self.tokenizer = tokenizer or FakeTokenizer()
        runtime.pending_limit = queue_size
        self.backend = backend_api.NativeBackend(
            runtime,
            self.tokenizer,
            request_logger=request_logger,
            thinking_end=thinking_end,
        )
        self.app = make_frontend(
            self.tokenizer,
            self.backend,
            model,
            max_context,
            timeout,
            2,
            constraint_factory=constraint_factory,
            thinking_codec=thinking_codec,
            **frontend_options,
        )
        # The chat templates are probed once, before the frontend is built;
        # keep only request renders in a recording tokenizer.
        if isinstance(getattr(self.tokenizer, "templates", None), list):
            self.tokenizer.templates.clear()
        self.server = api.FrontendServer(
            (host, 0),
            self.app,
            request_capacity=queue_size,
            api_key=api_key,
            max_request_bytes=max_request_bytes,
            allowed_hosts=allowed_hosts,
            allowed_origins=map(parse_allowed_origin, allowed_origins),
        )
        # The server reads HTTP_IO_TIMEOUT per connection. A harness given its
        # own holds it until close(); patching only once setup has succeeded
        # never leaves it patched.
        self._io_timeout = None
        if io_timeout is not None:
            self._io_timeout = mock.patch.object(api, "HTTP_IO_TIMEOUT", io_timeout)
            self._io_timeout.start()
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        if headers is None:
            headers = {"Content-Type": "application/json"} if body is not None else {}
        data = json.dumps(body) if body is not None else None
        connection.request(method, path, data, headers)
        response = connection.getresponse()
        payload = response.read()
        connection.close()
        return response.status, response.getheader("Content-Type"), payload

    def raw_post(self, payload, length):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        connection.putrequest("POST", "/v1/chat/completions")
        connection.putheader("Content-Type", "application/json")
        connection.putheader("Content-Length", str(length))
        connection.endheaders(payload)
        response = connection.getresponse()
        body = response.read()
        connection.close()
        return response.status, body

    def open_stream(self, path, body):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        connection.request(
            "POST",
            path,
            json.dumps(body),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return connection, response

    def close(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()
        self.backend.close()
        if self._io_timeout is not None:
            self._io_timeout.stop()


class HarnessTestCase(unittest.TestCase):
    """A test case whose harnesses close when its test ends."""

    def harness(self, runtime=None, **kwargs):
        harness = Harness(runtime or FakeRuntime(), **kwargs)
        self.addCleanup(harness.close)
        return harness

    def _wait_for_http_active(self, admission, expected):
        deadline = time.monotonic() + 1
        while admission.stats()["active"] != expected and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(admission.stats()["active"], expected)


def chat_body(**extra):
    body = {
        "model": "hy4",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0,
    }
    body.update(extra)
    return body


def responses_body(**extra):
    body = {
        "model": "hy4",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello"}],
            }
        ],
        "temperature": 0,
    }
    body.update(extra)
    return body


def anthropic_body(**extra):
    body = {
        "model": "hy4",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 16,
        "temperature": 0,
    }
    body.update(extra)
    return body


def judgment_body(**overrides):
    body = {
        "id": "row-1",
        "state": {"evidence": "the sky is blue"},
        "question": "Is the claim supported?",
        "options": [
            {"id": "yes", "description": "supported"},
            {"id": "no", "description": "not supported"},
        ],
    }
    body.update(overrides)
    return body


def request_body(path, stream=False):
    if path == PATHS[1]:
        return responses_body(stream=stream, reasoning={"effort": "none"})
    body = chat_body(stream=stream, max_tokens=16)
    body.update(
        {"thinking": {"type": "disabled"}}
        if path == PATHS[2]
        else {"reasoning_effort": "none"}
    )
    return body


def tool_request(path, stream=False, schema=None):
    body = request_body(path, stream)
    parameters = {
        "type": "object",
        "properties": {"value": schema or {}},
        "required": ["value"],
    }
    tool = {"name": "echo", "parameters": parameters}
    if path == PATHS[0]:
        body["tools"] = [{"type": "function", "function": tool}]
    elif path == PATHS[1]:
        body["tools"] = [{"type": "function", **tool}]
    else:
        body["tools"] = [{"name": "echo", "input_schema": parameters}]
    return body


def rich_weather_tool():
    return {
        "type": "function",
        "function": {
            "name": "weather",
            "parameters": {
                "$defs": {
                    "city": {
                        "anyOf": [
                            {"type": "string", "enum": ["Paris", "Rome"]},
                            {"type": "null"},
                        ]
                    }
                },
                "type": "object",
                "properties": {"city": {"$ref": "#/$defs/city"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }


def reasoning_template(*, default=True, efforts=None):
    validation = ""
    if efforts is not None:
        validation = (
            "{% if reasoning_effort is defined and reasoning_effort not in "
            + repr(efforts)
            + " %}{{ raise_exception('unsupported effort') }}{% endif %}"
        )
    return (
        validation + "{% for message in messages %}"
        "{{ '<｜hy_start:opensource｜>' + message.role + '\\n' + message.content + '<｜hy_end:opensource｜>\\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<｜hy_start:opensource｜>assistant\\n' }}"
        "{% if enable_thinking | default("
        + ("true" if default else "false")
        + ") %}{{ '<think:opensource>\\n' }}"
        "{% else %}{{ '<think:opensource>\\n\\n</think:opensource>\\n\\n' }}{% endif %}{% endif %}"
    )


def next_sse_data(response):
    data = []
    while True:
        raw = response.readline()
        if not raw:
            return None
        line = raw.decode().rstrip("\r\n")
        if not line:
            if data:
                return "\n".join(data)
            continue
        if line.startswith("data:"):
            data.append(line[5:].lstrip())


def response_events(payload):
    events = []
    for block in payload.decode().strip().split("\n\n"):
        lines = block.splitlines()
        event = next(line[7:] for line in lines if line.startswith("event: "))
        data = json.loads(next(line[6:] for line in lines if line.startswith("data: ")))
        if data["type"] != event:
            raise AssertionError(f"SSE event mismatch: {event} != {data['type']}")
        events.append(data)
    return events


def stream_events(payload):
    chunks = (payload[i : i + 1] for i in range(len(payload)))
    return [
        event.json()
        for event in SSEDecoder().iter_bytes(chunks)
        if event.data != "[DONE]"
    ]


def openai_client(harness):
    host, port = harness.server.server_address
    return OpenAI(
        api_key="test",
        base_url=f"http://{host}:{port}/v1",
        max_retries=0,
        timeout=3,
    )


def keep_stop_signals(test):
    """Give the process its stop-signal handlers and mask back after `test`:
    serve takes the signals, and blocks them for the exec a test stubs."""
    for number in (signal.SIGTERM, signal.SIGINT):
        test.addCleanup(signal.signal, number, signal.getsignal(number))
    test.addCleanup(
        signal.pthread_sigmask,
        signal.SIG_SETMASK,
        signal.pthread_sigmask(signal.SIG_BLOCK, ()),
    )


def server_arguments(argv):
    """The server's own arguments in the launcher's command for it."""
    return argv[argv.index("server.server") + 1 :]


def interface_drift(fake, real):
    """Where `fake` departs from the class `real` it stands in for: each of
    real's public methods it lacks or takes other parameters for, and each of
    its properties and declared attributes it lacks. Annotations aside."""

    def parameters(function):
        return [
            (parameter.name, parameter.kind, parameter.default)
            for parameter in inspect.signature(function).parameters.values()
        ]

    drift = []
    members = dict(inspect.getmembers_static(real))
    for name in sorted({*members, *inspect.get_annotations(real)}):
        if name.startswith("_"):
            continue
        member = members.get(name)
        if inspect.isfunction(member):
            own = inspect.getattr_static(type(fake), name, None)
            if not inspect.isfunction(own) or parameters(own) != parameters(member):
                drift.append(f"method {name}")
        elif (member is None or isinstance(member, property)) and not hasattr(
            fake, name
        ):
            drift.append(f"attribute {name}")
    return drift
