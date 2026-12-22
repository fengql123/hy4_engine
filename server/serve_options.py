# Derived from Splash (Apache-2.0): server/serve_options.py at upstream commit d40c250f. Modified for the Hy4 F4s engine.
"""Options shared by the HTTP server and the native F4s runtime."""

import argparse
import copy
import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from . import origins, request_fields, unix_socket
from .chat_format import REASONING_EFFORTS
from .http_security import validate_api_key
from .protocol import MAX_THINKING_END_TOKENS, SAMPLING_FIELDS

MAX_CONTEXT_TOKENS = 1048576
# The suffixes of a --max-context: K, 1024 tokens, and M, a million.
_CONTEXT_UNITS = {"K": 1024, "M": 1000000}
DEFAULT_MAX_REQUEST_BYTES = 128 * 1024 * 1024
DEFAULT_QUEUE_SIZE = 32
# The requests the engine decodes at once unless --max-concurrent-requests
# says otherwise (ExecutionLimits::defaultLanes), and the most it can
# (HY4_MAXIMUM_BATCH_WIDTH).
DEFAULT_CONCURRENT_REQUESTS = 4
MAX_CONCURRENT_REQUESTS = 8
DEFAULT_PORT = 8000
_SIZE_UNITS = {
    unit + suffix: 1024**power
    for power, unit in enumerate(("K", "M", "G"), 1)
    for suffix in ("", "B", "IB")
}
# A size's number: whole, or with a fraction before a unit (2.5G).
_SIZE_NUMBER = re.compile(r"\d+(\.\d+)?")


def parse_max_context(value):
    """'auto' (None), or a token count with an optional _CONTEXT_UNITS suffix,
    up to the native frame limit."""
    normalized = value.strip().upper()
    if normalized == "AUTO":
        return None
    number, multiplier = normalized, 1
    if normalized[-1:] in _CONTEXT_UNITS:
        number, multiplier = normalized[:-1], _CONTEXT_UNITS[normalized[-1]]
    try:
        tokens = int(number) * multiplier
    except ValueError:
        tokens = 0
    if not 1 <= tokens <= MAX_CONTEXT_TOKENS:
        raise argparse.ArgumentTypeError(
            "must be 'auto' or a token count up to 1048576, such as 100K or 1M "
            "(K = 1024 tokens, M = 1000000 tokens)"
        )
    return tokens


def parse_max_memory(value):
    """'auto' (None), or a byte count with an optional K, M or G suffix; a
    count with a suffix may have a fraction (2.5G), rounded down to whole
    bytes."""
    normalized = value.strip().upper()
    if normalized == "AUTO":
        return None
    multiplier = 1
    for suffix in sorted(_SIZE_UNITS, key=len, reverse=True):
        if normalized.endswith(suffix):
            normalized, multiplier = normalized[: -len(suffix)], _SIZE_UNITS[suffix]
            break
    number = _SIZE_NUMBER.fullmatch(normalized)
    size = 0
    if number and (multiplier > 1 or not number.group(1)):
        size = int(Decimal(normalized) * multiplier)
    if not 1 <= size <= 2**63 - 1:
        raise argparse.ArgumentTypeError(
            "must be 'auto' or a positive byte count such as 32G or 2.5G"
        )
    return size


def parse_max_cache_disk(value):
    """'auto' (None), 0 for no SSD cache, or a byte count with an optional K, M
    or G suffix."""
    if value.strip() == "0":
        return 0
    try:
        return parse_max_memory(value)
    except argparse.ArgumentTypeError:
        raise argparse.ArgumentTypeError(
            "use auto, 0 to disable, or a size such as 16G"
        ) from None


def parse_max_cache_disk_writes(value):
    """0 for no write budget, or a byte count a day with an optional K, M or G
    suffix."""
    if value.strip() == "0":
        return 0
    try:
        size = parse_max_memory(value)
    except argparse.ArgumentTypeError:
        size = None
    if size is None:
        raise argparse.ArgumentTypeError("use 0 for no limit, or a size such as 200G")
    return size


def _memory_size(value, example, choices):
    """'auto' (None), one of `choices` as given in lowercase, or a byte count
    with an optional K, M or G suffix: the memory of a store the engine plans
    when it is auto. The engine refuses a size below the store's smallest."""
    normalized = value.strip().lower()
    if normalized == "auto":
        return None
    if normalized in choices:
        return normalized
    try:
        return parse_max_memory(value)
    except argparse.ArgumentTypeError:
        options = ", ".join(("auto", *choices))
        raise argparse.ArgumentTypeError(
            f"use {options}, or a size such as {example}"
        ) from None


def parse_expert_memory(value):
    return _memory_size(value, "16G", ("off",))


def parse_cache_dir(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("must name a directory")
    return Path(value).expanduser().absolute()


def parse_request_size(value):
    try:
        size = parse_max_memory(value)
    except argparse.ArgumentTypeError:
        size = None
    if size is None:
        raise argparse.ArgumentTypeError("must be a positive byte count such as 128M")
    return size


# The units a duration takes after its number; seconds without one.
_DURATION_UNITS = {"s": 1, "m": 60, "h": 3600}


def _duration_seconds(value):
    """A duration in seconds, written as seconds or with an s, m or h suffix;
    None unless positive and finite."""
    text = value.strip().lower()
    unit = _DURATION_UNITS.get(text[-1:])
    try:
        seconds = float(text[:-1]) * unit if unit else float(text)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def parse_request_timeout(value):
    if (seconds := _duration_seconds(value)) is None:
        raise argparse.ArgumentTypeError(
            "must be a positive duration such as 30m, 2h or 3600"
        )
    return seconds


def parse_idle_release(value):
    """--idle-release in seconds, math.inf for off."""
    if value.strip().lower() == "off":
        return math.inf
    if (seconds := _duration_seconds(value)) is None:
        raise argparse.ArgumentTypeError(
            "must be off or a positive duration such as 30m, 2h or 600"
        )
    return seconds


def idle_release_text(seconds):
    """--idle-release as the server's and the engine's command lines spell it."""
    return "off" if math.isinf(seconds) else str(seconds)


def parse_queue_size(value):
    try:
        size = int(value)
    except ValueError:
        size = 0
    if size <= 0:
        raise argparse.ArgumentTypeError(
            "must be a positive number of requests such as 32"
        )
    return size


def parse_concurrent_requests(value):
    try:
        requests = int(value)
    except ValueError:
        requests = 0
    if not 1 <= requests <= MAX_CONCURRENT_REQUESTS:
        raise argparse.ArgumentTypeError(
            f"must be a number of requests from 1 to {MAX_CONCURRENT_REQUESTS}"
        )
    return requests


def parse_decode_share(value):
    try:
        share = float(value)
    except ValueError:
        share = math.nan
    if not math.isfinite(share) or share < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative number such as 0.5")
    return share


def parse_expert_cache_bias(value):
    """The lossy expert-cache routing penalty, 0..2 (0 = exact routing)."""
    try:
        penalty = float(value)
    except ValueError:
        penalty = math.nan
    if not math.isfinite(penalty) or penalty < 0 or penalty > 2:
        raise argparse.ArgumentTypeError("must be a number from 0 to 2 such as 0.1")
    return penalty


def parse_host(value):
    """An address to bind, which the bind checks, or unix:PATH with the path
    of a UNIX socket."""
    if unix_socket.path(value) == "":
        raise argparse.ArgumentTypeError(
            "unix: needs the socket's path, such as unix:/tmp/splash.sock"
        )
    return value


def parse_allowed_origin(value):
    """An --allowed-origin value as the server compares Origin headers with it."""
    try:
        return origins.parse_allowed_origin(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _origin_text(origin):
    """A parsed --allowed-origin value as parse_allowed_origin reads it back."""
    if origin == origins.ANY_ORIGIN:
        return origin
    scheme, host, port = origin
    authority = f"[{host}]" if ":" in host else host
    return f"{scheme}://{authority}" + ("" if port is None else f":{port}")


def parse_api_key(value):
    try:
        return validate_api_key(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def parse_reasoning_effort(value):
    if value not in REASONING_EFFORTS:
        raise argparse.ArgumentTypeError(
            f"must be one of {', '.join(REASONING_EFFORTS)}"
        )
    return value


def parse_sampling_default(value):
    """A --sampling-default NAME=VALUE as (name, number), a number a request
    may set (request_fields.sampling_refusal): `splash serve` refuses one
    before it downloads anything. The app's Sampling defaults field
    (LaunchOption.samplingDefaults) takes the same names and forms, and
    leaves the ranges to this check."""
    name, separator, number = value.partition("=")
    if not separator or name not in SAMPLING_FIELDS:
        raise argparse.ArgumentTypeError(
            f"must be NAME=VALUE, NAME one of {', '.join(SAMPLING_FIELDS)}"
        )
    try:
        parsed = int(number) if name == "top_k" else float(number)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{name} must be {'an integer' if name == 'top_k' else 'a number'}"
        ) from None
    if (refusal := request_fields.sampling_refusal(name, parsed)) is not None:
        raise argparse.ArgumentTypeError(refusal)
    return name, parsed


def parse_thinking_token_budget(value):
    try:
        tokens = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a nonnegative integer") from None
    if tokens < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return tokens


# The help's option groups, in the order `splash serve --help` lists them:
GROUPS = (
    ("network", "network and access"),
    ("memory", "memory and context"),
    ("cache", "SSD cache"),
    ("api", "API"),
    ("requests", "requests"),
)


@dataclass(frozen=True)
class EngineArgument:
    """How the server passes an option on to the engine's serve-native. The
    server leaves out an optional one at the option's default, which must
    equal the engine's own (native_arguments_test.cpp pins the KV and state
    verification rows and activations)."""

    # The engine's flag, or the slot of its positional argument after
    # MODEL_DIRECTORY. An optional positional comes after every required
    # one, so leaving it out moves none.
    at: str | int
    # A parsed value as the engine's command line spells it.
    text: Callable[[object], str] = str
    # Written at the default too: the engine requires MAX_CONTEXT and
    # MAX_MEMORY.
    required: bool = False


def _auto_text(value):
    """A value whose default None the engine spells auto."""
    return "auto" if value is None else str(value)


def _spelled(text):
    """The text of a switch, which the engine takes as a flag's value."""
    return lambda _value: text


@dataclass(frozen=True)
class ServeOption:
    """An option of both commands, how the launcher passes it on, and how
    the server passes it on to the engine (None: the server keeps it)."""

    flag: str
    # The key of the help group that lists it (GROUPS).
    group: str
    # add_argument's keywords, help included.
    options: dict
    # The environment variable that gives the default.
    environment: str | None = None
    # A secret reaches the server in its environment variable, never on its
    # command line, where other processes can read it.
    secret: bool = False
    # A parsed value as the server's command line spells it.
    text: Callable[[object], str] = str
    engine: EngineArgument | None = None

    @property
    def dest(self):
        return self.flag.removeprefix("--").replace("-", "_")

    def default(self):
        if self.environment is not None:
            return os.environ.get(self.environment)
        return self.options.get("default")


SERVE_OPTIONS = (
    ServeOption(
        "--host",
        "network",
        dict(
            type=parse_host,
            default="127.0.0.1",
            metavar="ADDRESS",
            help="HTTP bind address (default: 127.0.0.1; 0.0.0.0 for all IPv4 "
            "interfaces; unix:PATH for a UNIX socket); clients use an IP "
            "address, localhost or a name given with --allowed-host",
        ),
    ),
    ServeOption(
        "--allowed-host",
        "network",
        dict(
            action="append",
            default=[],
            metavar="HOST",
            help="additional HTTP Host name to accept, e.g. mymac.local; does not "
            "change the bind address (repeatable)",
        ),
    ),
    ServeOption(
        "--allowed-origin",
        "network",
        dict(
            action="append",
            default=[],
            type=parse_allowed_origin,
            metavar="ORIGIN",
            help="origin whose pages may call the API from a browser or webview, "
            "e.g. tauri://localhost; '*' for any (repeatable)",
        ),
        text=_origin_text,
    ),
    ServeOption(
        "--api-key",
        "network",
        dict(
            type=parse_api_key,
            metavar="KEY",
            help="require this key as a bearer token or x-api-key on every route "
            "but /health and /ready (default: HY4_API_KEY)",
        ),
        environment="HY4_API_KEY",
        secret=True,
    ),
    ServeOption(
        "--max-memory",
        "memory",
        dict(
            type=parse_max_memory,
            default=None,
            metavar="SIZE",
            help="Metal memory budget in place of the automatic one, e.g. 28G, up "
            "to the GPU's recommended working set less a margin (default: auto, "
            "which also leaves a tenth of the Mac's memory unwired)",
        ),
        engine=EngineArgument(1, text=_auto_text, required=True),
    ),
    ServeOption(
        "--max-context",
        "memory",
        dict(
            type=parse_max_context,
            default=None,
            metavar="TOKENS",
            help="context token limit, e.g. 100K or 1M (K = 1024 tokens, M = "
            "1000000 tokens), at most 1048576 (default: auto)",
        ),
        engine=EngineArgument(0, text=_auto_text, required=True),
    ),
    ServeOption(
        "--expert-memory",
        "memory",
        dict(
            type=parse_expert_memory,
            default=None,
            metavar="SIZE",
            help="expert cache size, e.g. 16G, auto or off for minimum retention",
        ),
        engine=EngineArgument("--expert-memory"),
    ),
    ServeOption(
        "--idle-release",
        "memory",
        dict(
            type=parse_idle_release,
            default=None,
            metavar="DURATION",
            help="time without a request before the engine unwires its memory and "
            "frees the weights: seconds, or with an s, m or h suffix, e.g. 30m "
            "(default: 10m); off keeps both, though POST /v1/memory/release "
            "still frees the weights",
        ),
        text=idle_release_text,
        engine=EngineArgument("--idle-release", text=idle_release_text),
    ),
    ServeOption(
        "--max-cache-disk",
        "cache",
        dict(
            type=parse_max_cache_disk,
            default=None,
            metavar="SIZE",
            help="SSD quota for cached KV pages and states: auto follows the "
            "volume, a quarter of its free space beyond a floor of 10G (5%% of "
            "a volume under 200G), at most 32G; a size such as 16G is held as "
            "given while the volume keeps that floor; 0 disables (default: auto)",
        ),
        engine=EngineArgument(2),
    ),
    ServeOption(
        "--max-cache-disk-writes",
        "cache",
        dict(
            type=parse_max_cache_disk_writes,
            default=0,
            metavar="SIZE",
            help="the most the SSD cache writes a day, e.g. 200G; the state a "
            "conversation resumes from and KV pages pass it (default: 0, no "
            "limit)",
        ),
        engine=EngineArgument("--max-cache-disk-writes"),
    ),
    ServeOption(
        "--persistent-cache",
        "cache",
        dict(
            action="store_true",
            default=False,
            help="keep the SSD cache across restarts",
        ),
        engine=EngineArgument("--persistent-cache", text=_spelled("on")),
    ),
    ServeOption(
        "--cache-dir",
        "cache",
        dict(
            type=parse_cache_dir,
            default=None,
            metavar="DIRECTORY",
            help="where --persistent-cache keeps its files; needs "
            "--persistent-cache (default: ~/Library/Caches/Splash/prefix-cache)",
        ),
        engine=EngineArgument("--cache-dir"),
    ),
    ServeOption(
        "--sampling-default",
        "api",
        dict(
            action="append",
            default=[],
            type=parse_sampling_default,
            metavar="NAME=VALUE",
            help="the value of a sampling parameter for requests that set "
            "none (repeatable): "
            + ", ".join(SAMPLING_FIELDS)
            + " (default: the served family's published sampling for "
            "temperature, top_p and top_k, else the value that leaves the "
            "logits unchanged)",
        ),
        text=lambda item: f"{item[0]}={item[1]}",
    ),
    ServeOption(
        "--reasoning-effort",
        "api",
        dict(
            type=parse_reasoning_effort,
            metavar="EFFORT",
            help="effort of every Chat, Responses and Messages request, whatever "
            "the request asks: "
            + ", ".join(REASONING_EFFORTS[:-1])
            + f" or {REASONING_EFFORTS[-1]}; none turns thinking off (default: "
            "HY4_REASONING_EFFORT, else each request's own)",
        ),
        environment="HY4_REASONING_EFFORT",
    ),
    ServeOption(
        "--default-reasoning-effort",
        "api",
        dict(
            type=parse_reasoning_effort,
            metavar="EFFORT",
            help="effort of Chat and Responses requests that set none: "
            + ", ".join(REASONING_EFFORTS[:-1])
            + f" or {REASONING_EFFORTS[-1]} (default: "
            "HY4_DEFAULT_REASONING_EFFORT, else the model template's)",
        ),
        environment="HY4_DEFAULT_REASONING_EFFORT",
    ),
    ServeOption(
        "--thinking-token-budget",
        "api",
        dict(
            type=parse_thinking_token_budget,
            metavar="N",
            help="thinking tokens of a thinking request that sets no "
            "thinking_token_budget, after which its thinking closes (default: "
            "HY4_THINKING_TOKEN_BUDGET, else no cap)",
        ),
        environment="HY4_THINKING_TOKEN_BUDGET",
    ),
    ServeOption(
        "--thinking-end-text",
        "api",
        dict(
            metavar="TEXT",
            help="text that ends thinking where a thinking budget runs out, such "
            "as a sentence that turns to the answer, then </think> as its last "
            f"token; at most {MAX_THINKING_END_TOKENS} tokens (default: "
            "HY4_THINKING_END_TEXT, else the close the chat template writes "
            "after a reasoning)",
        ),
        environment="HY4_THINKING_END_TEXT",
    ),
    ServeOption(
        "--max-request-size",
        "requests",
        dict(
            type=parse_request_size,
            default=DEFAULT_MAX_REQUEST_BYTES,
            metavar="SIZE",
            help="maximum HTTP request body size, e.g. 128M (default: 128M); "
            "shared input budget is max(512M, twice this limit)",
        ),
    ),
    ServeOption(
        "--request-timeout",
        "requests",
        dict(
            type=parse_request_timeout,
            default=None,
            metavar="DURATION",
            help="time before a queued or in-flight request expires with 504: "
            "seconds, or with an s, m or h suffix, e.g. 30m (default: none)",
        ),
    ),
    ServeOption(
        "--queue-size",
        "requests",
        dict(
            type=parse_queue_size,
            default=DEFAULT_QUEUE_SIZE,
            metavar="REQUESTS",
            help="requests admitted at once, running or waiting; more get 503 "
            f"(default: {DEFAULT_QUEUE_SIZE})",
        ),
    ),
    ServeOption(
        "--max-concurrent-requests",
        "requests",
        dict(
            type=parse_concurrent_requests,
            default=DEFAULT_CONCURRENT_REQUESTS,
            metavar="REQUESTS",
            help="requests the engine runs at once, 1 to "
            f"{MAX_CONCURRENT_REQUESTS}; more let more clients be answered "
            "together, each a little slower, and take memory for their "
            "states and arenas: where that streams more of the weights or "
            "leaves less context than four would, the start logs both, and "
            "/status reports four's context (default: "
            f"{DEFAULT_CONCURRENT_REQUESTS})",
        ),
        engine=EngineArgument("--max-concurrent-requests"),
    ),
    ServeOption(
        "--decode-share",
        "requests",
        dict(
            type=parse_decode_share,
            default=None,
            metavar="SHARE",
            help="decode time owed per unit of prefill time while other requests "
            "decode (default: 0.5; 0 alternates one command each)",
        ),
        engine=EngineArgument("--decode-share"),
    ),
    ServeOption(
        "--expert-cache-bias",
        "requests",
        dict(
            type=parse_expert_cache_bias,
            default=None,
            metavar="PENALTY",
            help="LOSSY: at decode widths lower the router score (sigmoid + bias) "
            "of every expert not resident in the expert store by PENALTY, so a "
            "resident near-tie wins; mixing weights stay unbiased (default: off "
            "= exact routing; HY4_EXPERT_BIAS sets it too)",
        ),
        engine=EngineArgument("--expert-cache-bias"),
    ),
    ServeOption(
        "--activations",
        "requests",
        dict(
            choices=("auto", "bf16", "int8"),
            default="auto",
            help="Hy4 uses the validated floating-point activation path by default. "
            "int8 enables experimental trunk and expert products on Apple family 10 "
            "and later devices. Family 9 always uses floating-point activations.",
        ),
        engine=EngineArgument("--activations"),
    ),
    ServeOption(
        "--verify-rows",
        "requests",
        dict(
            choices=("auto", "all"),
            default="auto",
            help="Hy4 runs serial decode in auto mode. Select all to enable the "
            "checkpoint drafter and target verification of every proposed row. "
            "HY4_DRAFT can override the choice for numeric tests.",
        ),
        engine=EngineArgument("--verify-rows"),
    ),
)


def option_groups(parser):
    """Help groups in display order."""

    return {key: parser.add_argument_group(title) for key, title in GROUPS}


def add_serve_arguments(parser, groups=None):
    """Add every shared option to its group of `parser`, from
    option_groups(parser) unless the caller made them. Defaults from the
    environment are read now, and checked like a value given on the command
    line; a list default is copied, so no parse returns the table's own
    list."""
    if groups is None:
        groups = option_groups(parser)
    for option in SERVE_OPTIONS:
        groups[option.group].add_argument(
            option.flag, **{**option.options, "default": copy.copy(option.default())}
        )


def check_serve_arguments(parser, args):
    """The checks of the shared options that involve more than one."""
    if args.persistent_cache and args.max_cache_disk == 0:
        parser.error(
            "--persistent-cache needs the SSD cache --max-cache-disk 0 turns off"
        )
    if args.max_cache_disk_writes and args.max_cache_disk == 0:
        parser.error(
            "--max-cache-disk-writes needs the SSD cache --max-cache-disk 0 turns off"
        )
    if args.cache_dir is not None and not args.persistent_cache:
        parser.error("--cache-dir needs --persistent-cache")
    if args.reasoning_effort is not None and args.default_reasoning_effort is not None:
        parser.error(
            "--default-reasoning-effort (HY4_DEFAULT_REASONING_EFFORT) sets "
            "the effort of requests that set none, and --reasoning-effort "
            "(HY4_REASONING_EFFORT) leaves none: it sets every request's"
        )


def serve_argv(args):
    """The server's command line for the shared options `args` sets to other
    than their defaults; the server reads the defaults itself."""
    argv = []
    for option in SERVE_OPTIONS:
        value = getattr(args, option.dest)
        if option.secret or value == option.default():
            continue
        if option.options.get("action") == "store_true":
            argv.append(option.flag)
        elif option.options.get("action") == "append":
            argv.extend(f"{option.flag}={option.text(item)}" for item in value)
        else:
            argv.append(f"{option.flag}={option.text(value)}")
    return argv


def engine_argv(args):
    """The engine's arguments after MODEL_DIRECTORY for the options `args`
    sets: the positional ones, then the flags (EngineArgument)."""
    positional, flags = {}, []
    for option in SERVE_OPTIONS:
        engine = option.engine
        value = getattr(args, option.dest)
        if engine is None or (value == option.default() and not engine.required):
            continue
        if isinstance(engine.at, int):
            positional[engine.at] = engine.text(value)
        else:
            flags.extend((engine.at, engine.text(value)))
    return [positional[position] for position in sorted(positional)] + flags


def serve_environment(args):
    """The environment the server reads the shared secrets from."""
    return {
        option.environment: getattr(args, option.dest)
        for option in SERVE_OPTIONS
        if option.secret and getattr(args, option.dest) is not None
    }
