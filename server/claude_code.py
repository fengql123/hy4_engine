"""Claude Code session hints for the remote prefix cache.

Claude Code tells a server things a generic client does not: which session and which
thread (main or a subagent) sent a request, and whether the call is one-shot (a title, a
summary), in headers; and when sessions start and end, when the user prompts, when an agent
stops and when a subagent finishes, through hooks a small script forwards to
POST /v1/claude-code/hooks.

This module turns that into:
  priority   a one-shot call is tiny and must not wait behind a long prompt: foreground
  hints      for the remote tier (runtime/remote/RemoteTier.cpp), sent over HY4_CC_HINTS
             (a unix socket the tier's sidecar relays to the engine), one line each:
               CCQ <page>     a request whose restore point is on that page waits: fetch it
               CCBUSY <page>  a request that extends its thread's last prompt arrived: its agent is in a turn
               CCNEW <page>   the same for a thread that starts from that page (a session's first
                              request on a shared system prompt, a subagent, a jump)
               CCIDLE <page>  that session's agent ended its turn (Stop): it waits for the person
               CCWAKE <page> <seconds>  that session's agent scheduled a wake-up: its next request
                              comes after that delay (ScheduleWakeup's delaySeconds, seen by the
                              PreToolUse hook; sent at Stop)
               CCDEAD <page>  nothing reads that page or anything below it again
               CCEND <page>   the same for a closed session's own branch, undone by
               CCLIVE <page>  when the session is resumed (with a CCQ for its newest restore
                              point, fetched while the user types the first prompt)

A page is named the way the tier names KV pages: <key> <depth> <parent key>, the key being
FNV-1a over the page's 32 little-endian token ids (its label bytes 40..168) and the depth
the tokens up to its end. A dead branch starts at the first page past what the thread
shares with every other live thread (main threads of open sessions and running subagents),
so a shared start (a system prompt, a fork point) is never marked:
  a one-shot call             its branch
  a finished subagent         (SubagentStop) its branch
                              (both once the session's main thread sends its next prompt:
                              a call made on the main thread's context may hold the reply
                              that prompt starts with)
  a thread that left a prompt (its next prompt does not extend it: a compaction or a rewind)
                              the left branch, once the thread's following request shows it
                              did not go back (otherwise the jump was a side call: that dies)
  a closed session            (SessionEnd) its main thread's branch, as CCEND

Without the headers or HY4_CC_HINTS nothing changes.
"""
import contextvars
from collections import deque
from itertools import count
import os
import socket
import struct
import threading
import time

import numpy as np

HEADERS = contextvars.ContextVar("claude_code_headers", default=None)
# These aliases only select expert ranks. Never mix them into the KV key.
# Send no session identifiers to the engine. An alias is never reassigned.
EXPERT_HINT = contextvars.ContextVar("expert_history",default=(0,0))
_aliases = {}
_jumps = {}
_retired = deque(maxlen=4)
_alias = count(1)


def _retire(value):
    if value:
        _retired.append(value)


def _forget(key):
    _retire(_aliases.pop(key,None))
    _retire(_jumps.pop(key,None))


PAGE = 32
# A one-shot call runs at foreground priority only if its prompt is at most this many tokens
# (0: never). A foreground start may suspend running requests for memory, and a one-shot call
# on a long context (a summary of the conversation) needs as much memory as the thread itself.
AUX_FOREGROUND_TOKENS = int(os.environ.get("HY4_CC_AUX_FG_TOKENS", "8192"))
# On SessionStart (resume), ask the tier for the session's newest restore point while the user types.
RESUME_PREFETCH = os.environ.get("HY4_CC_RESUME_PREFETCH", "1") != "0"

_lock = threading.Lock()
_sock = None
_live = {}       # (session, thread) -> np.uint32 tokens of the thread's latest prompt
_tentative = {}  # (session, thread) -> the prompt it jumped from, until its next request
_ended = {}      # session -> {thread: tokens} of a closed session, for a resume
_done = {}       # session -> prompts of one-shot calls and finished subagents, not yet marked
_wake = {}       # session -> when the wake-up its agent scheduled this turn is due (time.time())
stats = {"requests": 0, "hints": 0, "hooks": 0, "foreground": 0, "dead": 0, "ended": 0,
         "queued": 0, "jumps": 0, "side_calls": 0}


def page_key(tokens, p):
    """The tier's key for page p of `tokens`: FNV-1a over its 32 token ids."""
    key = 1469598103934665603
    for byte in tokens[p * PAGE:(p + 1) * PAGE].astype("<u4").tobytes():
        key = ((key ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return key or 1


def _name(tokens, p):
    """'<key> <depth> <parent key>' of page p, or None if the prompt has no full page p."""
    if p < 0 or (p + 1) * PAGE > len(tokens):
        return None
    parent = page_key(tokens, p - 1) if p > 0 else 0
    return f"{page_key(tokens, p)} {(p + 1) * PAGE} {parent}"


def _point(tokens, n):
    """The name of the page that ends at the restore point of a prompt whose first `n` tokens are
    known to the cache. The engine keeps a prompt's KV up to the last page boundary below its end
    (a 48,000-token prompt is cached to 47,968), so the page holding the last tokens is never
    stored and a hint naming it would match nothing in the tier."""
    return _name(tokens, (n - 1) // PAGE - 1) if n > 0 else None


def _best(tokens):
    """(tokens shared, length of that prompt) for the prompt the cache has seen that shares most."""
    best = (0, 0)
    pools = [_live.values(), _tentative.values()] + [t.values() for t in _ended.values()]
    for pool in pools:
        for t in pool:
            n = _lcp(tokens, t)
            if n > best[0]:
                best = (n, len(t))
    return best


def _lcp(a, b):
    n = min(len(a), len(b))
    if n == 0 or a[0] != b[0]:
        return 0
    diff = np.flatnonzero(a[:n] != b[:n])
    return int(diff[0]) if len(diff) else n


def _shared(tokens, skip=()):
    """Tokens `tokens` shares with the live thread sharing most with it."""
    best = 0
    for k, t in _live.items():
        if k not in skip:
            best = max(best, _lcp(tokens, t))
    for k, t in _tentative.items():
        if k not in skip:
            best = max(best, _lcp(tokens, t))
    return best


def _send(lines):
    global _sock
    path = os.environ.get("HY4_CC_HINTS")
    if not path or not lines:
        return
    data = "".join(lines).encode()
    for _ in range(2):
        try:
            if _sock is None:
                _sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                _sock.connect(path)
            _sock.sendall(data)
            stats["hints"] += len(lines)
            return
        except OSError:
            try:
                if _sock is not None:
                    _sock.close()
            finally:
                _sock = None


def _branch(op, tokens, skip=()):
    """The hint naming where `tokens` leaves every live thread (None if it never does)."""
    name = _name(tokens, _shared(tokens, skip) // PAGE)
    return f"{op} {name}\n" if name else None


def _header(headers, name):
    if headers is None:
        return None
    value = headers.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else None


def on_job(prompt_tokens, priority, foreground, normal):
    """A generation job is being made from `prompt_tokens`: send the tier what the request
    tells about the cache, and return the priority to run it at (`foreground`/`normal` are
    the wire enum's members, passed in so this module needs no protocol import)."""
    EXPERT_HINT.set((0,0))
    headers = HEADERS.get()
    session = _header(headers, "x-claude-code-session-id")
    if session is None:
        return priority
    stats["requests"] += 1
    cls = _header(headers, "x-claude-code-request-class") or "main"
    agent = _header(headers, "x-claude-code-agent-id")
    thread = (session, (agent or "main") if cls == "subagent" else "main")
    tokens = np.asarray(prompt_tokens, dtype=np.uint32)
    lines = []
    with _lock:
        # Its restore point: the deepest page it has in common with a prompt the cache has seen, a
        # closed session's included (sessions share their system prompt, and a session's first request
        # shares nothing else with anyone). A page is stored only up to that prompt's own restore point.
        n, length = _best(tokens)
        q = _name(tokens, min(n // PAGE - 1, (length - 1) // PAGE - 1)) if n > 0 else None
        mine = _live.get(thread)
        extends = mine is not None and _lcp(tokens, mine) >= len(mine) - PAGE
        if q:
            lines.append(f"CCQ {q}\n")
            stats["queued"] += 1
            if cls != "auxiliary":
                # Its agent is in a turn. CCBUSY: the request extends its thread's last prompt.
                # CCNEW: the thread starts from that page (a first request, a subagent, a jump).
                lines.append(f"{'CCBUSY' if extends else 'CCNEW'} {q}\n")
        if cls == "auxiliary":
            # A one-shot call: nothing builds on what it adds (marked at the next main prompt).
            _done.setdefault(session, []).append(tokens)
        else:
            old = _live.get(thread)
            jumped = _tentative.pop(thread, None)
            branch = _aliases.get(thread)
            pending = _jumps.pop(thread,None)
            left = None
            if jumped is not None:
                # The request after a jump tells what the jump was.
                if old is None or _lcp(tokens, jumped) >= _lcp(tokens, old):
                    _retire(branch)
                    branch = pending
                    left, old = old, jumped       # it stayed on the new prompt: old is left
                else:
                    _retire(pending)
                    left = jumped                 # it went back: the jump was a side call
                    stats["side_calls"] += 1
                _live[thread] = old
                _aliases[thread] = branch
            if old is not None and _lcp(tokens, old) < len(old) - PAGE:
                # It does not extend its last prompt: keep both until the next request.
                branch = _jumps[thread] = next(_alias)
                _tentative[thread] = tokens
                stats["jumps"] += 1
            else:
                if old is None or branch is None:
                    branch = next(_alias)
                _aliases[thread] = branch
                _live[thread] = tokens
            EXPERT_HINT.set((branch,_retired.popleft() if _retired else 0))
            if left is not None:
                d = _branch("CCDEAD", left)       # past what any live prompt (its own new one too) shares
                if d:
                    lines.append(d)
                    stats["dead"] += 1
            if thread[1] == "main":
                lines += _flush(session)
    _send(lines)
    if cls == "auxiliary" and priority == normal and len(tokens) <= AUX_FOREGROUND_TOKENS:
        stats["foreground"] += 1
        return foreground
    return priority


def _flush(session):
    """CCDEAD for the session's finished one-shot calls and subagents (lock held)."""
    out = []
    for tokens in _done.pop(session, ()):
        d = _branch("CCDEAD", tokens)
        if d:
            out.append(d)
            stats["dead"] += 1
    return out


def on_hook(body):
    """A hook event as Claude Code's hook script forwards it."""
    if not isinstance(body, dict):
        return
    event = body.get("event") or body.get("hook_event_name")
    session = body.get("session_id")
    if not isinstance(event, str) or not isinstance(session, str):
        return
    stats["hooks"] += 1
    lines = []
    with _lock:
        if event == "SubagentStop" and body.get("agent_id"):
            key = (session, str(body["agent_id"]))
            _forget(key)
            for tokens in (_live.pop(key, None), _tentative.pop(key, None)):
                if tokens is not None:
                    _done.setdefault(session, []).append(tokens)
        elif event == "PreToolUse" and body.get("tool_name") == "ScheduleWakeup":
            # The agent asks to be woken after a stated delay; the turn ends soon after.
            delay = (body.get("tool_input") or {}).get("delaySeconds")
            if isinstance(delay, (int, float)) and delay > 0:
                _wake[session] = time.time() + float(delay)
        elif event == "PostToolUse" and body.get("tool_name") == "ScheduleWakeup":
            # The exact time: Claude Code rounds a wake-up to the next whole minute (a 90 s delay came back
            # 124 s later), and says when in the tool's response (milliseconds since 1970).
            at = (body.get("tool_response") or {}).get("scheduledFor") if isinstance(body.get("tool_response"), dict) else None
            if isinstance(at, (int, float)) and at > 0:
                _wake[session] = float(at) / 1000.0
        elif event == "Stop":
            # The agent ended its turn and waits for the person: its data may leave the SSD before
            # that of a session whose agent is still working.
            tokens = _tentative.get((session, "main"))
            if tokens is None:
                tokens = _live.get((session, "main"))
            q = _point(tokens, len(tokens)) if tokens is not None else None
            # A turn that ends with a background task still running (a subagent runs in the background
            # by default) is not waiting for the person: the task's result comes back as a new prompt,
            # often within seconds. The session stays mid-turn until a Stop with nothing running.
            tasks = body.get("background_tasks")
            running = isinstance(tasks, list) and any(isinstance(t, dict) and t.get("status") == "running" for t in tasks)
            if running:
                stats["stop_with_tasks"] = stats.get("stop_with_tasks", 0) + 1
            if q and not running:
                lines.append(f"CCIDLE {q}\n")
                stats["idle"] = stats.get("idle", 0) + 1
            due = _wake.pop(session, None)
            if q and due is not None and due - time.time() > 5:
                # Its next request comes when the delay has passed, unless something wakes it sooner.
                lines.append(f"CCWAKE {q} {int(due - time.time())}\n")
                stats["wake"] = stats.get("wake", 0) + 1
        elif event == "SessionEnd":
            mine = {k: v for k, v in list(_live.items()) + list(_tentative.items()) if k[0] == session}
            for k in mine:
                _forget(k)
                _live.pop(k, None)
                _tentative.pop(k, None)
            _ended[session] = mine
            lines += _flush(session)
            while len(_ended) > 256:
                _ended.pop(next(iter(_ended)))
            for (_, thread), tokens in mine.items():
                d = _branch("CCEND" if thread == "main" else "CCDEAD", tokens)
                if d:
                    lines.append(d)
                    stats["ended" if thread == "main" else "dead"] += 1
        elif event == "SessionStart" and body.get("source") == "resume":
            back = _ended.pop(session, {})
            for k, tokens in back.items():
                if k[1] == "main":
                    d = _branch("CCLIVE", tokens)
                    if d:
                        lines.append(d)
                    _live[k] = tokens
                    # The user types the first prompt now: the session's newest restore point can
                    # come back from the remote meanwhile.
                    q = _point(tokens, len(tokens)) if RESUME_PREFETCH else None
                    if q:
                        lines.append(f"CCQ {q}\n")
                        stats["resume_prefetch"] = stats.get("resume_prefetch", 0) + 1
    _send(lines)
