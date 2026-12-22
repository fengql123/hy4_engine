# Derived from Splash (Apache-2.0): server/chat_format.py at upstream commit d40c250f. Modified for the Hy4 F4s engine.
"""Hy4 token, reasoning and tool-call contract."""
import json
from dataclasses import dataclass

THINK_START = "<think:opensource>"
THINK_END = "</think:opensource>"
TOOL_CALL_OPEN = "<tool_call:opensource>"
TOOL_CALL_CLOSE = "</tool_call:opensource>"
# The reasoning efforts a request, --reasoning-effort or
# --default-reasoning-effort may name, least first.
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True, kw_only=True)
class ToolCallSyntax:
    """How a family's chat template lays a tool call out between call_tag
    and call_close: name_open, the function's name and name_close, then its
    arguments. Arguments of the "tags" kind are each argument, then
    arguments_close; an argument is key_open, its name and key_close, then
    value_open, its value and value_close. Arguments of the "json" kind are
    one JSON object of the function's name and its arguments under the keys
    the syntax states, {json_name_key: NAME, json_arguments_key: ARGUMENTS},
    as the call's whole text before call_close, after the header that names
    the function (name_close ends it). Grammars write calls that way
    (tool_schema.py), and the projector reads them that way (output.py); a
    syntax that lays a call out otherwise is refused where it is defined."""

    name_open: str
    name_close: str
    key_open: str
    key_close: str
    value_open: str
    value_close: str
    arguments_close: str
    # Whether each of its tags is a token of the family's tokenizer, as
    # call_tag and call_close are in every family's, which grammars then
    # write as that token; otherwise they write the tags as text.
    tags_are_tokens: bool
    # The tags a call opens and closes with.
    call_tag: str = TOOL_CALL_OPEN
    call_close: str = TOOL_CALL_CLOSE
    # How its arguments are laid out: "tags" or "json".
    arguments: str = "tags"
    # A "json" call's object keys: its function's name's and its arguments'
    # (json_prefix); a "tags" call has none.
    json_name_key: str | None = None
    json_arguments_key: str | None = None
    # The tags a turn's calls stand between together, as Hy4's template
    # writes <tool_calls:opensource>, its calls back to back, then
    # </tool_calls:opensource>: calls_open before the first call's call_tag
    # and calls_close after the last call's call_close, each one token where
    # the tags are. Grammars write them around the calls, and the projector
    # drops them from the answer's text. Empty where each call stands alone.
    calls_open: str = ""
    calls_close: str = ""

    def __post_init__(self):
        """A call's name ends at a tag after it (name_end). A "json" call
        names its function in a header before its object, which name_close
        ends, and states its object's keys; a "tags" call states none. Calls
        stand between two tags together or between none."""
        if self.arguments not in ("tags", "json"):
            raise ValueError(f"a call's arguments are tags or json: {self.arguments!r}")
        if bool(self.calls_open) != bool(self.calls_close):
            raise ValueError("calls that open together close together")
        if not (self.name_close or self.key_open):
            raise ValueError("a call's name ends at a tag (name_close or key_open)")
        keys = (self.json_name_key, self.json_arguments_key)
        if self.arguments == "json" and not (self.name_close and all(keys)):
            raise ValueError(
                "a json call's header ends at name_close, and the call states "
                "its object's keys (json_name_key, json_arguments_key)"
            )
        if self.arguments == "tags" and any(key is not None for key in keys):
            raise ValueError("a tags call has no object keys")

    @property
    def call_open(self):
        """The text a call opens with, up to its function's name."""
        return self.call_tag + self.name_open

    @property
    def calls_tags(self):
        """The tags around a turn's calls (calls_open, calls_close); none
        where each call stands alone."""
        return tuple(tag for tag in (self.calls_open, self.calls_close) if tag)

    def function_opening(self, name):
        """What follows call_tag in a call of tool `name`, up to its
        arguments."""
        return f"{self.name_open}{name}{self.name_close}"

    def json_prefix(self, name):
        """What a call of the "json" kind writes of tool `name` before its
        arguments, as the template writes it: its object's name under its
        key, then its arguments' key, compact, as the template's tojson
        writes them, their characters unescaped."""
        name_key, name, arguments_key = (
            json.dumps(text, ensure_ascii=False, separators=(",", ":"))
            for text in (self.json_name_key, name, self.json_arguments_key)
        )
        return "{" + name_key + ":" + name + "," + arguments_key + ":"

    @property
    def name_end(self):
        """The character a function's name ends at: the first of name_close,
        or where it has none, of the tags that follow the name, each of which
        opens with it."""
        return (self.name_close or self.key_open)[0]

    @property
    def argument_tags(self):
        """The tags that may follow an argument: the next one's opening, the
        arguments' close without the space its layout sets around it, and
        the call's close a model may write without the arguments'."""
        return tuple(
            tag
            for tag in (self.key_open, self.arguments_close.strip(), self.call_close)
            if tag
        )

    @property
    def value_ends(self):
        """Where a value ends: at its close where a tag that may follow an
        argument follows it, so a value may hold the tags in any other
        order."""
        return tuple(self.value_close + tag for tag in self.argument_tags)



@dataclass(frozen=True, kw_only=True)
class ChatFormat:
    """What the server reads, writes and checks in a family's tokens: the
    blocks its model writes, each a kind's opening, then its text, then its
    close (the reasoning, the answer's text where the format frames it, a
    tool call in call_syntax's layout), and the tokens that end a turn."""

    # The texts its tokenizer encodes as the engine's stop tokens (Ready's
    # stop_token_ids), one token each; the tokenizer's EOS is one of them.
    stop_tokens: tuple[str, ...]
    # The text that opens a reasoning block and the one that closes it.
    think_open: str = THINK_START
    think_close: str = THINK_END
    # The token of think_close.
    think_end_id: int
    think_start_ids: tuple[int, ...]
    # Whether the model may open a reasoning block again after text, where
    # reasoning starts again; otherwise only the output's start reasons, and
    # think_open after text is text.
    reasoning_returns: bool = False
    # The texts that open a block of the answer's text, each closed by
    # text_close, which the answer's text leaves out; none for a format whose
    # answer is the text outside other blocks. The first opens an answer.
    text_frames: tuple[str, ...] = ()
    text_close: str | None = None
    # The token of call_syntax.call_tag.
    call_open_id: int
    # The layout of a call.
    call_syntax: ToolCallSyntax
    reasoning_switch: bool
    # The reasoning_effort the template takes for each of the
    # REASONING_EFFORTS, where it names its own efforts and refuses any other
    # (Hy4's no_think and high), as (effort, the template's) pairs: every
    # render passes the template's in place of the effort, the request's own
    # chat_template_kwargs one too (chat_templates.render_chat_template).
    template_efforts: tuple[tuple[str, str], ...] = ()
    calls_end_reasoning: bool
    # Whether the model opens its own message: its template appends no
    # generation prompt, and a prompt ends with the last message's close.
    opens_own_message: bool = False
    # The added tokens the format's blocks are framed with where they are
    # special tokens, which decoding would leave out: the text holds each,
    # as it holds a tag that is not special. Never a stop token.
    visible_tags: tuple[str, ...] = ()
    # The template's special token after which prompt tokenization reuses a
    # cached prompt's tokens (tokenization.PromptTokenizer).
    message_boundary: str
    # The texts that open a message of a role outside a prompt's head, as the
    # template writes them, one for each role that follows it: the user's,
    # the assistant's and a tool result's. The head is the system or
    # developer messages and the tools a template renders at the prompt's
    # start, which other conversations of the same agent or app share,
    # however many blocks it renders them in; it ends where the first of
    # these begins (frontend._head_tokens).
    turn_openings: tuple[str, ...]

    def __post_init__(self):
        """A format frames its answer's text with a close or not at all, and
        each frame and the close is its visible tags alone (frame_tags),
        which a grammar writes as their tokens: a format whose frames hold
        other text is refused where it is defined, not left out of every
        grammar."""
        if bool(self.text_frames) != (self.text_close is not None):
            raise ValueError("a format that frames its answer's text closes it")
        for text in self.text_frames + ((self.text_close,) if self.text_frames else ()):
            self.frame_tags(text)
        if self.template_efforts and {
            effort for effort, _ in self.template_efforts
        } != set(REASONING_EFFORTS):
            raise ValueError(
                "a template's own efforts stand for every one of the REASONING_EFFORTS"
            )

    def frame_tags(self, text):
        """The visible tags a text frame or close is, back to back, in order:
        each a token a grammar writes (tool_schema). Raises ValueError for a
        text that is anything else."""
        tags, at = [], 0
        while at < len(text):
            tag = next(
                (tag for tag in self.visible_tags if text.startswith(tag, at)), None
            )
            if tag is None:
                raise ValueError(
                    f"a text frame is the format's visible tags alone: {text!r}"
                )
            tags.append(tag)
            at += len(tag)
        if not tags:
            raise ValueError(
                "a text frame is the format's visible tags alone, one at least"
            )
        return tuple(tags)

    @property
    def prompt_switches_reasoning(self):
        return self.reasoning_switch and not self.think_start_ids


# Hy4-flash uses argument tags with
# the template's ':opensource' suffix, the function's name right after
# <tool_call:opensource>, then a key tag and a value tag for each argument,
# with nothing between the tags; a turn's calls stand back to back between
# <tool_calls:opensource> and </tool_calls:opensource>. Each tag is one
# token, none of them special.
HY4_ARGS = ToolCallSyntax(
    name_open="",
    name_close="",
    key_open="<arg_key:opensource>",
    key_close="</arg_key:opensource>",
    value_open="<arg_value:opensource>",
    value_close="</arg_value:opensource>",
    arguments_close="",
    tags_are_tokens=True,
    call_tag="<tool_call:opensource>",
    call_close="</tool_call:opensource>",
    calls_open="<tool_calls:opensource>",
    calls_close="</tool_calls:opensource>",
)
# Hy4-flash's (Hy4Flash.hpp), as its template lays a turn out: each message
# <｜hy_start:opensource｜>ROLE<｜hy_middle:opensource｜>, its text and
# <｜hy_end:opensource｜>, the turn end and its tokenizer's EOS (120025), the
# engine's one stop token. A tool result is a tool turn, consecutive results
# one turn. Its template takes its own two efforts, no_think and high (its
# default), and refuses any other: none renders no_think, whose generation
# prompt writes an empty think block, and every other effort high, whose
# generation prompt opens <think:opensource>. Every reply's reasoning closes
# before its calls, so a call's opening inside the reasoning is reasoning.
HY4 = ChatFormat(
    stop_tokens=("<｜hy_end:opensource｜>",),
    think_open="<think:opensource>",
    think_close="</think:opensource>",
    think_end_id=120030,
    think_start_ids=(),
    call_open_id=120033,
    call_syntax=HY4_ARGS,
    reasoning_switch=True,
    template_efforts=tuple(
        (effort, "no_think" if effort == "none" else "high")
        for effort in REASONING_EFFORTS
    ),
    calls_end_reasoning=False,
    message_boundary="<｜hy_end:opensource｜>",
    turn_openings=(
        "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>",
        "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>",
        "<｜hy_start:opensource｜>tool<｜hy_middle:opensource｜>",
    ),
)
