# Derived from Splash (Apache-2.0): dev/tests/server/test_chat_templates.py at upstream commit d40c250f. Modified for the Hy4 F4s engine.
import copy
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

from jinja2 import TemplateError
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from dev.tests.server import server_fixtures as fixtures
from server import chat_messages, chat_templates
from server.chat_format import HY4, REASONING_EFFORTS
from server.chat_templates import (
    LATER_SYSTEM_UNSUPPORTED,
    NATIVE,
    PATCHED,
    UNSUPPORTED,
    ChatTemplateError,
    ChatTemplates,
    template_options,
)
from server.dialects import anthropic as anthropic_dialect
from server.dialects import responses as responses_dialect
from server.dialects import scoring
from server.errors import APIError

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {"type": "function", "function": {"name": "list", "parameters": {}}},
]
# Normalized as request preparation leaves them: one leading system message.
AGENT_TURNS = [
    {"role": "system", "content": "You are a coding agent.\n\nWork in /repo."},
    {"role": "user", "content": "Fix the failing test"},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Read the test first.",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_file", "arguments": {"path": "t.py"}},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "def test(): ..."},
    {"role": "system", "content": "Approval mode changed: never ask."},
    {"role": "user", "content": "Continue"},
]


BY_EFFORT = (
    "{% for m in messages %}<｜hy_start:opensource｜>{{ m.role }}\n"
    "{{ m.content }}<｜hy_end:opensource｜>\n{% endfor %}"
    "{% if add_generation_prompt %}<｜hy_start:opensource｜>assistant\n"
    "{% if reasoning_effort == 'none' %}<think:opensource>\n\n</think:opensource>\n\n"
    "{% else %}<think:opensource>{% endif %}{% endif %}"
)


def tokenizer(template):
    result = PreTrainedTokenizerFast(
        tokenizer_object=fixtures.byte_backend({0: "hello"})
    )
    result.chat_template = template
    return result


def chat_tokenizer(template, *special):
    """A byte-level BPE tokenizer for `template`, with `special` and the think
    tags as added tokens. Like Hy4's, it encodes `assistant` and a blank line
    as one token each."""
    backend = Tokenizer(models.BPE({ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens([AddedToken(text, normalized=False) for text in special])
    backend.add_tokens(
        [AddedToken(text, normalized=False) for text in ("<think:opensource>", "</think:opensource>")]
    )
    result = PreTrainedTokenizerFast(tokenizer_object=backend)
    result.chat_template = template
    return result


def chat_frontend(template, **options):
    """A frontend over chat_tokenizer(template) with Hy4's turn tokens."""
    return fixtures.make_frontend(
        chat_tokenizer(template, "<｜hy_start:opensource｜>", "<｜hy_end:opensource｜>"),
        None,
        "f4s",
        4096,
        10,
        2,

        **options,
    )


def render(template_tokenizer, messages, template=None, **options):
    return template_tokenizer.apply_chat_template(
        messages,
        chat_template=template,
        tokenize=False,
        add_generation_prompt=True,
        **options,
    )


class ChatTemplateProbeTests(unittest.TestCase):


    def test_native_template_is_used_unchanged(self):
        native = (
            "{%- for message in messages %}"
            "{{- '<｜hy_start:opensource｜>' + message.role + '\\n' + message.content"
            " + '<｜hy_end:opensource｜>\\n' }}{%- endfor %}"
            "{%- if add_generation_prompt %}{{- '<｜hy_start:opensource｜>assistant\\n' }}"
            "{%- endif %}"
        )
        chosen = ChatTemplates(tokenizer(native)).select(None)
        self.assertEqual((chosen.later_system, chosen.source), (NATIVE, native))


class ChatTemplateFrontendTests(unittest.TestCase):
    class OffsetTokenizer(fixtures.TemplateTokenizer):
        def __call__(self, text, **kwargs):
            return self.renderer(text, **kwargs)

    def harness(self, template, runtime=None):
        harness = fixtures.Harness(
            runtime or fixtures.FakeRuntime(), tokenizer=self.OffsetTokenizer(template)
        )
        self.addCleanup(harness.close)
        return harness

    def post(self, harness, path, body, status=200):
        code, _, payload = harness.request(
            "POST", path, {"model": "f4s", **body}
        )
        self.assertEqual(code, status, payload)
        return json.loads(payload)


    def test_probed_generation_prompts_are_kept_within_a_byte_budget(self):
        """A request may set template variables as large as its body, which
        BY_EFFORT does not even read. The generation prompts probed for them
        are kept within a budget of the bytes they keep as well as of their
        count: one larger than the budget is not kept, and one that would
        outgrow it drops the least recently used."""
        with mock.patch.object(chat_templates, "_PROBED_OPTIONS_BYTES", 4096):
            template = ChatTemplates(tokenizer(BY_EFFORT)).select(None)
        options = template_options(
            reasoning_effort=None,
            preserve_thinking=None,
            tools=None,
            add_generation_prompt=True,
        )
        with mock.patch.object(
            chat_templates,
            "_generation_prompt",
            wraps=chat_templates._generation_prompt,
        ) as probe:
            for context, probes in (
                ("a" * 1500, 1),
                ("a" * 1500, 1),
                ("b" * 5000, 2),
                ("b" * 5000, 3),
                ("a" * 1500, 3),
                ("c" * 1500, 4),
                ("d" * 1500, 5),
                ("a" * 1500, 6),
            ):
                text, _ = template.generation_prompt({**options, "context": context})
                self.assertEqual(text, "<｜hy_start:opensource｜>assistant\n<think:opensource>")
                self.assertEqual(probe.call_count, probes)

    def test_probed_generation_prompts_count_their_text_and_tokens(self):
        """A template may render a request's variable into its generation
        prompt, whose text and tokens then outweigh the variable. The budget
        counts them: a prompt that alone outgrows it is probed every time,
        however little its variables take."""
        prefixed = BY_EFFORT.replace(
            "<｜hy_start:opensource｜>assistant\n", "<｜hy_start:opensource｜>assistant\n{{ prefix }}", 1
        )
        with mock.patch.object(chat_templates, "_PROBED_OPTIONS_BYTES", 4096):
            template = ChatTemplates(
                chat_tokenizer(prefixed, "<｜hy_start:opensource｜>", "<｜hy_end:opensource｜>")
            ).select(None)
        options = template_options(
            reasoning_effort=None,
            preserve_thinking=None,
            tools=None,
            add_generation_prompt=True,
        )
        with mock.patch.object(
            chat_templates,
            "_generation_prompt",
            wraps=chat_templates._generation_prompt,
        ) as probe:
            for prefix, probes in (
                ("p" * 10, 1),
                ("p" * 10, 1),
                ("p" * 1000, 2),
                ("p" * 1000, 3),
                ("p" * 10, 3),
            ):
                text, tokens = template.generation_prompt({**options, "prefix": prefix})
                self.assertEqual(text, f"<｜hy_start:opensource｜>assistant\n{prefix}<think:opensource>")
                self.assertGreater(len(tokens), len(prefix))
                self.assertEqual(probe.call_count, probes)


    class ScoringTokenizer(fixtures.TemplateTokenizer, fixtures.CharTokenizer):
        """Renders the real template; one token per character for answer slots."""


class LeadingSystemMergeTests(unittest.TestCase):
    def test_leading_system_and_developer_messages_merge_into_one(self):
        merged = chat_messages.normalize_messages(
            [
                {"role": "system", "content": "One"},
                {"role": "developer", "content": [{"type": "text", "text": "Two"}]},
                {"role": "system", "content": ""},
                {"role": "developer", "content": "Three"},
                {"role": "user", "content": "Ask"},
                {"role": "developer", "content": "Later"},
                {"role": "system", "content": "Later still"},
            ],

        )
        self.assertEqual(
            merged,
            [
                {"role": "system", "content": "One\n\nTwo\n\nThree"},
                {"role": "user", "content": "Ask"},
                {"role": "system", "content": "Later"},
                {"role": "system", "content": "Later still"},
            ],
        )
        self.assertEqual(
            chat_messages.normalize_messages(
                [
                    {"role": "system", "content": "  Only  "},
                    {"role": "user", "content": "x"},
                ],

            )[0],
            {"role": "system", "content": "  Only  "},
        )


if __name__ == "__main__":
    unittest.main()
