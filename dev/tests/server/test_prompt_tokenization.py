# Derived from Splash (Apache-2.0): dev/tests/server/test_prompt_tokenization.py at upstream commit d40c250f. Modified for the Hy4 F4s engine.
import random
import unicodedata
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

from tokenizers import (
    AddedToken,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
)
from transformers import PreTrainedTokenizerFast

from dev.tests.server.server_fixtures import NATIVE_CONTEXT
from server.chat_format import HY4
from server.dialects import scoring
from server.tokenization import PromptTokenizer, tokenizable, unquoted


def tokenizer():
    backend = Tokenizer(models.BPE({ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}, []))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    backend.add_special_tokens(
        [
            AddedToken(text, normalized=False, lstrip=False, rstrip=False)
            for text in ("<｜hy_start:opensource｜>", "<｜hy_end:opensource｜>")
        ]
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend)


class PromptTokenizationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = tokenizer()
        self.cache = PromptTokenizer(
            self.tokenizer, HY4.message_boundary, NATIVE_CONTEXT
        )
        self.assertTrue(self.cache.enabled)

    def assert_encoding(self, text, cache=None):
        actual = (cache or self.cache).encode(text)
        expected = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        self.assertEqual(actual, expected)
        return actual

    def test_extensions_unicode_and_changed_history_match_full_encoding(self):
        randomizer = random.Random(4321)
        fragments = [
            "e\u0301",
            "中文",
            " 👨‍👩‍👧‍👦",
            "\n\r\t ",
            "<｜hy_end:opensource｜>",
            "<｜hy_end:opensource",
            "'s",
            "12345",
        ]
        history = "<｜hy_start:opensource｜>system\n" + "Release notes. " * 400 + "<｜hy_end:opensource｜>"
        for turn in range(30):
            text = "".join(randomizer.choices(fragments, k=12))
            history += "\n<｜hy_start:opensource｜>user\n" + text + "<｜hy_end:opensource｜>"
            prompt = history + "\n<｜hy_start:opensource｜>assistant\n<think:opensource>\n"
            ids = self.assert_encoding(prompt)
            # Returned token lists are caller-owned, never the cache storage.
            ids[0] = 999999
            self.assert_encoding(prompt)
            if turn % 4 == 0:
                self.assert_encoding(
                    prompt.replace("Release notes.", "Other notes.", 1)
                )
        self.assertGreater(self.cache.stats()["reused_tokens"], 10000)

    def test_text_after_the_split_encodes_on_its_own_with_any_label(self):
        # Encoding text and a label equals the split's tokens followed by the
        # encoded end and label, so a label extends the whole text's tokens
        # by its token exactly when it so extends the end's: a slot check
        # need encode only the end (scoring.encode_prompt).
        randomizer = random.Random(1234)
        fragments = [
            "e\u0301",
            "中文",
            " 👨‍👩‍👧‍👦",
            "\n\r\t ",
            "<｜hy_end:opensource｜>",
            "<｜hy_end:opensource",
            "<｜hy_start:opensource｜>",
            "'s",
            "12345",
            "Hello",
            " world!",
            "AB",
            " ",
        ]
        labels = ("", "A", "Q", "Z", "AB", "ZZ")
        split = 0
        for _ in range(300):
            text = "".join(randomizer.choices(fragments, k=randomizer.randint(0, 12)))
            head, tail = self.cache.split(text)
            if head:
                split += 1
                self.assertNotIn("<｜hy_end:opensource｜>", tail)
                self.assertEqual(head[-1], self.cache.marker_id)
            else:
                self.assertEqual(tail, text)
            for label in labels:
                self.assertEqual(
                    head
                    + self.tokenizer(tail + label, add_special_tokens=False)[
                        "input_ids"
                    ],
                    self.tokenizer(text + label, add_special_tokens=False)["input_ids"],
                )
        self.assertGreater(split, 50)
        self.assertEqual(self.cache.stats()["entries"], 0)

    def test_text_is_not_split_where_the_tokenizer_may_not_split_it(self):
        consumed = tokenizer()
        consumed.backend_tokenizer.add_special_tokens(
            [AddedToken("hello<｜hy_end:opensource", normalized=False)]
        )
        for name, t, text in (
            ("no marker", self.tokenizer, "Hello world!"),
            ("consumed marker", consumed, "hello<｜hy_end:opensource｜>suffix"),
        ):
            with self.subTest(name):
                self.assertEqual(
                    PromptTokenizer(t, HY4.message_boundary, NATIVE_CONTEXT).split(
                        text
                    ),
                    ([], text),
                )

    def test_slot_checks_encode_only_the_prompt_end(self):
        template = (
            "{% for message in messages %}<｜hy_start:opensource｜>{{ message.role }}\n"
            "{{ message.content }}<｜hy_end:opensource｜>\n{% endfor %}"
            "{% if add_generation_prompt %}<｜hy_start:opensource｜>assistant\n{% endif %}"
        )
        messages = [
            {"role": "system", "content": "Choose one."},
            {"role": "user", "content": "Release notes 中文 e\u0301. " * 2000},
        ]
        labels = scoring.slot_labels(self.tokenizer)[:26]
        encode = self.tokenizer.encode
        tokens = self.cache.tokens
        encoded = []

        def counted(text):
            encoded.append(text)
            return tokens(text)

        with mock.patch.object(self.cache, "tokens", counted):
            ids, slots, prompt = scoring.encode_prompt(
                self.cache,
                template,
                messages,
                labels,
                chat_format=HY4,
                admit=lambda tokens: None,
                checkpoint=lambda: None,
            )
        self.assertEqual(
            ids, self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        )
        self.assertEqual(
            slots, [encode(label, add_special_tokens=False)[0] for label in labels]
        )
        end = "\n<｜hy_start:opensource｜>assistant\n"
        self.assertTrue(prompt.endswith("<｜hy_end:opensource｜>" + end))
        # The prompt up to its end once, the end, and each label after the
        # end.
        self.assertEqual(
            sorted(encoded),
            sorted([prompt[: -len(end)], end, *(end + label for label in labels)]),
        )

    def test_storage_holds_four_prompts_of_the_served_context(self):
        # Even text CPython stores at 4 bytes a character, as it does once
        # the text holds an emoji: each prompt stays and is read again.
        prompts = [
            f"<｜hy_start:opensource｜>user\n{i} " + "Hello world!" * 400 + " \U0001f680<｜hy_end:opensource｜>"
            for i in range(4)
        ]
        context = max(
            len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
            for prompt in prompts
        )
        cache = PromptTokenizer(self.tokenizer, HY4.message_boundary, context)
        for prompt in prompts:
            self.assert_encoding(prompt, cache)
        for prompt in prompts:
            self.assert_encoding(prompt + "\n<｜hy_start:opensource｜>assistant\n", cache)
        self.assertEqual(cache.stats()["entries"], 4)
        self.assertEqual(cache.stats()["hits"], 4)

    def test_interleaved_conversations_each_reuse_their_newest_prompt(self):
        # Agents interleave more conversations than there are lanes, each
        # waiting on its tool between turns: every next turn finds its own.
        prompts = [
            f"<｜hy_start:opensource｜>user\n{i} " + "Hello world!" * 400 + "<｜hy_end:opensource｜>\n"
            for i in range(8)
        ]
        for prompt in prompts:
            self.assert_encoding(prompt + "<｜hy_start:opensource｜>assistant\n")
        for i, prompt in enumerate(prompts):
            self.assert_encoding(
                prompt
                + f"<｜hy_start:opensource｜>assistant\n{i}<｜hy_end:opensource｜>\n"
                + "<｜hy_start:opensource｜>user\nnext<｜hy_end:opensource｜>\n<｜hy_start:opensource｜>assistant\n"
            )
        stats = self.cache.stats()
        self.assertEqual(
            (stats["hits"], stats["misses"], stats["evictions"], stats["entries"]),
            (8, 8, 0, 8),
        )

    def test_a_branch_reuses_the_messages_it_shares(self):
        shared = (
            "<｜hy_start:opensource｜>user\n" + "Repository 中文 e\u0301 🚀\n" * 400 + "<｜hy_end:opensource｜>\n"
        )
        first = shared + "<｜hy_start:opensource｜>user\nReview scheduling.<｜hy_end:opensource｜>"
        second = shared + "<｜hy_start:opensource｜>user\nReview KV growth.<｜hy_end:opensource｜>"
        self.assert_encoding(first)
        with mock.patch.object(self.cache, "tokens", wraps=self.cache.tokens) as encode:
            self.assert_encoding(second)
        self.assertEqual(self.cache.stats()["hits"], 1)
        self.assertEqual(
            self.cache.stats()["reused_tokens"],
            len(
                self.tokenizer(shared.rstrip("\n"), add_special_tokens=False)[
                    "input_ids"
                ]
            ),
        )
        self.assertTrue(
            all(
                len(call.args[0]) < self.cache.MIN_PREFIX_CHARS
                for call in encode.call_args_list
            )
        )

    def test_a_shortened_history_reuses_the_conversation_that_extends_it(self):
        first = (
            "<｜hy_start:opensource｜>user\n"
            + "Repository 中文 e\u0301 🚀\n" * 400
            + "<｜hy_end:opensource｜>\n<｜hy_start:opensource｜>user\nReview scheduling.<｜hy_end:opensource｜>"
        )
        extended = first + "<｜hy_start:opensource｜>assistant\nAnswer.<｜hy_end:opensource｜>"
        self.assert_encoding(first)
        self.assert_encoding(extended)
        self.assertEqual(self.cache.stats()["entries"], 1)
        self.assert_encoding(first)
        self.assertEqual(self.cache.stats()["entries"], 1)
        self.assertEqual(self.cache.stats()["hits"], 2)
        self.assertEqual(self.cache.stats()["evictions"], 0)

    def test_branch_reuse_is_exact_under_concurrent_unicode_edits(self):
        shared = (
            "<｜hy_start:opensource｜>system\n"
            + "Repository 👨‍👩‍👧‍👦 e\u0301 中文\n" * 300
            + "<｜hy_end:opensource｜>\n"
        )
        branches = [
            shared + f"<｜hy_start:opensource｜>user\nbranch {i}<｜hy_end:opensource｜>" for i in range(8)
        ]
        self.assert_encoding(branches[0])
        prompts = (
            branches
            + [p.replace("Repository", "Updated", 1) for p in branches]
            + branches[::-1]
        )
        expected = [
            self.tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts
        ]
        with ThreadPoolExecutor(4) as workers:
            actual = list(workers.map(self.cache.encode, prompts))
        self.assertEqual(actual, expected)
        self.assertGreater(self.cache.stats()["hits"], 0)
        self.assertLessEqual(
            self.cache.stats()["bytes"], self.cache.stats()["budget_bytes"]
        )

    def test_branch_with_a_consumed_marker_falls_back_after_shared_messages(self):
        t = tokenizer()
        t.backend_tokenizer.add_special_tokens(
            [AddedToken("hello<｜hy_end:opensource", normalized=False)]
        )
        cache = PromptTokenizer(t, HY4.message_boundary, NATIVE_CONTEXT)
        shared = "<｜hy_start:opensource｜>user\n" + "Hello world!" * 400 + "<｜hy_end:opensource｜>"
        prefix = shared + "<｜hy_start:opensource｜>user\nvalid<｜hy_end:opensource｜>"
        self.assertEqual(
            cache.encode(prefix), t(prefix, add_special_tokens=False)["input_ids"]
        )
        branch = shared + "<｜hy_start:opensource｜>user\nhello<｜hy_end:opensource｜>suffix"
        self.assertEqual(
            cache.encode(branch), t(branch, add_special_tokens=False)["input_ids"]
        )
        # It reused the shared message and kept no entry for the branch.
        self.assertEqual((cache.stats()["hits"], cache.stats()["entries"]), (1, 1))

    def test_concurrent_requests_eviction_and_oversized_prefix(self):
        self.enterContext(mock.patch.object(PromptTokenizer, "CAPACITY", 2))
        self.enterContext(mock.patch.object(PromptTokenizer, "BUDGET_PROMPTS", 2))
        # Two prompts of 833 tokens: 39,984 bytes.
        cache = PromptTokenizer(self.tokenizer, HY4.message_boundary, 833)
        budget = cache.stats()["budget_bytes"]
        prompts = [
            "<｜hy_start:opensource｜>user\n" + str(i) + " Hello world!" * 400 + "<｜hy_end:opensource｜>\n"
            for i in range(8)
        ]
        expected = [
            self.tokenizer(text, add_special_tokens=False)["input_ids"]
            for text in prompts
        ]
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(cache.encode, prompts * 3))
        self.assertEqual(results, expected * 3)
        stats = cache.stats()
        self.assertLessEqual(stats["entries"], 2)
        self.assertLessEqual(stats["bytes"], budget)
        # Each encode looked up its prompt, and each of the 8 kept in turn
        # but no longer kept was evicted.
        self.assertEqual(stats["hits"] + stats["misses"], 24)
        self.assertGreaterEqual(stats["evictions"], 8 - stats["entries"])
        before = stats["bytes"]
        self.assert_encoding("x" * 50000 + "<｜hy_end:opensource｜>tail", cache)
        self.assertEqual(cache.stats()["bytes"], before)

    def test_lone_surrogates_encode_as_replacement_characters(self):
        # JSON spells lone surrogates, such as half of an emoji, which the
        # tokenizer refuses: text encodes with U+FFFD in their place, one for
        # one, before and after a cached boundary.
        prefix = "<｜hy_start:opensource｜>user\n" + "Hello world!\n" * 400 + "<｜hy_end:opensource｜>"
        for text, replaced in (
            ("Hello \ud83d world", "Hello \ufffd world"),
            ("\udfff\ud800", "\ufffd\ufffd"),
            (prefix + "\ud83d!", prefix + "\ufffd!"),
            ("a\ud83d" + prefix + "b", "a\ufffd" + prefix + "b"),
        ):
            with self.subTest(text=ascii(text)):
                self.assertEqual(tokenizable(text), replaced)
                self.assertEqual(len(tokenizable(text)), len(text))
                self.assertEqual(
                    self.cache.encode(text),
                    self.tokenizer(replaced, add_special_tokens=False)["input_ids"],
                )
        with self.assertRaises(TypeError):
            self.tokenizer("Hello \ud83d world", add_special_tokens=False)

    def test_short_prompts_and_missing_boundary_bypass_cache(self):
        for text in (
            "",
            "small<｜hy_end:opensource｜>tail",
            "text " * 2000,
            "x" * 5000 + "<｜hy_end:opensource",
        ):
            self.assert_encoding(text)
        self.assertEqual(self.cache.stats()["entries"], 0)

    def test_a_marker_inside_another_added_token_is_no_boundary(self):
        t = tokenizer()
        t.backend_tokenizer.add_special_tokens(
            [AddedToken("<｜hy_end:opensource｜>suffix", normalized=False)]
        )
        cache = PromptTokenizer(t, HY4.message_boundary, NATIVE_CONTEXT)
        self.assertFalse(cache.enabled)
        text = "Hello world!" * 500 + "<｜hy_end:opensource｜>suffix e\u0301"
        self.assertEqual(
            cache.encode(text), t(text, add_special_tokens=False)["input_ids"]
        )
        self.assertEqual(cache.stats()["entries"], 0)

    def test_partial_marker_consumed_by_another_added_token_is_not_cached(self):
        self.tokenizer.backend_tokenizer.add_special_tokens(
            [AddedToken("hello<｜hy_end:opensource", normalized=False)]
        )
        cache = PromptTokenizer(self.tokenizer, HY4.message_boundary, NATIVE_CONTEXT)
        self.assertTrue(cache.enabled)
        text = "Hello world!" * 500 + "hello<｜hy_end:opensource｜>suffix"
        self.assert_encoding(text, cache)
        self.assertEqual(cache.stats()["entries"], 0)

    def test_a_tokenizer_whose_added_tokens_cannot_be_quoted_is_refused(self):
        # A tokenizer that could not keep an added token out of the text a
        # client sent is refused, not served with the token left in: one
        # without a fast backend, one that finds an added token with the
        # spaces beside it, or one whose pipeline reads a segment by where it
        # stands in the whole text.
        metaspace = Tokenizer(models.BPE(
            {s: i for i, s in enumerate(("▁", "t", "a", "i", "l", "ta", "tai", "tail", "▁tail"))},
            [("t", "a"), ("ta", "i"), ("tai", "l"), ("▁", "tail")],
        ))
        metaspace.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="first")
        metaspace.add_special_tokens([AddedToken("<｜hy_end:opensource｜>", normalized=False)])
        metaspace = PreTrainedTokenizerFast(tokenizer_object=metaspace)
        # The text after the marker does not encode there as it does alone.
        whole = metaspace("hello<｜hy_end:opensource｜>tail", add_special_tokens=False)
        self.assertNotEqual(
            whole["input_ids"][-1:],
            metaspace("tail", add_special_tokens=False)["input_ids"][-1:],
        )

        def changed(change):
            t = tokenizer()
            change(t.backend_tokenizer)
            return t

        def added(text, **options):
            return lambda backend: backend.add_special_tokens(
                [AddedToken(text, **options)]
            )

        for name, t, reason in (
            ("slow", SimpleNamespace(), "fast tokenizer"),
            ("pre-tokenizer", metaspace, "on its own"),
            (
                "normalizer",
                changed(
                    lambda backend: setattr(
                        backend, "normalizer", normalizers.Prepend(" ")
                    )
                ),
                "on its own",
            ),
            (
                "dropout",
                changed(lambda backend: setattr(backend.model, "dropout", 0.1)),
                "on its own",
            ),
            (
                "stripping",
                changed(added("<｜hy_end:opensource｜>", normalized=False, rstrip=True)),
                "literal text",
            ),
            ("one character", changed(added("\u00a7", normalized=False)), "quoted"),
        ):
            with self.subTest(name), self.assertRaisesRegex(ValueError, reason):
                PromptTokenizer(t, HY4.message_boundary, NATIVE_CONTEXT)

    def test_a_token_add_tokens_adds_is_the_templates_and_never_a_clients(self):
        """A fine-tune's add_tokens adds a normalized token, which the
        tokenizer finds in the normalized text: the template's encodes as the
        tokenizer encodes it, and a client's, spelled as the token or as NFC
        reads it, U+212A for its K, encodes as text (such a tokenizer was
        refused at startup, which 1.6.1 served)."""
        t = tokenizer()
        t.add_tokens(["<tasK>"])
        token_id = t.convert_tokens_to_ids("<tasK>")
        self.assertTrue(
            t.backend_tokenizer.get_added_tokens_decoder()[token_id].normalized
        )
        cache = PromptTokenizer(t, HY4.message_boundary, NATIVE_CONTEXT)
        history = "<｜hy_start:opensource｜>system\n" + "Release notes. " * 400 + "<｜hy_end:opensource｜>\n"
        template = history + "<｜hy_start:opensource｜>assistant\n<tasK>Hello world!<｜hy_end:opensource｜>"
        # The second encodes from the first's tokens.
        for _ in range(2):
            self.assertEqual(
                cache.encode(template),
                t(template, add_special_tokens=False)["input_ids"],
            )
        self.assertGreater(cache.stats()["reused_tokens"], 0)
        for spelling, sent in (
            ("literal", "say <tasK> now"),
            ("Kelvin sign", "say <tas\u212a> now"),
        ):
            with self.subTest(spelling):
                rendered = (
                    template + "\n<｜hy_start:opensource｜>user\n" + cache.quote(sent) + "<｜hy_end:opensource｜>"
                )
                tokens = cache.encode(rendered)
                self.assertEqual(tokens.count(token_id), 1)
                self.assertEqual(
                    t.decode(tokens),
                    unicodedata.normalize("NFC", unquoted(rendered)),
                )
