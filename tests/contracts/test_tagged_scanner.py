"""The vendored tagged scanner preserves Prime's output without quadratic decoding."""

import pytest
from renderers import tagged as prime

from loops_cookbook.llm.renderer_extensions import deepseek_v41 as extension
from loops_cookbook.llm.renderer_extensions import tagged
from loops_cookbook.llm.renderer_extensions.deepseek_v41 import (
    DeepSeekV41Renderer,
    DeepSeekV41RendererConfig,
)

TOOLS = [{"name": "alpha", "parameters": {"type": "object"}}]
CALLS = (
    '<｜DSML｜ calls>\n<｜DSML｜ invoke name="alpha">\n'
    '<｜DSML｜ parameter name="text" string="true">café 世界 😀</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="count" string="false">3</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)


class BatchOnlyTokenizer:
    """Delegate batch operations without exposing an incremental tokenizer backend."""

    def __init__(self, real):
        self.real = real
        self.decode_calls = 0

    def encode(self, *args, **kwargs):
        return self.real.encode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        self.decode_calls += 1
        return self.real.decode(*args, **kwargs)


class StreamTokenizer(BatchOnlyTokenizer):
    """Expose the real incremental backend while counting batch decode calls."""

    def __init__(self, real):
        super().__init__(real)
        self._tokenizer = real._tokenizer


def renderer(tokenizer, variant):
    return DeepSeekV41Renderer(tokenizer, variant, DeepSeekV41RendererConfig())


def parse_with(monkeypatch, scanner, renderer, ids):
    with monkeypatch.context() as context:
        context.setattr(extension, "scan_tagged_response", scanner)
        return renderer.parse_response(ids, tools=TOOLS)


def assert_same_at_renderer_boundary(monkeypatch, renderer, ids):
    expected = parse_with(monkeypatch, prime.scan_tagged_response, renderer, ids)
    actual = parse_with(monkeypatch, tagged.scan_tagged_response, renderer, ids)
    assert actual == expected
    return actual


def test_the_renderer_uses_linear_decoding_without_changing_output(deepseek_v41, monkeypatch):
    """A long tool completion matches Prime and needs a bounded number of batch decodes."""
    variant, real, _ = deepseek_v41
    tokenizer = StreamTokenizer(real)
    built = renderer(tokenizer, variant)
    head = real.encode("Inspect the synthetic input</think>\n\n", add_special_tokens=False)
    unit = real.encode("ordinary repeated text 0123456789; café 世界 😀 ", add_special_tokens=False)
    tail = real.encode(CALLS + extension.EOS, add_special_tokens=False)
    ids = head + unit * 16 + tail

    expected = parse_with(monkeypatch, prime.scan_tagged_response, built, ids)
    tokenizer.decode_calls = 0
    actual = parse_with(monkeypatch, tagged.scan_tagged_response, built, ids)

    assert actual == expected
    assert actual.reasoning_content == "Inspect the synthetic input"
    assert actual.content.startswith("\n\nordinary repeated text")
    assert [call.arguments for call in actual.tool_calls] == [{"text": "café 世界 😀", "count": 3}]
    assert tokenizer.decode_calls <= 8


def test_every_token_truncation_through_markup_matches_prime(deepseek_v41, monkeypatch):
    """Every partial tool block retains Prime's content, status, raw text and token span."""
    variant, tokenizer, _ = deepseek_v41
    built = renderer(tokenizer, variant)
    ids = tokenizer.encode("reason 😀</think>\n\n" + CALLS, add_special_tokens=False)
    for cut in range(len(ids) + 1):
        assert_same_at_renderer_boundary(monkeypatch, built, ids[:cut])


@pytest.mark.parametrize("streaming", [True, False], ids=["split-utf8", "stream-unavailable"])
def test_streaming_and_its_fallback_match_prime(deepseek_v41, monkeypatch, streaming):
    """Buffered UTF-8 and an unavailable stream both preserve Prime's exact parse result."""
    variant, real, _ = deepseek_v41
    tokenizer = StreamTokenizer(real) if streaming else BatchOnlyTokenizer(real)
    built = renderer(tokenizer, variant)
    text = "reason 😀 𝄞</think>\n\nRésumé 世界 😀\n\n" + CALLS + extension.EOS
    ids = real.encode(text, add_special_tokens=False)
    if streaming:
        from tokenizers.decoders import DecodeStream

        stream = DecodeStream(skip_special_tokens=False)
        chunks = [stream.step(real._tokenizer, token_id) for token_id in ids]
        assert None in chunks

    parsed = assert_same_at_renderer_boundary(monkeypatch, built, ids)
    assert parsed.tool_calls[0].arguments["text"] == "café 世界 😀"
    if streaming:
        tokenizer.decode_calls = 0
        parse_with(monkeypatch, tagged.scan_tagged_response, built, ids)
        assert tokenizer.decode_calls <= 8


def _byte_level_tokenizer(pieces: list[bytes]):
    """A byte-level BPE tokenizer whose token ``i`` is exactly the bytes ``pieces[i]``."""
    from tokenizers import Tokenizer, decoders, models

    printable = [
        *range(ord("!"), ord("~") + 1),
        *range(ord("¡"), ord("¬") + 1),
        *range(ord("®"), ord("ÿ") + 1),
    ]
    others = [byte for byte in range(256) if byte not in printable]
    spelling = {
        **{byte: chr(byte) for byte in printable},
        **{byte: chr(256 + index) for index, byte in enumerate(others)},
    }
    vocab = {"".join(spelling[byte] for byte in piece): index for index, piece in enumerate(pieces)}
    tokenizer = Tokenizer(models.BPE(vocab, []))
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def _lexemes(module, tokenizer, ids):
    markers = {"<tag>": "open", "</tag>": "close"}
    return [
        (lexeme.terminal, lexeme.text, lexeme.start, lexeme.end)
        for lexeme in module._text_lexemes(tokenizer, ids, 0, markers)
    ]


class _Counting:
    """A tokenizer that counts batch decodes and exposes the backend for streaming."""

    def __init__(self, backend):
        self._tokenizer = backend
        self.decode_calls = 0

    def decode(self, ids, skip_special_tokens=False):
        self.decode_calls += 1
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


def test_a_token_with_text_before_a_split_character_keeps_prime_boundaries():
    """Batch decoding shows "bc" and a replacement character before the stream shows any."""
    tokenizer = _byte_level_tokenizer([b"a", b"bc\xf0", b"\x9f\x98\x80", b"<tag>", b"z"])
    ids = [0, 1, 2, 3, 4]
    assert _lexemes(tagged, tokenizer, ids) == _lexemes(prime, tokenizer, ids)


def test_random_byte_splits_keep_prime_boundaries():
    """Markers next to split characters, at every kind of byte split, match Prime."""
    import random

    generator = random.Random(0)
    words = ["a", "bc", " ", "é", "世界", "😀", "𝄞", "<tag>", "</tag>", "\n\n"]
    for _ in range(300):
        data = "".join(generator.choice(words) for _ in range(generator.randint(1, 30))).encode()
        cuts = sorted(
            generator.sample(range(1, len(data)), min(len(data) - 1, generator.randint(0, 20)))
        )
        pieces = [data[a:b] for a, b in zip([0, *cuts], [*cuts, len(data)], strict=True)]
        unique = list(dict.fromkeys(pieces))
        tokenizer = _byte_level_tokenizer(unique)
        ids = [unique.index(piece) for piece in pieces]
        assert _lexemes(tagged, tokenizer, ids) == _lexemes(prime, tokenizer, ids), pieces


def test_split_characters_far_from_a_marker_are_not_batch_decoded():
    """Hundreds of split emoji before a marker cost a few batch decodes, not one per token."""
    pieces = [b"\xf0\x9f", b"\x98\x80", b"<tag>", b"z"]
    tokenizer = _byte_level_tokenizer(pieces)
    ids = [0, 1] * 500 + [2, 3]
    counting = _Counting(tokenizer)
    assert _lexemes(tagged, counting, ids) == _lexemes(prime, tokenizer, ids)
    assert counting.decode_calls <= 4
