"""Regression tests for Local OpenAI helper behavior."""

from __future__ import annotations

import asyncio
import base64
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

import openai
import probatio as vol
import pytest
from homeassistant.components import conversation
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm

from tests.conftest import HelpersModule, Modules


@dataclass
class _Function:
    """Minimal streaming tool function payload."""

    name: str | None = None
    arguments: str | None = None


@dataclass
class _ToolCall:
    """Minimal streaming tool call payload."""

    index: int
    function: _Function | None = None


@dataclass
class _Delta:
    """Minimal streaming delta payload."""

    content: str | None = None
    tool_calls: list[_ToolCall] | None = None
    reasoning_content: str | None = None


@dataclass
class _Choice:
    """Minimal streaming choice payload."""

    delta: _Delta
    finish_reason: str | None = None


@dataclass
class _Event:
    """Minimal streaming event payload."""

    choices: list[_Choice] = field(default_factory=list)


def _event(
    content: str | None = None,
    *,
    finish_reason: str | None = None,
    tool_calls: list[_ToolCall] | None = None,
) -> _Event:
    """Build a single-choice streaming event."""
    return _Event(
        choices=[
            _Choice(
                delta=_Delta(content=content, tool_calls=tool_calls),
                finish_reason=finish_reason,
            )
        ]
    )


async def _iter_events(events: list[_Event]) -> AsyncIterator[_Event]:
    """Yield pre-built streaming events."""
    for event in events:
        yield event


async def _collect(
    helpers: HelpersModule,
    events: list[_Event],
    *,
    strip_emojis: bool = False,
    strip_emphasis: bool = False,
    strip_latex: bool = False,
) -> list[dict[str, object]]:
    """Collect transformed stream chunks."""
    chunks: list[dict[str, object]] = []
    async for chunk in helpers._transform_stream(
        _iter_events(events),
        strip_emojis,
        strip_emphasis,
        strip_latex,
    ):
        chunks.append(chunk)
    return chunks


def _content_text(chunks: list[dict[str, object]]) -> str:
    """Join all content fields from transformed chunks."""
    parts: list[str] = []
    for chunk in chunks:
        content = chunk.get("content")
        if isinstance(content, str):
            parts.append(content)
    return "".join(parts)


def _contains_key(value: object, key: str) -> bool:
    """Return whether a nested structure contains a key."""
    if isinstance(value, dict):
        return any(
            str(nested_key) == key or _contains_key(nested_value, key)
            for nested_key, nested_value in value.items()
        )
    if isinstance(value, list):
        return any(_contains_key(item, key) for item in value)
    return False


def test_structured_output_uses_json_schema_null(modules: Modules) -> None:
    """A required nullable field must not use OpenAPI 3.0 nullable."""
    schema = vol.Schema({vol.Required("x"): vol.Any(None, str)})

    result = modules.helpers._format_structured_output("Response", schema, None)

    result_schema = result["schema"]
    assert isinstance(result_schema, dict)
    assert result_schema["additionalProperties"] is False
    assert not _contains_key(result_schema, "nullable")

    properties = result_schema["properties"]
    assert isinstance(properties, dict)
    field_schema = properties["x"]
    assert isinstance(field_schema, dict)
    assert field_schema["anyOf"] == [{"type": "null"}, {"type": "string"}]


def test_structured_output_sanitizes_schema_name(modules: Modules) -> None:
    """Free-form AI Task names must become valid json_schema names."""
    schema = vol.Schema({vol.Required("x"): str})

    for raw_name in ("My AI Task!", "a" * 100):
        result = modules.helpers._format_structured_output(raw_name, schema, None)
        name = result["name"]
        assert isinstance(name, str)
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name)

    fallback = modules.helpers._format_structured_output("   ", schema, None)
    assert fallback["name"] == "response"


def test_strip_emphasis_preserves_multiplication(modules: Modules) -> None:
    """Single stars between digits are multiplication, not emphasis."""
    assert modules.helpers._sync_strip_emphasis_markers("3*4*5") == "3*4*5"
    sentence = "This is 5*10*2 units"
    assert modules.helpers._sync_strip_emphasis_markers(sentence) == sentence


def test_strip_emphasis_preserves_escapes_and_dunders(modules: Modules) -> None:
    """Escaped markers and Python dunder identifiers stay literal."""
    assert modules.helpers._sync_strip_emphasis_markers(r"\*literal\*") == r"\*literal\*"
    assert modules.helpers._sync_strip_emphasis_markers("__init__") == "__init__"


def test_strip_emphasis_keeps_normal_markdown(modules: Modules) -> None:
    """Normal Markdown emphasis continues to be stripped."""
    assert modules.helpers._sync_strip_emphasis_markers("**bold** and *italic*") == (
        "bold and italic"
    )
    assert modules.helpers._sync_strip_emphasis_markers("_italic_") == "italic"


def test_consume_emphasis_skips_literal_markers(modules: Modules) -> None:
    """Streaming must not hold literal math or escaped stars indefinitely."""
    ready, pending = modules.helpers._consume_emphasis("3*4*5")
    assert ready + pending == "3*4*5"
    assert pending == "5"

    ready, pending = modules.helpers._consume_emphasis(r"\*literal")
    assert ready + pending == r"\*literal"
    assert pending == "l"


def test_consume_emphasis_flushes_excessive_hold(modules: Modules) -> None:
    """An oversized unclosed emphasis buffer must be flushed."""
    buffer = "*" + "a" * (modules.const.MAX_STREAM_HOLD + 1)

    ready, pending = modules.helpers._consume_emphasis(buffer)

    assert pending == ""
    assert ready == buffer


def test_sync_latex_converts_math_with_dollar_delimiters(modules: Modules) -> None:
    """Currency-looking math spans must be converted, not masked."""
    result = modules.helpers._sync_latex_to_text("$5 + 3$")

    assert "5 + 3" in result
    assert "$" not in result


def test_sync_latex_converts_display_math(modules: Modules) -> None:
    """Display math delimiters must be removed after conversion."""
    result = modules.helpers._sync_latex_to_text(r"\[x+y=z\]")

    assert "x+y=z" in result
    assert "\\[" not in result
    assert "\\]" not in result


@pytest.mark.parametrize(
    "text",
    [
        "The price is $5 today",
        "Total $1,000.50 and $5",
        "cost $5.99 or $10",
    ],
)
def test_currency_examples_are_unchanged(modules: Modules, text: str) -> None:
    """Ordinary currency text must pass through unchanged."""
    assert modules.helpers._sync_latex_to_text(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "$5-$10",
        "$5\u2013$10",
        "$5\u2014$10",
        "ranges: $5-$10 and $20-$30",
    ],
)
def test_currency_ranges_are_unchanged(modules: Modules, text: str) -> None:
    """Currency ranges with dash separators must not become math."""
    assert modules.helpers._sync_latex_to_text(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$5 + 3$", "5 + 3"),
        ("$5+3$", "5+3"),
        (r"$10 \times 2$", "10 \u00d7 2"),
    ],
)
def test_math_spans_still_convert(
    modules: Modules,
    text: str,
    expected: str,
) -> None:
    """Valid LaTeX math spans must still convert."""
    result = modules.helpers._sync_latex_to_text(text)

    assert expected in result
    assert "$" not in result


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$5/2$", "5/2"),
        ("$5x$", "5x"),
        ("$5<2$", "5<2"),
        ("$2n+1$", "2n+1"),
    ],
)
def test_math_spans_starting_with_numbers_convert(
    modules: Modules,
    text: str,
    expected: str,
) -> None:
    """Numeric math spans with operators or coefficients must still convert."""
    result = modules.helpers._sync_latex_to_text(text)

    assert expected in result
    assert "$" not in result


@pytest.mark.parametrize(
    "text",
    [
        "The price is $5-$10 today.",
        "The range is $5\u2013$10 per unit.",
        "The range is $5\u2014$10 per unit.",
        "Use $5->$10 as a range.",
        "It costs $5+$10 total.",
        "Budget is $1,000-$2,000.",
        "Total ($5) plus ($10)",
        "Price $5-$",
        "Cost $5/hour",
    ],
)
def test_currency_streaming_matches_sync_at_all_splits(
    modules: Modules,
    text: str,
) -> None:
    """Currency must not become math when a chunk boundary splits a range."""
    expected = modules.helpers._sync_latex_to_text(text)
    assert expected == text

    for split in range(1, len(text)):
        transformed = _content_text(
            asyncio.run(
                _collect(
                    modules.helpers,
                    [_event(text[:split]), _event(text[split:])],
                    strip_latex=True,
                )
            )
        )
        assert transformed == expected, (text, split)

    transformed = _content_text(
        asyncio.run(
            _collect(
                modules.helpers,
                [_event(char) for char in text],
                strip_latex=True,
            )
        )
    )
    assert transformed == expected, text


@pytest.mark.parametrize(
    "text",
    [
        "$5/2$",
        "$5x^2$",
        "$5<2$",
        "$2n+1$",
    ],
)
def test_numeric_math_streaming_matches_sync_at_all_splits(
    modules: Modules,
    text: str,
) -> None:
    """Numeric math spans must convert regardless of chunk boundaries."""
    expected = modules.helpers._sync_latex_to_text(text)
    assert "$" not in expected

    for split in range(1, len(text)):
        transformed = _content_text(
            asyncio.run(
                _collect(
                    modules.helpers,
                    [_event(text[:split]), _event(text[split:])],
                    strip_latex=True,
                )
            )
        )
        assert transformed == expected, (text, split)

    transformed = _content_text(
        asyncio.run(
            _collect(
                modules.helpers,
                [_event(char) for char in text],
                strip_latex=True,
            )
        )
    )
    assert transformed == expected, text


def test_transform_stream_buffers_display_math(modules: Modules) -> None:
    """Display math split across chunks must be buffered and converted."""
    chunks = asyncio.run(
        _collect(
            modules.helpers,
            [_event("Display \\[x+y"), _event("=z\\] done")],
            strip_latex=True,
        )
    )

    content = _content_text(chunks)
    assert "x+y=z" in content
    assert "\\[" not in content
    assert "\\]" not in content


def test_transform_stream_preserves_currency(modules: Modules) -> None:
    """Currency split across chunks must not be interpreted as LaTeX."""
    chunks = asyncio.run(
        _collect(
            modules.helpers,
            [_event("The price is $5 to"), _event("day")],
            strip_latex=True,
        )
    )

    assert _content_text(chunks) == "The price is $5 today"


def test_consume_latex_flushes_oversized_holds(modules: Modules) -> None:
    """Oversized dollar holds must be released as literal text."""
    hold_length = modules.const.MAX_STREAM_HOLD + 1
    double_buffer = "$$" + "a" * hold_length
    single_buffer = "$" + "a" * hold_length

    assert modules.helpers._consume_latex(double_buffer) == (double_buffer, "")
    assert modules.helpers._consume_latex(single_buffer) == (single_buffer, "")


def test_transform_stream_keeps_tool_arguments_from_finish_chunk(
    modules: Modules,
) -> None:
    """Final tool arguments must be processed before finish_reason."""
    events = [
        _event(
            tool_calls=[
                _ToolCall(
                    index=0,
                    function=_Function(name="do_thing", arguments='{"a": 1'),
                )
            ]
        ),
        _event(
            tool_calls=[_ToolCall(index=0, function=_Function(arguments="}"))],
            finish_reason="tool_calls",
        ),
    ]

    chunks = asyncio.run(_collect(modules.helpers, events))

    tool_inputs: list[llm.ToolInput] = []
    for chunk in chunks:
        tool_calls = chunk.get("tool_calls")
        if isinstance(tool_calls, list):
            tool_inputs.extend(call for call in tool_calls if isinstance(call, llm.ToolInput))

    assert len(tool_inputs) == 1
    assert tool_inputs[0].tool_name == "do_thing"
    assert tool_inputs[0].tool_args == {"a": 1}


@pytest.mark.parametrize(
    "mime_type",
    [
        "audio/G722",
        "audio/L16",
        "audio/MP4A-LATM",
        "audio/iLBC",
    ],
)
def test_attachment_supported_accepts_case_variants(
    modules: Modules,
    mime_type: str,
) -> None:
    """Uppercase MIME variants must match the lowercase allowlist."""
    assert modules.helpers._attachment_supported(mime_type)
    assert mime_type.lower() in modules.const.GEMINI_MIME_TYPES_SUPPORTED


def test_attachment_supported_rejects_unknown(modules: Modules) -> None:
    """Unknown MIME types must remain rejected."""
    assert not modules.helpers._attachment_supported("application/octet-stream")


async def test_uppercase_mime_type_is_routed_as_image(
    modules: Modules,
    tmp_path: Path,
) -> None:
    """Uppercase MIME types with parameters are normalized before routing."""
    path = tmp_path / "image.jpg"
    path.write_bytes(b"image-data")
    content = conversation.UserContent(
        content="",
        attachments=[
            conversation.Attachment(
                media_content_id="media-source://image",
                mime_type="IMAGE/JPEG; charset=binary",
                path=path,
            )
        ],
    )

    result = await modules.helpers._convert_content_to_chat_message(content, "model")

    assert isinstance(result, dict)
    parts = result.get("content")
    assert isinstance(parts, list)
    assert parts
    first = parts[0]
    assert isinstance(first, dict)
    assert first.get("type") == "image_url"


def test_mime_allowlist_is_lowercase(modules: Modules) -> None:
    """Every allowlist entry must be lowercase."""
    assert all(
        mime_type == mime_type.lower() for mime_type in modules.const.GEMINI_MIME_TYPES_SUPPORTED
    )


def test_b64_file_reads_small_attachment(modules: Modules, tmp_path: Path) -> None:
    """Small files are encoded normally."""
    path = tmp_path / "small.txt"
    path.write_bytes(b"hello")

    expected = base64.b64encode(b"hello").decode("utf-8")
    assert modules.helpers.b64_file(path) == expected


def test_b64_file_rejects_oversized_attachment(modules: Modules, tmp_path: Path) -> None:
    """Files above the attachment limit must raise a translated error."""
    path = tmp_path / "large.bin"
    path.write_bytes(b"")
    with path.open("r+b") as file:
        file.truncate(modules.const.MAX_ATTACHMENT_SIZE + 1)

    with pytest.raises(HomeAssistantError) as exc_info:
        modules.helpers.b64_file(path)

    error = exc_info.value
    assert error.translation_domain == "local_openai"
    assert error.translation_key == "attachment_too_large"
    assert error.translation_placeholders == {"max_size_mb": "50"}


def test_b64_file_rejects_missing_attachment(modules: Modules, tmp_path: Path) -> None:
    """Missing files keep the existing not-found behavior."""
    path = tmp_path / "missing.bin"

    with pytest.raises(HomeAssistantError, match="Attachment file not found"):
        modules.helpers.b64_file(path)


def test_stream_and_timeout_constants(modules: Modules) -> None:
    """Streaming and request timeout limits must have the expected values."""
    assert modules.const.MAX_STREAM_HOLD == 4096
    assert modules.const.MAX_ATTACHMENT_SIZE == 50 * 1024 * 1024
    assert modules.const.CHAT_TIMEOUT == 120.0
    assert modules.const.IMAGE_TIMEOUT == 180.0
    assert modules.const.API_KEY_PLACEHOLDER


@pytest.mark.parametrize(
    "text",
    [
        "Total ($5) plus ($10)",
        "Save $5/$10 today",
        "Use $5->$10",
        "It ranges from $5 ($10) up",
    ],
)
def test_currency_punctuation_is_unchanged(modules: Modules, text: str) -> None:
    """Currency next to punctuation must not be paired into math spans."""
    assert modules.helpers._sync_latex_to_text(text) == text


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (
            ["Rate $5/hour, $x+y$", " done"],
            "Rate $5/hour, x+y done",
        ),
        (
            ["Cost ($5), formula $x+y$", " end"],
            "Cost ($5), formula x+y end",
        ),
    ],
)
def test_currency_before_math_streaming(
    modules: Modules,
    chunks: list[str],
    expected: str,
) -> None:
    """An earlier currency must not prevent a later math span from converting."""
    transformed = _content_text(
        asyncio.run(
            _collect(
                modules.helpers,
                [_event(chunk) for chunk in chunks],
                strip_latex=True,
            )
        )
    )

    assert transformed == expected


@pytest.mark.parametrize(
    "text",
    [
        "3*4*5 units",
        "This is 5*10*2 units",
        r"\*literal\*",
        "**bold** and *italic*",
        "_italic_",
        "__init__",
        "a * b * c",
    ],
)
def test_emphasis_streaming_matches_sync_at_all_splits(
    modules: Modules,
    text: str,
) -> None:
    """Emphasis cleanup must not depend on where a chunk boundary falls."""
    expected = modules.helpers._sync_strip_emphasis_markers(text)

    for split in range(1, len(text)):
        transformed = _content_text(
            asyncio.run(
                _collect(
                    modules.helpers,
                    [_event(text[:split]), _event(text[split:])],
                    strip_emphasis=True,
                )
            )
        )
        assert transformed == expected, (text, split)


@pytest.mark.parametrize(
    "text",
    [
        "3*4*5 units",
        "This is 5*10*2 units",
        r"\*literal\*",
    ],
)
def test_emphasis_streaming_matches_sync_single_chars(
    modules: Modules,
    text: str,
) -> None:
    """Single-character streaming must preserve multiplication and escapes."""
    expected = modules.helpers._sync_strip_emphasis_markers(text)
    transformed = _content_text(
        asyncio.run(
            _collect(
                modules.helpers,
                [_event(char) for char in text],
                strip_emphasis=True,
            )
        )
    )

    assert transformed == expected


def test_api_key_placeholder_is_accepted(modules: Modules) -> None:
    """The no-key sentinel must construct an OpenAI client."""
    client = openai.AsyncOpenAI(api_key=modules.const.API_KEY_PLACEHOLDER)

    assert client.api_key == modules.const.API_KEY_PLACEHOLDER
