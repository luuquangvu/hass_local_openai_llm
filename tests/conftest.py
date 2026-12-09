"""Test fixtures for the Local OpenAI integration."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import pytest


class HelpersModule(Protocol):
    """Typed subset of helpers used by the tests."""

    def _sync_strip_emphasis_markers(self, text: str) -> str:
        """Strip emphasis markers synchronously."""
        ...

    def _consume_emphasis(self, buffer: str, flush: bool = False) -> tuple[str, str]:
        """Split a streaming emphasis buffer."""
        ...

    def _sync_latex_to_text(self, text: str) -> str:
        """Convert LaTeX math spans synchronously."""
        ...

    def _consume_latex(self, buffer: str, flush: bool = False) -> tuple[str, str]:
        """Split a streaming LaTeX buffer."""
        ...

    def _attachment_supported(self, mime_type: str) -> bool:
        """Return whether an attachment MIME type is supported."""
        ...

    def b64_file(self, file_path: Path) -> str:
        """Return base64 encoded file contents."""
        ...

    def _sanitize_schema_name(self, name: str) -> str:
        """Sanitize a JSON schema name."""
        ...

    def _adjust_schema(self, schema: dict[str, object]) -> None:
        """Adjust a JSON schema in place."""
        ...

    def _format_structured_output(
        self,
        name: str,
        schema: object,
        llm_api: object | None,
    ) -> dict[str, object]:
        """Format a structured output schema."""
        ...

    async def _convert_content_to_chat_message(
        self,
        content: object,
        model: str,
    ) -> dict[str, object] | None:
        """Convert chat log content to a chat completion message."""
        ...

    def _transform_stream(
        self,
        stream: AsyncIterator[object],
        strip_emojis: bool,
        strip_emphasis: bool,
        strip_latex: bool,
    ) -> AsyncIterator[dict[str, object]]:
        """Transform a streaming response."""
        ...


class ConstModule(Protocol):
    """Typed subset of const used by the tests."""

    MAX_STREAM_HOLD: int
    MAX_ATTACHMENT_SIZE: int
    CHAT_TIMEOUT: float
    IMAGE_TIMEOUT: float
    API_KEY_PLACEHOLDER: str
    GEMINI_MIME_TYPES_SUPPORTED: frozenset[str]


@dataclass(frozen=True)
class Modules:
    """Loaded integration modules for tests."""

    helpers: HelpersModule
    const: ConstModule


@pytest.fixture(scope="session")
def modules() -> Modules:
    """Return the integration's const and helpers modules."""
    from custom_components.local_openai import const, helpers

    return Modules(
        helpers=cast(HelpersModule, helpers),
        const=cast(ConstModule, const),
    )
