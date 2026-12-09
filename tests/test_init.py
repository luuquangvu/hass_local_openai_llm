"""Integration tests for Local OpenAI config entry setup."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady
from pytest_homeassistant.common import MockConfigEntry

from custom_components import local_openai
from custom_components.local_openai.const import DOMAIN, LocalAiConfigKey
from tests.utils import authentication_error, connection_error, not_found_error

BASE_URL = "http://localhost:8000/v1"


class _ModelStream:
    """Async iterator used by the fake models endpoint."""

    def __init__(self, error: Exception | None) -> None:
        """Initialize the stream."""
        self._error = error

    def __aiter__(self) -> _ModelStream:
        """Return the iterator."""
        return self

    async def __anext__(self) -> object:
        """Raise the configured error or stop."""
        if self._error is not None:
            raise self._error
        raise StopAsyncIteration


class _FakeModels:
    """Fake models resource."""

    def __init__(self, error: Exception | None) -> None:
        """Initialize the resource."""
        self._error = error

    def list(self) -> _ModelStream:
        """Return an async model stream."""
        return _ModelStream(self._error)


class _FakeClient:
    """Minimal AsyncOpenAI replacement for entry setup."""

    def __init__(self, error: Exception | None) -> None:
        """Initialize the fake client."""
        self.models = _FakeModels(error)
        self.chat = SimpleNamespace(completions=None)
        self.responses = None

    def platform_headers(self) -> dict[str, str]:
        """Return empty platform headers."""
        return {}

    def with_options(self, **kwargs: object) -> _FakeClient:
        """Return the same fake client."""
        return self


def _entry(hass: HomeAssistant) -> MockConfigEntry:
    """Create and register a config entry for setup tests."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        unique_id=BASE_URL,
        data={
            LocalAiConfigKey.SERVER_NAME: "Server",
            LocalAiConfigKey.BASE_URL: BASE_URL,
        },
    )
    entry.add_to_hass(hass)
    return entry


def _patch_client(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception | None = None,
) -> _FakeClient:
    """Replace the OpenAI client used during setup."""
    client = _FakeClient(error)
    monkeypatch.setattr(local_openai, "AsyncOpenAI", lambda **kwargs: client)
    monkeypatch.setattr(local_openai, "get_async_client", lambda hass: None)
    return client


async def test_setup_entry_succeeds(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reachable server sets up the entry and forwards platforms."""
    entry = _entry(hass)
    client = _patch_client(monkeypatch)
    forward = AsyncMock()
    monkeypatch.setattr(hass.config_entries, "async_forward_entry_setups", forward)

    assert await local_openai.async_setup_entry(hass, entry)
    assert entry.runtime_data is client
    forward.assert_awaited_once_with(entry, local_openai.PLATFORMS)


async def test_setup_entry_raises_auth_failed(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 401 starts Home Assistant's reauth flow."""
    entry = _entry(hass)
    _patch_client(monkeypatch, authentication_error())
    forward = AsyncMock()
    monkeypatch.setattr(hass.config_entries, "async_forward_entry_setups", forward)

    with pytest.raises(ConfigEntryAuthFailed):
        await local_openai.async_setup_entry(hass, entry)

    forward.assert_not_awaited()


async def test_setup_entry_raises_not_ready(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connection failures mark the entry for a retry."""
    entry = _entry(hass)
    _patch_client(monkeypatch, connection_error())
    forward = AsyncMock()
    monkeypatch.setattr(hass.config_entries, "async_forward_entry_setups", forward)

    with pytest.raises(ConfigEntryNotReady):
        await local_openai.async_setup_entry(hass, entry)

    forward.assert_not_awaited()


async def test_setup_entry_accepts_missing_models_endpoint(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A missing models endpoint sets up the entry with a warning."""
    entry = _entry(hass)
    client = _patch_client(monkeypatch, not_found_error())
    forward = AsyncMock()
    monkeypatch.setattr(hass.config_entries, "async_forward_entry_setups", forward)

    with caplog.at_level(logging.WARNING, logger=local_openai.LOGGER.name):
        assert await local_openai.async_setup_entry(hass, entry)

    assert entry.runtime_data is client
    assert "models endpoint" in caplog.text
    forward.assert_awaited_once()
