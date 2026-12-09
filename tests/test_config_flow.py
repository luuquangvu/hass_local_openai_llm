"""Integration tests for the Local OpenAI config flow."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
from homeassistant import config_entries
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry

from custom_components.local_openai import config_flow
from custom_components.local_openai.const import DOMAIN, LocalAiConfigKey
from tests.utils import authentication_error, connection_error, not_found_error

BASE_URL = "http://localhost:8000/v1"


class _EmptyPage:
    """Async iterator returned by the fake models endpoint."""

    def __aiter__(self) -> _EmptyPage:
        """Return the iterator."""
        return self

    async def __anext__(self) -> object:
        """Stop immediately."""
        raise StopAsyncIteration


class _FakeModels:
    """Fake models resource that can raise or return an empty list."""

    def __init__(self, error: Exception | None) -> None:
        """Initialize the fake models resource."""
        self._error = error

    async def list(self, timeout: float | None = None) -> _EmptyPage:
        """Return an empty page or raise the configured error."""
        if self._error is not None:
            raise self._error
        return _EmptyPage()


class _FakeClient:
    """Minimal AsyncOpenAI replacement for connection validation."""

    def __init__(self, error: Exception | None) -> None:
        """Initialize the fake client."""
        self.models = _FakeModels(error)


def _patch_validation(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception | None = None,
) -> None:
    """Replace the validation client with a fake."""
    monkeypatch.setattr(
        config_flow,
        "AsyncOpenAI",
        lambda **kwargs: _FakeClient(error),
    )
    monkeypatch.setattr(config_flow, "get_async_client", lambda hass: None)


@pytest.fixture(autouse=True)
async def _setup_homeassistant(hass: HomeAssistant) -> None:
    """Set up the core component required by the conversation dependency."""
    assert await async_setup_component(hass, "homeassistant", {})


async def test_user_flow_shows_form(hass: HomeAssistant) -> None:
    """The initial user step renders the server form."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )

    assert result.get("type") == "form"
    assert result.get("step_id") == "user"


async def test_user_flow_creates_entry(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A successful validation creates an entry with a normalized unique id."""
    _patch_validation(monkeypatch)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        user_input={
            LocalAiConfigKey.SERVER_NAME: "Test Server",
            LocalAiConfigKey.BASE_URL: f"  {BASE_URL}/  ",
            "api_key": "test-key",
        },
    )

    assert result.get("type") == "create_entry"
    assert result.get("title") == "Test Server"
    data = result.get("data")
    assert isinstance(data, dict)
    assert data[LocalAiConfigKey.BASE_URL] == BASE_URL
    entries = hass.config_entries.async_entries(DOMAIN)
    assert len(entries) == 1
    assert entries[0].unique_id == BASE_URL


async def test_user_flow_reports_invalid_auth(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 401 during validation is reported as an invalid API key."""
    _patch_validation(monkeypatch, authentication_error())
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        user_input={
            LocalAiConfigKey.SERVER_NAME: "Test Server",
            LocalAiConfigKey.BASE_URL: BASE_URL,
        },
    )

    assert result.get("type") == "form"
    assert result.get("errors") == {"base": "invalid_auth"}


async def test_user_flow_reports_connection_error(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connection failures are reported as cannot_connect."""
    _patch_validation(monkeypatch, connection_error())
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        user_input={
            LocalAiConfigKey.SERVER_NAME: "Test Server",
            LocalAiConfigKey.BASE_URL: BASE_URL,
        },
    )

    assert result.get("type") == "form"
    assert result.get("errors") == {"base": "cannot_connect"}


async def test_user_flow_accepts_missing_models_endpoint(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing models endpoint does not block setup."""
    _patch_validation(monkeypatch, not_found_error())
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        user_input={
            LocalAiConfigKey.SERVER_NAME: "Test Server",
            LocalAiConfigKey.BASE_URL: BASE_URL,
        },
    )

    assert result.get("type") == "create_entry"


async def test_user_flow_aborts_duplicate_url(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second entry for the same server URL is rejected."""
    MockConfigEntry(
        domain=DOMAIN,
        unique_id=BASE_URL,
        data={
            LocalAiConfigKey.SERVER_NAME: "Existing",
            LocalAiConfigKey.BASE_URL: BASE_URL,
        },
    ).add_to_hass(hass)
    _patch_validation(monkeypatch)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        user_input={
            LocalAiConfigKey.SERVER_NAME: "Duplicate",
            LocalAiConfigKey.BASE_URL: f"{BASE_URL}/",
        },
    )

    assert result.get("type") == "abort"
    assert result.get("reason") == "already_configured"


async def test_reconfigure_updates_entry(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reconfiguration updates the entry and schedules a reload."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        unique_id=BASE_URL,
        data={
            LocalAiConfigKey.SERVER_NAME: "Old Server",
            LocalAiConfigKey.BASE_URL: BASE_URL,
            "api_key": "old-key",
        },
    )
    entry.add_to_hass(hass)
    _patch_validation(monkeypatch)
    schedule_reload = Mock()
    monkeypatch.setattr(hass.config_entries, "async_schedule_reload", schedule_reload)

    result = await entry.start_reconfigure_flow(hass)
    assert result.get("type") == "form"
    assert result.get("step_id") == "reconfigure"

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        user_input={
            LocalAiConfigKey.SERVER_NAME: "New Server",
            LocalAiConfigKey.BASE_URL: "http://localhost:9000/v1",
            "api_key": "new-key",
        },
    )

    assert result.get("type") == "abort"
    assert result.get("reason") == "reconfigure_successful"
    assert entry.title == "New Server"
    assert entry.unique_id == "http://localhost:9000/v1"
    assert entry.data[LocalAiConfigKey.BASE_URL] == "http://localhost:9000/v1"
    assert entry.data["api_key"] == "new-key"
    schedule_reload.assert_called_once_with(entry.entry_id)


async def test_reauth_updates_credentials(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reauthentication updates the API key and schedules a reload."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        unique_id=BASE_URL,
        data={
            LocalAiConfigKey.SERVER_NAME: "Server",
            LocalAiConfigKey.BASE_URL: BASE_URL,
            "api_key": "old-key",
        },
    )
    entry.add_to_hass(hass)
    _patch_validation(monkeypatch)
    schedule_reload = Mock()
    monkeypatch.setattr(hass.config_entries, "async_schedule_reload", schedule_reload)

    result = await entry.start_reauth_flow(hass)
    assert result.get("type") == "form"
    assert result.get("step_id") == "reauth_confirm"

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        user_input={
            LocalAiConfigKey.SERVER_NAME: "Server",
            LocalAiConfigKey.BASE_URL: BASE_URL,
            "api_key": "new-key",
        },
    )

    assert result.get("type") == "abort"
    assert result.get("reason") == "reauth_successful"
    assert entry.data["api_key"] == "new-key"
    assert entry.unique_id == BASE_URL
    schedule_reload.assert_called_once_with(entry.entry_id)
