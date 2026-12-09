"""Config flow for Local OpenAI LLM integration."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import probatio as vol
else:
    try:
        import probatio as vol
    except ImportError:
        import voluptuous as vol

from homeassistant.config_entries import (
    SOURCE_REAUTH,
    SOURCE_RECONFIGURE,
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.const import (
    CONF_API_KEY,
    CONF_LLM_HASS_API,
    CONF_MODEL,
    CONF_NAME,
    CONF_PROMPT,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.data_entry_flow import AbortFlow
from homeassistant.helpers import llm
from homeassistant.helpers.httpx_client import get_async_client
from homeassistant.helpers.selector import (
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    TemplateSelector,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)
from openai import (
    APIConnectionError,
    AsyncOpenAI,
    AuthenticationError,
    NotFoundError,
    OpenAIError,
)

from .const import (
    API_KEY_PLACEHOLDER,
    DOMAIN,
    LOGGER,
    RECOMMENDED_CONVERSATION_OPTIONS,
    TIMEOUT,
    LocalAiConfigKey,
    LocalAiSubentryType,
)

DEFAULT_SERVER_NAME = "Local LLM Server"


def _normalize_base_url(base_url: object) -> str:
    """Strip whitespace and trailing slashes from a server base URL."""
    return str(base_url).strip().rstrip("/")


def _server_schema() -> vol.Schema:
    """Return the schema for configuring an OpenAI-compatible server."""
    return vol.Schema(
        {
            vol.Required(LocalAiConfigKey.SERVER_NAME, default=DEFAULT_SERVER_NAME): str,
            vol.Required(LocalAiConfigKey.BASE_URL): str,
            vol.Optional(CONF_API_KEY): TextSelector(
                TextSelectorConfig(type=TextSelectorType.PASSWORD)
            ),
        }
    )


async def _async_validate_connection(hass: HomeAssistant, base_url: str, api_key: str) -> None:
    """Validate that an OpenAI-compatible server is reachable."""
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key or API_KEY_PLACEHOLDER,
        http_client=get_async_client(hass),
    )
    try:
        await client.models.list(timeout=TIMEOUT)
    except NotFoundError:
        LOGGER.warning("The server does not expose the models endpoint; skipping model validation")


class LocalAiConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Local OpenAI LLM."""

    VERSION = 1

    @classmethod
    @callback
    def async_get_supported_subentry_types(
        cls, config_entry: ConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Return subentries supported by this handler."""
        return {
            LocalAiSubentryType.CONVERSATION: ConversationFlowHandler,
            LocalAiSubentryType.AI_TASK_DATA: AITaskDataFlowHandler,
        }

    async def async_step_user(
        self, user_input: dict[str, object] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial config flow step."""
        return await self._async_step_server(user_input, "user")

    async def async_step_reconfigure(
        self, user_input: dict[str, object] | None = None
    ) -> ConfigFlowResult:
        """Handle reconfiguration of the server connection."""
        return await self._async_step_server(user_input, "reconfigure")

    async def async_step_reauth(self, entry_data: Mapping[str, Any]) -> ConfigFlowResult:
        """Handle reauthentication after an authentication failure."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, object] | None = None
    ) -> ConfigFlowResult:
        """Handle confirmation of new credentials during reauthentication."""
        return await self._async_step_server(user_input, "reauth_confirm")

    @callback
    def _async_abort_duplicate_servers(self, normalized_url: str) -> None:
        """Abort when another entry already points at the same server URL."""
        current_entry_id = self.context.get("entry_id")
        for entry in self._async_current_entries(include_ignore=False):
            if entry.entry_id == current_entry_id:
                continue
            stored_url = entry.data.get(LocalAiConfigKey.BASE_URL)
            if stored_url is None:
                continue
            if _normalize_base_url(stored_url) == normalized_url:
                raise AbortFlow("already_configured")

    async def _async_step_server(
        self, user_input: dict[str, object] | None, step_id: str
    ) -> ConfigFlowResult:
        """Handle a server configuration form for user, reconfigure, or reauth."""
        errors: dict[str, str] = {}
        entry: ConfigEntry | None = None
        if self.source == SOURCE_REAUTH:
            entry = self._get_reauth_entry()
        elif self.source == SOURCE_RECONFIGURE:
            entry = self._get_reconfigure_entry()

        if user_input is not None:
            normalized_url = _normalize_base_url(user_input[LocalAiConfigKey.BASE_URL])
            user_input = {
                **user_input,
                LocalAiConfigKey.BASE_URL: normalized_url,
            }
            self._async_abort_duplicate_servers(normalized_url)
            existing = await self.async_set_unique_id(normalized_url)
            if entry is None or existing is None or existing.entry_id != entry.entry_id:
                self._abort_if_unique_id_configured()

            LOGGER.debug(
                "Validating server connection: %s",
                user_input[LocalAiConfigKey.BASE_URL],
            )
            try:
                api_key = user_input.get(CONF_API_KEY, "")
                await _async_validate_connection(
                    self.hass,
                    normalized_url,
                    str(api_key) if api_key is not None else "",
                )
            except AuthenticationError:
                errors["base"] = "invalid_auth"
            except (APIConnectionError, OpenAIError):
                errors["base"] = "cannot_connect"
            except Exception:
                LOGGER.exception("Unexpected exception validating server connection")
                errors["base"] = "unknown"
            else:
                title = str(user_input.get(LocalAiConfigKey.SERVER_NAME, DEFAULT_SERVER_NAME))
                if entry is not None:
                    if entry.update_listeners:
                        return self.async_update_and_abort(
                            entry,
                            unique_id=normalized_url,
                            title=title,
                            data_updates=user_input,
                        )
                    return self.async_update_reload_and_abort(
                        entry,
                        unique_id=normalized_url,
                        title=title,
                        data_updates=user_input,
                    )
                return self.async_create_entry(title=title, data=user_input)

        suggested_values: Mapping[str, Any] | None = user_input
        if suggested_values is None and entry is not None:
            suggested_values = entry.data

        return self.async_show_form(
            step_id=step_id,
            data_schema=self.add_suggested_values_to_schema(_server_schema(), suggested_values),
            errors=errors,
        )


class LocalAiSubentryFlowHandler(ConfigSubentryFlow):
    """Handle subentry flow for Local OpenAI LLM."""

    @staticmethod
    def strip_model_pathing(model_name: str) -> str:
        """Strip file path and .gguf extension from model name."""
        matches = re.search(r"([^/]*)\.gguf$", model_name.strip())
        return matches[1] if matches else model_name


class ConversationFlowHandler(LocalAiSubentryFlowHandler):
    """Handle subentry flow."""

    def get_llm_apis(self) -> list[SelectOptionDict]:
        """Return available LLM APIs as select options."""
        return [
            SelectOptionDict(
                label=api.name,
                value=api.id,
            )
            for api in llm.async_get_apis(self.hass)
        ]

    async def get_schema(self, options: dict[str, object] | None = None):
        """Return the configuration schema for conversation options."""
        if options is None:
            options = {}
        llm_apis = self.get_llm_apis()
        client = self._get_entry().runtime_data

        try:
            response = await client.with_options(timeout=TIMEOUT).models.list()
            downloaded_models: list[SelectOptionDict] = [
                SelectOptionDict(
                    label=model.id,
                    value=model.id,
                )
                for model in response.data
            ]
            LOGGER.debug("Found %s models", len(downloaded_models))
        except NotFoundError:
            LOGGER.warning("The server does not expose the models endpoint; no models to select")
            downloaded_models = []
        except OpenAIError as err:
            LOGGER.exception(f"OpenAI Error retrieving models list: {err}")
            downloaded_models = []
        except Exception as err:
            LOGGER.exception(f"Unexpected exception retrieving models list: {err}")
            downloaded_models = []

        default_model: str = "Local"
        if raw_model := options.get(CONF_MODEL):
            default_model = str(raw_model)
        elif downloaded_models:
            default_model = downloaded_models[0]["value"]

        default_title = self.strip_model_pathing(default_model)
        default_name: str = f"{default_title} AI Agent"
        if raw_name := options.get(CONF_NAME):
            default_name = str(raw_name)

        return vol.Schema(
            {
                vol.Optional(
                    CONF_NAME,
                    default=default_name,
                ): str,
                vol.Required(
                    CONF_MODEL,
                    default=default_model,
                ): SelectSelector(
                    SelectSelectorConfig(options=downloaded_models, custom_value=True)
                ),
                vol.Optional(
                    CONF_PROMPT,
                    default=options.get(CONF_PROMPT, RECOMMENDED_CONVERSATION_OPTIONS[CONF_PROMPT]),
                ): TemplateSelector(),
                vol.Optional(
                    CONF_LLM_HASS_API,
                    default=options.get(
                        CONF_LLM_HASS_API,
                        RECOMMENDED_CONVERSATION_OPTIONS[CONF_LLM_HASS_API],
                    ),
                ): SelectSelector(SelectSelectorConfig(options=llm_apis, multiple=True)),
                vol.Optional(
                    LocalAiConfigKey.PARALLEL_TOOL_CALLS,
                    default=options.get(LocalAiConfigKey.PARALLEL_TOOL_CALLS, True),
                ): bool,
                vol.Optional(
                    LocalAiConfigKey.STRIP_EMOJIS,
                    default=options.get(LocalAiConfigKey.STRIP_EMOJIS, True),
                ): bool,
                vol.Optional(
                    LocalAiConfigKey.STRIP_EMPHASIS,
                    default=options.get(LocalAiConfigKey.STRIP_EMPHASIS, True),
                ): bool,
                vol.Optional(
                    LocalAiConfigKey.STRIP_LATEX,
                    default=options.get(LocalAiConfigKey.STRIP_LATEX, True),
                ): bool,
                vol.Optional(
                    LocalAiConfigKey.MANUAL_PROMPTING,
                    default=options.get(LocalAiConfigKey.MANUAL_PROMPTING, False),
                ): bool,
                vol.Optional(
                    LocalAiConfigKey.TEMPERATURE,
                    default=options.get(LocalAiConfigKey.TEMPERATURE, 1),
                ): NumberSelector(
                    NumberSelectorConfig(min=0, max=1, step=0.05, mode=NumberSelectorMode.SLIDER)
                ),
            }
        )

    async def async_step_user(
        self, user_input: dict[str, object] | None = None
    ) -> SubentryFlowResult:
        """Handle user step to create a conversation subentry."""
        if user_input is None:
            return self.async_show_form(
                step_id="user",
                data_schema=await self.get_schema(),
            )
        user_input = user_input.copy()
        raw_name = user_input.get(CONF_NAME)
        custom_name = raw_name.strip() if isinstance(raw_name, str) else None
        if custom_name:
            user_input[CONF_NAME] = custom_name
        else:
            user_input.pop(CONF_NAME, None)

        raw_model = user_input.get(CONF_MODEL, "Local")
        model_name = self.strip_model_pathing(str(raw_model) if raw_model is not None else "Local")
        entry_title = custom_name or f"{model_name} AI Agent"

        return self.async_create_entry(title=entry_title, data=user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, object] | None = None
    ) -> SubentryFlowResult:
        """Handle reconfigure step for a conversation subentry."""
        if user_input is not None:
            user_input = user_input.copy()
            raw_name = user_input.get(CONF_NAME)
            custom_name = raw_name.strip() if isinstance(raw_name, str) else None
            if custom_name:
                user_input[CONF_NAME] = custom_name
            else:
                user_input.pop(CONF_NAME, None)

            raw_model = user_input.get(CONF_MODEL, "Local")
            model_name = self.strip_model_pathing(
                str(raw_model) if raw_model is not None else "Local"
            )
            entry_title = custom_name or f"{model_name} AI Agent"

            return self.async_update_and_abort(
                self._get_entry(),
                self._get_reconfigure_subentry(),
                title=entry_title,
                data=user_input,
            )

        options = self._get_reconfigure_subentry().data.copy()

        hass_apis = [api.get("value") for api in self.get_llm_apis()]
        options["llm_hass_api"] = [
            api for api in options.get("llm_hass_api", []) if api in hass_apis
        ]

        return self.async_show_form(
            step_id="reconfigure",
            data_schema=await self.get_schema(options),
        )


class AITaskDataFlowHandler(LocalAiSubentryFlowHandler):
    """Handle subentry flow."""

    async def get_schema(self, options: dict[str, object] | None = None):
        """Return the configuration schema for AI task options."""
        if options is None:
            options = {}
        try:
            client = self._get_entry().runtime_data
            response = await client.with_options(timeout=TIMEOUT).models.list()
            downloaded_models: list[SelectOptionDict] = [
                SelectOptionDict(
                    label=model.id,
                    value=model.id,
                )
                for model in response.data
            ]
        except NotFoundError:
            LOGGER.warning("The server does not expose the models endpoint; no models to select")
            downloaded_models = []
        except OpenAIError as err:
            LOGGER.exception(f"OpenAI Error retrieving models list: {err}")
            downloaded_models = []
        except Exception as err:
            LOGGER.exception(f"Unexpected exception retrieving models list: {err}")
            downloaded_models = []

        default_model: str = "Local"
        if raw_model := options.get(CONF_MODEL):
            default_model = str(raw_model)
        elif downloaded_models:
            default_model = downloaded_models[0]["value"]

        default_title = self.strip_model_pathing(default_model)
        default_name: str = f"{default_title} AI Task"
        if raw_name := options.get(CONF_NAME):
            default_name = str(raw_name)

        return vol.Schema(
            {
                vol.Optional(
                    CONF_NAME,
                    default=default_name,
                ): str,
                vol.Required(
                    CONF_MODEL,
                    default=default_model,
                ): SelectSelector(
                    SelectSelectorConfig(options=downloaded_models, custom_value=True)
                ),
                vol.Optional(
                    LocalAiConfigKey.GENERATE_DATA,
                    default=options.get(LocalAiConfigKey.GENERATE_DATA, True),
                ): bool,
                vol.Optional(
                    LocalAiConfigKey.GENERATE_IMAGE,
                    default=options.get(LocalAiConfigKey.GENERATE_IMAGE, True),
                ): bool,
                vol.Optional(
                    LocalAiConfigKey.SUPPORT_ATTACHMENTS,
                    default=options.get(LocalAiConfigKey.SUPPORT_ATTACHMENTS, True),
                ): bool,
                vol.Optional(
                    LocalAiConfigKey.STRIP_EMOJIS,
                    default=options.get(LocalAiConfigKey.STRIP_EMOJIS, True),
                ): bool,
                vol.Optional(
                    LocalAiConfigKey.STRIP_EMPHASIS,
                    default=options.get(LocalAiConfigKey.STRIP_EMPHASIS, True),
                ): bool,
                vol.Optional(
                    LocalAiConfigKey.STRIP_LATEX,
                    default=options.get(LocalAiConfigKey.STRIP_LATEX, True),
                ): bool,
                vol.Optional(
                    LocalAiConfigKey.TEMPERATURE,
                    default=options.get(LocalAiConfigKey.TEMPERATURE, 1),
                ): NumberSelector(
                    NumberSelectorConfig(min=0, max=1, step=0.05, mode=NumberSelectorMode.SLIDER)
                ),
            }
        )

    async def async_step_user(
        self, user_input: dict[str, object] | None = None
    ) -> SubentryFlowResult:
        """Handle user step to create an AI task subentry."""
        if user_input is None:
            return self.async_show_form(
                step_id="user",
                data_schema=await self.get_schema(),
            )
        user_input = user_input.copy()
        raw_name = user_input.get(CONF_NAME)
        custom_name = raw_name.strip() if isinstance(raw_name, str) else None
        if custom_name:
            user_input[CONF_NAME] = custom_name
        else:
            user_input.pop(CONF_NAME, None)

        raw_model = user_input.get(CONF_MODEL, "Local")
        model_name = self.strip_model_pathing(str(raw_model) if raw_model is not None else "Local")
        entry_title = custom_name or f"{model_name} AI Task"

        return self.async_create_entry(title=entry_title, data=user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, object] | None = None
    ) -> SubentryFlowResult:
        """Handle reconfigure step for an AI task subentry."""
        if user_input is not None:
            user_input = user_input.copy()
            raw_name = user_input.get(CONF_NAME)
            custom_name = raw_name.strip() if isinstance(raw_name, str) else None
            if custom_name:
                user_input[CONF_NAME] = custom_name
            else:
                user_input.pop(CONF_NAME, None)

            raw_model = user_input.get(CONF_MODEL, "Local")
            model_name = self.strip_model_pathing(
                str(raw_model) if raw_model is not None else "Local"
            )
            entry_title = custom_name or f"{model_name} AI Task"

            return self.async_update_and_abort(
                self._get_entry(),
                self._get_reconfigure_subentry(),
                title=entry_title,
                data=user_input,
            )

        options = self._get_reconfigure_subentry().data.copy()

        return self.async_show_form(
            step_id="reconfigure",
            data_schema=await self.get_schema(options),
        )
