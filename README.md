# Local OpenAI LLM for Home Assistant

**🇺🇸 English | [🇻🇳 Tiếng Việt](README.vi.md)**

This repository is a specialized fork of the original [Local OpenAI LLM](https://github.com/skye-harris/hass_local_openai_llm) project by [@skye-harris](https://github.com/skye-harris). It maintains core capabilities while adding powerful enhancements specifically designed for running Google's Gemini models for free via [Gemini-FastAPI](https://github.com/luuquangvu/ha-addons).

---

## Key Features

- **Extended Context Awareness**: Optimized to fully leverage the model's long-context capabilities and maximize context-caching efficiency, ensuring the agent maintains consistent memory throughout long-running conversations.
- **Multimodal Mastery**: Seamlessly send text, images, audio, video, and PDF files directly to Google Gemini for advanced analysis and reasoning.
- **Completely Free & No API Key**: Access powerful Google Gemini models for free as a drop-in OpenAI replacement. No Google Cloud project or official API key required (powered by [Gemini-FastAPI](https://github.com/luuquangvu/ha-addons)).
- **Native Home Assistant Integration**: Deeply integrated with Assist, supporting tool calling (intent handling), image inputs for AI tasks, and temperature tuning.
- **Manual Prompt Control**: Take full control of system instructions with Jinja2 template support for precise response shaping and personality.
- **Image Generation**: Integrated support for generating images through AI Task actions (`ai_task.generate_image`).
- **Announcement-Ready Output**: Built-in emoji stripping, Markdown emphasis cleanup, and LaTeX removal to ensure clear, high-quality TTS announcements.

---

## Prerequisites

- **Home Assistant 2026.11 or newer** (includes the built-in Marketplace; no separate HACS installation is needed). If you are on Home Assistant 2026.10.x or earlier, [HACS](https://hacs.xyz/) is required for the legacy installation option.
- **Gemini-FastAPI Server**: [Available here](https://github.com/luuquangvu/ha-addons) (recommended for seamless Gemini access).
- **Gemini Credentials**: The entire raw `Cookie` request header from a signed-in Gemini web session (required by your Gemini-FastAPI instance). It must include `__Secure-1PSID`; the live transport also needs `__Secure-1PSIDTS`, `SAPISID` / `__Secure-1PAPISID`, and the rest of the signed-in cookie set for request signing and BotGuard.

---

## Installation

### Option 1: Marketplace (Recommended)

> [!NOTE]
> The Marketplace is built into Home Assistant 2026.11.0 and later. No separate HACS installation is needed.
>
> This fork is **not listed** in the Marketplace catalog, so you must add it from the link below or use **Add from link** in the Marketplace.

[![Open Local OpenAI LLM in the Marketplace](https://my.home-assistant.io/badges/marketplace_repository.svg)](https://my.home-assistant.io/redirect/marketplace_repository/?owner=luuquangvu&repository=hass_local_openai_llm&category=integration)

1. Click the badge above to add the repository automatically, or in Home Assistant go to **Settings** > **Marketplace** and choose **Add from link**, then paste `https://github.com/luuquangvu/hass_local_openai_llm`.
2. Select **Local OpenAI LLM** from the added repository.
3. Click **Install** and confirm the installation.
4. The integration is available immediately; no restart is required on Home Assistant 2026.11.0 or later.

### Option 2: HACS (Legacy Versions)

> [!NOTE]
> Use this option only if you are still on Home Assistant 2026.10.x or earlier. Since Home Assistant 2026.11.0, HACS has been replaced by the built-in Marketplace; on those versions the link below opens the Marketplace instead.
>
> This fork is **not in the default HACS catalog**, so you must add it as a **Custom Repository** first.

[![Add Local OpenAI LLM to HACS](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=luuquangvu&repository=hass_local_openai_llm&category=integration)

1. Make sure [HACS](https://hacs.xyz/) is installed.
2. Open **HACS**, select **Integrations**, open the three-dot menu, and choose **Custom repositories**.
3. Add `https://github.com/luuquangvu/hass_local_openai_llm` with category **Integration** and click **Add**.
4. Search for **Local OpenAI LLM** and click **Download**.
5. Restart Home Assistant.

### Option 3: Manual Installation

1. Download this repository as a ZIP file or clone it using Git.
2. Copy the `custom_components/local_openai` directory into your Home Assistant's `custom_components/` folder.
3. Restart Home Assistant.

---

## Configuration

1. Go to **Settings** → **Devices & Services**.
2. Click **Add Integration** and search for **Local OpenAI LLM**.
3. Provide your server details:
   - **Server Name**: A friendly name (e.g., `Gemini AI`).
   - **Server URL**: The full endpoint (e.g., `http://127.0.0.1:8000/v1`). **Note:** Must include the `/v1` suffix.
   - **API Key**: Optional (use the API key if configured in your Gemini-FastAPI server, for example in the Home Assistant App's **Configuration** tab or its `config.yaml` when running standalone).
4. Follow the setup wizard to create **Conversation Agents** or **AI Tasks**.

> **Note:** Gemini-FastAPI discovers models from each configured account and exposes them at `GET /v1/models`; pick a model name from that list. Model names come from Google and change as new models are released, so avoid hardcoding old model names. If model listing is unavailable on another server, you can still type a custom model name in the model selector when configuring conversation agents or AI tasks.

---

## Acknowledgements

- Based on the excellent [Local OpenAI LLM](https://github.com/skye-harris/hass_local_openai_llm) project by [@skye-harris](https://github.com/skye-harris).
- Powered by [Gemini-FastAPI](https://github.com/luuquangvu/Gemini-FastAPI) (a fork of [Nativu5/Gemini-FastAPI](https://github.com/Nativu5/Gemini-FastAPI), distributed via [luuquangvu/ha-addons](https://github.com/luuquangvu/ha-addons)) and [HanaokaYuzu/Gemini-API](https://github.com/HanaokaYuzu/Gemini-API) with its [luuquangvu/Gemini-API](https://github.com/luuquangvu/Gemini-API) fork.
