# astrbot_plugin_google_oauth

An [AstrBot](https://github.com/AstrBotDevs/AstrBot) plugin that registers a Google OAuth 2.0 (PKCE + OIDC + RFC 9449 DPoP) chat completion provider targeting Google's Interactions `perUserQuota` API (`v1beta/interactions:createPerUserQuota`).

> [!IMPORTANT]
> Configure your own authorized Google OAuth Desktop App credentials in plugin settings or environment variables. Inference requests use the OpenCode User-Agent by default. You can override it in `custom_headers`.

## Features

- **Standard Google OAuth 2.0 + PKCE (`S256`) + OIDC + DPoP (`ES256`)**:
  - Generates a fresh P-256 EC key per sign-in with IEEE-P1363 raw `R||S` ES256 DPoP proofs.
  - Supports automatic token refresh with `DPoP-Nonce` rotation (`400 use_dpop_nonce`) and server `Date` clock-skew retry (`400 invalid_dpop_proof`).
  - Serializes and coalesces concurrent refreshes across multiple model instances, with generation guards against logout/reload races.
  - Revokes refresh tokens cleanly at `https://oauth2.googleapis.com/revoke` on sign-out.
- **Standalone AstrBot WebUI Plugin Page (`views/oauth/index.html`)**:
  - No chat commands exposed; all sign-in, status inspection, manual token refresh, inference testing, and logout happen inside AstrBot's Dashboard.
  - Supports both **local loopback auto-callback** (`http://127.0.0.1:8787/oauth2callback`, falling back to an ephemeral free port if busy) and **manual callback URL paste** for remote / VPS deployments.
  - Rejects plugin-scoped API key principals (`api_key:*`) and scopes pending login attempts to the initiating dashboard user.
- **Native AstrBot Provider Integration (`google_oauth_chat_completion`)**:
  - Registers cleanly during enabled plugin initialization and tears down live instances, Web APIs, registry entries, and cached schema templates on disable/reload.
  - Reports each inference attempt to AstrBot versions with request-level Dashboard statistics, including cached input and output usage when Google supplies them.
  - Supports streaming (`text_chat_stream`) and non-streaming (`text_chat`), multi-turn history, images, Function Calling (including local JSON Schema `$ref` resolution), Thinking / `thought_signature`, `context_token_usage`, and layered `custom_headers` overrides (`plugin < provider source < model`).

## Installation

1. In AstrBot Dashboard, go to **Plugins** -> **Install from GitHub URL**, and install:
   ```text
   https://github.com/RC-CHN/astrbot_plugin_google_oauth
   ```
   Or clone directly into AstrBot's plugin directory:
   ```bash
   git clone https://github.com/RC-CHN/astrbot_plugin_google_oauth data/plugins/astrbot_plugin_google_oauth
   ```
2. Restart or reload AstrBot plugins.

## Configuration & Usage

### 1. Configure Plugin Settings

Open **Plugins -> `astrbot_plugin_google_oauth` -> Config** in AstrBot Dashboard:

| Field | Default | Description |
| --- | --- | --- |
| `client_id` | `""` | Your Google OAuth Desktop App Client ID (falls back to `GOOGLE_OAUTH_CLIENT_ID`). |
| `client_secret` | `""` | Your Google OAuth Desktop App Client Secret (password field; falls back to `GOOGLE_OAUTH_CLIENT_SECRET`). |
| `scope` | `openid email profile https://www.googleapis.com/auth/generative-language.peruserquota` | OAuth scopes requested during sign-in (must include `openid` and `generative-language.peruserquota`). |
| `custom_headers` | `{"User-Agent": "opencode/2.4.3"}` | HTTP headers merged case-insensitively onto inference requests; the preset matches OpenCode's attribution. Set a header value to `""` to omit the default. |
| `advanced.api_base` | `https://generativelanguage.googleapis.com/v1beta` | Must target the official HTTPS `generativelanguage.googleapis.com` origin. |
| `advanced.api_revision` | `""` | Optional `Api-Revision` header; empty omits it to match OpenCode's request shape. |
| `advanced.loopback_port` | `8787` | Preferred localhost OAuth callback port (`0` for ephemeral). |
| `advanced.proxy` | `""` | Optional HTTP proxy URL (inherits AstrBot environment proxy when empty). |
| `advanced.timeout` | `300` | Stream read timeout in seconds. |
| `advanced.thinking_level` | `""` | Optional default `thinking_level` (`low`, `medium`, `high`, `xhigh`). |
| `advanced.models` | `["gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon", "gemini-3.5-flash-lite", "gemini-flash-lite-latest"]` | Static model catalog returned by `get_models()`. |

### 2. Sign In via the WebUI Plugin Page

1. Open the **Google OAuth** page from AstrBot's sidebar / plugin views.
2. Click **开始 Google 登录**, copy the generated authorization URL, and open it in a browser tab.
3. On a local deployment, the callback to `http://127.0.0.1:<port>/oauth2callback` completes automatically. On a remote / VPS deployment, copy the full unreachable `http://127.0.0.1:...` URL from the browser address bar and submit it in the manual callback box.
4. Use **手动刷新 Token (DPoP)** and **测试推理** to verify your grant and headers end-to-end.

### 3. Add the Provider in AstrBot

1. Go to AstrBot **Providers (模型提供商)** and click **Add** -> select **`google_oauth_chat_completion`**.
2. Leave the generic `key` field empty (OAuth Bearer tokens are managed automatically by this plugin). You may optionally override `api_base`, `timeout`, `proxy`, or `custom_headers` at the source or model level.
3. Click **Fetch Models** (or add a model manually) and enable the desired model(s).

## Security Notes

- OAuth tokens and P-256 DPoP private keys are stored outside `_conf_schema.json` in `data/plugin_data/astrbot_plugin_google_oauth/credentials.json` with `0600` atomic file writes (symlinked directories/files are rejected).
- Inference requests strictly validate the `https://generativelanguage.googleapis.com` origin, disable HTTP redirects, strip `x-goog-api-key` / `x-goog-user-project` / `DPoP`, and enforce `Authorization: Bearer <token>` last.
- Be aware that AstrBot backups may include `data/plugin_data/`; protect backup archives accordingly.

## Development & Testing

From the AstrBot repository root:

```bash
uv run ruff check data/plugins/astrbot_plugin_google_oauth
uv run pytest data/plugins/astrbot_plugin_google_oauth/tests/test_google_oauth_plugin.py -v
```

## Supports

- [AstrBot Repo](https://github.com/AstrBotDevs/AstrBot)
- [AstrBot Plugin Development Docs (Chinese)](https://docs.astrbot.app/dev/star/plugin-new.html)
- [AstrBot Plugin Development Docs (English)](https://docs.astrbot.app/en/dev/star/plugin-new.html)

## License

[AGPL-3.0](LICENSE)
