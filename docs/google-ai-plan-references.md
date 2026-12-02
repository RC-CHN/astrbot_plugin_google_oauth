# Google AI Ultra Plan (`createPerUserQuota`) Reference Implementations

> Updated: 2026-12-02
>
> Technical comparison of open-source implementations integrating Google's per-user-quota Gemini Interactions API (`v1beta/interactions:createPerUserQuota`).

---

## 1. Overview & Release Status

| Project | Repository | Auth Architecture | Built-in Client Source Location | Latest Release | Shipped / Default Visible |
|---|---|---|---|---|---|
| **OpenClaw** | [`openclaw/openclaw`](https://github.com/openclaw/openclaw) | Desktop OAuth + PKCE + DPoP | `extensions/google/plan-oauth.ts` (ID + Secret in source) | `v2026.12.1` | **Shipped & enabled by default** |
| **Hermes Agent** | [`NousResearch/hermes-agent`](https://github.com/NousResearch/hermes-agent) | Confidential Client + Nous Portal token broker (no local DPoP) | None (brokered via Nous Portal) | `v0.23.6` | **Code shipped, hidden (`hidden=True`)** — requires `hermes auth add solstice` |
| **OpenCode** | [`anomalyco/opencode`](https://github.com/anomalyco/opencode) | Desktop OAuth + PKCE + DPoP | `packages/core/src/plugin/provider/google-ai-plan.ts` (ID + Secret in source) | `v2.4.3` | **Not in release yet** (merged 2026-12-01; gated behind `google_ai_plan` flag, off by default in release builds) |
| **Vercel `fx`** | [`vercel-labs/fx`](https://github.com/vercel-labs/fx) | Desktop OAuth + PKCE + DPoP | `src/core/auth/google_oauth.zig` (ID in source; Secret injected at build time via `build.zig`) | `v0.0.18` (2026-11-25) | **Not in release yet** (`v0.0.18` predates `google_oauth.zig`; main branch only) |
| **Pi** | [`earendil-works/pi`](https://github.com/earendil-works/pi) | Desktop OAuth + PKCE + DPoP (client injected by host app) | None on `main` yet | — | **Not merged yet** (PR #12614 open) |

> **Note on OAuth Clients**: Every third-party app's allowlisted Google OAuth client is registered for that specific project only. Forks and independent applications (including this AstrBot plugin) must configure their own Google OAuth client credentials rather than hardcoding another project's credentials.

---

## 2. Shared Protocol & Endpoint Specification

All five implementations target the same Google per-user-quota OAuth & Interactions protocol:

### 2.1 OAuth 2.0 + PKCE + DPoP (RFC 9449)
- **Authorization endpoint**: `https://accounts.google.com/o/oauth2/v2/auth`
- **Token endpoint**: `https://oauth2.googleapis.com/token`
- **Revoke endpoint**: `https://oauth2.googleapis.com/revoke` (`POST token=<refresh_token>`, **no `DPoP` header**)
- **Scope**: `openid email profile https://www.googleapis.com/auth/generative-language.peruserquota`
- **Redirect URI**: Loopback only (`http://127.0.0.1:<port>/oauth2callback` or `localhost`), with manual callback URL paste as a fallback for headless/remote hosts.
- **DPoP binding**:
  - Generate a fresh **P-256 (ES256)** device keypair per sign-in; sign JWTs with raw `R || S` (64-byte) JOSE signatures.
  - Send `DPoP` **only** on `/token` requests (code exchange and refresh). **Never** attach `DPoP` to inference requests.
  - Authorization code exchange is single-use and must not be retried (OpenCode derives `jti` from `sha256(code)`).
  - Token refresh must handle both `400 use_dpop_nonce` (retry with response `DPoP-Nonce` header) and `400 invalid_dpop_proof` (retry using response `Date` header for clock-skew correction).

### 2.2 Inference Endpoint & Fixed Model Catalog
- **Endpoint**: `POST https://generativelanguage.googleapis.com/v1beta/interactions:createPerUserQuota`
- **Streaming**: SSE (`stream: true`, `store: false`)
- **No `/models` discovery**: Calling `/models` with a `peruserquota` token returns `403 ACCESS_TOKEN_SCOPE_INSUFFICIENT`; clients maintain a fixed model list.
- **Supported models** (first is default):
  1. `gemini-4-hydrogen` (default)
  2. `gemini-4-neon`
  3. `gemini-4-carbon`
  4. `gemini-3.5-flash-lite`
  5. `gemini-flash-lite-latest`

---

## 3. Request Headers & `User-Agent` Attribution

Shared header rules on inference requests:
- **Include**: `Authorization: Bearer <access_token>`, `Content-Type: application/json` (some clients also explicitly set `Accept: text/event-stream`).
- **Strip**: `x-goog-api-key`, `x-goog-user-project`, `DPoP`.
- **Traffic attribution**: Plain `<harness>/<semver>` format per project.

| Project | Inference Headers / `User-Agent` | Source Reference |
|---|---|---|
| **OpenCode** | `user-agent: opencode/<semver>` (e.g. `opencode/2.4.3`, falls back to `opencode/0.0.0` on non-semver dev builds); deletes `x-goog-api-key`, sets `authorization: Bearer <token>` | `packages/core/src/plugin/provider/google-ai-plan.ts` (L159-L171), `packages/core/package.json` (L3) |
| **OpenClaw** | Sets `Authorization: Bearer <token>`, clears `x-goog-api-key: null`; partner attribution via `x-goog-api-client: openclaw/<version>` | `extensions/google/transport-stream.ts` (L704), `extensions/google/memory-embedding-adapter.ts` (L38) |
| **Vercel `fx`** | `user-agent: fx/<app_version>`, `accept: text/event-stream`, `authorization: Bearer <token>`; strips `x-goog-api-key`, `x-goog-user-project`, `dpop` | `src/gateway/client.zig` (L281), `src/gateway/google_gemini.zig` (L1672-L1678) |
| **Hermes Agent (`solstice`)** | `User-Agent: hermes-agent/<version>`, `Authorization: Bearer <token>`, `Content-Type: application/json`; drops `x-goog-api-key`, `x-goog-user-project`, `dpop`, and omits `X-Goog-Api-Client` | `plugins/model-providers/google/account_client.py` (L35, L108-L111) |

---

## 4. Notable Google Guidance Details Observed in Reference Code

### 4.1 From OpenCode (`packages/core/src/plugin/provider/google-ai-plan.ts`)
1. **Immediate post-sign-in refresh** (L354-L365): Refresh once immediately after code exchange so broken device keys or DPoP proofs fail during login rather than an hour later, while priming the initial `DPoP-Nonce`.
2. **Conditional `prompt=consent`** (L36-L37, L286-L287): Omit `prompt=consent` by default; only set it on the next sign-in if the previous sign-in returned no `refresh_token`.
3. **Order-independent DPoP refresh retry loop** (L380-L389): Allow up to 2 retries per refresh (at most once for `use_dpop_nonce` and once for `invalid_dpop_proof` in either order).
4. **60-minute request timeout** (L123): Clients are expected to allow up to 60 minutes for responses on `createPerUserQuota` (`headerTimeout` and `chunkTimeout` = `3_600_000` ms).
5. **Thinking summaries** (L140): Set `thinkingSummaries: "auto"` so thinking summaries appear even at default thinking levels.
6. **Retry & error classification** (L175-L230, L451-L504):
   - `503` / `504`: Retry at most twice with `2s` then `4s` backoff (admitted requests consume quota even when they fail).
   - `401`: Refresh token once and replay immediately.
   - `429` per-minute rate limit: Respect `Retry-After` (seconds or HTTP date) or parse `"retry in 5h18m24s"` from the message body; default to `15s` when omitted.
   - `429` daily limit (`today's ... limit` / `per day` / `daily limit` / `limit: 0`) or `402`: Non-retryable quota error.
   - `403`: Distinguish config errors (`scope`, `SERVICE_DISABLED`, `serviceusage`, `oauth client is not authorized`) from plan-ineligible accounts.
   - `400`: Distinguish regional blocks (`location is not supported`) and unsupported model/feature errors (`not supported for per-user quota`).

### 4.2 From Hermes Agent (`plugins/model-providers/google/account.py`)
- **Per-model `thinkingLevel` validation** (L35-L45) — invalid levels return `HTTP 400`:
  - `gemini-4-hydrogen` / `gemini-4-neon`: `low`, `medium`, `high`, `xhigh` (default `high`; rejects `minimal`)
  - `gemini-4-carbon`: `low`, `medium`, `high` (default `medium`; rejects `minimal` and `xhigh`)
  - `gemini-3.5-flash-lite` / `gemini-flash-lite-latest`: `minimal`, `low`, `medium`, `high` (default `low`; rejects `xhigh`)
- **Retired model fallback** (L50): Maps retired IDs (`gemini-4-argon`, `gemini-3.1-pro`, `gemini-3.8-flash`) back to the default model.

---

## 5. Reference File Index

- **OpenCode** (`anomalyco/opencode`):
  - `packages/core/src/plugin/provider/google-ai-plan.ts`
  - `packages/core/src/oauth/dpop.ts`
  - `packages/schema/src/config/flag.ts`
  - `packages/ai/src/protocols/google-interactions.ts`
  - `packages/core/test/plugin/provider-google-ai-plan.test.ts`
- **OpenClaw** (`openclaw/openclaw`):
  - `extensions/google/plan-oauth.ts`
  - `extensions/google/provider-registration.ts`
  - `extensions/google/transport-stream.ts`
- **Vercel `fx`** (`vercel-labs/fx`):
  - `src/core/auth/google_oauth.zig`
  - `src/gateway/google_gemini.zig`
  - `src/gateway/client.zig`
- **Hermes Agent** (`NousResearch/hermes-agent`):
  - `plugins/model-providers/google/__init__.py`
  - `plugins/model-providers/google/account.py`
  - `plugins/model-providers/google/account_client.py`
