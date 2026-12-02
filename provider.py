"""Google OAuth chat provider targeting Google Interactions per-user-quota API."""

from __future__ import annotations

import asyncio
import copy
import json
import re
import time
from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager, AsyncExitStack, aclosing
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

import astrbot.core.message.components as Comp
from astrbot.api import logger
from astrbot.api.provider import Provider
from astrbot.core.agent.message import AudioURLPart, ContentPart, ImageURLPart, TextPart
from astrbot.core.agent.tool import ToolSet
from astrbot.core.config.default import CONFIG_METADATA_2
from astrbot.core.exceptions import EmptyModelOutputError
from astrbot.core.message.message_event_result import MessageChain
from astrbot.core.provider.entities import (
    LLMResponse,
    ProviderMetaData,
    ProviderType,
    TokenUsage,
)
from astrbot.core.provider.register import provider_cls_map, provider_registry
from astrbot.core.utils.media_utils import resolve_media_ref_to_base64_data

from .oauth_client import GoogleOAuthStore

try:
    from astrbot.core.provider.sources.chat_request import chat_request
except ModuleNotFoundError as exc:
    if exc.name != "astrbot.core.provider.sources.chat_request":
        raise
    chat_request = None  # Older AstrBot versions only collect turn-level usage.

PROVIDER_TYPE_NAME = "google_oauth_chat_completion"
PROVIDER_DISPLAY_NAME = "Google OAuth (Interactions)"
DEFAULT_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_USER_AGENT = "opencode/2.4.3"
DEFAULT_API_REVISION = ""
DEFAULT_MODELS = [
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
]
ALLOWED_API_HOST = "generativelanguage.googleapis.com"
ALLOWED_API_PATHS = frozenset({"/v1beta", "/v1", "/v1alpha"})
FORBIDDEN_INFERENCE_HEADERS = frozenset(
    {
        "x-goog-api-key",
        "x-goog-user-project",
        "dpop",
        "authorization",
        "content-type",
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "te",
        "upgrade",
    }
)
MAX_SSE_FRAME_BYTES = 8 * 1024 * 1024
UPGRADE_URL = (
    "https://one.google.com/settings?expand=upgrade&g1_last_touchpoint=64"
    "&g1_landing_page=75&utm_source=ai_studio&utm_campaign=ais_gemini_api_upsell"
    "&utm_medium=web"
)
GEMINI_4_MIN_LOW_PREFIX = "gemini-4"


class GoogleInteractionsError(RuntimeError):
    """Error raised when calling Google Interactions API."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


@dataclass
class PluginRuntimeState:
    """Shared runtime state wired by GoogleOAuthPlugin and read by providers."""

    oauth_store: GoogleOAuthStore | None = None
    provider_manager: Any = None
    custom_headers: dict[str, str] = field(default_factory=dict)
    api_base: str = DEFAULT_API_BASE
    api_revision: str = DEFAULT_API_REVISION
    proxy: str = ""
    timeout: int = 300
    thinking_level: str = ""
    models: list[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    active: bool = False


_RUNTIME_STATE = PluginRuntimeState()
_OWNED_METADATA: ProviderMetaData | None = None
_OWNED_TEMPLATE: dict[str, Any] | None = None


def get_runtime_state() -> PluginRuntimeState:
    """Return the plugin-wide shared runtime state singleton."""
    return _RUNTIME_STATE


def normalize_and_validate_api_base(api_base: str | None) -> str:
    """Normalize and strictly validate that api_base targets official Google AI origin.

    Args:
        api_base: Configured API base URL string.

    Returns:
        Normalized HTTPS base URL ending in /v1beta (or /v1, /v1alpha).

    Raises:
        ValueError: If the URL is not on the official HTTPS Google AI origin.
    """
    raw = (api_base or DEFAULT_API_BASE).strip().rstrip("/")
    if not raw:
        raw = DEFAULT_API_BASE
    parsed = urlparse(raw)
    if parsed.scheme.lower() != "https":
        raise ValueError("Google OAuth api_base must use https://.")
    if parsed.username or parsed.password:
        raise ValueError("Google OAuth api_base must not include userinfo.")
    if (parsed.hostname or "").lower() != ALLOWED_API_HOST:
        raise ValueError(
            f"Google OAuth api_base must target {ALLOWED_API_HOST} to protect bearer tokens."
        )
    if parsed.port not in (None, 443):
        raise ValueError("Google OAuth api_base must use the default HTTPS port (443).")
    if parsed.query or parsed.fragment:
        raise ValueError("Google OAuth api_base must not contain query or fragment.")

    path = parsed.path.rstrip("/") or "/v1beta"
    if path not in ALLOWED_API_PATHS:
        raise ValueError(
            f"Unsupported Google OAuth api_base path '{path}'; expected one of {sorted(ALLOWED_API_PATHS)}."
        )
    return f"https://{ALLOWED_API_HOST}{path}"


def format_interactions_http_error(
    status_code: int, body_text: str, *, model_id: str, retry_after: str | None = None
) -> str:
    """Format Google AI plan / Interactions HTTP errors into actionable messages.

    Args:
        status_code: HTTP status code returned by Google.
        body_text: Raw response body text.
        model_id: Target model identifier.
        retry_after: Optional Retry-After response header value.

    Returns:
        Human-readable error string.
    """
    daily_match = re.search(
        r"reached today's AI Ultra limit(?: for ([\w.-]+))?",
        body_text,
        flags=re.IGNORECASE,
    )
    if status_code == 429 and daily_match:
        pool = daily_match.group(1) or model_id
        if pool == "gemini-flash-lite-latest":
            pool = "gemini-3.5-flash-lite"
        reset_match = re.search(
            r"refreshes in ((?:\d+ (?:days?|hours?|minutes?|seconds?)(?:, | and )?)+)",
            body_text,
            flags=re.IGNORECASE,
        )
        reset_note = f" It refreshes in {reset_match.group(1)}." if reset_match else ""
        retry_note = f" (Retry-After: {retry_after})" if retry_after else ""
        return (
            f"Reached today's Google AI Ultra plan limit for {pool}.{reset_note}{retry_note} "
            "Switch to another Gemini model or wait until reset."
        )

    if status_code in (402, 403) and re.search(
        r"AI Ultra|one\.google\.com", body_text, flags=re.IGNORECASE
    ):
        return (
            "This Google account has no eligible Google AI Ultra plan. "
            f"Upgrade at {UPGRADE_URL} or use a Gemini API key."
        )

    snippet = body_text.strip()[:500]
    retry_note = f" (Retry-After: {retry_after})" if retry_after else ""
    return f"Google Interactions API error HTTP {status_code}{retry_note}: {snippet}"


def _sort_json_objects(value: Any) -> Any:
    """Order object members by their JSON key while preserving array order."""
    if isinstance(value, dict):
        # Native tool arguments may mix string keys with numbers or other JSON scalars.
        keys = sorted(
            value,
            key=lambda key: (
                key if isinstance(key, str) else json.dumps(key, allow_nan=False)
            ),
        )
        return {key: _sort_json_objects(value[key]) for key in keys}
    if isinstance(value, (list, tuple)):
        return [_sort_json_objects(item) for item in value]
    return value


def _resolve_json_pointer(root: dict[str, Any], ref: str) -> Any:
    if not ref.startswith("#/"):
        return None
    current: Any = root
    for segment in ref[2:].split("/"):
        decoded = segment.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict) and decoded in current:
            current = current[decoded]
        else:
            return None
    return current


def _sanitize_tool_schema(
    schema: Any,
    *,
    tool_name: str,
    root: dict[str, Any] | None = None,
    seen_refs: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Resolve local JSON Schema $ref pointers and clean unsupported keywords."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    schema_root = schema if root is None else root

    if "$ref" in schema:
        ref = str(schema["$ref"])
        if ref in seen_refs:
            raise ValueError(
                f"Tool '{tool_name}' schema contains a cyclic $ref ('{ref}') unsupported by Google Interactions."
            )
        target = _resolve_json_pointer(schema_root, ref)
        if not isinstance(target, dict):
            raise ValueError(
                f"Tool '{tool_name}' schema contains unresolvable $ref '{ref}'."
            )
        merged = {
            **copy.deepcopy(target),
            **{k: v for k, v in schema.items() if k != "$ref"},
        }
        return _sanitize_tool_schema(
            merged,
            tool_name=tool_name,
            root=schema_root,
            seen_refs=seen_refs | {ref},
        )

    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key in {"$schema", "$defs", "definitions"}:
            continue
        if key == "additionalProperties":
            # Drop boolean additionalProperties, but preserve typed dict schemas.
            if isinstance(value, dict):
                cleaned[key] = _sanitize_tool_schema(
                    value, tool_name=tool_name, root=schema_root, seen_refs=seen_refs
                )
            continue
        if key == "properties" and isinstance(value, dict):
            cleaned[key] = {
                str(prop_name): _sanitize_tool_schema(
                    prop_val,
                    tool_name=tool_name,
                    root=schema_root,
                    seen_refs=seen_refs,
                )
                for prop_name, prop_val in value.items()
            }
        elif key == "required" and isinstance(value, list):
            cleaned[key] = sorted(value, key=str)
        elif key == "items" and isinstance(value, dict):
            cleaned[key] = _sanitize_tool_schema(
                value, tool_name=tool_name, root=schema_root, seen_refs=seen_refs
            )
        elif key in {"anyOf", "oneOf", "allOf"} and isinstance(value, list):
            cleaned[key] = [
                (
                    _sanitize_tool_schema(
                        item,
                        tool_name=tool_name,
                        root=schema_root,
                        seen_refs=seen_refs,
                    )
                    if isinstance(item, dict)
                    else item
                )
                for item in value
            ]
        else:
            cleaned[key] = value
    return cleaned


def _parse_data_url(data_url: str) -> tuple[str, str] | None:
    if not data_url.startswith("data:") or "," not in data_url:
        return None
    meta, payload = data_url.split(",", 1)
    mime_part = meta[5:].split(";")[0].strip() or "image/jpeg"
    return mime_part, payload


def _is_usable_google_signature(signature: str | None) -> bool:
    """Reject identifiable foreign reasoning blobs (such as OpenAI Responses JSON state)."""
    if not isinstance(signature, str):
        return False
    stripped = signature.strip()
    if not stripped:
        return False
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return False
        except json.JSONDecodeError:
            pass
    return True


def _extract_thought_signature(tool_call: dict[str, Any]) -> str | None:
    extra = tool_call.get("extra_content")
    if not isinstance(extra, dict):
        return None
    google_extra = extra.get("google")
    if isinstance(google_extra, dict):
        sig = google_extra.get("thought_signature")
        if _is_usable_google_signature(sig):
            return str(sig).strip()
    sig = extra.get("thought_signature")
    if _is_usable_google_signature(sig):
        return str(sig).strip()
    return None


def _join_text_parts(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        text = value.get("text")
        return text if isinstance(text, str) else ""
    if isinstance(value, list):
        chunks = []
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                chunks.append(item["text"])
            elif isinstance(item, str):
                chunks.append(item)
        return "".join(chunks)
    return ""


def _build_default_config_tmpl() -> dict[str, Any]:
    # Leave api_base empty and timeout unset (0) so newly created sources inherit
    # plugin advanced settings unless explicitly overridden by the administrator.
    return {
        "id": "google_oauth",
        "provider": "google",
        "type": PROVIDER_TYPE_NAME,
        "provider_type": "chat_completion",
        "enable": True,
        "key": [],
        "api_base": "",
        "timeout": 0,
        "proxy": "",
        "custom_headers": {},
    }


def register_google_oauth_provider() -> ProviderMetaData:
    """Explicitly register the Google OAuth provider adapter in AstrBot registries.

    Returns:
        The registered ProviderMetaData instance owned by this plugin activation.

    Raises:
        ValueError: If another unrelated module already registered the adapter name.
    """
    global _OWNED_METADATA, _OWNED_TEMPLATE

    existing = provider_cls_map.get(PROVIDER_TYPE_NAME)
    if existing is not None:
        existing_cls = existing.cls_type
        same_owner = existing is _OWNED_METADATA or (
            existing_cls is not None
            and getattr(existing_cls, "__name__", None) == "GoogleOAuthProvider"
            and getattr(existing_cls, "__module__", "").endswith(
                "astrbot_plugin_google_oauth.provider"
            )
        )
        if not same_owner:
            raise ValueError(
                f"Provider adapter '{PROVIDER_TYPE_NAME}' is already registered by another component."
            )
        unregister_google_oauth_provider(owned_metadata=existing)

    tmpl = _build_default_config_tmpl()
    metadata = ProviderMetaData(
        id="default",
        model=None,
        type=PROVIDER_TYPE_NAME,
        desc="Google OAuth (PKCE + DPoP) Interactions chat completion provider",
        provider_type=ProviderType.CHAT_COMPLETION,
        cls_type=GoogleOAuthProvider,
        default_config_tmpl=tmpl,
        provider_display_name=PROVIDER_DISPLAY_NAME,
    )
    provider_registry.append(metadata)
    provider_cls_map[PROVIDER_TYPE_NAME] = metadata
    _OWNED_METADATA = metadata
    _OWNED_TEMPLATE = tmpl
    logger.info("Registered plugin provider adapter: %s", PROVIDER_TYPE_NAME)
    return metadata


def unregister_google_oauth_provider(
    *, owned_metadata: ProviderMetaData | None = None
) -> None:
    """Remove only this plugin's owned provider registration and cached schema template.

    Args:
        owned_metadata: Exact ProviderMetaData returned by register_google_oauth_provider().
            When omitted, falls back to the module-owned metadata singleton.
    """
    global _OWNED_METADATA, _OWNED_TEMPLATE

    target_meta = owned_metadata if owned_metadata is not None else _OWNED_METADATA
    target_tmpl = (
        target_meta.default_config_tmpl if target_meta is not None else _OWNED_TEMPLATE
    )
    if target_meta is None:
        return

    existing = provider_cls_map.get(PROVIDER_TYPE_NAME)
    if existing is target_meta:
        del provider_cls_map[PROVIDER_TYPE_NAME]

    for item in list(provider_registry):
        if item is target_meta:
            provider_registry.remove(item)

    # ConfigService.get_provider_schema() shallow-copies CONFIG_METADATA_2 and mutates
    # config_template in place; remove only our exact owned template by identity.
    try:
        templates = CONFIG_METADATA_2["provider_group"]["metadata"]["provider"][
            "config_template"
        ]
        if isinstance(templates, dict) and target_tmpl is not None:
            if templates.get(PROVIDER_TYPE_NAME) is target_tmpl:
                del templates[PROVIDER_TYPE_NAME]
    except Exception:
        pass

    if _OWNED_METADATA is target_meta:
        _OWNED_METADATA = None
        _OWNED_TEMPLATE = None
    logger.info("Unregistered plugin provider adapter: %s", PROVIDER_TYPE_NAME)


class GoogleOAuthProvider(Provider):
    """Chat completion provider calling Google Interactions per-user-quota with OAuth Bearer."""

    def __init__(
        self,
        provider_config: dict[str, Any],
        provider_settings: dict[str, Any],
    ) -> None:
        super().__init__(provider_config, provider_settings)
        self._http_client: httpx.AsyncClient | None = None
        self.set_model(str(provider_config.get("model") or DEFAULT_MODELS[0]))

    def get_current_key(self) -> str:
        """Return empty string because OAuth credentials are never exposed as API keys."""
        return ""

    def set_key(self, key: str) -> None:
        """No-op for OAuth-backed provider."""
        return None

    async def get_models(self) -> list[str]:
        """Return the configured static Google AI plan model catalog.

        Returns:
            List of model identifiers supported on the per-user-quota route.
        """
        state = get_runtime_state()
        models = [m.strip() for m in state.models if isinstance(m, str) and m.strip()]
        return models or list(DEFAULT_MODELS)

    def _resolve_proxy(self) -> str:
        provider_proxy = str(self.provider_config.get("proxy") or "").strip()
        if provider_proxy:
            return provider_proxy
        return get_runtime_state().proxy

    def _resolve_timeout(self) -> float:
        raw = self.provider_config.get("timeout")
        try:
            if raw is not None and raw != "" and float(raw) > 0:
                return float(raw)
        except (TypeError, ValueError):
            pass
        state_timeout = get_runtime_state().timeout
        return float(state_timeout) if state_timeout > 0 else 300.0

    def _resolve_api_base(self) -> str:
        provider_base = str(self.provider_config.get("api_base") or "").strip()
        raw = provider_base or get_runtime_state().api_base or DEFAULT_API_BASE
        return normalize_and_validate_api_base(raw)

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is not None and not self._http_client.is_closed:
            return self._http_client
        timeout_sec = self._resolve_timeout()
        proxy = self._resolve_proxy()
        kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(
                connect=30.0,
                read=timeout_sec,
                write=60.0,
                pool=30.0,
            ),
            "follow_redirects": False,
        }
        if proxy:
            kwargs["proxy"] = proxy
            kwargs["trust_env"] = False
        else:
            kwargs["trust_env"] = True
        self._http_client = httpx.AsyncClient(**kwargs)
        self._http_client.headers.pop("user-agent", None)
        return self._http_client

    def _collect_layered_custom_headers(self) -> dict[str, str]:
        """Merge plugin, provider-source, and model-level custom_headers case-insensitively."""
        state = get_runtime_state()
        layers: list[dict[str, Any]] = []
        if isinstance(state.custom_headers, dict):
            layers.append(state.custom_headers)

        pm = state.provider_manager
        source_id = str(self.provider_config.get("provider_source_id") or "").strip()
        provider_id = str(self.provider_config.get("id") or "").strip()

        source_headers: dict[str, Any] | None = None
        model_headers: dict[str, Any] | None = None
        if pm is not None and source_id:
            for source in getattr(pm, "provider_sources_config", []) or []:
                if isinstance(source, dict) and source.get("id") == source_id:
                    if isinstance(source.get("custom_headers"), dict):
                        source_headers = source["custom_headers"]
                    break
        if pm is not None and provider_id:
            for item in getattr(pm, "providers_config", []) or []:
                if isinstance(item, dict) and item.get("id") == provider_id:
                    if isinstance(item.get("custom_headers"), dict):
                        model_headers = item["custom_headers"]
                    break

        if source_headers:
            layers.append(source_headers)
        if model_headers is not None:
            layers.append(model_headers)
        elif isinstance(self.provider_config.get("custom_headers"), dict):
            layers.append(self.provider_config["custom_headers"])

        merged_by_lower: dict[str, tuple[str, str]] = {}
        for layer in layers:
            for raw_name, raw_value in layer.items():
                name = str(raw_name).strip()
                if not name:
                    continue
                lower = name.lower()
                if lower in FORBIDDEN_INFERENCE_HEADERS:
                    continue
                value = "" if raw_value is None else str(raw_value).strip()
                merged_by_lower[lower] = (name, value)
        return dict(merged_by_lower.values())

    def build_inference_headers(self, access_token: str) -> dict[str, str]:
        """Build final HTTP headers for the Google Interactions per-user-quota request.

        Args:
            access_token: Fresh OAuth Bearer access token.

        Returns:
            Dictionary of validated HTTP request headers with protocol headers enforced last.
        """
        state = get_runtime_state()
        by_lower: dict[str, tuple[str, str]] = {
            "user-agent": ("User-Agent", DEFAULT_USER_AGENT),
        }
        if state.api_revision:
            by_lower["api-revision"] = ("Api-Revision", state.api_revision)

        for name, value in self._collect_layered_custom_headers().items():
            lower = name.lower()
            if lower in FORBIDDEN_INFERENCE_HEADERS:
                continue
            if not value:
                by_lower.pop(lower, None)
            else:
                by_lower[lower] = (name, value)

        # Enforce authoritative protocol headers last.
        by_lower["authorization"] = ("Authorization", f"Bearer {access_token}")
        by_lower["content-type"] = ("Content-Type", "application/json")
        return dict(by_lower.values())

    async def _assemble_user_message(
        self,
        prompt: str,
        image_urls: list[str] | None,
        extra_user_content_parts: list[ContentPart] | None,
    ) -> dict[str, Any]:
        blocks: list[dict[str, Any]] = []
        if prompt:
            blocks.append({"type": "text", "text": prompt})
        elif image_urls:
            blocks.append({"type": "text", "text": "[Image]"})
        elif extra_user_content_parts:
            blocks.append({"type": "text", "text": " "})

        if extra_user_content_parts:
            for part in extra_user_content_parts:
                if isinstance(part, TextPart):
                    blocks.append({"type": "text", "text": part.text})
                elif isinstance(part, ImageURLPart):
                    img = await resolve_media_ref_to_base64_data(
                        part.image_url.url, media_type="image"
                    )
                    if img:
                        blocks.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": img.to_data_url()},
                            }
                        )
                elif isinstance(part, AudioURLPart):
                    raise ValueError(
                        "Google OAuth Interactions provider does not support audio input."
                    )

        if image_urls:
            for image_url in image_urls:
                img = await resolve_media_ref_to_base64_data(
                    image_url, media_type="image"
                )
                if img:
                    blocks.append(
                        {"type": "image_url", "image_url": {"url": img.to_data_url()}}
                    )

        if len(blocks) == 1 and blocks[0].get("type") == "text":
            return {"role": "user", "content": blocks[0]["text"]}
        return {"role": "user", "content": blocks or [{"type": "text", "text": " "}]}

    async def _convert_messages_to_interactions(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        system_chunks: list[str] = []
        if system_prompt and system_prompt.strip():
            system_chunks.append(system_prompt.strip())

        steps: list[dict[str, Any]] = []
        call_id_to_name: dict[str, str] = {}
        pending_calls: dict[str, str] = {}

        def _flush_unanswered_calls() -> None:
            for missing_id, missing_name in list(pending_calls.items()):
                steps.append(
                    {
                        "type": "function_result",
                        "call_id": missing_id,
                        "name": missing_name,
                        "result": [
                            {
                                "type": "text",
                                "text": "Tool call was interrupted before returning a result.",
                            }
                        ],
                        "is_error": True,
                    }
                )
            pending_calls.clear()

        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").strip().lower()
            content = msg.get("content")

            if role == "system":
                text = _join_text_parts(content).strip()
                if text:
                    system_chunks.append(text)
                continue

            if role == "user":
                _flush_unanswered_calls()
                user_parts: list[dict[str, Any]] = []
                if isinstance(content, str):
                    user_parts.append({"type": "text", "text": content or " "})
                elif isinstance(content, list):
                    for item in content:
                        if not isinstance(item, dict):
                            continue
                        item_type = item.get("type")
                        if item_type == "text":
                            user_parts.append(
                                {"type": "text", "text": str(item.get("text") or " ")}
                            )
                        elif item_type == "image_url":
                            raw_url = (
                                item.get("image_url", {}).get("url")
                                if isinstance(item.get("image_url"), dict)
                                else item.get("image_url")
                            )
                            if not isinstance(raw_url, str) or not raw_url:
                                continue
                            parsed_img = _parse_data_url(raw_url)
                            if parsed_img is None:
                                media = await resolve_media_ref_to_base64_data(
                                    raw_url, media_type="image"
                                )
                                if media is not None:
                                    parsed_img = _parse_data_url(media.to_data_url())
                            if parsed_img is not None:
                                mime_type, b64_data = parsed_img
                                user_parts.append(
                                    {
                                        "type": "image",
                                        "mime_type": mime_type,
                                        "data": b64_data,
                                    }
                                )
                        elif item_type == "audio_url":
                            raise ValueError(
                                "Google OAuth Interactions provider does not support audio input."
                            )
                steps.append(
                    {
                        "type": "user_input",
                        "content": user_parts or [{"type": "text", "text": " "}],
                    }
                )
                continue

            if role == "assistant":
                _flush_unanswered_calls()
                emitted_signatures: set[str] = set()
                text_chunks: list[str] = []

                reasoning_text = str(msg.get("reasoning_content") or "").strip()
                reasoning_sig = str(msg.get("reasoning_signature") or "").strip()
                if _is_usable_google_signature(reasoning_sig):
                    thought_step: dict[str, Any] = {
                        "type": "thought",
                        "signature": reasoning_sig,
                    }
                    if reasoning_text:
                        thought_step["summary"] = [
                            {"type": "text", "text": reasoning_text}
                        ]
                    steps.append(thought_step)
                    emitted_signatures.add(reasoning_sig)

                if isinstance(content, str):
                    if content.strip():
                        text_chunks.append(content)
                elif isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        part_type = part.get("type")
                        if part_type == "think":
                            sig = str(part.get("encrypted") or "").strip()
                            think_text = str(part.get("think") or "").strip()
                            if (
                                _is_usable_google_signature(sig)
                                and sig not in emitted_signatures
                            ):
                                step: dict[str, Any] = {
                                    "type": "thought",
                                    "signature": sig,
                                }
                                if think_text:
                                    step["summary"] = [
                                        {"type": "text", "text": think_text}
                                    ]
                                steps.append(step)
                                emitted_signatures.add(sig)
                        elif part_type == "text":
                            t = str(part.get("text") or "")
                            if t.strip():
                                text_chunks.append(t)

                if text_chunks:
                    steps.append(
                        {
                            "type": "model_output",
                            "content": [
                                {"type": "text", "text": "\n\n".join(text_chunks)}
                            ],
                        }
                    )

                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        if not isinstance(tc, dict):
                            continue
                        sig = _extract_thought_signature(tc)
                        if sig and sig not in emitted_signatures:
                            steps.append({"type": "thought", "signature": sig})
                            emitted_signatures.add(sig)
                        fn = (
                            tc.get("function")
                            if isinstance(tc.get("function"), dict)
                            else {}
                        )
                        call_id = str(
                            tc.get("id") or f"call_{len(call_id_to_name) + 1}"
                        )
                        call_name = str(fn.get("name") or tc.get("name") or "tool")
                        raw_args = fn.get("arguments", tc.get("arguments", {}))
                        if isinstance(raw_args, str):
                            try:
                                parsed_args = (
                                    json.loads(raw_args) if raw_args.strip() else {}
                                )
                                if not isinstance(parsed_args, dict):
                                    parsed_args = {}
                            except json.JSONDecodeError:
                                parsed_args = {"raw": raw_args}
                        elif isinstance(raw_args, dict):
                            parsed_args = raw_args
                        else:
                            parsed_args = {}
                        call_id_to_name[call_id] = call_name
                        pending_calls[call_id] = call_name
                        steps.append(
                            {
                                "type": "function_call",
                                "id": call_id,
                                "name": call_name,
                                "arguments": parsed_args,
                            }
                        )
                continue

            if role == "tool":
                call_id = str(msg.get("tool_call_id") or "").strip()
                if not call_id or call_id not in call_id_to_name:
                    # Drop orphan tool results whose call_id was truncated from history.
                    continue
                tool_name = str(msg.get("name") or call_id_to_name[call_id])
                pending_calls.pop(call_id, None)
                result_items: list[dict[str, Any]] = []
                if isinstance(content, str):
                    result_items.append({"type": "text", "text": content})
                elif isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "image_url":
                            raw_url = (
                                item.get("image_url", {}).get("url")
                                if isinstance(item.get("image_url"), dict)
                                else item.get("image_url")
                            )
                            parsed_img = (
                                _parse_data_url(raw_url)
                                if isinstance(raw_url, str)
                                else None
                            )
                            if parsed_img:
                                result_items.append(
                                    {
                                        "type": "image",
                                        "mime_type": parsed_img[0],
                                        "data": parsed_img[1],
                                    }
                                )
                        elif isinstance(item, dict) and isinstance(
                            item.get("text"), str
                        ):
                            result_items.append({"type": "text", "text": item["text"]})
                        else:
                            result_items.append({"type": "text", "text": str(item)})
                else:
                    result_items.append({"type": "text", "text": str(content or "")})

                steps.append(
                    {
                        "type": "function_result",
                        "call_id": call_id,
                        "name": tool_name,
                        "result": result_items or [{"type": "text", "text": ""}],
                        "is_error": bool(msg.get("is_error", False)),
                    }
                )

        _flush_unanswered_calls()
        merged_system = "\n\n".join(system_chunks) if system_chunks else None
        return steps, merged_system

    @staticmethod
    def _normalize_thinking_level(raw_level: Any, model_id: str) -> str | None:
        if not isinstance(raw_level, str):
            return None
        level = raw_level.strip().lower()
        if not level or level in ("auto", "default", "none", "off"):
            return None
        if level == "minimal" and model_id.lower().startswith(GEMINI_4_MIN_LOW_PREFIX):
            return "low"
        return level

    async def build_interactions_payload(
        self,
        *,
        prompt: str | None = None,
        image_urls: list[str] | None = None,
        audio_urls: list[str] | None = None,
        func_tool: ToolSet | None = None,
        contexts: list[Any] | None = None,
        system_prompt: str | None = None,
        tool_calls_result: Any = None,
        model: str | None = None,
        extra_user_content_parts: list[ContentPart] | None = None,
        tool_choice: Literal["auto", "required", "none"] = "auto",
    ) -> dict[str, Any]:
        """Build a Google Interactions createPerUserQuota JSON request body.

        Args:
            prompt: Optional user prompt string.
            image_urls: Optional image references.
            audio_urls: Optional audio references (rejected by this adapter).
            func_tool: Optional AstrBot ToolSet.
            contexts: Existing conversation messages (never mutated in place).
            system_prompt: Optional system instruction.
            tool_calls_result: Optional ToolCallsResult or list of results.
            model: Optional per-call model override.
            extra_user_content_parts: Additional user content parts.
            tool_choice: Tool choice policy.

        Returns:
            JSON-serializable Interactions request body dict.

        Raises:
            ValueError: If unsupported audio inputs or invalid tool schemas are provided.
        """
        if audio_urls:
            raise ValueError(
                "Google OAuth Interactions provider does not support audio input."
            )

        messages = list(self._ensure_message_to_dicts(contexts or []))

        if prompt is not None or image_urls or extra_user_content_parts:
            user_msg = await self._assemble_user_message(
                prompt or "", image_urls, extra_user_content_parts
            )
            messages.append(user_msg)

        if tool_calls_result:
            results = (
                tool_calls_result
                if isinstance(tool_calls_result, list)
                else [tool_calls_result]
            )
            for item in results:
                messages.extend(item.to_openai_messages())

        steps, merged_system = await self._convert_messages_to_interactions(
            messages, system_prompt=system_prompt
        )
        if not steps:
            steps = [{"type": "user_input", "content": [{"type": "text", "text": " "}]}]

        target_model = (model or self.get_model() or DEFAULT_MODELS[0]).strip()
        if target_model.startswith("google/"):
            target_model = target_model[len("google/") :]

        generation_config: dict[str, Any] = {}
        extra_body = self.provider_config.get("custom_extra_body")
        raw_thinking: Any = None
        if isinstance(extra_body, dict):
            for key in ("temperature", "top_p", "top_k", "seed", "stop_sequences"):
                if key in extra_body and extra_body[key] is not None:
                    generation_config[key] = extra_body[key]
            if extra_body.get("max_output_tokens") is not None:
                generation_config["max_output_tokens"] = extra_body["max_output_tokens"]
            elif extra_body.get("max_tokens") is not None:
                generation_config["max_output_tokens"] = extra_body["max_tokens"]
            raw_thinking = extra_body.get("thinking_level") or extra_body.get(
                "reasoning_effort"
            )

        if not raw_thinking:
            raw_thinking = get_runtime_state().thinking_level

        thinking_level = self._normalize_thinking_level(raw_thinking, target_model)
        if thinking_level:
            generation_config["thinking_level"] = thinking_level
            generation_config["thinking_summaries"] = "auto"

        tools_payload: list[dict[str, Any]] = []
        if func_tool and not func_tool.empty():
            for tool in func_tool.tools:
                if not getattr(tool, "active", True):
                    continue
                tools_payload.append(
                    {
                        "type": "function",
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": _sanitize_tool_schema(
                            tool.parameters, tool_name=tool.name
                        ),
                    }
                )
            if tools_payload:
                tools_payload.sort(key=lambda item: item["name"])
                mapped_choice = "any" if tool_choice == "required" else tool_choice
                generation_config["tool_choice"] = mapped_choice

        body: dict[str, Any] = {
            "model": target_model,
            "input": steps,
            "store": False,
            "stream": True,
        }
        if merged_system:
            body["system_instruction"] = merged_system
        if tools_payload:
            body["tools"] = tools_payload
        if generation_config:
            body["generation_config"] = generation_config
        return _sort_json_objects(body)

    async def _iter_sse_frames(
        self, response: httpx.Response
    ) -> AsyncGenerator[str, None]:
        """Incrementally parse SSE frames without breaking CRLF split across chunks."""
        line_buf = ""
        pending_cr = False
        frame_lines: list[str] = []
        frame_bytes = 0

        async for chunk in response.aiter_text():
            if not chunk:
                continue
            for ch in chunk:
                if pending_cr:
                    pending_cr = False
                    if ch == "\n":
                        continue
                if ch in ("\r", "\n"):
                    if ch == "\r":
                        pending_cr = True
                    line = line_buf
                    line_buf = ""
                    if line == "":
                        if frame_lines:
                            yield "\n".join(frame_lines)
                            frame_lines = []
                            frame_bytes = 0
                    else:
                        frame_bytes += len(line.encode("utf-8")) + 1
                        if frame_bytes > MAX_SSE_FRAME_BYTES:
                            raise GoogleInteractionsError(
                                "Google Interactions SSE frame exceeded maximum allowed size."
                            )
                        frame_lines.append(line)
                else:
                    line_buf += ch
                    if (
                        frame_bytes + len(line_buf.encode("utf-8"))
                        > MAX_SSE_FRAME_BYTES
                    ):
                        raise GoogleInteractionsError(
                            "Google Interactions SSE frame exceeded maximum allowed size."
                        )

        if line_buf:
            frame_lines.append(line_buf)
        if frame_lines:
            yield "\n".join(frame_lines)

    async def _stream_once(
        self,
        *,
        url: str,
        payload: dict[str, Any],
        access_token: str,
        conversation_id: str | None,
    ) -> AsyncGenerator[LLMResponse, None]:
        headers = self.build_inference_headers(access_token)
        client = self._get_http_client()
        model_id = str(payload.get("model") or self.get_model())

        def open_stream() -> AbstractAsyncContextManager[httpx.Response]:
            return client.stream("POST", url, headers=headers, json=payload)

        async with AsyncExitStack() as stack:
            attempt = None
            if chat_request is None:
                response = await stack.enter_async_context(open_stream())
            else:
                response, attempt = await stack.enter_async_context(
                    chat_request(
                        self,
                        PROVIDER_DISPLAY_NAME,
                        model_id,
                        open_stream,
                        conversation_id=conversation_id,
                        max_attempts=1,
                        streaming=True,
                    )
                )

            def mark_first_token() -> None:
                if attempt is not None:
                    attempt.mark_first_token()

            if response.status_code >= 400:
                body_bytes = await response.aread()
                body_text = body_bytes.decode("utf-8", errors="replace")
                retry_after = response.headers.get("retry-after")
                raise GoogleInteractionsError(
                    format_interactions_http_error(
                        response.status_code,
                        body_text,
                        model_id=model_id,
                        retry_after=retry_after,
                    ),
                    status_code=response.status_code,
                    retry_after=retry_after,
                )

            text_parts: list[str] = []
            thinking_parts: list[str] = []
            latest_signature: str | None = None
            tool_calls: list[dict[str, Any]] = []
            active_tool: dict[str, Any] | None = None
            final_usage: TokenUsage | None = None
            context_token_usage: int | None = None
            terminal_status = "completed"
            saw_completion = False
            tool_counter = 0

            def _finalize_active_tool() -> None:
                nonlocal active_tool
                if active_tool is None:
                    return
                raw_json = active_tool.pop("_partial_json", "")
                if isinstance(raw_json, str) and raw_json.strip():
                    try:
                        parsed_args = json.loads(raw_json)
                    except json.JSONDecodeError as exc:
                        raise GoogleInteractionsError(
                            f"Invalid JSON arguments for tool call '{active_tool['name']}': {exc}"
                        ) from exc
                    if not isinstance(parsed_args, dict):
                        raise GoogleInteractionsError(
                            f"Tool call '{active_tool['name']}' arguments must be a JSON object."
                        )
                    active_tool["arguments"] = parsed_args
                tool_calls.append(active_tool)
                active_tool = None

            async for frame in self._iter_sse_frames(response):
                data_lines = [
                    line[5:].lstrip(" ")
                    for line in frame.split("\n")
                    if line.startswith("data:")
                ]
                data_str = "\n".join(data_lines).strip()
                if not data_str:
                    continue
                if data_str == "[DONE]":
                    break

                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError as exc:
                    raise GoogleInteractionsError(
                        f"Malformed JSON in Google Interactions SSE stream: {exc}"
                    ) from exc
                if not isinstance(event, dict):
                    continue

                event_type = event.get("event_type") or event.get("type")

                if event_type == "error":
                    err_obj = event.get("error")
                    err_msg = (
                        err_obj.get("message")
                        if isinstance(err_obj, dict)
                        and isinstance(err_obj.get("message"), str)
                        else "Google Interactions stream failed."
                    )
                    raise GoogleInteractionsError(err_msg)

                if event_type == "step.start":
                    _finalize_active_tool()
                    step = event.get("step")
                    if not isinstance(step, dict):
                        continue
                    step_type = step.get("type")
                    if step_type == "thought":
                        sig = step.get("signature")
                        if isinstance(sig, str) and sig.strip():
                            latest_signature = sig.strip()
                        initial_think = _join_text_parts(step.get("summary"))
                        if initial_think:
                            mark_first_token()
                            thinking_parts.append(initial_think)
                            yield LLMResponse(
                                role="assistant",
                                reasoning_content=initial_think,
                                is_chunk=True,
                            )
                    elif step_type == "model_output":
                        initial_text = _join_text_parts(step.get("content"))
                        if initial_text:
                            mark_first_token()
                            text_parts.append(initial_text)
                            yield LLMResponse(
                                role="assistant",
                                result_chain=MessageChain([Comp.Plain(initial_text)]),
                                is_chunk=True,
                            )
                    elif step_type == "function_call":
                        mark_first_token()
                        tool_counter += 1
                        name = str(step.get("name") or "tool")
                        call_id = str(
                            step.get("id")
                            or f"{name}_{int(time.time() * 1000)}_{tool_counter}"
                        )
                        raw_step_args = step.get("arguments")
                        if raw_step_args is not None and not isinstance(
                            raw_step_args, dict
                        ):
                            raise GoogleInteractionsError(
                                f"Tool call '{name}' initial arguments must be a JSON object."
                            )
                        active_tool = {
                            "id": call_id,
                            "name": name,
                            "arguments": raw_step_args if raw_step_args else {},
                            "signature": latest_signature,
                            "_partial_json": "",
                        }
                    continue

                if event_type == "step.delta":
                    delta = event.get("delta")
                    if not isinstance(delta, dict):
                        continue
                    delta_type = delta.get("type")
                    if delta_type == "text":
                        piece = delta.get("text")
                        if isinstance(piece, str) and piece:
                            mark_first_token()
                            text_parts.append(piece)
                            yield LLMResponse(
                                role="assistant",
                                result_chain=MessageChain([Comp.Plain(piece)]),
                                is_chunk=True,
                            )
                    elif delta_type in ("thought", "thought_summary", "raw_thought"):
                        think_piece = (
                            delta.get("text")
                            if isinstance(delta.get("text"), str)
                            else _join_text_parts(delta.get("content"))
                        )
                        if think_piece:
                            mark_first_token()
                            thinking_parts.append(think_piece)
                            yield LLMResponse(
                                role="assistant",
                                reasoning_content=think_piece,
                                is_chunk=True,
                            )
                    elif delta_type == "thought_signature" or (
                        isinstance(delta.get("signature"), str)
                        and not delta.get("text")
                    ):
                        sig = str(delta.get("signature") or "").strip()
                        if sig:
                            latest_signature = sig
                    elif delta_type in ("arguments", "arguments_delta"):
                        arg_chunk = (
                            delta.get("arguments")
                            if isinstance(delta.get("arguments"), str)
                            else (
                                delta.get("text")
                                if isinstance(delta.get("text"), str)
                                else ""
                            )
                        )
                        if arg_chunk:
                            mark_first_token()
                        if active_tool is None:
                            tool_counter += 1
                            name = str(delta.get("name") or "tool")
                            call_id = str(
                                delta.get("id")
                                or f"{name}_{int(time.time() * 1000)}_{tool_counter}"
                            )
                            active_tool = {
                                "id": call_id,
                                "name": name,
                                "arguments": {},
                                "signature": latest_signature,
                                "_partial_json": "",
                            }
                        if isinstance(delta.get("name"), str) and delta["name"].strip():
                            if active_tool["name"] in ("", "tool"):
                                active_tool["name"] = delta["name"].strip()
                        if isinstance(delta.get("id"), str) and delta["id"].strip():
                            active_tool["id"] = delta["id"].strip()
                        active_tool["_partial_json"] += arg_chunk
                    continue

                if event_type in (
                    "step.stop",
                    "interaction.completed",
                    "interaction.complete",
                ):
                    is_terminal = event_type != "step.stop"
                    interaction = event.get("interaction") if is_terminal else None
                    details = interaction if isinstance(interaction, dict) else event
                    # Both events report cumulative usage; the latest snapshot wins.
                    raw_usage = details.get("usage")
                    if isinstance(raw_usage, dict) and raw_usage:
                        prompt_tokens = int(raw_usage.get("total_input_tokens") or 0)
                        cached_tokens = int(raw_usage.get("total_cached_tokens") or 0)
                        output_tokens = int(raw_usage.get("total_output_tokens") or 0)
                        thought_tokens = int(raw_usage.get("total_thought_tokens") or 0)
                        tool_use_tokens = int(
                            raw_usage.get("total_tool_use_tokens") or 0
                        )
                        final_usage = TokenUsage(
                            input_other=max(0, prompt_tokens - cached_tokens)
                            + tool_use_tokens,
                            input_cached=cached_tokens,
                            output=output_tokens + thought_tokens,
                        )
                        if attempt is not None:
                            attempt.usage = final_usage
                        if is_terminal and prompt_tokens > 0:
                            # Exclude hidden thought tokens from retained context size.
                            context_token_usage = (
                                prompt_tokens + tool_use_tokens + output_tokens
                            )

                    _finalize_active_tool()
                    if is_terminal:
                        saw_completion = True
                        terminal_status = str(details.get("status") or "completed")
                        if terminal_status in (
                            "failed",
                            "cancelled",
                            "budget_exceeded",
                        ):
                            raise GoogleInteractionsError(
                                f"Google Interactions API completed with status: {terminal_status}"
                            )

            _finalize_active_tool()
            if not saw_completion:
                raise GoogleInteractionsError(
                    "Google Interactions stream ended before a terminal completion event."
                )

            full_text = "".join(text_parts)
            full_thinking = "".join(thinking_parts) or None
            tools_call_name: list[str] = []
            tools_call_args: list[dict[str, Any]] = []
            tools_call_ids: list[str] = []
            tools_call_extra: dict[str, dict[str, Any]] = {}

            # Do not dispatch potentially truncated tool calls when status is incomplete.
            if terminal_status != "incomplete":
                for tc in tool_calls:
                    cid = str(tc["id"])
                    tools_call_ids.append(cid)
                    tools_call_name.append(str(tc["name"]))
                    tools_call_args.append(
                        tc["arguments"] if isinstance(tc["arguments"], dict) else {}
                    )
                    sig = tc.get("signature") or latest_signature
                    if isinstance(sig, str) and sig:
                        tools_call_extra[cid] = {"google": {"thought_signature": sig}}

            if not full_text.strip() and not full_thinking and not tools_call_name:
                raise EmptyModelOutputError(
                    f"Google Interactions returned empty output (model={model_id}, status={terminal_status})."
                )

            role = "tool" if tools_call_name else "assistant"
            chain = MessageChain([Comp.Plain(full_text)]) if full_text else None
            final_resp = LLMResponse(
                role=role,
                result_chain=chain,
                tools_call_args=tools_call_args,
                tools_call_name=tools_call_name,
                tools_call_ids=tools_call_ids,
                tools_call_extra_content=tools_call_extra,
                reasoning_content=full_thinking,
                reasoning_signature=latest_signature,
                is_chunk=False,
                usage=final_usage,
            )
            if context_token_usage is not None:
                final_resp.context_token_usage = context_token_usage
        # Consumers can stop iterating as soon as they receive the terminal response.
        yield final_resp

    async def text_chat_stream(
        self,
        prompt: str | None = None,
        session_id: str | None = None,
        image_urls: list[str] | None = None,
        audio_urls: list[str] | None = None,
        func_tool: ToolSet | None = None,
        contexts: list[Any] | None = None,
        system_prompt: str | None = None,
        tool_calls_result: Any = None,
        model: str | None = None,
        extra_user_content_parts: list[ContentPart] | None = None,
        tool_choice: Literal["auto", "required"] = "auto",
        request_max_retries: int | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[LLMResponse, None]:
        """Stream chat completion deltas followed by one final aggregate LLMResponse.

        Args:
            prompt: Optional user prompt.
            session_id: Deprecated session ID parameter.
            image_urls: Optional image URLs or local paths.
            audio_urls: Unsupported audio inputs.
            func_tool: Optional tool set.
            contexts: Conversation history.
            system_prompt: Optional system instruction.
            tool_calls_result: Optional tool call execution results.
            model: Optional model override.
            extra_user_content_parts: Optional extra user content parts.
            tool_choice: Tool choice policy ("auto" or "required").
            request_max_retries: Total HTTP attempt budget (>= 1). Defaults to 2.
            **kwargs: Optional conversation_id for AstrBot request statistics.

        Yields:
            Incremental LLMResponse chunks (is_chunk=True) and one terminal
            LLMResponse (is_chunk=False).
        """
        state = get_runtime_state()
        if not state.active or state.oauth_store is None:
            raise GoogleInteractionsError(
                "Google OAuth plugin is inactive. Enable the plugin and sign in first."
            )

        payload = await self.build_interactions_payload(
            prompt=prompt,
            image_urls=image_urls,
            audio_urls=audio_urls,
            func_tool=func_tool,
            contexts=contexts,
            system_prompt=system_prompt,
            tool_calls_result=tool_calls_result,
            model=model,
            extra_user_content_parts=extra_user_content_parts,
            tool_choice=tool_choice,
        )
        url = f"{self._resolve_api_base()}/interactions:createPerUserQuota"

        max_attempts = max(
            1, int(request_max_retries) if request_max_retries is not None else 2
        )
        access_token = await state.oauth_store.get_valid_access_token()
        refreshed_after_401 = False

        for attempt_idx in range(max_attempts):
            emitted_any = False
            try:
                async with aclosing(
                    self._stream_once(
                        url=url,
                        payload=payload,
                        access_token=access_token,
                        conversation_id=kwargs.get("conversation_id"),
                    )
                ) as stream:
                    async for item in stream:
                        emitted_any = True
                        yield item
                return
            except GoogleInteractionsError as exc:
                has_more = attempt_idx + 1 < max_attempts
                if emitted_any or not has_more:
                    raise
                if exc.status_code == 401 and not refreshed_after_401:
                    refreshed_after_401 = True
                    access_token = await state.oauth_store.get_valid_access_token(
                        force_refresh=True,
                        failed_token=access_token,
                    )
                    continue
                if exc.status_code is not None and exc.status_code >= 500:
                    await asyncio.sleep(min(0.5 * (attempt_idx + 1), 2.0))
                    continue
                raise
            except httpx.HTTPError:
                has_more = attempt_idx + 1 < max_attempts
                if emitted_any or not has_more:
                    raise
                await asyncio.sleep(min(0.5 * (attempt_idx + 1), 2.0))

    async def text_chat(
        self,
        prompt: str | None = None,
        session_id: str | None = None,
        image_urls: list[str] | None = None,
        audio_urls: list[str] | None = None,
        func_tool: ToolSet | None = None,
        contexts: list[Any] | None = None,
        system_prompt: str | None = None,
        tool_calls_result: Any = None,
        model: str | None = None,
        extra_user_content_parts: list[ContentPart] | None = None,
        tool_choice: Literal["auto", "required"] = "auto",
        request_max_retries: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Execute a non-streaming chat completion backed by the Interactions SSE stream.

        Returns:
            Final aggregate LLMResponse.

        Raises:
            GoogleInteractionsError: If the stream fails or produces no terminal response.
        """
        final_response: LLMResponse | None = None
        async for chunk in self.text_chat_stream(
            prompt=prompt,
            session_id=session_id,
            image_urls=image_urls,
            audio_urls=audio_urls,
            func_tool=func_tool,
            contexts=contexts,
            system_prompt=system_prompt,
            tool_calls_result=tool_calls_result,
            model=model,
            extra_user_content_parts=extra_user_content_parts,
            tool_choice=tool_choice,
            request_max_retries=request_max_retries,
            **kwargs,
        ):
            if not chunk.is_chunk:
                final_response = chunk
        if final_response is None:
            raise GoogleInteractionsError(
                "Google Interactions did not return a terminal response."
            )
        return final_response

    async def test(self) -> None:
        """Verify live OAuth inference connectivity and raise on failure.

        Raises:
            GoogleInteractionsError: If inference fails or returns an error role.
        """
        response = await self.text_chat(prompt="Hi", request_max_retries=2)
        if response.role == "err":
            raise GoogleInteractionsError(
                response.completion_text or "Google OAuth test inference failed."
            )
        state = get_runtime_state()
        if state.oauth_store is not None:
            await state.oauth_store.mark_inference_tested()

    async def terminate(self) -> None:
        """Close this provider instance's HTTP client without touching shared OAuth state."""
        if self._http_client is not None:
            try:
                await self._http_client.aclose()
            except Exception as exc:
                logger.debug(
                    "Ignored error closing GoogleOAuthProvider httpx client: %s", exc
                )
            self._http_client = None
