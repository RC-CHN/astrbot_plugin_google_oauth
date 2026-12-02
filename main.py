"""AstrBot plugin entry for Google OAuth (PKCE + DPoP) chat provider."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.star import Context, Star, StarTools
from astrbot.api.web import request as web_request
from astrbot.core.exceptions import EmptyModelOutputError
from astrbot.core.provider.entities import ProviderMetaData
from astrbot.core.utils.astrbot_path import get_astrbot_data_path

from .oauth_client import (
    DEFAULT_LOOPBACK_PORT,
    DEFAULT_SCOPE,
    GoogleOAuthError,
    GoogleOAuthStore,
)
from .provider import (
    DEFAULT_API_BASE,
    DEFAULT_API_REVISION,
    DEFAULT_MODELS,
    PROVIDER_TYPE_NAME,
    GoogleInteractionsError,
    GoogleOAuthProvider,
    get_runtime_state,
    register_google_oauth_provider,
    unregister_google_oauth_provider,
)

PLUGIN_NAME = "astrbot_plugin_google_oauth"


def _ok(data: dict[str, Any] | None = None, message: str = "") -> dict[str, Any]:
    return {"status": "ok", "message": message, "data": data or {}}


def _err(message: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"status": "error", "message": message, "data": data or {}}


class GoogleOAuthPlugin(Star):
    """Manage Google OAuth credentials and register the Interactions chat provider."""

    def __init__(
        self, context: Context, config: AstrBotConfig | dict[str, Any] | None = None
    ) -> None:
        super().__init__(context)
        self.config: dict[str, Any] = config if config is not None else {}
        self._active = False
        self._owned_web_apis: list[tuple[str, Any, list[str], str]] = []
        self._owned_metadata: ProviderMetaData | None = None
        self._store: GoogleOAuthStore | None = None

    def _resolve_data_dir(self) -> Path:
        try:
            return Path(StarTools.get_data_dir(PLUGIN_NAME))
        except Exception:
            return Path(get_astrbot_data_path()) / "plugin_data" / PLUGIN_NAME

    def _sync_runtime_config(self) -> GoogleOAuthStore:
        cfg = self.config if isinstance(self.config, dict) else {}
        advanced = cfg.get("advanced") if isinstance(cfg.get("advanced"), dict) else {}

        client_id = str(cfg.get("client_id") or "")
        client_secret = str(cfg.get("client_secret") or "")
        scope = str(cfg.get("scope") or DEFAULT_SCOPE)
        raw_headers = cfg.get("custom_headers")
        custom_headers = (
            {str(k): str(v) for k, v in raw_headers.items()}
            if isinstance(raw_headers, dict)
            else {}
        )

        api_base = str(advanced.get("api_base") or DEFAULT_API_BASE).strip()
        api_revision = str(
            advanced.get("api_revision")
            if advanced.get("api_revision") is not None
            else DEFAULT_API_REVISION
        ).strip()
        try:
            raw_port = advanced.get("loopback_port")
            loopback_port = (
                DEFAULT_LOOPBACK_PORT
                if raw_port is None or raw_port == ""
                else int(raw_port)
            )
        except (TypeError, ValueError):
            loopback_port = DEFAULT_LOOPBACK_PORT
        proxy = str(advanced.get("proxy") or "").strip()
        try:
            timeout = int(advanced.get("timeout") or 300)
        except (TypeError, ValueError):
            timeout = 300
        thinking_level = str(advanced.get("thinking_level") or "").strip().lower()
        raw_models = advanced.get("models")
        models = (
            [str(m).strip() for m in raw_models if str(m).strip()]
            if isinstance(raw_models, list)
            else list(DEFAULT_MODELS)
        )
        if not models:
            models = list(DEFAULT_MODELS)

        data_dir = self._resolve_data_dir()
        state = get_runtime_state()
        store = self._store
        if store is None:
            store = GoogleOAuthStore(data_dir)
            self._store = store
        state.oauth_store = store
        store.configure(
            client_id=client_id,
            client_secret=client_secret,
            scope=scope,
            loopback_port=loopback_port,
            proxy=proxy,
            data_dir=data_dir,
        )
        state.provider_manager = getattr(self.context, "provider_manager", None)
        state.custom_headers = custom_headers
        state.api_base = api_base or DEFAULT_API_BASE
        state.api_revision = api_revision
        state.proxy = proxy
        state.timeout = timeout if timeout > 0 else 300
        state.thinking_level = thinking_level
        state.models = models
        return store

    def _register_owned_web_api(
        self,
        route: str,
        handler: Any,
        methods: list[str],
        desc: str,
    ) -> None:
        self.context.register_web_api(route, handler, methods, desc)
        for entry in reversed(self.context.registered_web_apis):
            if entry[0] == route and entry[1] is handler and entry[2] == methods:
                self._owned_web_apis.append(entry)
                break

    def _unregister_owned_web_apis(self) -> None:
        for entry in self._owned_web_apis:
            try:
                self.context.registered_web_apis.remove(entry)
            except ValueError:
                pass
        self._owned_web_apis.clear()

    def _check_authorized_active(self) -> tuple[str | None, dict[str, Any] | None]:
        if not self._active or self._store is None:
            return None, _err("Google OAuth plugin is currently inactive.")
        try:
            username = web_request.username
        except RuntimeError:
            return None, _err("Dashboard authentication is required.")
        if not isinstance(username, str) or not username.strip():
            return None, _err("Dashboard authentication is required.")
        principal = username.strip()
        if principal.startswith("api_key:"):
            return None, _err(
                "API keys cannot access Google OAuth credential management endpoints; use a dashboard session."
            )
        return principal, None

    def _build_status_payload(self, *, principal: str) -> dict[str, Any]:
        assert self._store is not None
        state = get_runtime_state()
        status = self._store.get_public_status(principal=principal)
        status["api_base"] = state.api_base
        status["api_revision"] = state.api_revision
        status["custom_header_names"] = sorted(state.custom_headers.keys())
        status["models"] = list(state.models)
        status["provider_type"] = PROVIDER_TYPE_NAME
        return status

    async def _api_status(self) -> dict[str, Any]:
        principal, err = self._check_authorized_active()
        if err is not None or principal is None:
            return err or _err("Unauthorized.")
        return _ok(self._build_status_payload(principal=principal))

    async def _api_start(self) -> dict[str, Any]:
        principal, err = self._check_authorized_active()
        if err is not None or principal is None:
            return err or _err("Unauthorized.")
        assert self._store is not None
        try:
            attempt = await self._store.start_login(principal)
            payload = self._build_status_payload(principal=principal)
            payload["started_attempt"] = attempt
            return _ok(payload, message="Sign-in started.")
        except GoogleOAuthError as exc:
            return _err(str(exc), data={"error_code": exc.code})

    async def _api_callback(self) -> dict[str, Any]:
        principal, err = self._check_authorized_active()
        if err is not None or principal is None:
            return err or _err("Unauthorized.")
        assert self._store is not None
        body = await web_request.json(default={})
        if not isinstance(body, dict):
            return _err("Invalid JSON request body.")
        callback_url = str(body.get("callback_url") or "")
        try:
            await self._store.submit_callback_url(callback_url, principal=principal)
            return _ok(
                self._build_status_payload(principal=principal),
                message="Google OAuth connected successfully.",
            )
        except GoogleOAuthError as exc:
            return _err(str(exc), data={"error_code": exc.code})

    async def _api_cancel(self) -> dict[str, Any]:
        principal, err = self._check_authorized_active()
        if err is not None or principal is None:
            return err or _err("Unauthorized.")
        assert self._store is not None
        try:
            await self._store.cancel_login(principal=principal)
            return _ok(
                self._build_status_payload(principal=principal),
                message="Sign-in cancelled.",
            )
        except GoogleOAuthError as exc:
            return _err(str(exc), data={"error_code": exc.code})

    async def _api_refresh(self) -> dict[str, Any]:
        principal, err = self._check_authorized_active()
        if err is not None or principal is None:
            return err or _err("Unauthorized.")
        assert self._store is not None
        try:
            await self._store.get_valid_access_token(force_refresh=True)
            return _ok(
                self._build_status_payload(principal=principal),
                message="Token refreshed successfully via DPoP.",
            )
        except GoogleOAuthError as exc:
            return _err(str(exc), data={"error_code": exc.code})

    async def _api_test(self) -> dict[str, Any]:
        principal, err = self._check_authorized_active()
        if err is not None or principal is None:
            return err or _err("Unauthorized.")
        state = get_runtime_state()
        body = await web_request.json(default={})
        if not isinstance(body, dict):
            body = {}
        requested_model = str(body.get("model") or "").strip()
        model_id = requested_model or (
            state.models[0] if state.models else DEFAULT_MODELS[0]
        )
        probe = GoogleOAuthProvider(
            {
                "id": "_google_oauth_probe",
                "type": PROVIDER_TYPE_NAME,
                "provider_type": "chat_completion",
                "model": model_id,
                "api_base": state.api_base,
                "timeout": min(state.timeout, 60),
                "proxy": state.proxy,
            },
            {},
        )
        try:
            response = await probe.text_chat(
                prompt="Reply with OK.", request_max_retries=2
            )
            if response.role == "err":
                raise GoogleInteractionsError(
                    response.completion_text or "Test inference returned an error."
                )
            if self._store is not None:
                await self._store.mark_inference_tested()
            payload = self._build_status_payload(principal=principal)
            payload["test_result"] = {
                "model": model_id,
                "preview": (response.completion_text or "").strip()[:200],
            }
            return _ok(payload, message=f"Inference test succeeded ({model_id}).")
        except (
            GoogleOAuthError,
            GoogleInteractionsError,
            EmptyModelOutputError,
            ValueError,
        ) as exc:
            return _err(str(exc))
        except Exception as exc:
            logger.warning("Google OAuth test inference failed: %s", exc)
            return _err(f"Test inference failed: {exc}")
        finally:
            await probe.terminate()

    async def _api_logout(self) -> dict[str, Any]:
        principal, err = self._check_authorized_active()
        if err is not None or principal is None:
            return err or _err("Unauthorized.")
        assert self._store is not None
        result = await self._store.revoke_and_logout()
        payload = self._build_status_payload(principal=principal)
        payload["logout_result"] = result
        if not result.get("local_deleted", True):
            return _err(
                result.get("detail") or "Failed to delete local credential file.",
                data=payload,
            )
        return _ok(payload, message=result.get("detail") or "Disconnected.")

    async def _reconcile_live_providers_after_hot_enable(self) -> None:
        """Load enabled google_oauth model providers on hot reload/enable without duplicating cold boot."""
        pm = getattr(self.context, "provider_manager", None)
        if pm is None:
            return
        # On cold boot, ProviderManager.initialize() has not started yet (_mcp_init_task is None)
        # and will load all configured providers right after plugins finish loading.
        if getattr(pm, "_mcp_init_task", None) is None:
            return
        for raw_cfg in list(getattr(pm, "providers_config", []) or []):
            if not isinstance(raw_cfg, dict):
                continue
            merged = pm.get_merged_provider_config(raw_cfg)
            if merged.get("type") != PROVIDER_TYPE_NAME or not merged.get("enable"):
                continue
            provider_id = merged.get("id")
            if not provider_id or provider_id in pm.inst_map:
                continue
            try:
                await pm.load_provider(raw_cfg)
            except Exception as exc:
                logger.warning(
                    "Failed to reconcile Google OAuth provider '%s' on plugin reload: %s",
                    provider_id,
                    exc,
                )

    async def _terminate_live_providers(self) -> None:
        """Terminate running GoogleOAuthProvider instances owned by this plugin."""
        pm = getattr(self.context, "provider_manager", None)
        if pm is None:
            return
        owned_ids = [
            pid
            for pid, inst in list(getattr(pm, "inst_map", {}).items())
            if isinstance(inst, GoogleOAuthProvider)
        ]
        for pid in owned_ids:
            try:
                await pm.terminate_provider(pid)
            except Exception as exc:
                logger.warning(
                    "Failed to terminate Google OAuth provider '%s': %s", pid, exc
                )

    async def initialize(self) -> None:
        """Activate plugin: register provider adapter, Web API routes, and reconcile models."""
        try:
            self._sync_runtime_config()
            self._owned_metadata = register_google_oauth_provider()

            state = get_runtime_state()
            state.active = True
            self._active = True

            base = f"/{PLUGIN_NAME}/oauth"
            self._register_owned_web_api(
                f"{base}/status",
                self._api_status,
                ["GET"],
                "Get Google OAuth connection status",
            )
            self._register_owned_web_api(
                f"{base}/start",
                self._api_start,
                ["POST"],
                "Start Google OAuth PKCE sign-in",
            )
            self._register_owned_web_api(
                f"{base}/callback",
                self._api_callback,
                ["POST"],
                "Submit manual OAuth callback URL",
            )
            self._register_owned_web_api(
                f"{base}/cancel",
                self._api_cancel,
                ["POST"],
                "Cancel pending Google OAuth sign-in",
            )
            self._register_owned_web_api(
                f"{base}/refresh",
                self._api_refresh,
                ["POST"],
                "Force refresh Google OAuth token via DPoP",
            )
            self._register_owned_web_api(
                f"{base}/test",
                self._api_test,
                ["POST"],
                "Test Google Interactions per-user-quota inference",
            )
            self._register_owned_web_api(
                f"{base}/logout",
                self._api_logout,
                ["POST"],
                "Revoke Google OAuth grant and clear local credentials",
            )

            await self._reconcile_live_providers_after_hot_enable()
        except Exception:
            await self.terminate()
            raise

    async def terminate(self) -> None:
        """Deactivate plugin cleanly: stop listeners, unregister APIs, and tear down owned providers."""
        self._active = False
        state = get_runtime_state()
        if state.oauth_store is self._store:
            state.active = False

        self._unregister_owned_web_apis()

        if self._store is not None:
            try:
                await self._store.shutdown()
            except Exception as exc:
                logger.warning(
                    "Failed to shut down Google OAuth store cleanly: %s", exc
                )
            if state.oauth_store is self._store:
                state.oauth_store = None

        if self._owned_metadata is not None:
            await self._terminate_live_providers()
            unregister_google_oauth_provider(owned_metadata=self._owned_metadata)
            self._owned_metadata = None
