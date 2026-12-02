"""Unit and regression tests for astrbot_plugin_google_oauth."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import stat
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from copy import deepcopy
from email.utils import formatdate
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
import pytest_asyncio
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from sqlmodel import select

from astrbot.api.web import PluginRequest, bind_request_context
from astrbot.core.agent.message import (
    AssistantMessageSegment,
    ThinkPart,
    ToolCall,
    ToolCallMessageSegment,
)
from astrbot.core.agent.tool import FunctionTool, ToolSet
from astrbot.core.config.default import CONFIG_METADATA_2
from astrbot.core.db.po import ChatRequestStat
from astrbot.core.db.sqlite import SQLiteDatabase
from astrbot.core.exceptions import EmptyModelOutputError
from astrbot.core.provider.entities import (
    ProviderMetaData,
    ProviderType,
    ToolCallsResult,
)
from astrbot.core.provider.register import provider_cls_map, provider_registry
from astrbot.core.provider.sources import chat_request as chat_request_module
from astrbot.dashboard.services.plugin_page_service import PluginPageService
from astrbot.dashboard.services.stat_service import StatService
from data.plugins.astrbot_plugin_google_oauth import provider as provider_module
from data.plugins.astrbot_plugin_google_oauth.main import (
    PLUGIN_NAME,
    GoogleOAuthPlugin,
)
from data.plugins.astrbot_plugin_google_oauth.oauth_client import (
    GOOGLE_REVOKE_URL,
    GOOGLE_TOKEN_URL,
    PLAN_SCOPE,
    GoogleOAuthError,
    GoogleOAuthStore,
    OAuthCredential,
    _export_ec_jwk,
    build_dpop_proof,
    generate_pkce_pair,
    validate_id_token_claims,
)
from data.plugins.astrbot_plugin_google_oauth.provider import (
    DEFAULT_USER_AGENT,
    PROVIDER_TYPE_NAME,
    GoogleInteractionsError,
    GoogleOAuthProvider,
    get_runtime_state,
    normalize_and_validate_api_base,
    unregister_google_oauth_provider,
)


@pytest_asyncio.fixture
async def usage_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[SQLiteDatabase]:
    db = SQLiteDatabase(str(tmp_path / "requests.db"))
    monkeypatch.setattr(chat_request_module, "db_helper", db)
    try:
        yield db
    finally:
        await db.chat_usage_writer.close()
        await db.engine.dispose()


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _make_id_token(claims: dict[str, Any]) -> str:
    header = _b64url(json.dumps({"alg": "RS256", "typ": "JWT"}).encode("utf-8"))
    payload = _b64url(json.dumps(claims).encode("utf-8"))
    return f"{header}.{payload}.sig"


def _decode_jwt(jwt_token: str) -> tuple[dict[str, Any], dict[str, Any], bytes]:
    h, p, s = jwt_token.split(".")
    return (
        json.loads(_b64url_decode(h).decode("utf-8")),
        json.loads(_b64url_decode(p).decode("utf-8")),
        _b64url_decode(s),
    )


def _verify_es256_dpop(proof: str) -> tuple[dict[str, Any], dict[str, Any]]:
    header, payload, sig = _decode_jwt(proof)
    assert header["typ"] == "dpop+jwt"
    assert header["alg"] == "ES256"
    jwk = header["jwk"]
    assert set(jwk.keys()) == {"kty", "crv", "x", "y"}
    assert "d" not in jwk
    assert len(sig) == 64

    x = int.from_bytes(_b64url_decode(jwk["x"]), "big")
    y = int.from_bytes(_b64url_decode(jwk["y"]), "big")
    pub = ec.EllipticCurvePublicNumbers(x, y, ec.SECP256R1()).public_key()
    r = int.from_bytes(sig[:32], "big")
    s = int.from_bytes(sig[32:], "big")
    der = encode_dss_signature(r, s)
    signing_input = ".".join(proof.split(".")[:2]).encode("ascii")
    pub.verify(der, signing_input, ec.ECDSA(hashes.SHA256()))
    return header, payload


class _FakeStarletteRequest:
    def __init__(
        self,
        *,
        method: str = "POST",
        path: str = "/",
        json_body: Any = None,
    ) -> None:
        self.method = method
        self.url = SimpleNamespace(path=path)
        self.headers: dict[str, str] = {"content-type": "application/json"}
        self.cookies: dict[str, str] = {}
        self.client = SimpleNamespace(host="127.0.0.1")
        self.query_params = SimpleNamespace(multi_items=lambda: [])
        self._json_body = json_body

    async def body(self) -> bytes:
        return json.dumps(self._json_body or {}).encode("utf-8")

    async def json(self) -> Any:
        return self._json_body


def _make_plugin_request(
    *, username: str, method: str = "POST", json_body: Any = None
) -> PluginRequest:
    return PluginRequest(
        _FakeStarletteRequest(method=method, json_body=json_body),
        plugin_name=PLUGIN_NAME,
        username=username,
    )


def test_pkce_and_dpop_es256_signature_and_oidc_validation() -> None:
    verifier, challenge = generate_pkce_pair()
    assert _b64url(hashlib.sha256(verifier.encode("ascii")).digest()) == challenge

    key = ec.generate_private_key(ec.SECP256R1())
    proof = build_dpop_proof(key, jti="jti-123", nonce="nonce-abc")
    _, payload = _verify_es256_dpop(proof)
    assert payload["jti"] == "jti-123"
    assert payload["htm"] == "POST"
    assert payload["htu"] == GOOGLE_TOKEN_URL
    assert payload["nonce"] == "nonce-abc"

    good_token = _make_id_token(
        {
            "sub": "user-123",
            "email": "alice@example.com",
            "iss": "https://accounts.google.com",
            "aud": "client-1",
            "nonce": "n-1",
            "exp": int(time.time()) + 3600,
        }
    )
    assert validate_id_token_claims(
        good_token, expected_client_id="client-1", expected_nonce="n-1"
    ) == ("user-123", "alice@example.com")

    with pytest.raises(GoogleOAuthError):
        validate_id_token_claims(
            good_token, expected_client_id="client-1", expected_nonce="wrong-nonce"
        )


def test_plugin_page_html_places_bridge_sdk_before_app_script() -> None:
    html_path = (
        Path("data/plugins/astrbot_plugin_google_oauth/views/oauth/index.html")
    )
    service = PluginPageService(plugin_manager=SimpleNamespace())  # type: ignore[arg-type]
    processed = service.process_plugin_page_html(
        html_path.read_text(encoding="utf-8"),
        theme="dark",
        extra_query_params={"token": "t1"},
    )
    sdk_pos = processed.find("/api/plugin/page/bridge-sdk.js")
    app_pos = processed.find("async function boot()")
    assert sdk_pos != -1
    assert app_pos != -1
    assert sdk_pos < app_pos
    assert "google_oauth_chat_completion" in processed


@pytest.mark.asyncio
async def test_oauth_loopback_exchange_dpop_refresh_nonce_and_revoke(
    tmp_path: Path,
) -> None:
    store = GoogleOAuthStore(tmp_path / "oauth_data")
    store.configure(
        client_id="my-client-id",
        client_secret="my-client-secret",
        loopback_port=0,
    )

    refresh_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal refresh_calls
        form = {
            k: v[0]
            for k, v in parse_qs(request.content.decode("utf-8")).items()
        }

        if str(request.url) == GOOGLE_TOKEN_URL:
            dpop_header = request.headers.get("dpop")
            assert dpop_header
            _, dpop_payload = _verify_es256_dpop(dpop_header)

            if form.get("grant_type") == "authorization_code":
                expected_jti = _b64url(hashlib.sha256(form["code"].encode()).digest())
                assert dpop_payload["jti"] == expected_jti
                assert "nonce" not in dpop_payload
                attempt = store._attempt
                assert attempt is not None
                id_token = _make_id_token(
                    {
                        "sub": "google-sub-42",
                        "email": "tester@example.com",
                        "iss": "https://accounts.google.com",
                        "aud": "my-client-id",
                        "nonce": attempt.nonce,
                        "exp": int(time.time()) + 3600,
                    }
                )
                return httpx.Response(
                    200,
                    headers={"DPoP-Nonce": "exchange-nonce-should-be-discarded"},
                    json={
                        "access_token": "access-1",
                        "refresh_token": "refresh-1",
                        "expires_in": 3600,
                        "token_type": "Bearer",
                        "scope": f"openid email {PLAN_SCOPE}",
                        "id_token": id_token,
                    },
                )

            if form.get("grant_type") == "refresh_token":
                refresh_calls += 1
                if refresh_calls == 1:
                    assert "nonce" not in dpop_payload
                    return httpx.Response(
                        400,
                        headers={"DPoP-Nonce": "refresh-nonce-1"},
                        json={"error": "use_dpop_nonce"},
                    )
                if refresh_calls == 2:
                    assert dpop_payload.get("nonce") == "refresh-nonce-1"
                    return httpx.Response(
                        200,
                        headers={"DPoP-Nonce": "refresh-nonce-2"},
                        json={
                            "access_token": "access-2",
                            "expires_in": 3600,
                            "token_type": "Bearer",
                            "scope": f"openid email {PLAN_SCOPE}",
                        },
                    )
                if refresh_calls == 3:
                    return httpx.Response(
                        400,
                        headers={"Date": formatdate(time.time() + 120, usegmt=True)},
                        json={"error": "invalid_dpop_proof"},
                    )
                return httpx.Response(
                    200,
                    headers={"DPoP-Nonce": "refresh-nonce-3"},
                    json={
                        "access_token": "access-3",
                        "expires_in": 3600,
                        "token_type": "Bearer",
                    },
                )

        if str(request.url) == GOOGLE_REVOKE_URL:
            assert "dpop" not in {k.lower() for k in request.headers}
            assert form.get("token") == "refresh-1"
            return httpx.Response(200)

        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    store._http_client_factory = lambda: httpx.AsyncClient(
        transport=transport, follow_redirects=False
    )

    started = await store.start_login("admin")
    auth_qs = parse_qs(urlparse(started["authorize_url"]).query)
    state = auth_qs["state"][0]
    redirect_uri = started["redirect_uri"]

    # Complete via loopback HTTP listener without deadlocking
    async with httpx.AsyncClient(trust_env=False) as loopback_client:
        resp = await loopback_client.get(
            f"{redirect_uri}?state={state}&code=auth-code-xyz"
        )
    assert resp.status_code == 200
    assert "tester@example.com" in resp.text

    # Second manual submission must fail because attempt is atomically claimed.
    with pytest.raises(GoogleOAuthError):
        await store.submit_callback_url(
            f"{redirect_uri}?state={state}&code=auth-code-xyz",
            principal="admin",
        )

    cred_file = tmp_path / "oauth_data" / "credentials.json"
    assert cred_file.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(cred_file.stat().st_mode) == 0o600
    assert store._credential is not None
    assert store._credential.dpop_nonce is None

    # Force refresh -> hits use_dpop_nonce -> retries once -> persists rotated nonce.
    token2 = await store.get_valid_access_token(force_refresh=True)
    assert token2 == "access-2"
    assert store._credential.dpop_nonce == "refresh-nonce-2"
    assert store._credential.refresh_token == "refresh-1"

    # Reopen the file as a fresh plugin instance and refresh using the persisted key.
    await store.shutdown()
    store = GoogleOAuthStore(cred_file.parent)
    store.configure(client_id="my-client-id", client_secret="my-client-secret")
    store._http_client_factory = lambda: httpx.AsyncClient(transport=transport)
    assert store.get_public_status()["authenticated"]
    assert await store.get_valid_access_token() == token2

    # Force refresh again -> hits invalid_dpop_proof -> retries with Date skew.
    token3 = await store.get_valid_access_token(force_refresh=True)
    assert token3 == "access-3"
    assert store._credential.dpop_nonce == "refresh-nonce-3"

    logout_res = await store.revoke_and_logout()
    assert logout_res["logged_out"] is True
    assert logout_res["local_deleted"] is True
    assert logout_res["revoked_remotely"] is True
    assert not cred_file.exists()


@pytest.mark.asyncio
async def test_cancel_during_exchange_and_failed_delete_and_scope_validation(
    tmp_path: Path,
) -> None:
    store = GoogleOAuthStore(tmp_path / "cancel_data")
    # Missing required plan scope must fail before starting sign-in.
    store.configure(client_id="cid", client_secret="csec", scope="openid email")
    with pytest.raises(GoogleOAuthError, match="peruserquota"):
        await store.start_login("admin")

    store.configure(
        client_id="cid",
        client_secret="csec",
        scope=f"openid email {PLAN_SCOPE}",
        loopback_port=0,
    )

    exchange_started = asyncio.Event()
    allow_exchange_finish = asyncio.Event()

    async def slow_exchange(**kwargs: Any) -> OAuthCredential:
        exchange_started.set()
        await allow_exchange_finish.wait()
        key = ec.generate_private_key(ec.SECP256R1())
        return OAuthCredential(
            client_id="cid",
            account_id="sub-cancelled",
            email="cancelled@example.com",
            access_token="tok",
            refresh_token="ref",
            expires_at=time.time() + 3600,
            scope=f"openid {PLAN_SCOPE}",
            plan_scope_granted=True,
            dpop_jwk=_export_ec_jwk(key),
        )

    store._exchange_code = slow_exchange  # type: ignore[method-assign]

    started = await store.start_login("admin")
    state = parse_qs(urlparse(started["authorize_url"]).query)["state"][0]
    cb_url = f"{started['redirect_uri']}?state={state}&code=code-1"

    # Start manual callback exchange, then cancel before it finishes.
    task = asyncio.create_task(store.submit_callback_url(cb_url, principal="admin"))
    await exchange_started.wait()
    await store.cancel_login(principal="admin")
    allow_exchange_finish.set()

    with pytest.raises(GoogleOAuthError, match="cancelled or superseded"):
        await task
    assert store._credential is None

    # Failed disk unlink during logout must report local_deleted=False and NOT reload on status.
    key = ec.generate_private_key(ec.SECP256R1())
    cred = OAuthCredential(
        client_id="cid",
        account_id="sub-del",
        email="del@example.com",
        access_token="tok-del",
        refresh_token="ref-del",
        expires_at=time.time() + 3600,
        scope=f"openid {PLAN_SCOPE}",
        plan_scope_granted=True,
        dpop_jwk=_export_ec_jwk(key),
    )
    store._save_credential_to_disk(cred)
    store._credential = cred
    store._http_client_factory = lambda: httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200))
    )

    def failing_delete() -> None:
        raise PermissionError("disk read-only")

    store._delete_credential_from_disk = failing_delete  # type: ignore[method-assign]
    res = await store.revoke_and_logout()
    assert res["local_deleted"] is False
    assert res["logged_out"] is False
    status_after = store.get_public_status(principal="admin")
    assert status_after["authenticated"] is False


@pytest.mark.asyncio
async def test_concurrent_refresh_coalescing_and_logout_race(tmp_path: Path) -> None:
    store = GoogleOAuthStore(tmp_path / "race_data")
    store.configure(client_id="cid-1", client_secret="csec-1")

    key = ec.generate_private_key(ec.SECP256R1())
    store._credential = OAuthCredential(
        client_id="cid-1",
        account_id="sub-1",
        email="u@example.com",
        access_token="expired-token",
        refresh_token="ref-1",
        expires_at=time.time() - 10,
        scope=f"openid {PLAN_SCOPE}",
        plan_scope_granted=True,
        dpop_jwk=_export_ec_jwk(key),
    )

    refresh_started = asyncio.Event()
    allow_refresh_finish = asyncio.Event()
    refresh_count = 0

    async def fake_request_token(**kwargs: Any) -> dict[str, Any]:
        nonlocal refresh_count
        refresh_count += 1
        refresh_started.set()
        await allow_refresh_finish.wait()
        return {
            "access_token": f"fresh-{refresh_count}",
            "expires_at": time.time() + 3600,
            "refresh_token": None,
            "refresh_expires_at": None,
            "scope": f"openid {PLAN_SCOPE}",
            "id_token": None,
            "dpop_nonce": "n-1",
        }

    store._request_token = fake_request_token  # type: ignore[method-assign]

    t1 = asyncio.create_task(
        store.get_valid_access_token(force_refresh=True, failed_token="expired-token")
    )
    t2 = asyncio.create_task(
        store.get_valid_access_token(force_refresh=True, failed_token="expired-token")
    )
    await refresh_started.wait()
    allow_refresh_finish.set()
    r1, r2 = await asyncio.gather(t1, t2)
    assert r1 == "fresh-1"
    assert r2 == "fresh-1"
    assert refresh_count == 1

    # Logout happens while refresh is in flight -> refresh must NOT restore credential.
    refresh_started.clear()
    allow_refresh_finish.clear()
    store._http_client_factory = lambda: httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200))
    )
    t3 = asyncio.create_task(store.get_valid_access_token(force_refresh=True))
    await refresh_started.wait()
    await store.revoke_and_logout()
    allow_refresh_finish.set()
    with pytest.raises(GoogleOAuthError, match="changed while refreshing"):
        await t3
    assert store._credential is None


def test_default_inference_headers_match_opencode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        provider_module, "_RUNTIME_STATE", provider_module.PluginRuntimeState()
    )
    provider = GoogleOAuthProvider(
        {"id": "p-opencode", "type": PROVIDER_TYPE_NAME, "model": "gemini-4-hydrogen"},
        {},
    )
    headers = provider.build_inference_headers("tok-opencode")
    lower = {k.lower(): v for k, v in headers.items()}
    assert lower["user-agent"] == "opencode/2.4.3"
    assert lower["authorization"] == "Bearer tok-opencode"
    assert lower["content-type"] == "application/json"
    # OpenCode sends no x-goog-api-client and no Api-Revision on this endpoint.
    assert "x-goog-api-client" not in lower
    assert "api-revision" not in lower

    schema_path = Path(__file__).resolve().parents[1] / "_conf_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["custom_headers"]["default"] == {"User-Agent": DEFAULT_USER_AGENT}
    assert schema["advanced"]["items"]["api_revision"]["default"] == ""


def test_api_base_validation_inheritance_and_layered_header_overrides() -> None:
    assert (
        normalize_and_validate_api_base("https://generativelanguage.googleapis.com")
        == "https://generativelanguage.googleapis.com/v1beta"
    )
    for bad in (
        "http://generativelanguage.googleapis.com/v1beta",
        "https://evil.example.com/v1beta",
        "https://user:pass@generativelanguage.googleapis.com/v1beta",
        "https://generativelanguage.googleapis.com:8443/v1beta",
        "https://generativelanguage.googleapis.com/v1beta?foo=bar",
    ):
        with pytest.raises(ValueError):
            normalize_and_validate_api_base(bad)

    state = get_runtime_state()
    state.api_base = "https://generativelanguage.googleapis.com/v1alpha"
    state.timeout = 420
    state.api_revision = "2026-05-20"
    state.custom_headers = {
        "User-Agent": "plugin-agent/1.0",
        "X-Plugin": "p1",
        "x-goog-api-key": "must-strip",
        "DPoP": "must-strip",
    }
    state.provider_manager = SimpleNamespace(
        provider_sources_config=[
            {
                "id": "src-1",
                "custom_headers": {
                    "user-agent": "source-agent/2.0",
                    "X-Source": "s1",
                },
            }
        ],
        providers_config=[
            {
                "id": "src-1/gemini-4-hydrogen",
                "provider_source_id": "src-1",
                "custom_headers": {
                    "X-Model": "m1",
                    "Api-Revision": "2026-09-01",
                    "Authorization": "Bearer spoofed",
                },
            }
        ],
    )

    provider = GoogleOAuthProvider(
        {
            "id": "src-1/gemini-4-hydrogen",
            "provider_source_id": "src-1",
            "type": PROVIDER_TYPE_NAME,
            "model": "gemini-4-hydrogen",
            "api_base": "",
            "timeout": 0,
            "custom_headers": {"X-Model": "m1"},
        },
        {},
    )
    # Empty api_base / 0 timeout inherit plugin advanced settings.
    assert provider._resolve_api_base() == "https://generativelanguage.googleapis.com/v1alpha"
    assert provider._resolve_timeout() == 420.0

    headers = provider.build_inference_headers("real-oauth-token")
    lower_keys = {k.lower(): v for k, v in headers.items()}
    assert lower_keys["authorization"] == "Bearer real-oauth-token"
    assert lower_keys["content-type"] == "application/json"
    assert lower_keys["user-agent"] == "source-agent/2.0"
    assert lower_keys["api-revision"] == "2026-09-01"
    assert lower_keys["x-plugin"] == "p1"
    assert lower_keys["x-source"] == "s1"
    assert lower_keys["x-model"] == "m1"
    assert "x-goog-api-key" not in lower_keys
    assert "dpop" not in lower_keys

    # Clearing User-Agent via empty string omits User-Agent from prepared httpx.Request.
    state.custom_headers = {"User-Agent": ""}
    state.provider_manager = None
    state.api_base = "https://generativelanguage.googleapis.com/v1beta"
    provider2 = GoogleOAuthProvider(
        {"id": "p2", "type": PROVIDER_TYPE_NAME, "model": "gemini-4-hydrogen"}, {}
    )
    h2 = provider2.build_inference_headers("tok-2")
    req = provider2._get_http_client().build_request(
        "POST",
        "https://generativelanguage.googleapis.com/v1beta/interactions:createPerUserQuota",
        headers=h2,
    )
    assert "user-agent" not in {k.lower() for k in req.headers}


@pytest.mark.asyncio
async def test_fragmented_sse_schema_refs_context_immutability_and_retries(
    tmp_path: Path,
    usage_db: SQLiteDatabase,
) -> None:
    store = GoogleOAuthStore(tmp_path / "stream_data")
    store.configure(client_id="cid-s", client_secret="csec-s")

    tokens = ["stale-token", "fresh-token"]
    refresh_called = 0

    async def fake_get_token(
        *, force_refresh: bool = False, failed_token: str | None = None
    ) -> str:
        nonlocal refresh_called
        if force_refresh:
            refresh_called += 1
            return tokens[1]
        return tokens[0]

    store.get_valid_access_token = fake_get_token  # type: ignore[method-assign]

    state = get_runtime_state()
    state.oauth_store = store
    state.active = True
    state.custom_headers = {"User-Agent": "custom-test/1.0"}
    state.provider_manager = None
    state.api_revision = "2026-05-20"
    state.api_base = "https://generativelanguage.googleapis.com/v1beta"

    captured_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    class FragmentedStream(httpx.AsyncByteStream):
        """Yields SSE chunks with CRLF split right across chunk boundaries."""

        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks

        async def __aiter__(self):
            for c in self._chunks:
                yield c

    # Split \r\n across chunk boundary + multi-line data frame.
    fragmented_chunks = [
        b'data: {"event_type":"step.start","step":{"type":"thought","signature":"sig-xyz"}}\r',
        b'\n\r\ndata: {"event_type":"step.delta","delta":{"type":"thought","text":"thinking..."}}\r\n\r\n',
        b'data: {"event_type":"step.start",\r\ndata: "step":{"type":"model_output","content":[{"type":"text","text":"Hello "}]}}\r\n\r\n',
        b'data: {"event_type":"step.delta","delta":{"type":"text","text":"world"}}\r\n\r\n',
        b'data: {"event_type":"step.start","step":{"type":"function_call","id":"call_1","name":"lookup","arguments":{}}}\r\n\r\n',
        b'data: {"event_type":"step.delta","delta":{"type":"arguments_delta","arguments":"{\\"filter\\":{\\"city\\":\\"Tokyo\\"}}"}}\r\n\r\n',
        b'data: {"event_type":"step.stop"}\r\n\r\n',
        b'data: {"event_type":"interaction.completed","interaction":{"status":"completed","usage":{"total_input_tokens":100,"total_cached_tokens":20,"total_output_tokens":15,"total_thought_tokens":5,"total_tool_use_tokens":10}}}\r\n\r\n',
    ]

    def transport_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(
            (str(request.url), dict(request.headers), json.loads(request.content))
        )
        if request.headers.get("authorization") == "Bearer stale-token":
            return httpx.Response(401, text="token expired")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=FragmentedStream(fragmented_chunks),
        )

    provider = GoogleOAuthProvider(
        {
            "id": "google_oauth/gemini-4-hydrogen",
            "type": PROVIDER_TYPE_NAME,
            "model": "gemini-4-hydrogen",
            "custom_extra_body": {"reasoning_effort": "minimal"},
        },
        {},
    )
    provider._http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(transport_handler), follow_redirects=False
    )

    # Caller dict with _no_save must NOT be mutated; foreign JSON reasoning_signature
    # and orphan tool result must be skipped; local $ref and typed additionalProperties preserved.
    caller_msg = {"role": "user", "content": "Check weather", "_no_save": True}
    history = [
        caller_msg,
        {
            "role": "assistant",
            "content": [
                {
                    "type": "think",
                    "think": "foreign",
                    "encrypted": '{"type":"openai_responses","items":[]}',
                },
                {"type": "text", "text": "Checking..."},
            ],
        },
        {"role": "tool", "tool_call_id": "orphan_id", "content": "ignored"},
    ]
    prior_tcr = ToolCallsResult(
        tool_calls_info=AssistantMessageSegment(
            content=[ThinkPart(think="prior thought", encrypted="prior-sig")],
            tool_calls=[
                ToolCall(
                    id="prev_call",
                    function=ToolCall.FunctionBody(
                        name="lookup", arguments='{"filter":{"city":"Osaka"}}'
                    ),
                    extra_content={"google": {"thought_signature": "prior-sig"}},
                )
            ],
        ),
        tool_calls_result=[
            ToolCallMessageSegment(role="tool", tool_call_id="prev_call", content="20C")
        ],
    )
    toolset = ToolSet(
        [
            FunctionTool(
                name="lookup",
                description="Fetch weather",
                parameters={
                    "type": "object",
                    "$defs": {
                        "CityFilter": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "additionalProperties": False,
                        }
                    },
                    "properties": {
                        "filter": {"$ref": "#/$defs/CityFilter"},
                        "labels": {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                        },
                    },
                },
            )
        ]
    )

    # request_max_retries=1 must NOT issue a second POST on 401.
    with pytest.raises(GoogleInteractionsError) as exc_info:
        await provider.text_chat(contexts=history, request_max_retries=1)
    assert exc_info.value.status_code == 401
    assert len(captured_requests) == 1
    assert caller_msg["_no_save"] is True

    captured_requests.clear()
    chunks = []
    async for resp in provider.text_chat_stream(
        contexts=history,
        tool_calls_result=prior_tcr,
        func_tool=toolset,
        system_prompt="Be concise.",
        conversation_id="conv-retry",
        tool_choice="required",
        request_max_retries=2,
    ):
        chunks.append(resp)

    assert refresh_called == 1
    assert len(captured_requests) == 2
    req_url, req_headers, req_body = captured_requests[1]
    assert (
        req_url
        == "https://generativelanguage.googleapis.com/v1beta/interactions:createPerUserQuota"
    )
    assert req_headers["authorization"] == "Bearer fresh-token"
    assert req_body["generation_config"]["thinking_level"] == "low"
    tool_params = req_body["tools"][0]["parameters"]
    assert "$defs" not in tool_params
    assert tool_params["properties"]["filter"]["properties"]["city"] == {"type": "string"}
    assert tool_params["properties"]["labels"]["additionalProperties"] == {"type": "string"}
    # Foreign OpenAI JSON signature skipped; only Google prior-sig emitted.
    thought_steps = [s for s in req_body["input"] if s["type"] == "thought"]
    assert [s["signature"] for s in thought_steps] == ["prior-sig"]
    # Orphan tool result dropped; real tool result retained.
    func_results = [s for s in req_body["input"] if s["type"] == "function_result"]
    assert len(func_results) == 1
    assert func_results[0]["call_id"] == "prev_call"

    final = [c for c in chunks if not c.is_chunk][0]
    assert final.role == "tool"
    assert final.completion_text == "Hello world"
    assert final.tools_call_args == [{"filter": {"city": "Tokyo"}}]
    assert final.usage is not None
    assert final.usage.output == 20
    # context_token_usage excludes hidden thought tokens (100 + 10 + 15 = 125).
    assert final.context_token_usage == 125

    await usage_db.chat_usage_writer.flush()
    async with usage_db.get_db() as session:
        rows = (
            (
                await session.execute(
                    select(ChatRequestStat).order_by(ChatRequestStat.id)
                )
            )
            .scalars()
            .all()
        )
    assert [(row.status, row.token_output) for row in rows] == [
        ("error", None),
        ("error", None),
        ("completed", 20),
    ]
    assert rows[-1].conversation_id == "conv-retry"
    assert rows[-1].provider_id == "google_oauth/gemini-4-hydrogen"
    assert rows[-1].provider_model == "gemini-4-hydrogen"
    stats = await StatService(usage_db, MagicMock(), {}).get_provider_token_stats(1)
    assert stats["range_total_calls"] == 3
    assert stats["range_total_tokens"] == 130
    assert stats["range_cache_hit_rate"] == pytest.approx(20 / 110)

    # Non-object tool arguments must fail.
    provider._http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                content=(
                    b'data: {"event_type":"step.start","step":{"type":"function_call","id":"c1","name":"lookup","arguments":{}}}\n\n'
                    b'data: {"event_type":"step.delta","delta":{"type":"arguments_delta","arguments":"[1,2,3]"}}\n\n'
                    b'data: {"event_type":"interaction.completed","interaction":{"status":"completed"}}\n\n'
                ),
            )
        )
    )
    with pytest.raises(GoogleInteractionsError, match="JSON object"):
        await provider.text_chat(prompt="hi", request_max_retries=1)

    # Incomplete status must suppress tool dispatch and raise EmptyModelOutputError if no text.
    provider._http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                content=(
                    b'data: {"event_type":"step.start","step":{"type":"function_call","id":"c1","name":"lookup","arguments":{"a":1}}}\n\n'
                    b'data: {"event_type":"interaction.completed","interaction":{"status":"incomplete"}}\n\n'
                ),
            )
        )
    )
    with pytest.raises(EmptyModelOutputError):
        await provider.text_chat(prompt="hi", request_max_retries=1)

    await provider.terminate()


@pytest.mark.asyncio
async def test_usage_on_stream_close_and_completion(
    tmp_path: Path,
    usage_db: SQLiteDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = GoogleOAuthStore(tmp_path)
    monkeypatch.setattr(
        store, "get_valid_access_token", AsyncMock(return_value="token")
    )
    monkeypatch.setattr(
        provider_module,
        "_RUNTIME_STATE",
        provider_module.PluginRuntimeState(active=True, oauth_store=store),
    )
    events = [
        {"event_type": "step.delta", "delta": {"type": "text", "text": "first"}},
        {
            "event_type": "step.stop",
            "usage": {"total_input_tokens": 5, "total_cached_tokens": 2},
        },
        {"event_type": "step.delta", "delta": {"type": "text", "text": "second"}},
        {"event_type": "interaction.completed", "interaction": {"status": "completed"}},
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=body))
    provider = GoogleOAuthProvider({"id": "stream-test", "model": "gemini-test"}, {})
    async with httpx.AsyncClient(transport=transport) as client:
        provider._http_client = client
        async with aclosing(provider.text_chat_stream(prompt="test")) as stream:
            assert (await anext(stream)).completion_text == "first"
            assert (await anext(stream)).completion_text == "second"

        async with aclosing(provider.text_chat_stream(prompt="test")) as stream:
            async for item in stream:
                if not item.is_chunk:
                    assert item.usage is not None and item.usage.total == 5
                    break
            # The completed record must exist before the caller closes the generator.
            await usage_db.chat_usage_writer.flush()
            async with usage_db.get_db() as session:
                rows = (
                    (
                        await session.execute(
                            select(ChatRequestStat).order_by(ChatRequestStat.id)
                        )
                    )
                    .scalars()
                    .all()
                )
            assert [
                (r.status, r.token_input_other, r.token_input_cached) for r in rows
            ] == [
                ("aborted", 3, 2),
                ("completed", 3, 2),
            ]
            assert all(r.time_to_first_token is not None for r in rows)

        monkeypatch.setattr(provider_module, "chat_request", None)
        response = await provider.text_chat(prompt="older AstrBot")
        assert response.usage is not None and response.usage.total == 5


@pytest.mark.asyncio
async def test_web_api_principal_isolation_and_foreign_collision_rollback(
    tmp_path: Path,
) -> None:
    unregister_google_oauth_provider()

    terminated_ids: list[str] = []

    class ForeignProvider:
        def __init__(self) -> None:
            self.provider_config = {"type": PROVIDER_TYPE_NAME}

    class FakeProviderManager:
        def __init__(self) -> None:
            self._mcp_init_task = object()
            self.provider_sources_config = [
                {
                    "id": "google_oauth",
                    "type": PROVIDER_TYPE_NAME,
                    "provider_type": "chat_completion",
                }
            ]
            self.providers_config = [
                {
                    "id": "google_oauth/gemini-4-hydrogen",
                    "provider_source_id": "google_oauth",
                    "model": "gemini-4-hydrogen",
                    "enable": True,
                }
            ]
            self.inst_map: dict[str, Any] = {}

        def get_merged_provider_config(self, cfg: dict[str, Any]) -> dict[str, Any]:
            src = self.provider_sources_config[0]
            merged = {**src, **cfg}
            merged["id"] = cfg["id"]
            return merged

        async def load_provider(self, cfg: dict[str, Any]) -> None:
            merged = self.get_merged_provider_config(cfg)
            self.inst_map[merged["id"]] = GoogleOAuthProvider(merged, {})

        async def terminate_provider(self, pid: str) -> None:
            terminated_ids.append(pid)
            inst = self.inst_map.pop(pid, None)
            if inst is not None and hasattr(inst, "terminate"):
                await inst.terminate()

    class FakeContext:
        def __init__(self, pm: FakeProviderManager) -> None:
            self.provider_manager = pm
            self.registered_web_apis: list[tuple[str, Any, list[str], str]] = []

        def register_web_api(
            self, route: str, handler: Any, methods: list[str], desc: str
        ) -> None:
            self.registered_web_apis.append((route, handler, methods, desc))

    # 1. Collision with an already-running foreign adapter must NOT tear down foreign state.
    foreign_tmpl = {"type": PROVIDER_TYPE_NAME, "id": "foreign"}
    foreign_meta = ProviderMetaData(
        id="default",
        model=None,
        type=PROVIDER_TYPE_NAME,
        desc="foreign",
        provider_type=ProviderType.CHAT_COMPLETION,
        cls_type=ForeignProvider,
        default_config_tmpl=foreign_tmpl,
    )
    provider_cls_map[PROVIDER_TYPE_NAME] = foreign_meta
    provider_registry.append(foreign_meta)
    tmpl_map = CONFIG_METADATA_2["provider_group"]["metadata"]["provider"][
        "config_template"
    ]
    tmpl_map[PROVIDER_TYPE_NAME] = foreign_tmpl

    pm = FakeProviderManager()
    pm.inst_map["foreign/1"] = ForeignProvider()
    ctx = FakeContext(pm)
    colliding_plugin = GoogleOAuthPlugin(ctx, {"client_id": "cid", "client_secret": "csec"})  # type: ignore[arg-type]
    colliding_plugin._resolve_data_dir = lambda: tmp_path / "collide"  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="already registered"):
        await colliding_plugin.initialize()

    assert provider_cls_map[PROVIDER_TYPE_NAME] is foreign_meta
    assert tmpl_map[PROVIDER_TYPE_NAME] is foreign_tmpl
    assert "foreign/1" in pm.inst_map
    assert terminated_ids == []

    # Clean up foreign test fixture.
    del provider_cls_map[PROVIDER_TYPE_NAME]
    provider_registry.remove(foreign_meta)
    del tmpl_map[PROVIDER_TYPE_NAME]
    pm.inst_map.clear()

    # 2. Normal activation + real PluginRequest binding checks.
    plugin = GoogleOAuthPlugin(
        ctx,  # type: ignore[arg-type]
        {
            "client_id": "test-cid",
            "client_secret": "test-csec",
            "advanced": {"loopback_port": 0},
        },
    )
    plugin._resolve_data_dir = lambda: tmp_path / PLUGIN_NAME  # type: ignore[method-assign]
    await plugin.initialize()

    # API key principal must be rejected.
    with bind_request_context(_make_plugin_request(username="api_key:key_123", method="GET")):
        res = await plugin._api_status()
        assert res["status"] == "error"
        assert "API keys" in res["message"]

    # Alice starts login; Bob cannot see authorize_url or cancel Alice's attempt.
    with bind_request_context(_make_plugin_request(username="alice", method="POST")):
        start_res = await plugin._api_start()
        assert start_res["status"] == "ok"
        assert start_res["data"]["attempt"]["authorize_url"]

    with bind_request_context(_make_plugin_request(username="bob", method="GET")):
        bob_status = await plugin._api_status()
        assert bob_status["status"] == "ok"
        assert bob_status["data"]["attempt"] is None

    with bind_request_context(_make_plugin_request(username="bob", method="POST")):
        bob_cancel = await plugin._api_cancel()
        assert bob_cancel["status"] == "error"

    # Malformed port in callback URL returns clean error envelope (not unhandled ValueError).
    with bind_request_context(
        _make_plugin_request(
            username="alice",
            method="POST",
            json_body={"callback_url": "http://127.0.0.1:notaport/oauth2callback?state=x&code=y"},
        )
    ):
        bad_cb = await plugin._api_callback()
        assert bad_cb["status"] == "error"
        assert bad_cb["data"]["error_code"] == "invalid_callback"

    # Test endpoint binds JSON body cleanly (returns not_authenticated error, not AttributeError).
    with bind_request_context(
        _make_plugin_request(
            username="alice",
            method="POST",
            json_body={"model": "gemini-4-hydrogen"},
        )
    ):
        test_res = await plugin._api_test()
        assert test_res["status"] == "error"
        assert "not connected" in test_res["message"]

    # Clean teardown removes owned metadata, cached template, routes, and live instances.
    tmpl_map[PROVIDER_TYPE_NAME] = provider_cls_map[
        PROVIDER_TYPE_NAME
    ].default_config_tmpl
    await plugin.terminate()
    assert PROVIDER_TYPE_NAME not in provider_cls_map
    assert PROVIDER_TYPE_NAME not in tmpl_map
    assert ctx.registered_web_apis == []
    assert terminated_ids == ["google_oauth/gemini-4-hydrogen"]


@pytest.mark.asyncio
async def test_deterministic_tool_and_payload_serialization_for_prompt_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    usage_db: SQLiteDatabase,
) -> None:
    store = GoogleOAuthStore(tmp_path)
    monkeypatch.setattr(
        store, "get_valid_access_token", AsyncMock(return_value="tok-cache")
    )
    monkeypatch.setattr(
        provider_module,
        "_RUNTIME_STATE",
        provider_module.PluginRuntimeState(active=True, oauth_store=store),
    )
    captured: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request.content)
        return httpx.Response(
            200,
            content=(
                b'data: {"event_type":"step.start","step":{"type":"model_output","content":[{"type":"text","text":"ok"}]}}\n\n'
                b'data: {"event_type":"interaction.completed","interaction":{"status":"completed","usage":{"total_input_tokens":50,"total_cached_tokens":40}}}\n\n'
            ),
        )

    weather = FunctionTool(
        name="weather",
        description="Fetch weather",
        parameters={
            "type": "object",
            "properties": {
                "units": {"type": "string", "enum": ["metric", "imperial"]},
                "city": {"type": "string"},
            },
            "required": ["units", "city"],
        },
    )
    search = FunctionTool(
        name="search", description="Search", parameters={"type": "object"}
    )
    reordered = deepcopy(weather)
    params = reordered.parameters
    params["properties"] = dict(reversed(params["properties"].items()))
    params["required"].reverse()

    provider = GoogleOAuthProvider({"id": "p-cache", "type": PROVIDER_TYPE_NAME}, {})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider._http_client = client
        for tools, arguments in (
            ([weather, search], {"values": ["z", "a"], 2: "two"}),
            ([search, reordered], '{"2":"two","values":["z","a"]}'),
        ):
            history = [
                {"role": "user", "content": "check"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "search", "arguments": arguments},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
            ]
            result = await provider.text_chat(
                contexts=history, func_tool=ToolSet(tools)
            )
            assert result.usage is not None and result.usage.input_cached == 40

        await usage_db.chat_usage_writer.flush()
        stats = await StatService(usage_db, MagicMock(), {}).get_provider_token_stats(1)
        assert stats["range_total_calls"] == 2
        assert stats["range_total_tokens"] == 100
        assert stats["range_cache_hit_rate"] == pytest.approx(0.8)

        provider.provider_config["custom_extra_body"] = {"temperature": float("nan")}
        with pytest.raises(ValueError, match="JSON"):
            await provider.text_chat(prompt="invalid temperature")

    assert len(captured) == 2
    assert captured[0] == captured[1]
    body = json.loads(captured[0])
    assert [tool["name"] for tool in body["tools"]] == ["search", "weather"]
    schema = body["tools"][1]["parameters"]
    assert schema["required"] == ["city", "units"]
    assert schema["properties"]["units"]["enum"] == ["metric", "imperial"]
    assert weather.parameters["required"] == ["units", "city"]
    assert [step["type"] for step in body["input"]] == [
        "user_input",
        "function_call",
        "function_result",
    ]
    assert body["input"][1]["arguments"] == {"2": "two", "values": ["z", "a"]}
