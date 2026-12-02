"""Google OAuth 2.0 (PKCE + OIDC + DPoP) credential store and loopback flow."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import json
import os
import secrets
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

from astrbot.api import logger

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_REVOKE_URL = "https://oauth2.googleapis.com/revoke"
PLAN_SCOPE = "https://www.googleapis.com/auth/generative-language.peruserquota"
DEFAULT_SCOPE = f"openid email profile {PLAN_SCOPE}"
DEFAULT_LOOPBACK_PORT = 8787
SIGN_IN_TIMEOUT_SECONDS = 600
TOKEN_TIMEOUT_SECONDS = 30.0
TOKEN_REFRESH_BUFFER_SECONDS = 60
ALLOWED_ISSUERS = frozenset({"https://accounts.google.com", "accounts.google.com"})


class GoogleOAuthError(RuntimeError):
    """Error raised during Google OAuth authorization, refresh, or revocation."""

    def __init__(self, message: str, *, code: str = "oauth_error") -> None:
        super().__init__(message)
        self.code = code


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def _export_ec_jwk(private_key: ec.EllipticCurvePrivateKey) -> dict[str, str]:
    numbers = private_key.private_numbers()
    pub = numbers.public_numbers
    return {
        "kty": "EC",
        "crv": "P-256",
        "x": _b64url_encode(pub.x.to_bytes(32, "big")),
        "y": _b64url_encode(pub.y.to_bytes(32, "big")),
        "d": _b64url_encode(numbers.private_value.to_bytes(32, "big")),
    }


def _load_ec_jwk(jwk: dict[str, Any]) -> ec.EllipticCurvePrivateKey:
    if jwk.get("kty") != "EC" or jwk.get("crv") != "P-256":
        raise GoogleOAuthError(
            "Invalid stored DPoP key material.", code="invalid_grant"
        )
    try:
        x = int.from_bytes(_b64url_decode(str(jwk["x"])), "big")
        y = int.from_bytes(_b64url_decode(str(jwk["y"])), "big")
        d = int.from_bytes(_b64url_decode(str(jwk["d"])), "big")
        pub_numbers = ec.EllipticCurvePublicNumbers(x, y, ec.SECP256R1())
        return ec.EllipticCurvePrivateNumbers(d, pub_numbers).private_key()
    except Exception as exc:
        raise GoogleOAuthError(
            "Failed to reconstruct DPoP private key.", code="invalid_grant"
        ) from exc


def build_dpop_proof(
    private_key: ec.EllipticCurvePrivateKey,
    *,
    jti: str,
    htu: str = GOOGLE_TOKEN_URL,
    htm: str = "POST",
    nonce: str | None = None,
    clock_skew_seconds: float = 0.0,
) -> str:
    """Create an RFC 9449 DPoP ES256 proof JWT with raw IEEE-P1363 R||S signature.

    Args:
        private_key: P-256 EC private key bound to the OAuth session.
        jti: Unique JWT ID (SHA-256 of auth code on exchange, random on refresh).
        htu: Target HTTP URI without query or fragment.
        htm: Target HTTP method.
        nonce: Optional server-issued DPoP-Nonce for refresh requests.
        clock_skew_seconds: Clock offset derived from server Date header.

    Returns:
        Compact serialized DPoP JWT string.
    """
    pub = private_key.public_key().public_numbers()
    header = {
        "typ": "dpop+jwt",
        "alg": "ES256",
        "jwk": {
            "kty": "EC",
            "crv": "P-256",
            "x": _b64url_encode(pub.x.to_bytes(32, "big")),
            "y": _b64url_encode(pub.y.to_bytes(32, "big")),
        },
    }
    payload: dict[str, Any] = {
        "jti": jti,
        "htm": htm,
        "htu": htu,
        "iat": int(time.time() + clock_skew_seconds),
    }
    if nonce:
        payload["nonce"] = nonce

    header_b64 = _b64url_encode(
        json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    payload_b64 = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    der_sig = private_key.sign(signing_input, ec.ECDSA(hashes.SHA256()))
    r, s = decode_dss_signature(der_sig)
    raw_sig = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    return f"{header_b64}.{payload_b64}.{_b64url_encode(raw_sig)}"


def generate_pkce_pair() -> tuple[str, str]:
    """Generate a PKCE S256 (verifier, challenge) pair.

    Returns:
        Tuple of (code_verifier, code_challenge).
    """
    verifier = _b64url_encode(secrets.token_bytes(32))
    challenge = _b64url_encode(hashlib.sha256(verifier.encode("ascii")).digest())
    return verifier, challenge


def validate_id_token_claims(
    id_token: str | None,
    *,
    expected_client_id: str,
    expected_nonce: str,
    now: float | None = None,
) -> tuple[str, str | None]:
    """Validate OIDC ID token claims received directly over TLS from Google's token endpoint.

    Args:
        id_token: Compact JWT returned in the token response.
        expected_client_id: OAuth client ID expected in aud/azp.
        expected_nonce: Nonce sent in the authorization request.
        now: Optional epoch seconds override for deterministic tests.

    Returns:
        Tuple of (sub, email).

    Raises:
        GoogleOAuthError: If the ID token is malformed or fails claim checks.
    """
    if not id_token or id_token.count(".") != 2:
        raise GoogleOAuthError(
            "Google token response did not include a valid ID token.",
            code="grant_rejected",
        )
    try:
        claims = json.loads(_b64url_decode(id_token.split(".")[1]).decode("utf-8"))
    except Exception as exc:
        raise GoogleOAuthError(
            "Failed to decode Google ID token payload.", code="grant_rejected"
        ) from exc

    if not isinstance(claims, dict):
        raise GoogleOAuthError("Invalid Google ID token claims.", code="grant_rejected")

    sub = claims.get("sub")
    iss = claims.get("iss")
    aud = claims.get("aud")
    azp = claims.get("azp")
    nonce = claims.get("nonce")
    exp = claims.get("exp")
    current_time = time.time() if now is None else now

    aud_ok = aud == expected_client_id or (
        isinstance(aud, list)
        and expected_client_id in aud
        and azp == expected_client_id
    )
    if (
        not isinstance(sub, str)
        or not sub.strip()
        or str(iss) not in ALLOWED_ISSUERS
        or not aud_ok
        or nonce != expected_nonce
        or not isinstance(exp, (int, float))
        or float(exp) < current_time - 60.0
    ):
        raise GoogleOAuthError(
            "Google returned an ID token that does not match this sign-in attempt.",
            code="grant_rejected",
        )

    email = claims.get("email")
    return sub.strip(), (
        email.strip() if isinstance(email, str) and email.strip() else None
    )


def _validate_configured_scope(scope: str) -> str:
    tokens = [part for part in scope.split() if part]
    if "openid" not in tokens or PLAN_SCOPE not in tokens:
        raise GoogleOAuthError(
            f"OAuth scope must include both 'openid' and '{PLAN_SCOPE}'.",
            code="invalid_scope",
        )
    return " ".join(tokens)


@dataclass
class OAuthCredential:
    """Persisted Google OAuth credential bound to a single P-256 DPoP key."""

    client_id: str
    account_id: str
    email: str | None
    access_token: str
    refresh_token: str
    expires_at: float
    scope: str
    plan_scope_granted: bool
    dpop_jwk: dict[str, str]
    dpop_nonce: str | None = None
    refresh_expires_at: float | None = None
    updated_at: float = 0.0
    last_inference_tested_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "client_id": self.client_id,
            "account_id": self.account_id,
            "email": self.email,
            "access_token": self.access_token,
            "refresh_token": self.refresh_token,
            "expires_at": self.expires_at,
            "scope": self.scope,
            "plan_scope_granted": self.plan_scope_granted,
            "dpop_jwk": self.dpop_jwk,
            "dpop_nonce": self.dpop_nonce,
            "refresh_expires_at": self.refresh_expires_at,
            "updated_at": self.updated_at,
            "last_inference_tested_at": self.last_inference_tested_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OAuthCredential:
        return cls(
            client_id=str(data["client_id"]),
            account_id=str(data["account_id"]),
            email=data.get("email") if isinstance(data.get("email"), str) else None,
            access_token=str(data["access_token"]),
            refresh_token=str(data["refresh_token"]),
            expires_at=float(data["expires_at"]),
            scope=str(data.get("scope", "")),
            plan_scope_granted=bool(data.get("plan_scope_granted", False)),
            dpop_jwk=dict(data["dpop_jwk"]),
            dpop_nonce=(
                str(data["dpop_nonce"])
                if isinstance(data.get("dpop_nonce"), str) and data["dpop_nonce"]
                else None
            ),
            refresh_expires_at=(
                float(data["refresh_expires_at"])
                if data.get("refresh_expires_at") is not None
                else None
            ),
            updated_at=float(data.get("updated_at", 0.0)),
            last_inference_tested_at=(
                float(data["last_inference_tested_at"])
                if data.get("last_inference_tested_at") is not None
                else None
            ),
        )


@dataclass
class LoginAttempt:
    """Single-use OAuth authorization transaction shared by loopback and manual paste."""

    attempt_id: str
    principal: str
    client_id: str
    scope: str
    redirect_uri: str
    verifier: str
    state: str
    nonce: str
    authorize_url: str
    created_at: float
    expires_at: float
    loopback_listening: bool
    status: str = "pending"
    error: str | None = None
    claimed: bool = False
    server: asyncio.AbstractServer | None = None
    expiry_task: asyncio.Task[None] | None = None


class GoogleOAuthStore:
    """Plugin-scoped OAuth manager owning credentials, refresh lock, and login attempts."""

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._cred_path = data_dir / "credentials.json"
        self._lock = asyncio.Lock()
        self._refresh_lock = asyncio.Lock()
        self._generation = 0
        self._credential: OAuthCredential | None = None
        self._disk_loaded = False
        self._attempt: LoginAttempt | None = None
        self._client_id = ""
        self._client_secret = ""
        self._scope = DEFAULT_SCOPE
        self._loopback_port = DEFAULT_LOOPBACK_PORT
        self._proxy = ""
        self._http_client_factory = self._default_http_client

    def configure(
        self,
        *,
        client_id: str,
        client_secret: str,
        scope: str = DEFAULT_SCOPE,
        loopback_port: int = DEFAULT_LOOPBACK_PORT,
        proxy: str = "",
        data_dir: Path | None = None,
    ) -> None:
        """Update runtime OAuth settings and invalidate pending attempts if client_id changed.

        Args:
            client_id: Configured Google OAuth client ID.
            client_secret: Configured Google OAuth client secret.
            scope: Space-separated OAuth scope string.
            loopback_port: Preferred localhost callback port (0 for ephemeral).
            proxy: Optional HTTP proxy URL.
            data_dir: Optional updated plugin data directory.
        """
        new_client_id = (
            client_id.strip() or os.getenv("GOOGLE_OAUTH_CLIENT_ID", "").strip()
        )
        new_client_secret = (
            client_secret.strip() or os.getenv("GOOGLE_OAUTH_CLIENT_SECRET", "").strip()
        )
        old_client_id = self._client_id
        self._client_id = new_client_id
        self._client_secret = new_client_secret
        self._scope = scope.strip() or DEFAULT_SCOPE
        self._loopback_port = (
            int(loopback_port)
            if int(loopback_port) == 0 or 1024 <= int(loopback_port) <= 65535
            else DEFAULT_LOOPBACK_PORT
        )
        self._proxy = proxy.strip()

        if data_dir is not None and data_dir != self._data_dir:
            self._data_dir = data_dir
            self._cred_path = data_dir / "credentials.json"
            self._credential = None
            self._disk_loaded = False

        if not self._disk_loaded:
            self._load_credential_from_disk()

        if old_client_id and old_client_id != new_client_id:
            self._generation += 1
            if self._attempt is not None:
                self._attempt.status = "cancelled"
                self._attempt.error = (
                    "OAuth Client ID changed; please start sign-in again."
                )
                self._attempt.claimed = True
                if self._attempt.server is not None:
                    self._attempt.server.close()
                    self._attempt.server = None
                if self._attempt.expiry_task is not None:
                    self._attempt.expiry_task.cancel()
                    self._attempt.expiry_task = None

    @property
    def client_id(self) -> str:
        return self._client_id

    @property
    def client_secret_configured(self) -> bool:
        return bool(self._client_secret)

    def _default_http_client(self) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(TOKEN_TIMEOUT_SECONDS),
            "follow_redirects": False,
        }
        if self._proxy:
            kwargs["proxy"] = self._proxy
            kwargs["trust_env"] = False
        else:
            kwargs["trust_env"] = True
        return httpx.AsyncClient(**kwargs)

    def _assert_safe_storage_paths(self, *, create: bool) -> None:
        if self._data_dir.is_symlink():
            raise GoogleOAuthError(
                "Refusing to access symlinked plugin data directory.",
                code="storage_error",
            )
        if create:
            self._data_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self._data_dir, 0o700)
            except OSError:
                pass
        if self._cred_path.is_symlink():
            raise GoogleOAuthError(
                "Refusing to access symlinked credential file.",
                code="storage_error",
            )

    def _load_credential_from_disk(self) -> None:
        self._disk_loaded = True
        try:
            self._assert_safe_storage_paths(create=False)
        except GoogleOAuthError as exc:
            logger.warning("%s", exc)
            self._credential = None
            return
        if not self._cred_path.is_file():
            return
        try:
            raw = json.loads(self._cred_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._credential = OAuthCredential.from_dict(raw)
        except Exception as exc:
            logger.warning("Failed to load persisted Google OAuth credential: %s", exc)
            self._credential = None

    def _save_credential_to_disk(self, credential: OAuthCredential) -> None:
        self._assert_safe_storage_paths(create=True)
        encoded = json.dumps(credential.to_dict(), indent=2, ensure_ascii=False).encode(
            "utf-8"
        )
        tmp_path = self._data_dir / f".credentials.{secrets.token_hex(8)}.tmp"
        fd = os.open(
            str(tmp_path),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self._cred_path)
            try:
                os.chmod(self._cred_path, 0o600)
            except OSError:
                pass
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _delete_credential_from_disk(self) -> None:
        self._assert_safe_storage_paths(create=False)
        self._cred_path.unlink(missing_ok=True)

    def _get_matching_credential(self) -> OAuthCredential | None:
        if not self._disk_loaded:
            self._load_credential_from_disk()
        cred = self._credential
        if cred is None:
            return None
        if self._client_id and cred.client_id != self._client_id:
            return None
        return cred

    def get_public_status(self, *, principal: str | None = None) -> dict[str, Any]:
        """Return read-only sanitized OAuth and login-attempt status for WebUI display.

        Args:
            principal: Authenticated dashboard username; pending attempts are
                returned only to the initiating principal.

        Returns:
            Dictionary describing configuration readiness, account identity,
            token validity timestamps, and non-sensitive attempt state.
        """
        cred = self._get_matching_credential()
        stale_client_mismatch = (
            self._credential is not None
            and bool(self._client_id)
            and self._credential.client_id != self._client_id
        )
        now = time.time()
        attempt_info: dict[str, Any] | None = None
        if self._attempt is not None and (
            principal is None or self._attempt.principal == principal
        ):
            effective_status = (
                "expired"
                if self._attempt.status == "pending" and now >= self._attempt.expires_at
                else self._attempt.status
            )
            attempt_info = {
                "attempt_id": self._attempt.attempt_id,
                "status": effective_status,
                "redirect_uri": self._attempt.redirect_uri,
                "authorize_url": (
                    self._attempt.authorize_url
                    if effective_status == "pending"
                    else None
                ),
                "loopback_listening": self._attempt.loopback_listening,
                "expires_in": max(0, int(self._attempt.expires_at - now)),
                "error": self._attempt.error,
            }

        return {
            "configured": bool(self._client_id and self._client_secret),
            "client_id_configured": bool(self._client_id),
            "client_secret_configured": bool(self._client_secret),
            "scope": self._scope,
            "authenticated": cred is not None,
            "has_stored_credential": self._credential is not None,
            "plan_scope_granted": bool(cred.plan_scope_granted) if cred else False,
            "inference_tested": bool(
                cred and cred.last_inference_tested_at is not None
            ),
            "last_inference_tested_at": (
                int(cred.last_inference_tested_at)
                if cred and cred.last_inference_tested_at is not None
                else None
            ),
            "client_id_mismatch": stale_client_mismatch,
            "account": (
                {
                    "sub": cred.account_id,
                    "email": cred.email,
                    "expires_at": int(cred.expires_at),
                    "expires_in": max(0, int(cred.expires_at - now)),
                    "dpop_bound": bool(cred.dpop_jwk),
                    "has_dpop_nonce": bool(cred.dpop_nonce),
                    "scope": cred.scope,
                }
                if cred
                else None
            ),
            "attempt": attempt_info,
        }

    async def mark_inference_tested(self) -> None:
        """Record a successful inference test against the currently stored credential."""
        async with self._lock:
            cred = self._get_matching_credential()
            if cred is None:
                return
            updated = OAuthCredential.from_dict(cred.to_dict())
            updated.last_inference_tested_at = time.time()
            self._save_credential_to_disk(updated)
            self._credential = updated

    def _detach_attempt_locked(
        self,
        attempt: LoginAttempt | None,
        *,
        status: str | None = None,
        error: str | None = None,
    ) -> asyncio.AbstractServer | None:
        """Mark attempt closed and stop listening under lock; caller awaits wait_closed outside lock."""
        if attempt is None:
            return None
        if status is not None and attempt.status in ("pending", "exchanging"):
            attempt.status = status
        if error is not None:
            attempt.error = error
        attempt.claimed = True
        if attempt.expiry_task is not None:
            attempt.expiry_task.cancel()
            attempt.expiry_task = None
        server = attempt.server
        attempt.server = None
        if server is not None:
            server.close()
        return server

    @staticmethod
    async def _drain_server(server: asyncio.AbstractServer | None) -> None:
        if server is None:
            return
        try:
            await asyncio.wait_for(server.wait_closed(), timeout=2.0)
        except Exception:
            pass

    async def cancel_login(self, *, principal: str | None = None) -> None:
        """Cancel an active sign-in attempt and close its loopback listener.

        Args:
            principal: Authenticated dashboard username; when provided, only the
                initiating principal can cancel the active attempt.

        Raises:
            GoogleOAuthError: If an active attempt belongs to another user.
        """
        async with self._lock:
            attempt = self._attempt
            if (
                attempt is not None
                and principal is not None
                and attempt.principal != principal
                and attempt.status in ("pending", "exchanging")
            ):
                raise GoogleOAuthError(
                    "Active sign-in belongs to another dashboard user.",
                    code="principal_mismatch",
                )
            self._generation += 1
            server = self._detach_attempt_locked(attempt, status="cancelled")
        await self._drain_server(server)

    async def start_login(self, principal: str) -> dict[str, Any]:
        """Start a new single-use OAuth PKCE login attempt and bind loopback callback listener.

        Args:
            principal: Authenticated dashboard username initiating the sign-in.

        Returns:
            Sanitized attempt details including the Google authorization URL.

        Raises:
            GoogleOAuthError: If client_id, client_secret, or required scopes are invalid.
        """
        if not self._client_id or not self._client_secret:
            raise GoogleOAuthError(
                "Please configure Google OAuth client_id and client_secret in plugin settings first.",
                code="not_configured",
            )
        validated_scope = _validate_configured_scope(self._scope)

        prev_server: asyncio.AbstractServer | None = None
        async with self._lock:
            self._generation += 1
            prev_server = self._detach_attempt_locked(self._attempt, status="cancelled")
            self._attempt = None
        await self._drain_server(prev_server)

        verifier, challenge = generate_pkce_pair()
        state = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(32)
        attempt_id = secrets.token_urlsafe(16)

        server: asyncio.AbstractServer | None = None
        bound_port = self._loopback_port
        loopback_listening = False

        async def _on_loopback_client(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await self._handle_loopback_connection(attempt_id, reader, writer)

        try:
            server = await asyncio.start_server(
                _on_loopback_client, "127.0.0.1", self._loopback_port
            )
            sock = server.sockets[0] if server.sockets else None
            if sock is not None:
                bound_port = int(sock.getsockname()[1])
            loopback_listening = True
        except OSError:
            try:
                server = await asyncio.start_server(_on_loopback_client, "127.0.0.1", 0)
                sock = server.sockets[0] if server.sockets else None
                if sock is not None:
                    bound_port = int(sock.getsockname()[1])
                loopback_listening = True
            except OSError as exc:
                logger.warning(
                    "Unable to bind Google OAuth loopback port %s; falling back to paste-only mode: %s",
                    self._loopback_port,
                    exc,
                )
                server = None
                bound_port = self._loopback_port or DEFAULT_LOOPBACK_PORT
                loopback_listening = False

        redirect_uri = f"http://127.0.0.1:{bound_port}/oauth2callback"
        authorize_url = (
            f"{GOOGLE_AUTH_URL}?"
            f"{urlencode({'client_id': self._client_id, 'redirect_uri': redirect_uri, 'response_type': 'code', 'scope': validated_scope, 'code_challenge': challenge, 'code_challenge_method': 'S256', 'state': state, 'nonce': nonce})}"
        )
        now = time.time()
        attempt = LoginAttempt(
            attempt_id=attempt_id,
            principal=principal,
            client_id=self._client_id,
            scope=validated_scope,
            redirect_uri=redirect_uri,
            verifier=verifier,
            state=state,
            nonce=nonce,
            authorize_url=authorize_url,
            created_at=now,
            expires_at=now + SIGN_IN_TIMEOUT_SECONDS,
            loopback_listening=loopback_listening,
            server=server,
        )

        async def _expire_after_timeout() -> None:
            try:
                await asyncio.sleep(SIGN_IN_TIMEOUT_SECONDS)
                expired_server: asyncio.AbstractServer | None = None
                async with self._lock:
                    if self._attempt is attempt and attempt.status == "pending":
                        expired_server = self._detach_attempt_locked(
                            attempt,
                            status="expired",
                            error="Sign-in timed out after 10 minutes. Start sign-in again.",
                        )
                await self._drain_server(expired_server)
            except asyncio.CancelledError:
                pass

        async with self._lock:
            attempt.expiry_task = asyncio.create_task(_expire_after_timeout())
            self._attempt = attempt

        return {
            "attempt_id": attempt.attempt_id,
            "authorize_url": attempt.authorize_url,
            "redirect_uri": attempt.redirect_uri,
            "loopback_listening": attempt.loopback_listening,
            "expires_in": SIGN_IN_TIMEOUT_SECONDS,
        }

    async def _handle_loopback_connection(
        self,
        attempt_id: str,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        status_line = "400 Bad Request"
        title = "Google Sign-In Error"
        body_text = "Invalid OAuth callback request."
        try:
            raw_line = await asyncio.wait_for(reader.readline(), timeout=10.0)
            request_line = raw_line.decode("iso-8859-1", errors="replace").strip()
            parts = request_line.split(" ")
            if len(parts) < 2 or parts[0].upper() != "GET":
                status_line = "405 Method Not Allowed"
                body_text = "Only GET requests are accepted."
            else:
                target = parts[1]
                parsed = urlparse(target)
                if parsed.path != "/oauth2callback":
                    status_line = "404 Not Found"
                    body_text = "Unknown callback path."
                else:
                    params = parse_qs(parsed.query, keep_blank_values=True)
                    try:
                        cred = await self._complete_attempt_from_params(
                            attempt_id=attempt_id,
                            params=params,
                            principal=None,
                            drain_listener=False,
                        )
                        status_line = "200 OK"
                        title = "Google Sign-In Complete"
                        acct = cred.email or cred.account_id
                        body_text = f"Connected Google account ({acct}). You can close this tab and return to AstrBot."
                    except GoogleOAuthError as exc:
                        status_line = "400 Bad Request"
                        body_text = str(exc)
        except Exception as exc:
            logger.warning("Google OAuth loopback handler error: %s", exc)
            status_line = "500 Internal Server Error"
            body_text = "Failed to process OAuth callback."
        finally:
            page = (
                "<!doctype html><html><head><meta charset='utf-8'>"
                f"<title>{html.escape(title)}</title></head>"
                "<body style='font-family:system-ui,sans-serif;max-width:560px;margin:48px auto;padding:0 20px;'>"
                f"<h2>{html.escape(title)}</h2><p>{html.escape(body_text)}</p></body></html>"
            ).encode()
            response = (
                f"HTTP/1.1 {status_line}\r\n"
                "Content-Type: text/html; charset=utf-8\r\n"
                "Cache-Control: no-store\r\n"
                f"Content-Length: {len(page)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii") + page
            try:
                writer.write(response)
                await writer.drain()
            except Exception:
                pass
            finally:
                writer.close()

    async def submit_callback_url(
        self, raw_url: str, *, principal: str
    ) -> dict[str, Any]:
        """Complete an active login attempt using a pasted loopback callback URL.

        Args:
            raw_url: Full callback URL copied from the browser address bar.
            principal: Authenticated dashboard username submitting the URL.

        Returns:
            Updated sanitized OAuth status dictionary.

        Raises:
            GoogleOAuthError: If URL validation, state matching, or code exchange fails.
        """
        cleaned = raw_url.strip()
        if not cleaned:
            raise GoogleOAuthError(
                "Please paste the callback URL.", code="invalid_callback"
            )
        if cleaned.startswith("127.0.0.1:"):
            cleaned = f"http://{cleaned}"
        try:
            parsed = urlparse(cleaned)
            parsed_port = parsed.port
        except ValueError as exc:
            raise GoogleOAuthError(
                "Malformed callback URL. Please paste the full http://127.0.0.1:... address.",
                code="invalid_callback",
            ) from exc

        async with self._lock:
            attempt = self._attempt
            if attempt is None or attempt.status != "pending":
                raise GoogleOAuthError(
                    "No active Google sign-in attempt. Click Start Sign-In first.",
                    code="no_active_attempt",
                )
            if attempt.principal != principal:
                raise GoogleOAuthError(
                    "Active sign-in belongs to another dashboard user.",
                    code="principal_mismatch",
                )
            expected = urlparse(attempt.redirect_uri)
            if (
                parsed.scheme != expected.scheme
                or parsed.hostname != expected.hostname
                or parsed_port != expected.port
                or parsed.path != expected.path
            ):
                raise GoogleOAuthError(
                    f"Callback URL must match {attempt.redirect_uri}.",
                    code="invalid_callback",
                )
            attempt_id = attempt.attempt_id

        params = parse_qs(parsed.query, keep_blank_values=True)
        await self._complete_attempt_from_params(
            attempt_id=attempt_id,
            params=params,
            principal=principal,
            drain_listener=True,
        )
        return self.get_public_status(principal=principal)

    async def _complete_attempt_from_params(
        self,
        *,
        attempt_id: str,
        params: dict[str, list[str]],
        principal: str | None,
        drain_listener: bool,
    ) -> OAuthCredential:
        states = params.get("state", [])
        if len(states) != 1 or not states[0].strip():
            raise GoogleOAuthError(
                "Callback URL is missing a valid OAuth state parameter.",
                code="invalid_state",
            )
        state = states[0].strip()

        errors = params.get("error", [])
        codes = params.get("code", [])
        detached_server: asyncio.AbstractServer | None = None

        async with self._lock:
            attempt = self._attempt
            if (
                attempt is None
                or attempt.attempt_id != attempt_id
                or attempt.claimed
                or attempt.status != "pending"
            ):
                raise GoogleOAuthError(
                    "This Google sign-in attempt has already completed or expired.",
                    code="attempt_closed",
                )
            if principal is not None and attempt.principal != principal:
                raise GoogleOAuthError(
                    "Active sign-in belongs to another dashboard user.",
                    code="principal_mismatch",
                )
            if time.time() >= attempt.expires_at:
                detached_server = self._detach_attempt_locked(
                    attempt, status="expired", error="Sign-in attempt expired."
                )
                expired_err = GoogleOAuthError(
                    "Sign-in attempt expired.", code="expired"
                )
            else:
                expired_err = None

            if expired_err is None:
                if not secrets.compare_digest(state, attempt.state):
                    raise GoogleOAuthError(
                        "OAuth state mismatch. Please start a fresh sign-in.",
                        code="invalid_state",
                    )

                # Atomically claim the attempt before performing any network exchange.
                detached_server = self._detach_attempt_locked(attempt)

                if errors:
                    err_code = errors[0].strip() or "access_denied"
                    attempt.status = "failed"
                    attempt.error = f"Google sign-in denied ({err_code})."
                    claim_err: GoogleOAuthError | None = GoogleOAuthError(
                        attempt.error, code="grant_rejected"
                    )
                elif len(codes) != 1 or not codes[0].strip():
                    attempt.status = "failed"
                    attempt.error = (
                        "Callback URL did not contain a single authorization code."
                    )
                    claim_err = GoogleOAuthError(attempt.error, code="invalid_callback")
                else:
                    claim_err = None
                    attempt.status = "exchanging"
                    code = codes[0].strip()
                    exchange_gen = self._generation
                    client_id = attempt.client_id
                    client_secret = self._client_secret
                    verifier = attempt.verifier
                    redirect_uri = attempt.redirect_uri
                    nonce = attempt.nonce

        if drain_listener:
            await self._drain_server(detached_server)
        if expired_err is not None:
            raise expired_err
        if claim_err is not None:
            raise claim_err

        try:
            cred = await self._exchange_code(
                code=code,
                verifier=verifier,
                redirect_uri=redirect_uri,
                nonce=nonce,
                client_id=client_id,
                client_secret=client_secret,
            )
        except Exception as exc:
            async with self._lock:
                if self._attempt is attempt and attempt.status == "exchanging":
                    attempt.status = "failed"
                    attempt.error = str(exc)
            raise

        async with self._lock:
            if (
                self._attempt is not attempt
                or attempt.status != "exchanging"
                or self._generation != exchange_gen
                or self._client_id != client_id
            ):
                if attempt.status == "exchanging":
                    attempt.status = "cancelled"
                    attempt.error = "Sign-in was superseded by another operation."
                raise GoogleOAuthError(
                    "Sign-in was cancelled or superseded by another operation.",
                    code="superseded",
                )
            try:
                self._save_credential_to_disk(cred)
            except OSError as exc:
                attempt.status = "failed"
                attempt.error = f"Failed to persist OAuth credential: {exc}"
                raise GoogleOAuthError(attempt.error, code="storage_error") from exc
            self._generation += 1
            self._credential = cred
            self._disk_loaded = True
            attempt.status = "completed"
            attempt.error = None
            return cred

    async def _post_token_request(
        self,
        *,
        form: dict[str, str],
        private_key: ec.EllipticCurvePrivateKey,
        refreshing: bool,
        dpop_nonce: str | None = None,
        clock_skew_seconds: float = 0.0,
    ) -> tuple[httpx.Response, dict[str, Any] | None]:
        jti = (
            _b64url_encode(secrets.token_bytes(24))
            if refreshing
            else _b64url_encode(
                hashlib.sha256(form.get("code", "").encode("utf-8")).digest()
            )
        )
        proof = build_dpop_proof(
            private_key,
            jti=jti,
            htu=GOOGLE_TOKEN_URL,
            htm="POST",
            nonce=dpop_nonce if refreshing else None,
            clock_skew_seconds=clock_skew_seconds,
        )
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "DPoP": proof,
        }
        try:
            async with self._http_client_factory() as client:
                response = await client.post(
                    GOOGLE_TOKEN_URL,
                    data=form,
                    headers=headers,
                )
        except httpx.HTTPError as exc:
            raise GoogleOAuthError(
                f"Network error contacting Google OAuth token endpoint: {exc}",
                code="network_error",
            ) from exc

        try:
            payload = response.json()
            if not isinstance(payload, dict):
                payload = None
        except Exception:
            payload = None
        return response, payload

    async def _request_token(
        self,
        *,
        form: dict[str, str],
        private_key: ec.EllipticCurvePrivateKey,
        refreshing: bool,
        dpop_nonce: str | None = None,
    ) -> dict[str, Any]:
        nonce = dpop_nonce
        response, payload = await self._post_token_request(
            form=form,
            private_key=private_key,
            refreshing=refreshing,
            dpop_nonce=nonce,
        )

        # Refresh retries at most once for use_dpop_nonce or server Date clock skew.
        # Single-use authorization_code exchanges are never retried.
        if refreshing and response.status_code == 400 and payload is not None:
            err = payload.get("error")
            retry_nonce = response.headers.get("dpop-nonce")
            date_header = response.headers.get("date")
            if err == "use_dpop_nonce" and retry_nonce:
                nonce = retry_nonce
                response, payload = await self._post_token_request(
                    form=form,
                    private_key=private_key,
                    refreshing=True,
                    dpop_nonce=nonce,
                )
            elif err == "invalid_dpop_proof" and date_header:
                skew: float | None = None
                try:
                    server_ts = parsedate_to_datetime(date_header).timestamp()
                    skew = server_ts - time.time()
                except Exception:
                    skew = None
                if skew is not None:
                    response, payload = await self._post_token_request(
                        form=form,
                        private_key=private_key,
                        refreshing=True,
                        dpop_nonce=nonce,
                        clock_skew_seconds=skew,
                    )

        if response.status_code >= 400 or payload is None:
            err_code = (
                str(payload.get("error"))
                if isinstance(payload, dict) and payload.get("error")
                else f"http_{response.status_code}"
            )
            err_desc = (
                str(payload.get("error_description"))
                if isinstance(payload, dict) and payload.get("error_description")
                else ""
            )
            detail = f"{err_code}: {err_desc}" if err_desc else err_code
            raise GoogleOAuthError(
                f"Google token request failed ({detail}).",
                code=err_code,
            )

        token_type = payload.get("token_type")
        if token_type is not None and str(token_type).strip().lower() != "bearer":
            raise GoogleOAuthError(
                f"Unsupported OAuth token_type returned by Google: {token_type}",
                code="invalid_token_response",
            )

        access_token = payload.get("access_token")
        expires_in = payload.get("expires_in")
        if (
            not isinstance(access_token, str)
            or not access_token.strip()
            or not isinstance(expires_in, (int, float))
            or float(expires_in) <= 0
        ):
            raise GoogleOAuthError(
                "Google token response had no usable access_token or expires_in.",
                code="invalid_token_response",
            )

        now = time.time()
        refresh_expires_raw = payload.get("refresh_token_expires_in")
        refresh_expires_at = (
            now + float(refresh_expires_raw)
            if isinstance(refresh_expires_raw, (int, float))
            and float(refresh_expires_raw) > 0
            else None
        )
        return {
            "access_token": access_token.strip(),
            "expires_at": now + float(expires_in),
            "refresh_token": (
                payload["refresh_token"].strip()
                if isinstance(payload.get("refresh_token"), str)
                and payload["refresh_token"].strip()
                else None
            ),
            "refresh_expires_at": refresh_expires_at,
            "scope": (
                payload["scope"].strip()
                if isinstance(payload.get("scope"), str)
                else ""
            ),
            "id_token": (
                payload["id_token"].strip()
                if isinstance(payload.get("id_token"), str)
                else None
            ),
            "dpop_nonce": response.headers.get("dpop-nonce") or nonce,
        }

    async def _exchange_code(
        self,
        *,
        code: str,
        verifier: str,
        redirect_uri: str,
        nonce: str,
        client_id: str,
        client_secret: str,
    ) -> OAuthCredential:
        private_key = ec.generate_private_key(ec.SECP256R1())
        token = await self._request_token(
            form={
                "grant_type": "authorization_code",
                "code": code,
                "code_verifier": verifier,
                "redirect_uri": redirect_uri,
                "client_id": client_id,
                "client_secret": client_secret,
            },
            private_key=private_key,
            refreshing=False,
        )
        granted_scopes = set(token["scope"].split())
        if PLAN_SCOPE not in granted_scopes:
            raise GoogleOAuthError(
                'Google sign-in finished without the generative-language.peruserquota permission. When signing in again, keep "Use your Google Account to access generative AI capabilities" checked.',
                code="scope_missing",
            )
        if not token["refresh_token"]:
            raise GoogleOAuthError(
                "Google returned no refresh_token for this sign-in.",
                code="grant_rejected",
            )

        sub, email = validate_id_token_claims(
            token["id_token"],
            expected_client_id=client_id,
            expected_nonce=nonce,
        )
        # Sign-in and refresh use separate server DPoP nonces, so discard the exchange nonce.
        return OAuthCredential(
            client_id=client_id,
            account_id=sub,
            email=email,
            access_token=token["access_token"],
            refresh_token=token["refresh_token"],
            expires_at=token["expires_at"],
            scope=token["scope"],
            plan_scope_granted=True,
            dpop_jwk=_export_ec_jwk(private_key),
            dpop_nonce=None,
            refresh_expires_at=token["refresh_expires_at"],
            updated_at=time.time(),
        )

    async def get_valid_access_token(
        self,
        *,
        force_refresh: bool = False,
        failed_token: str | None = None,
    ) -> str:
        """Return a fresh OAuth access token, serializing and coalescing refreshes.

        Args:
            force_refresh: When True, refresh even if the cached token is unexpired.
            failed_token: Optional token that just received HTTP 401; if the stored
                token has already been rotated by a concurrent caller, reuse it.

        Returns:
            Valid OAuth Bearer access token string.

        Raises:
            GoogleOAuthError: If not signed in or refresh fails.
        """
        async with self._refresh_lock:
            async with self._lock:
                cred = self._get_matching_credential()
                if cred is None:
                    raise GoogleOAuthError(
                        "Google OAuth is not connected (or Client ID changed). Please sign in on the Google OAuth plugin page.",
                        code="not_authenticated",
                    )
                if not self._client_id or not self._client_secret:
                    raise GoogleOAuthError(
                        "Google OAuth client_id / client_secret is missing in plugin settings.",
                        code="not_configured",
                    )

                now = time.time()
                if (
                    failed_token is not None
                    and cred.access_token != failed_token
                    and cred.expires_at > now + TOKEN_REFRESH_BUFFER_SECONDS
                ):
                    return cred.access_token

                if (
                    not force_refresh
                    and cred.expires_at > now + TOKEN_REFRESH_BUFFER_SECONDS
                ):
                    return cred.access_token

                refresh_gen = self._generation
                client_id = self._client_id
                client_secret = self._client_secret
                private_key = _load_ec_jwk(cred.dpop_jwk)
                refresh_token = cred.refresh_token
                dpop_nonce = cred.dpop_nonce

            token = await self._request_token(
                form={
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                    "client_id": client_id,
                    "client_secret": client_secret,
                },
                private_key=private_key,
                refreshing=True,
                dpop_nonce=dpop_nonce,
            )

            async with self._lock:
                if self._generation != refresh_gen or self._client_id != client_id:
                    raise GoogleOAuthError(
                        "OAuth session changed while refreshing token.",
                        code="superseded",
                    )

                returned_scope = token["scope"]
                if returned_scope and PLAN_SCOPE not in set(returned_scope.split()):
                    raise GoogleOAuthError(
                        "Google sign-in no longer grants generative-language.peruserquota. Please sign in again.",
                        code="invalid_scope",
                    )

                updated = OAuthCredential(
                    client_id=cred.client_id,
                    account_id=cred.account_id,
                    email=cred.email,
                    access_token=token["access_token"],
                    refresh_token=token["refresh_token"] or cred.refresh_token,
                    expires_at=token["expires_at"],
                    scope=returned_scope or cred.scope,
                    plan_scope_granted=(
                        PLAN_SCOPE in set((returned_scope or cred.scope).split())
                    ),
                    dpop_jwk=cred.dpop_jwk,
                    dpop_nonce=token["dpop_nonce"],
                    refresh_expires_at=(
                        token["refresh_expires_at"] or cred.refresh_expires_at
                    ),
                    updated_at=time.time(),
                    last_inference_tested_at=cred.last_inference_tested_at,
                )
                try:
                    self._save_credential_to_disk(updated)
                except OSError as exc:
                    raise GoogleOAuthError(
                        f"Failed to persist refreshed OAuth credential: {exc}",
                        code="storage_error",
                    ) from exc
                self._credential = updated
                return updated.access_token

    async def revoke_and_logout(self) -> dict[str, Any]:
        """Disconnect local session and revoke the refresh token at Google.

        Returns:
            Dictionary reporting local_deleted and revoked_remotely independently.
        """
        local_deleted = True
        local_error: str | None = None
        detached_server: asyncio.AbstractServer | None = None

        async with self._lock:
            self._generation += 1
            cred = self._credential
            detached_server = self._detach_attempt_locked(
                self._attempt, status="cancelled"
            )
            self._attempt = None
            try:
                self._delete_credential_from_disk()
                self._credential = None
                self._disk_loaded = True
            except (OSError, GoogleOAuthError) as exc:
                local_deleted = False
                local_error = str(exc)
                self._credential = None
                self._disk_loaded = True

        await self._drain_server(detached_server)

        if cred is None or not cred.refresh_token:
            return {
                "logged_out": local_deleted,
                "local_deleted": local_deleted,
                "revoked_remotely": True,
                "detail": (
                    f"Failed to remove local credential file: {local_error}"
                    if not local_deleted
                    else "Already disconnected."
                ),
            }

        revoked_remotely = False
        remote_detail = ""
        try:
            async with self._http_client_factory() as client:
                response = await client.post(
                    GOOGLE_REVOKE_URL,
                    data={"token": cred.refresh_token},
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
            if response.status_code == 200:
                revoked_remotely = True
                remote_detail = "Google grant revoked."
            elif response.status_code == 400:
                try:
                    body = response.json()
                except Exception:
                    body = {}
                if isinstance(body, dict) and body.get("error") == "invalid_token":
                    revoked_remotely = True
                    remote_detail = "Google grant was already revoked."
                else:
                    remote_detail = (
                        f"Google revoke returned HTTP {response.status_code}."
                    )
            else:
                remote_detail = f"Google revoke returned HTTP {response.status_code}."
        except httpx.HTTPError:
            remote_detail = "Could not contact Google revoke endpoint."

        if not local_deleted:
            detail = (
                f"Failed to delete local credential file ({local_error}). "
                f"Remote revoke status: {remote_detail}"
            )
        elif not revoked_remotely:
            detail = (
                f"Local credentials deleted, but Google could not revoke access ({remote_detail}). "
                "You can remove access at https://myaccount.google.com/connections."
            )
        else:
            detail = remote_detail

        return {
            "logged_out": local_deleted,
            "local_deleted": local_deleted,
            "revoked_remotely": revoked_remotely,
            "detail": detail,
        }

    async def shutdown(self) -> None:
        """Invalidate in-flight exchanges/refreshes and close active loopback listener."""
        async with self._lock:
            self._generation += 1
            server = self._detach_attempt_locked(self._attempt, status="cancelled")
            self._attempt = None
        await self._drain_server(server)
