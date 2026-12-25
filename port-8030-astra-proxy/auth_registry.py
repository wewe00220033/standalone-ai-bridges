"""Dynamic authentication registry supporting guest mode now and future auth plugins."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Any, Dict, Protocol


GUEST_APP_HEADERS: Dict[str, str] = {
    "user-agent": "CaprioleAI/1.1.3 (Android 14; SM-S921B) build/14",
    "X-Capriole-Client": "app",
    "x-mobile": "1",
    "x-country": "eg",
    "x-expo-sdk-version": "54.0.0",
    "Accept": "application/json",
    "Content-Type": "application/json",
}


@dataclass(frozen=True)
class AuthContext:
    """Immutable per-request credentials and HTTP headers."""

    mode: str
    headers: Dict[str, str] = field(default_factory=dict)
    cookies: Dict[str, str] = field(default_factory=dict)
    requires_proxy: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


class AuthProvider(Protocol):
    """Contract implemented by all pluggable authentication modes."""

    mode: str

    def build_context(self, params: Dict[str, Any]) -> AuthContext:
        ...


class GuestProxyAuthProvider:
    """Stateless guest app-identity auth requiring :8029 proxy rotation."""

    mode = "guest"

    def build_context(self, params: Dict[str, Any]) -> AuthContext:
        return AuthContext(
            mode=self.mode,
            headers=dict(GUEST_APP_HEADERS),
            cookies={},
            requires_proxy=True,
        )


class BearerTokenAuthProvider:
    """Pluggable bearer/API-token auth backed by env var (never hardcoded)."""

    mode = "token"

    def build_context(self, params: Dict[str, Any]) -> AuthContext:
        env_name = str(params.get("token_env") or "").strip()
        token = os.environ.get(env_name, "").strip() if env_name else ""
        if not token:
            raise ValueError(f"Missing bearer token environment variable '{env_name}'")
        return AuthContext(
            mode=self.mode,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            cookies={},
            requires_proxy=bool(params.get("requires_proxy", False)),
        )


class AuthRegistry:
    """Registry mapping auth mode names to pluggable auth providers."""

    def __init__(self) -> None:
        self._providers: Dict[str, AuthProvider] = {}

    def register(self, provider: AuthProvider) -> None:
        self._providers[provider.mode.lower()] = provider

    def resolve(self, mode: str, params: Dict[str, Any] | None = None) -> AuthContext:
        key = (mode or "guest").strip().lower()
        provider = self._providers.get(key)
        if provider is None:
            supported = ", ".join(sorted(self._providers))
            raise ValueError(f"Unsupported auth mode '{mode}'. Registered: {supported}")
        return provider.build_context(params or {})


def default_auth_registry() -> AuthRegistry:
    """Create default registry with Guest active and Bearer ready for extension."""
    reg = AuthRegistry()
    reg.register(GuestProxyAuthProvider())
    reg.register(BearerTokenAuthProvider())
    return reg
