"""
Device Bound Session Credentials (DBSC) support for claude.ai.

claude.ai binds a logged-in session to an EC P-256 key held by the client:

1. After login (``verify_magic_link`` / ``verify_google``) the server answers
   with a ``Secure-Session-Registration`` header carrying a one-shot
   ``challenge``.
2. The client POSTs ``/api/auth/session_binding/register`` with a
   ``Secure-Session-Response`` header: an ES256 JWT (``typ: dbsc+jwt``) whose
   header embeds the public JWK and whose payload is ``{"jti": challenge}``.
3. The server sets the short-lived ``__Host-sessionBinding`` cookie (plus
   ``__Host-sessionBindingGrace``) and hands out the next challenge in a
   ``Secure-Session-Challenge: "<challenge>";id="<session id>"`` header.
4. Before the binding cookie runs out, the client proves possession of the key
   again by signing the latest challenge at the session's refresh URL.

This module holds the key handling, the JWT signing and the header parsing.
:class:`~claude_webapi.client.ClaudeClient` drives the HTTP side.
"""
from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, utils

# ── protocol constants ───────────────────────────────────────────────────────

REGISTRATION_HEADER = "Secure-Session-Registration"
CHALLENGE_HEADER    = "Secure-Session-Challenge"
RESPONSE_HEADER     = "Secure-Session-Response"
SESSION_ID_HEADER   = "Sec-Secure-Session-Id"

REGISTER_PATH = "/api/auth/session_binding/register"
# Used only when neither the register response nor the bundle names a
# refresh_url. Not seen in a capture yet: override it if the server disagrees.
DEFAULT_REFRESH_PATH = "/api/auth/session_binding/refresh"

BINDING_COOKIE       = "__Host-sessionBinding"
BINDING_GRACE_COOKIE = "__Host-sessionBindingGrace"


# ── encoding helpers ─────────────────────────────────────────────────────────

def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _int_to_32(n: int) -> bytes:
    return n.to_bytes(32, "big")


# ── keys ─────────────────────────────────────────────────────────────────────

def generate_private_key() -> ec.EllipticCurvePrivateKey:
    """Create a fresh EC P-256 key for a new session binding."""
    return ec.generate_private_key(ec.SECP256R1())


def load_private_key(source: str | Path | bytes) -> ec.EllipticCurvePrivateKey:
    """Load an EC P-256 private key from a PEM file path or PEM bytes."""
    pem = source if isinstance(source, bytes) else Path(source).read_bytes()
    key = serialization.load_pem_private_key(pem, password=None)
    if not isinstance(key, ec.EllipticCurvePrivateKey) or not isinstance(key.curve, ec.SECP256R1):
        raise ValueError("DBSC key must be an EC P-256 private key.")
    return key


def private_key_to_pem(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def save_private_key(key: ec.EllipticCurvePrivateKey, path: str | Path) -> Path:
    """Write *key* as unencrypted PKCS#8 PEM, readable by the owner only."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(private_key_to_pem(key))
    out.chmod(0o600)
    return out


def public_jwk(key: ec.EllipticCurvePrivateKey) -> dict[str, str]:
    """Public half of *key* as a JWK, in the field order claude.ai expects."""
    numbers = key.public_key().public_numbers()
    return {
        "crv": "P-256",
        "kty": "EC",
        "x":   _b64url(_int_to_32(numbers.x)),
        "y":   _b64url(_int_to_32(numbers.y)),
    }


def build_session_response(key: ec.EllipticCurvePrivateKey, challenge: str) -> str:
    """
    Sign *challenge* into the JWT sent as ``Secure-Session-Response``.

    The same shape is used for registration and refresh: ES256, ``typ``
    ``dbsc+jwt``, the public JWK in the header and ``jti`` = challenge.
    """
    header  = {"alg": "ES256", "jwk": public_jwk(key), "typ": "dbsc+jwt"}
    payload = {"jti": challenge}
    signing_input = (
        _b64url(json.dumps(header, separators=(",", ":")).encode())
        + "."
        + _b64url(json.dumps(payload, separators=(",", ":")).encode())
    )
    der_sig = key.sign(signing_input.encode(), ec.ECDSA(hashes.SHA256()))
    r, s = utils.decode_dss_signature(der_sig)
    return signing_input + "." + _b64url(_int_to_32(r) + _int_to_32(s))


# ── header parsing ───────────────────────────────────────────────────────────

@dataclass
class Registration:
    """Parsed ``Secure-Session-Registration`` header."""

    challenge: str
    path: str | None = None
    algorithms: tuple[str, ...] = ()


_PARAM_RE      = re.compile(r';\s*([A-Za-z0-9_-]+)\s*=\s*"([^"]*)"')
_ALGS_RE       = re.compile(r"^\s*\(([^)]*)\)")
_CHALLENGE_RE  = re.compile(r'^\s*"(?P<value>[^"]+)"(?P<params>.*)$')


def parse_registration_header(value: str | None) -> Registration | None:
    """
    Parse e.g. ``(ES256 RS256);path="/api/auth/session_binding/register";challenge="..."``.
    Returns ``None`` when there is no challenge in *value*.
    """
    if not value:
        return None
    params = dict(_PARAM_RE.findall(value))
    challenge = params.get("challenge")
    if not challenge:
        return None
    algs = _ALGS_RE.match(value)
    return Registration(
        challenge=challenge,
        path=params.get("path") or None,
        algorithms=tuple(algs.group(1).split()) if algs else (),
    )


def parse_challenge_header(value: str | None) -> tuple[str, str | None] | None:
    """Parse ``"<challenge>";id="<session id>"`` into ``(challenge, session_id)``."""
    if not value:
        return None
    m = _CHALLENGE_RE.match(value)
    if not m:
        return None
    params = dict(_PARAM_RE.findall(m.group("params")))
    return m.group("value"), params.get("id") or None


def parse_cookie_header(raw: str) -> dict[str, str]:
    """
    Split a raw ``Cookie`` header (``a=1; b=2``) into a dict, keeping every
    value byte-for-byte (``http.cookies`` would drop or re-quote some).
    """
    text = raw.strip()
    if text.lower().startswith("cookie:"):
        text = text[7:]
    cookies: dict[str, str] = {}
    for part in text.split(";"):
        name, sep, value = part.strip().partition("=")
        if sep and name.strip():
            cookies[name.strip()] = value.strip()
    return cookies


# ── session state ────────────────────────────────────────────────────────────

@dataclass
class DBSCSession:
    """
    Key and refresh state of one bound claude.ai session.

    Attributes
    ----------
    private_key:
        The EC P-256 key registered with the server.
    session_id:
        Session identifier (``id=`` of the challenge header, or
        ``session_identifier`` of the session config).
    refresh_url:
        Absolute URL to POST refreshes to.
    challenge:
        Latest unused challenge handed out by the server, if any.
    private_key_path:
        Where the key lives on disk (``None`` for an in-memory key).
    terminated:
        True once the server ended the binding (``"continue": false``).
    """

    private_key: ec.EllipticCurvePrivateKey
    session_id: str | None = None
    refresh_url: str | None = None
    challenge: str | None = None
    private_key_path: Path | None = None
    terminated: bool = False

    def sign(self, challenge: str) -> str:
        return build_session_response(self.private_key, challenge)

    def observe_challenge(self, header_value: str | None) -> bool:
        """Remember the challenge in a ``Secure-Session-Challenge`` header."""
        parsed = parse_challenge_header(header_value)
        if not parsed:
            return False
        challenge, session_id = parsed
        if session_id and self.session_id and session_id != self.session_id:
            # Challenge for a different binding: not ours to answer.
            return False
        self.challenge = challenge
        if session_id:
            self.session_id = session_id
        return True

    def apply_config(self, config: Any, relative_to: str) -> None:
        """Apply a session config JSON (register / refresh response body)."""
        if not isinstance(config, dict):
            return
        if config.get("session_identifier"):
            self.session_id = str(config["session_identifier"])
        if config.get("refresh_url"):
            self.refresh_url = urljoin(relative_to, str(config["refresh_url"]))
        if config.get("continue") is False:
            self.terminated = True

    @classmethod
    def from_bundle(
        cls,
        bundle: dict,
        *,
        bundle_dir: Path,
        base_url: str,
        private_key_path: str | Path | None = None,
    ) -> DBSCSession:
        """Rebuild the state saved in a bundle JSON (see ``ClaudeClient.from_dbsc_bundle``)."""
        key_path = _resolve_key_path(private_key_path, bundle.get("private_key_path"), bundle_dir)
        key = load_private_key(key_path)

        saved_jwk = bundle.get("jwk")
        if isinstance(saved_jwk, dict) and saved_jwk.get("x") and saved_jwk != public_jwk(key):
            raise ValueError(
                f"Private key {key_path} does not match the JWK registered in the bundle."
            )

        session = cls(private_key=key, private_key_path=key_path)
        register_url = bundle.get("register_url") or urljoin(base_url, REGISTER_PATH)

        body = bundle.get("register_body")
        if isinstance(body, str) and body.strip():
            try:
                session.apply_config(json.loads(body), register_url)
            except json.JSONDecodeError:
                pass  # dbsc_login.py may have cut the body short
        elif isinstance(body, dict):
            session.apply_config(body, register_url)

        if bundle.get("refresh_url"):
            session.refresh_url = urljoin(register_url, bundle["refresh_url"])
        if bundle.get("session_binding_id"):
            session.session_id = bundle["session_binding_id"]
        if "next_challenge" in bundle:
            session.challenge = bundle["next_challenge"] or None
        elif bundle.get("next_session_challenge_header"):
            session.observe_challenge(bundle["next_session_challenge_header"])
        return session


def _resolve_key_path(
    explicit: str | Path | None,
    from_bundle: str | None,
    bundle_dir: Path,
) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if from_bundle:
        p = Path(from_bundle)
        candidates.append(p if p.is_absolute() else bundle_dir / p)
        # The bundle may have been moved together with its key.
        candidates.append(bundle_dir / p.name)
    candidates.append(bundle_dir / "private.pem")
    for p in candidates:
        if p.is_file():
            return p
    tried = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"DBSC private key not found (tried: {tried}).")
