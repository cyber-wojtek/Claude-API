"""Tests for the DBSC protocol helpers (claude_webapi.dbsc)."""
from __future__ import annotations

import base64
import json

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils

from claude_webapi import dbsc


def _b64url_decode(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


# ── JWT ──────────────────────────────────────────────────────────────────────

def test_session_response_structure_and_signature():
    key = dbsc.generate_private_key()
    jwt = dbsc.build_session_response(key, "challenge-42")

    header_b64, payload_b64, sig_b64 = jwt.split(".")
    header = json.loads(_b64url_decode(header_b64))
    payload = json.loads(_b64url_decode(payload_b64))

    assert header["alg"] == "ES256"
    assert header["typ"] == "dbsc+jwt"
    assert header["jwk"] == dbsc.public_jwk(key)
    assert payload == {"jti": "challenge-42"}

    # The raw (r||s) signature must verify against the embedded public key.
    raw = _b64url_decode(sig_b64)
    assert len(raw) == 64
    r = int.from_bytes(raw[:32], "big")
    s = int.from_bytes(raw[32:], "big")
    der = utils.encode_dss_signature(r, s)
    signing_input = f"{header_b64}.{payload_b64}".encode()
    key.public_key().verify(der, signing_input, ec.ECDSA(hashes.SHA256()))  # raises on failure


def test_public_jwk_shape():
    key = dbsc.generate_private_key()
    jwk = dbsc.public_jwk(key)
    assert jwk["kty"] == "EC"
    assert jwk["crv"] == "P-256"
    # 32-byte coordinates → 43 base64url chars, no padding.
    assert len(_b64url_decode(jwk["x"])) == 32
    assert len(_b64url_decode(jwk["y"])) == 32


# ── key persistence ────────────────────────────────────────────────────────

def test_key_save_load_round_trip(tmp_path):
    key = dbsc.generate_private_key()
    path = tmp_path / "private.pem"
    dbsc.save_private_key(key, path)

    assert (path.stat().st_mode & 0o777) == 0o600
    loaded = dbsc.load_private_key(path)
    assert dbsc.public_jwk(loaded) == dbsc.public_jwk(key)


def test_load_private_key_rejects_non_p256(tmp_path):
    from cryptography.hazmat.primitives import serialization
    key = ec.generate_private_key(ec.SECP384R1())
    path = tmp_path / "wrong.pem"
    path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    with pytest.raises(ValueError):
        dbsc.load_private_key(path)


# ── header parsing ──────────────────────────────────────────────────────────

def test_parse_registration_header():
    reg = dbsc.parse_registration_header(
        '(ES256 RS256);path="/api/auth/session_binding/register";challenge="abc.def-123"'
    )
    assert reg is not None
    assert reg.challenge == "abc.def-123"
    assert reg.path == "/api/auth/session_binding/register"
    assert reg.algorithms == ("ES256", "RS256")


def test_parse_registration_header_none():
    assert dbsc.parse_registration_header(None) is None
    assert dbsc.parse_registration_header('(ES256);path="/x"') is None  # no challenge


def test_parse_challenge_header():
    assert dbsc.parse_challenge_header('"chal-xyz";id="sess_9"') == ("chal-xyz", "sess_9")
    assert dbsc.parse_challenge_header('"chal-only"') == ("chal-only", None)
    assert dbsc.parse_challenge_header("") is None


def test_parse_cookie_header_keeps_raw_values():
    # sessionKey values contain '=' and '+'/'/'; they must survive untouched.
    cookies = dbsc.parse_cookie_header("Cookie: sessionKey=sk-ant-sid01=aB+/cD==; lastActiveOrg=org-1")
    assert cookies["sessionKey"] == "sk-ant-sid01=aB+/cD=="
    assert cookies["lastActiveOrg"] == "org-1"


# ── DBSCSession state machine ─────────────────────────────────────────────────

def test_observe_challenge_updates_state():
    key = dbsc.generate_private_key()
    sess = dbsc.DBSCSession(private_key=key)
    assert sess.observe_challenge('"c1";id="s1"') is True
    assert sess.challenge == "c1"
    assert sess.session_id == "s1"


def test_observe_challenge_ignores_other_session():
    key = dbsc.generate_private_key()
    sess = dbsc.DBSCSession(private_key=key, session_id="s1")
    assert sess.observe_challenge('"c2";id="other"') is False
    assert sess.challenge is None  # not ours


def test_apply_config_sets_refresh_and_termination():
    key = dbsc.generate_private_key()
    sess = dbsc.DBSCSession(private_key=key)
    sess.apply_config(
        {"session_identifier": "s7", "refresh_url": "/api/auth/session_binding/refresh"},
        "https://claude.ai/api/auth/session_binding/register",
    )
    assert sess.session_id == "s7"
    assert sess.refresh_url == "https://claude.ai/api/auth/session_binding/refresh"
    assert sess.terminated is False

    sess.apply_config({"continue": False}, "https://claude.ai/")
    assert sess.terminated is True


# ── bundle round-trip ─────────────────────────────────────────────────────────

def test_from_bundle_round_trip(tmp_path):
    key = dbsc.generate_private_key()
    key_path = tmp_path / "private.pem"
    dbsc.save_private_key(key, key_path)

    bundle = {
        "private_key_path": str(key_path),
        "jwk": dbsc.public_jwk(key),
        "register_url": "https://claude.ai/api/auth/session_binding/register",
        "register_body": json.dumps(
            {"session_identifier": "s1", "refresh_url": "/api/auth/session_binding/refresh"}
        ),
        "session_binding_id": "s1",
        "next_challenge": "next-chal",
    }
    sess = dbsc.DBSCSession.from_bundle(
        bundle, bundle_dir=tmp_path, base_url="https://claude.ai"
    )
    assert sess.session_id == "s1"
    assert sess.refresh_url == "https://claude.ai/api/auth/session_binding/refresh"
    assert sess.challenge == "next-chal"
    assert dbsc.public_jwk(sess.private_key) == dbsc.public_jwk(key)


def test_from_bundle_rejects_mismatched_key(tmp_path):
    key = dbsc.generate_private_key()
    other = dbsc.generate_private_key()
    key_path = tmp_path / "private.pem"
    dbsc.save_private_key(key, key_path)
    bundle = {"private_key_path": str(key_path), "jwk": dbsc.public_jwk(other)}
    with pytest.raises(ValueError):
        dbsc.DBSCSession.from_bundle(bundle, bundle_dir=tmp_path, base_url="https://claude.ai")


def test_from_bundle_falls_back_to_sibling_key(tmp_path):
    # private_key_path points somewhere stale; the key sits next to the bundle.
    key = dbsc.generate_private_key()
    dbsc.save_private_key(key, tmp_path / "private.pem")
    bundle = {"private_key_path": "/old/machine/accounts/x/private.pem"}
    sess = dbsc.DBSCSession.from_bundle(bundle, bundle_dir=tmp_path, base_url="https://claude.ai")
    assert dbsc.public_jwk(sess.private_key) == dbsc.public_jwk(key)
