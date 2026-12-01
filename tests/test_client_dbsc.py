"""Control-flow tests for DBSC rebind in ClaudeClient, via httpx.MockTransport.

No network: a MockTransport stands in for claude.ai and simulates a server that
answers 401 until the client proves possession of its key, then sets
``__Host-sessionBinding`` and answers 200.
"""
from __future__ import annotations

import base64
import json

import httpx
import pytest

from claude_webapi import dbsc
from claude_webapi.client import ClaudeClient
from claude_webapi.constants import CLAUDE_BASE_URL
from claude_webapi.exceptions import AuthenticationError

BINDING = f"{dbsc.BINDING_COOKIE}=ok"


class DBSCServer:
    """Simulates the claude.ai DBSC endpoints with the client's own key."""

    def __init__(self):
        self.public_jwk = None
        self.bound = False
        self.challenge = "chal-0"
        self.log: list[tuple[str, str]] = []

    def _signed_for(self, request, expected_challenge):
        jwt = request.headers.get(dbsc.RESPONSE_HEADER)
        if not jwt:
            return False
        header_b64, payload_b64, _sig = jwt.split(".")
        pad = lambda s: s + "=" * (-len(s) % 4)
        header = json.loads(base64.urlsafe_b64decode(pad(header_b64)))
        payload = json.loads(base64.urlsafe_b64decode(pad(payload_b64)))
        return header.get("jwk") == self.public_jwk and payload.get("jti") == expected_challenge

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.log.append((request.method, path))

        if path.endswith("/session_binding/refresh"):
            if self._signed_for(request, self.challenge):
                self.bound = True
                self.challenge = "chal-next"
                return httpx.Response(
                    200,
                    headers=[
                        ("set-cookie", f"{BINDING}; Path=/"),
                        (dbsc.CHALLENGE_HEADER, f'"{self.challenge}";id="s1"'),
                    ],
                    json={},
                )
            return httpx.Response(
                401, headers=[(dbsc.CHALLENGE_HEADER, f'"{self.challenge}";id="s1"')], text="need sig"
            )

        bound_now = self.bound and BINDING in request.headers.get("cookie", "")
        if path.endswith("/completion"):
            if bound_now:
                return httpx.Response(200, content=b"data: {}\n\n")
            return httpx.Response(401, headers=[(dbsc.CHALLENGE_HEADER, f'"{self.challenge}";id="s1"')])

        # other protected resource (e.g. account_profile)
        if bound_now:
            return httpx.Response(200, json={"account": {"uuid": "u1"}})
        return httpx.Response(
            401, headers=[(dbsc.CHALLENGE_HEADER, f'"{self.challenge}";id="s1"')], text="unbound"
        )


def _make_client(server: DBSCServer) -> ClaudeClient:
    key = dbsc.generate_private_key()
    server.public_jwk = dbsc.public_jwk(key)
    session = dbsc.DBSCSession(
        private_key=key,
        session_id="s1",
        refresh_url=f"{CLAUDE_BASE_URL}/api/auth/session_binding/refresh",
        challenge="chal-0",
    )
    client = ClaudeClient(session_key="sk", organization_id="org-1", dbsc=session)
    client._session = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    client._cookies = {"sessionKey": "sk"}
    client._sync_cookie_header()
    return client


@pytest.mark.asyncio
async def test_get_rebinds_on_401_then_succeeds():
    server = DBSCServer()
    client = _make_client(server)
    result = await client._get(f"{CLAUDE_BASE_URL}/api/account_profile")
    assert result == {"account": {"uuid": "u1"}}
    assert server.bound is True
    assert server.log == [
        ("GET", "/api/account_profile"),
        ("POST", "/api/auth/session_binding/refresh"),
        ("GET", "/api/account_profile"),
    ]
    assert client._dbsc_generation == 1
    await client.close()


@pytest.mark.asyncio
async def test_completion_stream_rebinds_on_401():
    server = DBSCServer()
    client = _make_client(server)
    url = f"{CLAUDE_BASE_URL}/api/organizations/org-1/chat_conversations/c1/completion"
    async with client._open_completion(url, {"prompt": "hi"}) as resp:
        assert resp.status_code == 200
        body = b"".join([c async for c in resp.aiter_bytes()])
    assert body
    assert server.bound is True
    assert ("POST", "/api/auth/session_binding/refresh") in server.log
    await client.close()


@pytest.mark.asyncio
async def test_terminated_session_raises():
    server = DBSCServer()
    client = _make_client(server)
    client._dbsc.terminated = True
    with pytest.raises(AuthenticationError):
        await client._get(f"{CLAUDE_BASE_URL}/api/account_profile")
    await client.close()


@pytest.mark.asyncio
async def test_no_dbsc_means_single_attempt():
    server = DBSCServer()
    key = dbsc.generate_private_key()
    server.public_jwk = dbsc.public_jwk(key)
    client = ClaudeClient(session_key="sk", organization_id="org-1")  # no dbsc
    client._session = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    client._cookies = {"sessionKey": "sk"}
    client._sync_cookie_header()
    with pytest.raises(AuthenticationError):
        await client._get(f"{CLAUDE_BASE_URL}/api/account_profile")
    assert server.log == [("GET", "/api/account_profile")]
    await client.close()
