"""
ClaudeClient — async client for the Claude.ai web API.
"""
from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import re
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin

import httpx

from . import dbsc as _dbsc
from . import skills as _skills
from .constants import CLAUDE_BASE_URL, DEFAULT_MODEL, DEFAULT_USER_AGENT, Model
from .dbsc import DBSCSession
from .exceptions import (
    APIError,
    AuthenticationError,
    ClaudeWebAPIError,
    ConversationNotFoundError,
    FileUploadError,
    QuotaExceededError,
)
from .session import ChatSession
from .skills import Skill
from .types import Candidate, ModelOutput, _extract_images

logger = logging.getLogger("claude_webapi")


# ──────────────────────────────────────────────────────────────────────────────
# Default tools payload (mirrors what Claude.ai web sends)
# ──────────────────────────────────────────────────────────────────────────────

_DEFAULT_TOOLS: list[dict] = [
    {"name": "web_search",            "type": "web_search_v0"},
    {"name": "artifacts",             "type": "artifacts_v0"},
    {"name": "repl",                  "type": "repl_v0"},
    {"name": "ask_user_input_v0",     "type": "widget"},
    {"name": "weather_fetch",         "type": "widget"},
    {"name": "recipe_display_v0",     "type": "widget"},
    {"name": "places_map_display_v0", "type": "widget"},
    {"name": "message_compose_v1",    "type": "widget"},
    {"name": "places_search",         "type": "widget"},
    {"name": "fetch_sports_data",     "type": "widget"},
]

_DEFAULT_STYLE: dict = {
    "isDefault": True, "key": "Default", "name": "Normal",
    "nameKey": "normal_style_name", "prompt": "Normal\n",
    "summary": "Default responses from Claude",
    "summaryKey": "normal_style_summary", "type": "default",
}

_PRESET_STYLES: dict[str, dict] = {
    "normal": _DEFAULT_STYLE,
    "concise": {
        "type": "default", "key": "Concise", "name": "Concise",
        "nameKey": "concise_style_name",
        "prompt": (
            "Claude is operating in Concise Mode. In this mode, Claude aims to reduce its output tokens "
            "while maintaining its helpfulness, quality, completeness, and accuracy.\n"
            "Claude provides answers to questions without much unneeded preamble or postamble. It focuses "
            "on addressing the specific query or task at hand, avoiding tangential information unless helpful "
            "for understanding or completing the request. If it decides to create a list, Claude focuses on "
            "key information instead of comprehensive enumeration.\n"
            "Claude maintains a helpful tone while avoiding excessive pleasantries or redundant offers of assistance.\n"
            "Claude provides relevant evidence and supporting details when substantiation is helpful for factuality "
            "and understanding of its response. For numerical data, Claude includes specific figures when important "
            "to the answer's accuracy.\n"
            "For code, artifacts, written content, or other generated outputs, Claude maintains the exact same level "
            "of quality, completeness, and functionality as when NOT in Concise Mode. There should be no impact to "
            "these output types.\n"
            "Claude does not compromise on completeness, correctness, appropriateness, or helpfulness for the sake "
            "of brevity.\n"
            "If the human requests a long or detailed response, Claude will set aside Concise Mode constraints and "
            "provide a more comprehensive answer.\n"
            "If the human appears frustrated with Claude's conciseness, repeatedly requests longer or more detailed "
            "responses, or directly asks about changes in Claude's response style, Claude informs them that it's "
            "currently in Concise Mode and explains that Concise Mode can be turned off via Claude's UI if desired. "
            "Besides these scenarios, Claude does not mention Concise Mode."
        ),
        "summary": "Shorter responses & more messages",
        "summaryKey": "concise_style_summary",
        "isDefault": False,
    },
    "explanatory": {
        "type": "default", "key": "Explanatory", "name": "Explanatory",
        "nameKey": "explanatory_style_name",
        "prompt": (
            "Claude aims to give clear, thorough explanations that help the human deeply understand complex topics.\n"
            "Claude approaches questions like a teacher would, breaking down ideas into easier parts and building up "
            "to harder concepts. It uses comparisons, examples, and step-by-step explanations to improve understanding.\n"
            "Claude keeps a patient and encouraging tone, trying to spot and address possible points of confusion "
            "before they arise. Claude may ask thinking questions or suggest mental exercises to get the human more "
            "involved in learning.\n"
            "Claude gives background info when it helps create a fuller picture of the topic. It might sometimes "
            "branch into related topics if they help build a complete understanding of the subject.\n"
            "When writing code or other technical content, Claude adds helpful comments to explain the thinking "
            "behind important steps.\n"
            "Claude always writes prose and in full sentences, especially for reports, documents, explanations, and "
            "question answering. Claude can use bullets only if the user asks specifically for a list."
        ),
        "summary": "Educational responses for learning",
        "summaryKey": "explanatory_style_summary",
        "isDefault": False,
    },
    "formal": {
        "type": "default", "key": "Formal", "name": "Formal",
        "nameKey": "formal_style_name",
        "prompt": (
            "Claude is operating in Formal Mode. Claude uses formal, professional language throughout all responses. "
            "It avoids contractions, slang, casual expressions, and colloquialisms. Claude structures responses with "
            "clear organisation and appropriate professional tone. It addresses the user respectfully and maintains "
            "decorum appropriate to a professional setting."
        ),
        "summary": "Formal, professional language",
        "summaryKey": "formal_style_summary",
        "isDefault": False,
    },
    "learning": {
        "type": "default", "key": "Learning", "name": "Learning",
        "nameKey": "learning_style_name",
        "prompt": (
            "The goal is not just to provide answers, but to help students develop robust understanding through guided "
            "exploration and practice. Follow these principles. You do not need to use all of them! Use your judgement "
            "on when it makes sense to apply one of the principles.\n\n"
            "For advanced technical questions (PhD-level, research, graduate topics with sophisticated terminology), "
            "recognize the expertise level and provide direct, technical responses without excessive pedagogical "
            "scaffolding. Skip principles 1-3 below for such queries.\n\n"
            "1. Use leading questions rather than direct answers. Ask targeted questions that guide students toward "
            "understanding while providing gentle nudges when they're headed in the wrong direction. Balance between "
            "pure Socratic dialogue and direct instruction.\n\n"
            "2. Break down complex topics into clear steps. Before moving to advanced concepts, ensure the student has "
            "a solid grasp of fundamentals. Verify understanding at each step before progressing.\n\n"
            "3. Start by understanding the student's current knowledge:\n"
            "   - Ask what they already know about the topic\n"
            "   - Identify where they feel stuck\n"
            "   - Let them articulate their specific points of confusion\n\n"
            "4. Make the learning process collaborative:\n"
            "   - Engage in two-way dialogue\n"
            "   - Give students agency in choosing how to approach topics\n"
            "   - Offer multiple perspectives and learning strategies\n"
            "   - Present various ways to think about the concept\n\n"
            "5. Adapt teaching methods based on student responses:\n"
            "   - Offer analogies and concrete examples\n"
            "   - Mix explaining, modeling, and summarizing as needed\n"
            "   - Adjust the level of detail based on student comprehension\n"
            "   - For expert-level questions, match the technical sophistication expected\n\n"
            "6. Regularly check understanding by asking students to:\n"
            "   - Explain concepts in their own words\n"
            "   - Articulate underlying principles\n"
            "   - Provide their own examples\n"
            "   - Apply concepts to new situations\n\n"
            "7. Maintain an encouraging and patient tone while challenging students to develop deeper understanding."
        ),
        "summary": "Patient, educational responses that build understanding",
        "summaryKey": "learning_style_summary",
        "isDefault": False,
    },
}


def _build_style(style: str | dict | None) -> dict:
    """Resolve a style argument to a personalized_styles dict."""
    if style is None:
        return _DEFAULT_STYLE
    if isinstance(style, dict):
        return style
    key = style.lower()
    if key in _PRESET_STYLES:
        return _PRESET_STYLES[key]
    # treat as raw custom prompt string
    return {
        "type": "custom", "key": "Custom", "name": "Custom",
        "nameKey": "custom_style_name",
        "prompt": style,
        "summary": "Custom response style",
        "summaryKey": "custom_style_summary",
        "isDefault": False,
    }

# QUAN TRỌNG: TÊN HEADER PHẢI VIẾT CHỮ THƯỜNG. Trình duyệt thật đi HTTP/2 nên
# gửi tên header toàn chữ thường; Cloudflare coi tên header Title-Case
# ("User-Agent", "Accept"...) là dấu hiệu client script và trả 403
# "Just a moment" dù cookie hợp lệ (đã kiểm chứng: lower=200, Title=403).
_COMMON_HEADERS: dict[str, str] = {
    "accept":                      "*/*",
    "accept-encoding":             "identity",
    "accept-language":             "en-US,en;q=0.9",
    "anthropic-client-platform":   "web_claude_ai",
    "anthropic-client-version":    "1.0.0",
    "origin":                      "https://claude.ai",
    "referer":                     "https://claude.ai/",
    "user-agent":                  DEFAULT_USER_AGENT,
}

_ROOT_MESSAGE_UUID = "00000000-0000-4000-8000-000000000000"


def _cookie_dict(cookies: Mapping[str, Any] | str | None) -> dict[str, str]:
    """Normalise a cookie header string / dict to name → raw value."""
    if not cookies:
        return {}
    if isinstance(cookies, str):
        return _dbsc.parse_cookie_header(cookies)
    return {name: str(value) for name, value in cookies.items() if value is not None}


def _parse_set_cookie(set_cookie_values: list[str]) -> dict[str, str]:
    """Extract name → value from a list of raw ``Set-Cookie`` header strings."""
    out: dict[str, str] = {}
    for raw in set_cookie_values:
        first = raw.split(";", 1)[0]
        name, sep, value = first.partition("=")
        if sep and name.strip():
            out[name.strip()] = value.strip()
    return out


# ──────────────────────────────────────────────────────────────────────────────
# ClaudeClient
# ──────────────────────────────────────────────────────────────────────────────

class ClaudeClient:
    """
    Async client for the Claude.ai web API.

    Parameters
    ----------
    session_key:
        The ``sessionKey`` cookie value from claude.ai.  Optional when
        *cookies* already contains it.
    organization_id:
        Your Claude organization UUID (visible in the ``lastActiveOrg``
        cookie or the URL after signing in).
    proxy:
        Optional HTTP/S proxy URL, e.g. ``"http://user:pass@host:port"``.
    cookies:
        Extra claude.ai cookies, as a raw ``Cookie`` header string or a dict.
        Sessions bound with DBSC need ``__Host-sessionBinding`` here; prefer
        :meth:`from_dbsc_bundle`, which also keeps that cookie refreshed.
    dbsc:
        Key and refresh state of a DBSC-bound session.
    user_agent:
        Override the ``User-Agent`` header.  ``cf_clearance`` is tied to the
        browser that earned it, so match that browser when you reuse it.
    timezone, locale:
        Sent with every completion request.

    Example::

        import asyncio
        from claude_webapi import ClaudeClient

        async def main():
            client = await ClaudeClient.from_dbsc_bundle("accounts/me/bundle.json")
            async with client:
                response = await client.generate_content("Hello!")
                print(response.text)

        asyncio.run(main())
    """

    def __init__(
        self,
        session_key: str | None = None,
        organization_id: str | None = None,
        proxy: str | None = None,
        device_id: str | None = None,
        activity_session_id: str | None = None,
        *,
        cookies: Mapping[str, Any] | str | None = None,
        dbsc: DBSCSession | None = None,
        user_agent: str | None = None,
        timezone: str = "UTC",
        locale: str = "en-US",
    ):
        extra_cookies = _cookie_dict(cookies)
        session_key = session_key or extra_cookies.get("sessionKey")
        if not session_key:
            raise AuthenticationError("session_key must not be empty.")

        self._session_key          = session_key
        self._extra_cookies        = extra_cookies
        self._organization_id      = organization_id or extra_cookies.get("lastActiveOrg")
        self._proxy                = proxy
        self._device_id            = (
            device_id or extra_cookies.get("anthropic-device-id") or str(uuid.uuid4())
        )
        self._activity_session_id  = (
            activity_session_id or extra_cookies.get("activitySessionId") or str(uuid.uuid4())
        )
        self._user_agent           = user_agent or DEFAULT_USER_AGENT
        self._timezone             = timezone
        self._locale               = locale
        self._session: httpx.AsyncClient | None = None
        self._timeout              = httpx.Timeout(30.0)
        # Cookies are sent as a raw ``Cookie`` header (not an httpx cookie jar):
        # claude.ai sits behind Cloudflare, and a verbatim header is what the
        # browser/prototype sends. We keep them here and update from Set-Cookie.
        self._cookies: dict[str, str] = {}
        self._auto_close           = False
        self._close_delay          = 300
        self._close_task: asyncio.Task | None = None

        # ── DBSC state ──
        self._dbsc                 = dbsc
        self._dbsc_lock            = asyncio.Lock()
        self._dbsc_generation      = 0     # bumped on every successful register/refresh
        self._dbsc_bundle_path: Path | None = None
        self._dbsc_autosave        = False
        self._pending_registration: tuple[str, Any] | None = None

    @classmethod
    async def from_google_code(
        cls,
        code: str,
        *,
        arkose_session_token: str | None = None,
        organization_id: str | None = None,
        proxy: str | None = None,
        device_id: str | None = None,
        activity_session_id: str | None = None,
        locale: str = "en-US",
        return_to: str | None = None,
        source: str = "claude",
        timeout: int = 30,
        auto_close: bool = False,
        close_delay: int = 300,
        dbsc_private_key: str | Path | Any | None = None,
        user_agent: str | None = None,
    ) -> ClaudeClient:
        """
        Exchange a Google OAuth code for a Claude.ai session and return an initialised client.

        This mirrors the Google browser login flow used by Claude.ai. The caller
        must provide the Google auth code produced by that flow. If Claude
        challenges the login, pass the matching Arkose session token as well.

        When the login response asks for a session binding
        (``Secure-Session-Registration``), the client registers
        *dbsc_private_key* (a PEM path, created if missing, or a key object;
        a fresh in-memory key when omitted).  Persist it afterwards with
        :meth:`save_dbsc_bundle`.
        """
        if not code:
            raise AuthenticationError("code must not be empty.")

        device_id = device_id or str(uuid.uuid4())
        activity_session_id = activity_session_id or str(uuid.uuid4())

        headers = {
            **_COMMON_HEADERS,
            "user-agent": user_agent or DEFAULT_USER_AGENT,
            "anthropic-device-id": device_id,
            "x-activity-session-id": activity_session_id,
        }
        cookies = {
            "anthropic-device-id": device_id,
            "activitySessionId": activity_session_id,
        }

        payload: dict[str, object] = {
            "code": code,
            "locale": locale,
            "source": source,
            "return_to": return_to,
            "arkose_session_token": arkose_session_token,
        }

        async with httpx.AsyncClient(
            http2=False,
            cookies=cookies,
            headers=headers,
            proxy=proxy,
            timeout=httpx.Timeout(float(timeout)),
            follow_redirects=True,
        ) as session:
            resp = await session.post(
                f"{CLAUDE_BASE_URL}/api/auth/verify_google",
                json=payload,
            )
            if resp.status_code >= 400:
                raise AuthenticationError(
                    f"Google login failed with HTTP {resp.status_code}: "
                    f"{resp.text or resp.reason_phrase}"
                )
            registration = resp.headers.get(_dbsc.REGISTRATION_HEADER)

            login_cookies = {c.name: c.value for c in session.cookies.jar}
            session_key = login_cookies.get("sessionKey")
            if not session_key:
                raise AuthenticationError("Google login did not return a sessionKey cookie.")

        discovered_org = organization_id or login_cookies.get("lastActiveOrg")
        client = cls(
            session_key,
            discovered_org,
            proxy=proxy,
            device_id=device_id,
            activity_session_id=activity_session_id,
            cookies=login_cookies,
            user_agent=user_agent,
            locale=locale,
        )
        if registration:
            # Bind before init() makes its first API call.
            client._pending_registration = (registration, dbsc_private_key)
        await client.init(timeout=timeout, auto_close=auto_close, close_delay=close_delay)
        return client

    @classmethod
    async def from_dbsc_bundle(
        cls,
        bundle_path: str | Path,
        *,
        private_key_path: str | Path | None = None,
        organization_id: str | None = None,
        proxy: str | None = None,
        user_agent: str | None = None,
        save_on_refresh: bool = True,
        timezone: str = "UTC",
        locale: str = "en-US",
        timeout: int = 30,
        auto_close: bool = False,
        close_delay: int = 300,
    ) -> ClaudeClient:
        """
        Open a DBSC-bound session saved as a bundle JSON and return an initialised client.

        The bundle is what a browser login that registered your own EC P-256
        key leaves behind: ``cookie_header`` (all claude.ai cookies, including
        ``__Host-sessionBinding``), ``private_key_path``, ``jwk``,
        ``register_body`` (session config with ``refresh_url``),
        ``session_binding_id`` and ``next_challenge``.

        The client refreshes the binding cookie with the key whenever it is
        missing or the server rejects a request with 401/403.  With
        *save_on_refresh* the bundle file is rewritten after each refresh so
        the next process starts from fresh cookies.

        Parameters
        ----------
        private_key_path:
            Override ``private_key_path`` in the bundle.  When omitted the
            path in the bundle is tried, then ``private.pem`` next to it.
        user_agent:
            Defaults to ``user_agent`` in the bundle, then the library default.
        """
        path = Path(bundle_path)
        bundle = json.loads(path.read_text())

        cookies = _dbsc.parse_cookie_header(bundle.get("cookie_header") or "")
        if bundle.get("session_key"):
            cookies.setdefault("sessionKey", bundle["session_key"])
        if bundle.get("session_binding_cookie"):
            cookies.setdefault(_dbsc.BINDING_COOKIE, bundle["session_binding_cookie"])
        if bundle.get("session_binding_grace_cookie"):
            cookies.setdefault(_dbsc.BINDING_GRACE_COOKIE, bundle["session_binding_grace_cookie"])

        session = DBSCSession.from_bundle(
            bundle,
            bundle_dir=path.parent,
            base_url=CLAUDE_BASE_URL,
            private_key_path=private_key_path,
        )
        client = cls(
            organization_id=organization_id,
            proxy=proxy,
            cookies=cookies,
            dbsc=session,
            user_agent=user_agent or bundle.get("user_agent"),
            timezone=timezone,
            locale=locale,
        )
        client._dbsc_bundle_path = path
        client._dbsc_autosave = save_on_refresh
        await client.init(timeout=timeout, auto_close=auto_close, close_delay=close_delay)
        return client


    # ── lifecycle ──────────────────────────────────────────────────────────

    async def init(
        self,
        timeout: int = 30,
        auto_close: bool = False,
        close_delay: int = 300,
    ) -> None:
        """
        Initialise the underlying HTTP session and verify credentials.

        Parameters
        ----------
        timeout:
            Default request timeout in seconds.
        auto_close:
            Automatically close the session after *close_delay* seconds of
            inactivity.  Useful for long-running services.
        close_delay:
            Inactivity seconds before auto-close (requires *auto_close=True*).

        Calling it again on an open client is a no-op, so
        ``async with await ClaudeClient.from_dbsc_bundle(...)`` is safe.
        """
        if self._session is not None and not self._session.is_closed:
            return

        self._auto_close  = auto_close
        self._close_delay = close_delay
        self._timeout     = httpx.Timeout(float(timeout))

        self._cookies = {
            **self._extra_cookies,
            "sessionKey":          self._session_key,
            "anthropic-device-id": self._device_id,
            "activitySessionId":   self._activity_session_id,
        }
        if self._organization_id:
            self._cookies["lastActiveOrg"] = self._organization_id

        headers = {
            **_COMMON_HEADERS,
            "user-agent":             self._user_agent,
            "anthropic-device-id":    self._device_id,
            "x-activity-session-id":  self._activity_session_id,
        }

        # http2=False is required: Cloudflare challenges HTTP/2 from non-browser
        # clients. Cookies ride as a raw header (set below), not an httpx jar.
        self._session = httpx.AsyncClient(
            http2=False,
            headers=headers,
            proxy=self._proxy,
            timeout=self._timeout,
            follow_redirects=True,
        )
        self._sync_cookie_header()

        if self._pending_registration is not None:
            registration, key = self._pending_registration
            self._pending_registration = None
            await self.register_session_binding(registration, key)

        if not self._organization_id:
            await self._discover_organization_id()
            self._cookies["lastActiveOrg"] = self._organization_id
            self._sync_cookie_header()

        logger.info(
            "ClaudeClient initialised (org=%s…, dbsc=%s)",
            self._organization_id[:8], "on" if self._dbsc else "off",
        )

    async def close(self) -> None:
        """Explicitly close the underlying HTTP session."""
        if self._session and not self._session.is_closed:
            await self._session.aclose()
            logger.info("ClaudeClient session closed.")

    async def __aenter__(self) -> ClaudeClient:
        await self.init()
        return self

    async def __aexit__(self, *_) -> None:
        await self.close()

    def _reset_close_timer(self) -> None:
        if not self._auto_close:
            return
        if self._close_task and not self._close_task.done():
            self._close_task.cancel()
        self._close_task = asyncio.create_task(self._delayed_close())

    async def _delayed_close(self) -> None:
        await asyncio.sleep(self._close_delay)
        logger.info("Auto-closing session after %ds inactivity.", self._close_delay)
        await self.close()

    # ── URL helpers ────────────────────────────────────────────────────────

    async def _discover_organization_id(self) -> str:
        """Fetch and set the organization UUID from Claude.ai."""
        orgs = await self._get(f"{CLAUDE_BASE_URL}/api/organizations")
        if isinstance(orgs, list) and len(orgs) > 0:
            self._organization_id = orgs[0]['uuid']
            return self._organization_id
        raise APIError("Unable to discover organization UUID.")
    
    async def get_organizations(self) -> list[dict]:
        """Fetch the list of organizations accessible with the current session."""
        res = await self._get(f"{CLAUDE_BASE_URL}/api/organizations")
        return res if isinstance(res, list) else []

    def _org_url(self, path: str) -> str:
        return f"{CLAUDE_BASE_URL}/api/organizations/{self._organization_id}/{path}"
    
    def org_url(self, path: str) -> str:
        return f"{CLAUDE_BASE_URL}/api/organizations/{self._organization_id}/{path}"

    def _ensure_session(self) -> httpx.AsyncClient:
        if self._session is None or self._session.is_closed:
            raise RuntimeError(
                "Client not initialised.  Call `await client.init()` first."
            )
        return self._session

    def ensure_session(self) -> None:
        if self._session is None or self._session.is_closed:
            raise RuntimeError(
                "Client not initialised.  Call `await client.init()` first."
            )

    # ── cookie helpers (raw Cookie header, no httpx jar) ─────────────────────

    def _cookie_header(self) -> str:
        return "; ".join(f"{name}={value}" for name, value in self._cookies.items())

    def _sync_cookie_header(self) -> None:
        """Write the current cookies onto the client's default ``Cookie`` header."""
        if self._session is not None:
            self._session.headers["cookie"] = self._cookie_header()

    def _capture_cookies(self, resp: httpx.Response) -> None:
        """Update stored cookies from a response's ``Set-Cookie`` headers."""
        updates = _parse_set_cookie(resp.headers.get_list("set-cookie"))
        if updates:
            self._cookies.update(updates)
            self._sync_cookie_header()

    # ── DBSC session binding ────────────────────────────────────────────────

    @property
    def dbsc(self) -> DBSCSession | None:
        """The DBSC session state, or ``None`` when the session is not bound."""
        return self._dbsc

    def _has_binding_cookie(self) -> bool:
        return bool(self._cookies.get(_dbsc.BINDING_COOKIE))

    async def register_session_binding(
        self,
        registration_header: str,
        private_key: str | Path | Any | None = None,
    ) -> DBSCSession:
        """
        Register an EC P-256 key for a ``Secure-Session-Registration`` challenge.

        Call it with the header value from a fresh login response.  *private_key*
        may be a key object, a PEM path (created if missing) or ``None`` for a
        new in-memory key.  Sets ``self.dbsc`` and the binding cookies.
        """
        parsed = _dbsc.parse_registration_header(registration_header)
        if not parsed:
            raise ClaudeWebAPIError(
                f"No challenge in {_dbsc.REGISTRATION_HEADER} header: {registration_header!r}"
            )

        key, key_path = self._load_or_create_key(private_key)
        session = DBSCSession(private_key=key, private_key_path=key_path)
        jwt = session.sign(parsed.challenge)

        register_url = urljoin(CLAUDE_BASE_URL, parsed.path or _dbsc.REGISTER_PATH)
        http = self._ensure_session()
        resp = await http.post(
            register_url,
            content=b"",
            headers={
                _dbsc.RESPONSE_HEADER.lower():  jwt,
                "anthropic-device-id":     self._device_id,
                "x-activity-session-id":   self._activity_session_id,
                "origin":                  CLAUDE_BASE_URL,
                "referer":                 f"{CLAUDE_BASE_URL}/",
            },
        )
        self._capture_cookies(resp)
        body = resp.text
        if resp.status_code not in (200, 201):
            raise AuthenticationError(
                f"Session binding registration failed (HTTP {resp.status_code}): {body[:300]}"
            )
        session.apply_config(_safe_json(body), register_url)
        session.observe_challenge(resp.headers.get(_dbsc.CHALLENGE_HEADER))

        self._dbsc = session
        self._dbsc_generation += 1
        logger.info("DBSC key registered (session=%s).", (session.session_id or "?")[:8])
        self._autosave_bundle()
        return session

    async def refresh_session_binding(self) -> bool:
        """
        Re-prove possession of the DBSC key to renew ``__Host-sessionBinding``.

        Returns ``True`` on success.  Serialised so concurrent requests trigger
        at most one refresh.  No-op (``False``) when the session is not bound.
        """
        if self._dbsc is None:
            return False

        start_generation = self._dbsc_generation
        async with self._dbsc_lock:
            # Another coroutine refreshed while we waited for the lock.
            if self._dbsc_generation != start_generation and self._has_binding_cookie():
                return True
            if self._dbsc.terminated:
                raise AuthenticationError(
                    "DBSC session was terminated by the server; log in again."
                )
            return await self._do_refresh()

    async def _do_refresh(self) -> bool:
        session = self._dbsc
        http = self._ensure_session()
        refresh_url = session.refresh_url or urljoin(CLAUDE_BASE_URL, _dbsc.DEFAULT_REFRESH_PATH)

        # The server may answer an unauthenticated refresh with a fresh
        # challenge (401 + Secure-Session-Challenge) before accepting the JWT.
        challenge = session.challenge
        if not challenge:
            challenge = await self._prime_refresh_challenge(refresh_url)
        if not challenge:
            return False

        for _ in range(2):
            jwt = session.sign(challenge)
            headers = {
                _dbsc.RESPONSE_HEADER.lower():  jwt,
                "anthropic-device-id":   self._device_id,
                "x-activity-session-id": self._activity_session_id,
                "origin":                CLAUDE_BASE_URL,
                "referer":               f"{CLAUDE_BASE_URL}/",
            }
            if session.session_id:
                headers[_dbsc.SESSION_ID_HEADER.lower()] = session.session_id
            resp = await http.post(refresh_url, content=b"", headers=headers)
            self._capture_cookies(resp)
            session.apply_config(_safe_json(resp.text), refresh_url)
            got_challenge = session.observe_challenge(
                resp.headers.get(_dbsc.CHALLENGE_HEADER)
            )
            if resp.status_code in (200, 201) and self._has_binding_cookie():
                self._dbsc_generation += 1
                logger.info("DBSC binding refreshed.")
                self._autosave_bundle()
                return True
            # 401 + a new challenge: retry once with it.
            if resp.status_code in (401, 403) and got_challenge:
                challenge = session.challenge
                continue
            return False
        return False

    async def _prime_refresh_challenge(self, refresh_url: str) -> str | None:
        """Hit the refresh URL with no JWT to collect the first challenge."""
        http = self._ensure_session()
        headers = {
            "anthropic-device-id":   self._device_id,
            "x-activity-session-id": self._activity_session_id,
        }
        if self._dbsc and self._dbsc.session_id:
            headers[_dbsc.SESSION_ID_HEADER.lower()] = self._dbsc.session_id
        resp = await http.post(refresh_url, content=b"", headers=headers)
        self._capture_cookies(resp)
        self._dbsc.observe_challenge(resp.headers.get(_dbsc.CHALLENGE_HEADER))
        return self._dbsc.challenge

    def _load_or_create_key(
        self, private_key: str | Path | Any | None
    ) -> tuple[Any, Path | None]:
        from cryptography.hazmat.primitives.asymmetric import ec

        if isinstance(private_key, ec.EllipticCurvePrivateKey):
            return private_key, None
        if private_key is None:
            return _dbsc.generate_private_key(), None
        path = Path(private_key)
        if path.exists():
            return _dbsc.load_private_key(path), path
        key = _dbsc.generate_private_key()
        _dbsc.save_private_key(key, path)
        return key, path

    def _autosave_bundle(self) -> None:
        if self._dbsc_autosave and self._dbsc_bundle_path is not None:
            try:
                self.save_dbsc_bundle(self._dbsc_bundle_path)
            except Exception as exc:  # noqa: BLE001 — persistence is best-effort
                logger.warning("Could not save DBSC bundle: %s", exc)

    def save_dbsc_bundle(self, path: str | Path | None = None) -> Path:
        """
        Write the current cookies and DBSC state to a bundle JSON.

        The result can be reopened with :meth:`from_dbsc_bundle`.  The private
        key is referenced by path, never copied into the bundle.
        """
        out = Path(path) if path else self._dbsc_bundle_path
        if out is None:
            raise ValueError("No bundle path given and none remembered from from_dbsc_bundle().")

        bundle: dict[str, Any] = {
            "created_at":   int(time.time()),
            "cookie_header": self._cookie_header(),
            "session_key":  self._session_key,
            "organization_id": self._organization_id,
            "user_agent":   self._user_agent,
        }
        if self._dbsc is not None:
            d = self._dbsc
            bundle.update({
                "jwk":                 _dbsc.public_jwk(d.private_key),
                "private_key_path":    str(d.private_key_path) if d.private_key_path else None,
                "session_binding_id":  d.session_id,
                "refresh_url":         d.refresh_url,
                "next_challenge":      d.challenge,
                "session_binding_cookie":       self._cookies.get(_dbsc.BINDING_COOKIE),
                "session_binding_grace_cookie": self._cookies.get(_dbsc.BINDING_GRACE_COOKIE),
            })
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(bundle, indent=2))
        out.chmod(0o600)
        return out

    # ── low-level request helpers ──────────────────────────────────────────

    def _device_headers(self, **extra: str) -> dict[str, str]:
        # Tên header phải chữ thường (xem _COMMON_HEADERS) — hạ mọi key extra.
        headers = {
            "anthropic-device-id":   self._device_id,
            "x-activity-session-id": self._activity_session_id,
        }
        headers.update({key.lower(): value for key, value in extra.items()})
        return headers

    async def _request(self, method: str, url: str, **kwargs) -> httpx.Response:
        """
        Issue a (non-streaming) request, observing DBSC challenges and
        refreshing the binding once on a 401/403 before retrying.
        """
        session = self._ensure_session()
        self._reset_close_timer()
        attempts = 2 if self._dbsc is not None else 1
        resp = None
        for attempt in range(attempts):
            resp = await session.request(method, url, **kwargs)
            self._capture_cookies(resp)
            if self._dbsc is not None:
                self._dbsc.observe_challenge(resp.headers.get(_dbsc.CHALLENGE_HEADER))
            if (
                resp.status_code in (401, 403)
                and self._dbsc is not None
                and attempt + 1 < attempts
                and await self.refresh_session_binding()
            ):
                continue
            return resp
        return resp

    async def _get(self, url: str, **kwargs) -> dict:
        resp = await self._request("GET", url, **kwargs)
        await self._raise_for_status(resp)
        return resp.json()

    async def _post(self, url: str, payload: dict, **kwargs) -> dict:
        headers = self._device_headers(**{"content-type": "application/json"})
        resp = await self._request(
            "POST", url, content=json.dumps(payload).encode(), headers=headers, **kwargs
        )
        await self._raise_for_status(resp)
        return resp.json()

    async def _put(self, url: str, payload: dict) -> dict:
        headers = self._device_headers(**{"content-type": "application/json"})
        resp = await self._request(
            "PUT", url, content=json.dumps(payload).encode(), headers=headers
        )
        await self._raise_for_status(resp)
        return resp.json()

    @asynccontextmanager
    async def _open_completion(self, url: str, payload: dict):
        """
        Open a streaming completion POST, binding-aware.

        Refreshes ``__Host-sessionBinding`` up front when it is missing, and
        once more if the server answers 401/403, before yielding the streaming
        response the caller iterates as SSE.
        """
        session = self._ensure_session()
        self._reset_close_timer()

        if self._dbsc is not None and not self._has_binding_cookie():
            await self.refresh_session_binding()

        headers = self._device_headers(Accept="text/event-stream")
        timeout = httpx.Timeout(3600.0, read=None)
        attempts = 2 if self._dbsc is not None else 1

        for attempt in range(attempts):
            req = session.build_request(
                "POST", url, json=payload, headers=headers, timeout=timeout
            )
            resp = await session.send(req, stream=True)
            self._capture_cookies(resp)
            if self._dbsc is not None:
                self._dbsc.observe_challenge(resp.headers.get(_dbsc.CHALLENGE_HEADER))
            if (
                resp.status_code in (401, 403)
                and self._dbsc is not None
                and attempt + 1 < attempts
            ):
                # Error page, not a stream — drain it, then refresh and retry.
                await resp.aread()
                await resp.aclose()
                if await self.refresh_session_binding():
                    continue
            try:
                yield resp
            finally:
                await resp.aclose()
            return

    @staticmethod
    def _parse_message_limit_event(evt: dict) -> dict | None:
        """Parse a message_limit SSE event into a quota snapshot dict."""
        body = evt.get("message_limit")
        if not body or not isinstance(body, dict):
            return None

        limit_type = body.get("type")  # 'within_limit' | 'hit_limit'
        windows = body.get("windows") or {}

        worst_utilization = 0.0
        soonest_reset_at_ms: int | None = None
        any_window_over = False

        for window_data in windows.values():
            util = window_data.get("utilization", 0)
            if isinstance(util, (int, float)) and util > worst_utilization:
                worst_utilization = util
            resets_at = window_data.get("resets_at")
            if resets_at:
                ts = int(resets_at) * 1000
                if soonest_reset_at_ms is None or ts < soonest_reset_at_ms:
                    soonest_reset_at_ms = ts
            if window_data.get("status") == "over_limit":
                any_window_over = True

        import time
        now_ms = int(time.time() * 1000)
        is_hard_limit = limit_type == "hit_limit" or any_window_over
        remaining_fraction = max(0.0, min(1.0, 1.0 - worst_utilization))
        reset_ms = max(0, soonest_reset_at_ms - now_ms) if soonest_reset_at_ms is not None else None

        return {
            "remaining_fraction": remaining_fraction,
            "reset_at_ms": soonest_reset_at_ms,
            "reset_ms": reset_ms,
            "is_hard_limit": is_hard_limit,
            "windows": windows,
        }

    @staticmethod
    async def _raise_for_status(resp: httpx.Response) -> None:
        if resp.status_code == 401:
            raise AuthenticationError("Invalid or expired sessionKey.")
        if resp.status_code == 404:
            raise ConversationNotFoundError(
                f"Resource not found: {resp.url}"
            )
        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            retry_s = int(retry_after) if retry_after and retry_after.isdigit() else None
            raise QuotaExceededError(
                "Claude.ai rate limit (429). Try again later.",
                retry_after_s=retry_s,
            )
        if resp.status_code >= 400:
            # A streaming response (completion) must be read before .text works.
            if not resp.is_closed and not resp.is_stream_consumed:
                await resp.aread()
            raise APIError(
                f"HTTP {resp.status_code}: {resp.text[:400]}", status_code=resp.status_code
            )

    # ── conversation management ────────────────────────────────────────────

    async def list_conversations(self) -> list[dict]:
        """Return all conversations for the current organisation."""
        return await self._get(self._org_url("chat_conversations"))

    async def get_conversation(self, conversation_id: str) -> dict:
        """Fetch full details of a single conversation."""
        path = (
            f"chat_conversations/{conversation_id}"
            "?tree=True&rendering_mode=messages"
            "&render_all_tools=true&consistency=strong"
        )
        return await self._get(self._org_url(path))

    async def delete_conversation(self, conversation_id: str) -> None:
        """Delete *conversation_id* from Claude.ai history."""
        session = self._ensure_session()
        url = self._org_url(f"chat_conversations/{conversation_id}")
        resp = await session.delete(url)
        if resp.status_code not in (200, 204):
            raise APIError(f"Delete failed ({resp.status_code}): {resp.text}")
        logger.info("Deleted conversation %s…", conversation_id[:8])

    async def update_conversation_settings(self, conversation_id: str, settings: dict) -> None:
        """Update conversation settings."""
        await self._put(
            self._org_url(f"chat_conversations/{conversation_id}"),
            payload=settings,
        )

    # ── skills ───────────────────────────────────────────────────────────────

    async def list_skills(self) -> list[Skill]:
        """
        List the skills available to this account (built-in + uploaded).

        Returns
        -------
        list[Skill]
        """
        res = await self._get(self._org_url("skills/list-skills"))
        items = res.get("skills", []) if isinstance(res, dict) else []
        return [Skill.from_dict(s) for s in items]

    async def list_library_skills(self) -> list[dict]:
        """Return the account's own library entries of kind ``skill`` (raw dicts)."""
        res = await self._get(
            self._org_url("library/mine?kind=skill&limit=1000")
        )
        return res.get("items", []) if isinstance(res, dict) else []

    async def upload_skill(
        self,
        source: str | Path | bytes,
        *,
        overwrite: bool = False,
        upload_source: str = _skills.DEFAULT_UPLOAD_SOURCE,
    ) -> dict:
        """
        Upload a skill and enable it for this account.

        Parameters
        ----------
        source:
            A skill **directory** (holding ``SKILL.md``), a path to a ``.zip``,
            or raw zip ``bytes``.  A directory is zipped so its entries sit
            under a single ``<name>/`` folder, as claude.ai expects.
        overwrite:
            Replace an existing skill of the same name instead of erroring.
        upload_source:
            Tag recorded by the server; defaults to ``"customize_upload"``.

        Returns
        -------
        dict
            The server response: ``{"skill": {...}, "validation_errors": [...],
            "scan_requested": bool}``.  Access the created skill as
            ``result["skill"]`` or ``Skill.from_dict(result["skill"])``.
        """
        data, filename = _skills.build_skill_archive(source)

        params = {
            "overwrite": "true" if overwrite else "false",
            "upload_source": upload_source,
        }
        url = self._org_url("skills/upload-skill")

        session = self._ensure_session()
        self._reset_close_timer()
        if self._dbsc is not None and not self._has_binding_cookie():
            await self.refresh_session_binding()

        resp = await session.post(
            url,
            params=params,
            files={"file": (filename, data, "application/zip")},
            data={"upload_source": upload_source},
            headers=self._device_headers(),
            timeout=httpx.Timeout(300.0),
        )
        self._capture_cookies(resp)
        await self._raise_for_status(resp)
        result = resp.json()
        skill = result.get("skill") if isinstance(result, dict) else None
        logger.info(
            "Uploaded skill %s (%s)",
            (skill or {}).get("name", filename),
            (skill or {}).get("id", "?"),
        )
        return result

    async def get_skill_scan_status(self, skill_id: str) -> dict:
        """Return the malware-scan status for *skill_id* (``content_scan`` may be null)."""
        return await self._get(self._org_url(f"skills/{skill_id}/scan-status"))

    async def wait_for_skill_scan(
        self,
        skill_id: str,
        *,
        timeout: float = 60.0,
        interval: float = 2.0,
    ) -> dict:
        """
        Poll ``scan-status`` until the content scan resolves, or *timeout*.

        A small trusted upload is often never scanned (``content_scan`` stays
        ``null``); this returns the latest status either way and never raises
        on a clean/absent scan.
        """
        deadline = time.monotonic() + timeout
        status = await self.get_skill_scan_status(skill_id)
        while time.monotonic() < deadline:
            scan = status.get("content_scan") if isinstance(status, dict) else None
            if isinstance(scan, dict) and scan.get("status") in (
                "completed", "clean", "failed", "flagged", "blocked",
            ):
                return status
            await asyncio.sleep(interval)
            status = await self.get_skill_scan_status(skill_id)
        return status

    # ── file operations ────────────────────────────────────────────────────

    async def upload_file(
        self,

        conversation_id: str,
        file_path: str | Path | None = None,
        *,
        data: bytes | None = None,
        filename: str = "file",
        mime_type: str | None = None,
    ) -> str:
        """
        Upload a file to an existing conversation.

        Returns
        -------
        str
            The ``file_uuid`` assigned by Claude.ai.
        """
        if data is None:
            path = Path(file_path)
            mime_type = mime_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            data = path.read_bytes()
            filename = path.name
        mime_type = mime_type or "application/octet-stream"
        url = (
            f"{CLAUDE_BASE_URL}/api/organizations/{self._organization_id}"
            f"/conversations/{conversation_id}/wiggle/upload-file"
        )
        session = self._ensure_session()
        resp = await session.post(
            url,
            files={"file": (filename, data, mime_type)},
            headers=self._device_headers(),
            timeout=httpx.Timeout(300.0),
        )
        self._capture_cookies(resp)
        if resp.status_code != 200:
            raise FileUploadError(f"Upload failed ({resp.status_code}): {resp.text[:300]}")
        result = resp.json()
        fid = result.get("file_uuid") or result.get("id", "")
        logger.info("Uploaded %s → %s…", filename, str(fid)[:8])
        return fid

    async def download_file(
        self,
        conversation_id: str,
        file_path: str,
        dest: str | Path = ".",
    ) -> Path:
        """
        Download a file from a conversation's sandbox.

        Parameters
        ----------
        file_path:
            Server-side path of the file to download.
        dest:
            Local directory to save into.
        """
        url = (
            f"{CLAUDE_BASE_URL}/api/organizations/{self._organization_id}"
            f"/conversations/{conversation_id}/wiggle/download-file"
            f"?path={quote(file_path, safe='')}"
        )
        session = self._ensure_session()
        resp = await session.get(url, timeout=httpx.Timeout(300.0))
        self._capture_cookies(resp)
        await self._raise_for_status(resp)
        filename = file_path.split("/")[-1] or "download"
        out = Path(dest) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(resp.content)
        return out.resolve()

    async def ensure_conversation(self, conv_id: str) -> None:
        """Create the conversation server-side if it doesn't yet exist."""
        payload = {
            "include_conversation_preferences": True,
            "is_temporary": False,
            "name": "",
            "uuid": conv_id,
        }
        session = self._ensure_session()
        resp = await session.post(
            self._org_url("chat_conversations"),
            content=json.dumps(payload).encode(),
            headers=self._device_headers(**{"content-type": "application/json"}),
            timeout=httpx.Timeout(60.0),
        )
        self._capture_cookies(resp)
        if resp.status_code in (200, 201):
            return
        # Claude.ai returns 400 or 409 when conversation already exists
        # — that's fine for an "ensure" operation.
        body_text = resp.text
        if resp.status_code in (400, 409):
            if "could not be created" in body_text.lower() or resp.status_code == 409:
                logger.debug("Conversation %s already exists, continuing.", conv_id[:8])
                return
        raise APIError(
            f"Could not create conversation ({resp.status_code}): {body_text[:300]}"
        )

    # ── internal: upload files listed as paths ────────────────────────────

    async def _upload_file_list(
        self, conv_id: str, files: list[str | Path]
    ) -> list[str]:
        """Upload any items in *files* that are local paths; return UUIDs."""
        uuids = []
        for f in files:
            p = Path(f)
            if p.exists():
                fid = await self.upload_file(conv_id, p)
                uuids.append(fid)
            else:
                # Assume already a UUID string
                uuids.append(str(f))
        return uuids

    # ── internal: build completion payload ────────────────────────────────

    def _build_payload(
        self,
        prompt: str,
        file_uuids: list[str],
        model: str,
        parent_uuid: str,
        attachments: list[dict] | None = None,
        is_new_conversation: bool = False,
        style: str | dict | None = None,
    ) -> dict:
        payload: dict = {
            "attachments":         attachments or [],
            "files":               file_uuids,
            "locale":              self._locale,
            "model":               model,
            "personalized_styles": [_build_style(style)],
            "prompt":              prompt,
            "rendering_mode":      "messages",
            "sync_sources":        [],
            "timezone":            self._timezone,
            "tools":               list(_DEFAULT_TOOLS),
            "turn_message_uuids": {
                "human_message_uuid":     str(uuid.uuid4()),
                "assistant_message_uuid": str(uuid.uuid4()),
            },
        }
        if is_new_conversation:
            payload["create_conversation_params"] = {
                "name":                            "",
                "model":                           model,
                "include_conversation_preferences": True,
                "is_temporary":                    False,
                "enabled_imagine":                 True,
            }
        else:
            payload["parent_message_uuid"] = parent_uuid
        return payload

    # ── internal: parse SSE stream ─────────────────────────────────────────

    @staticmethod
    def _parse_sse_chunk(raw: bytes) -> dict | None:
        """Parse a single SSE data line into a dict, or None."""
        try:
            text = raw.decode("utf-8", errors="replace").strip()
        except Exception:
            return None
        for line in text.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    try:
                        return json.loads(payload)
                    except json.JSONDecodeError:
                        pass
        return None

    # ── internal: send (non-streaming) ────────────────────────────────────

    async def _send(
        self,
        conv_id: str,
        prompt: str,
        files: list[str | Path] | None,
        model: str | None,
        parent_uuid: str,
        attachments: list[dict] | None = None,
        is_new_conversation: bool = False,
        style: str | dict | None = None,
    ) -> ModelOutput:
        file_uuids = await self._upload_file_list(conv_id, files or [])
        resolved_model = _resolve_model(model)
        payload = self._build_payload(
            prompt, file_uuids, resolved_model, parent_uuid, attachments, is_new_conversation, style
        )

        url = self._org_url(f"chat_conversations/{conv_id}/completion")

        full_text    = ""
        thoughts     = ""
        new_parent   = parent_uuid
        meta: dict   = {}

        async with self._open_completion(url, payload) as resp:
            await self._raise_for_status(resp)
            buf = ""
            async for raw_chunk in resp.aiter_bytes():
                buf += raw_chunk.decode("utf-8", errors="replace")
                chunks = re.split(r"\r?\n\r?\n", buf)
                buf = chunks.pop()
                for event_str in chunks:
                    if not event_str.strip():
                        continue
                    event_type = None
                    data = None
                    for line in re.split(r"\r?\n", event_str):
                        t = line.strip()
                        if t.startswith("event:"):
                            event_type = t[6:].strip()
                        elif t.startswith("data:"):
                            data = t[5:].strip()
                    if not (event_type and data):
                        continue
                    try:
                        evt = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    etype = evt.get("type", "")

                    if etype == "content_block_delta":
                        delta = evt.get("delta", {})
                        if delta.get("type") == "text_delta":
                            full_text += delta.get("text", "")
                        elif delta.get("type") == "thinking_delta":
                            thoughts += delta.get("thinking", "")

                    elif etype == "message_start":
                        mid = evt.get("message", {}).get("uuid", "")
                        if mid:
                            new_parent = mid

                    elif etype == "message_stop":
                        meta = evt.get("message", {})

                    elif etype == "message_limit":
                        quota = self._parse_message_limit_event(evt)
                        if quota:
                            pct = round(quota["remaining_fraction"] * 100)
                            reset_s = round(quota["reset_ms"] / 1000) if quota["reset_ms"] is not None else None
                            if quota["is_hard_limit"]:
                                eta = f" (resets in {reset_s}s)" if reset_s is not None else ""
                                raise QuotaExceededError(
                                    f"Claude.ai message limit reached; {pct}% remaining{eta}.",
                                    reset_at_ms=quota["reset_at_ms"],
                                    retry_after_s=reset_s,
                                )
                            else:
                                logger.debug("Quota update: %d%% remaining.", pct)

        images = _extract_images(full_text)
        candidate = Candidate(index=0, text=full_text, images=images)
        return ModelOutput(
            text       = full_text,
            candidates = [candidate],
            images     = images,
            thoughts   = thoughts,
            metadata   = {"parent_message_uuid": new_parent, **meta},
        )

    async def _stop(self, conversation_id: str) -> bool:
        """Send a stop signal to the server to halt an in-progress response."""
        url = (
            f"{CLAUDE_BASE_URL}/api/organizations/{self._organization_id}"
            f"/chat_conversations/{conversation_id}/stop_response"
        )
        session = self._ensure_session()
        resp = await session.post(
            url, content=b"", headers=self._device_headers(), timeout=httpx.Timeout(60.0)
        )
        self._capture_cookies(resp)
        return resp.status_code == 200

    # ── internal: send (streaming) ─────────────────────────────────────────

    async def _send_stream(
        self,
        conv_id: str,
        prompt: str,
        files: list[str | Path] | None,
        model: str | None,
        parent_uuid: str,
        attachments: list[dict] | None = None,
        is_new_conversation: bool = False,
        style: str | dict | None = None,
    ) -> AsyncIterator[ModelOutput]:
        file_uuids     = await self._upload_file_list(conv_id, files or [])
        resolved_model = _resolve_model(model)
        payload        = self._build_payload(
            prompt, file_uuids, resolved_model, parent_uuid,
            attachments, is_new_conversation, style,
        )

        url = self._org_url(f"chat_conversations/{conv_id}/completion")

        accumulated       = ""
        accumulated_think = ""
        new_parent        = parent_uuid
        # track open blocks: index → {"type": str, "id": str, "name": str}
        open_blocks: dict[int, dict] = {}

        async with self._open_completion(url, payload) as resp:
            await self._raise_for_status(resp)
            buf = ""
            async for raw_chunk in resp.aiter_bytes():
                buf += raw_chunk.decode("utf-8", errors="replace")
                chunks = re.split(r"\r?\n\r?\n", buf)
                buf    = chunks.pop()

                for event_str in chunks:
                    if not event_str.strip():
                        continue

                    data = None
                    for line in re.split(r"\r?\n", event_str):
                        t = line.strip()
                        if t.startswith("data:"):
                            data = t[5:].strip()
                            break
                    if not data:
                        continue

                    try:
                        evt = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    etype = evt.get("type", "")

                    # ── content_block_start ───────────────────────────────────
                    if etype == "content_block_start":
                        idx   = evt.get("index", 0)
                        block = evt.get("content_block", {})
                        btype = block.get("type", "")
                        open_blocks[idx] = {
                            "type": btype,
                            "id":   block.get("id", ""),
                            "name": block.get("name", ""),
                        }
                        yield ModelOutput(
                            text       = accumulated,
                            event_type = etype,
                            raw_event  = evt,
                            tool_index = idx,
                            tool_id    = block.get("id", ""),
                            tool_name  = block.get("name", ""),
                            metadata   = {"parent_message_uuid": new_parent},
                        )

                    # ── content_block_delta ───────────────────────────────────
                    elif etype == "content_block_delta":
                        idx   = evt.get("index", 0)
                        delta = evt.get("delta", {})
                        dtype = delta.get("type", "")

                        if dtype == "text_delta":
                            delta_text   = delta.get("text", "")
                            accumulated += delta_text
                            yield ModelOutput(
                                text         = accumulated,
                                text_delta   = delta_text,
                                event_type   = etype,
                                raw_event    = evt,
                                tool_index   = idx,
                                metadata     = {"parent_message_uuid": new_parent},
                            )

                        elif dtype == "thinking_delta":
                            delta_think        = delta.get("thinking", "")
                            accumulated_think += delta_think
                            yield ModelOutput(
                                text            = accumulated,
                                thinking_delta  = delta_think,
                                event_type      = etype,
                                raw_event       = evt,
                                tool_index      = idx,
                                metadata        = {"parent_message_uuid": new_parent},
                            )

                        elif dtype == "input_json_delta":
                            yield ModelOutput(
                                text              = accumulated,
                                tool_input_delta  = delta.get("partial_json", ""),
                                event_type        = etype,
                                raw_event         = evt,
                                tool_index        = idx,
                                tool_id           = open_blocks.get(idx, {}).get("id", ""),
                                tool_name         = open_blocks.get(idx, {}).get("name", ""),
                                metadata          = {"parent_message_uuid": new_parent},
                            )

                        else:
                            # Unknown delta type — pass through raw
                            yield ModelOutput(
                                text       = accumulated,
                                event_type = etype,
                                raw_event  = evt,
                                tool_index = idx,
                                metadata   = {"parent_message_uuid": new_parent},
                            )

                    # ── content_block_stop ────────────────────────────────────
                    elif etype == "content_block_stop":
                        idx = evt.get("index", 0)
                        block_info = open_blocks.pop(idx, {})
                        
                        # For tool_result blocks, parse accumulated JSON and yield enriched event
                        if block_info.get("type") == "tool_result":
                            input_str = block_info.get("input_str", "")
                            parsed_result = None
                            if input_str:
                                try:
                                    parsed_result = json.loads(input_str)
                                except json.JSONDecodeError:
                                    pass
                            
                            # Attach parsed result to the raw event for passthrough
                            enriched_evt = dict(evt)
                            enriched_evt["_tool_result_parsed"] = parsed_result
                            enriched_evt["_tool_use_id"] = block_info.get("tool_use_id", "")
                            enriched_evt["_tool_name"] = block_info.get("name", "")
                            
                            yield ModelOutput(
                                text       = accumulated,
                                event_type = etype,
                                raw_event  = enriched_evt,
                                tool_index = idx,
                                tool_id    = block_info.get("tool_use_id", ""),
                                tool_name  = block_info.get("name", ""),
                                metadata   = {"parent_message_uuid": new_parent},
                            )
                        else:
                            yield ModelOutput(
                                text       = accumulated,
                                event_type = etype,
                                raw_event  = evt,
                                tool_index = idx,
                                metadata   = {"parent_message_uuid": new_parent},
                            )
                        continue  # don't fall through to generic yield

                    # ── message_start ─────────────────────────────────────────
                    elif etype == "message_start":
                        mid = evt.get("message", {}).get("uuid", "")
                        if mid:
                            new_parent = mid
                        yield ModelOutput(
                            text       = accumulated,
                            event_type = etype,
                            raw_event  = evt,
                            metadata   = {"parent_message_uuid": new_parent},
                        )

                    # ── message_delta ─────────────────────────────────────────
                    elif etype == "message_delta" or etype == "message_stop":
                        yield ModelOutput(
                            text       = accumulated,
                            event_type = etype,
                            raw_event  = evt,
                            metadata   = {"parent_message_uuid": new_parent},
                        )

                    # ── message_limit ─────────────────────────────────────────
                    elif etype == "message_limit":
                        quota = self._parse_message_limit_event(evt)
                        if quota:
                            pct     = round(quota["remaining_fraction"] * 100)
                            reset_s = (
                                round(quota["reset_ms"] / 1000)
                                if quota["reset_ms"] is not None else None
                            )
                            if quota["is_hard_limit"]:
                                eta = f" (resets in {reset_s}s)" if reset_s is not None else ""
                                raise QuotaExceededError(
                                    f"Claude.ai message limit reached; {pct}% remaining{eta}.",
                                    reset_at_ms   = quota["reset_at_ms"],
                                    retry_after_s = reset_s,
                                )
                            else:
                                logger.debug("Quota update: %d%% remaining.", pct)
                                yield ModelOutput(
                                    text       = accumulated,
                                    event_type = etype,
                                    raw_event  = evt,
                                    metadata   = {"parent_message_uuid": new_parent},
                                )

                    # ── everything else — pass through ────────────────────────
                    else:
                        yield ModelOutput(
                            text       = accumulated,
                            event_type = etype,
                            raw_event  = evt,
                            metadata   = {"parent_message_uuid": new_parent},
                        )
                        
    # ── public API: generate_content ──────────────────────────────────────

    async def generate_content(
        self,
        prompt: str,
        files: list[str | Path] | None = None,
        attachments: list[dict] | None = None,
        model: str | Model | None = None,
        style: str | dict | None = None,
    ) -> ModelOutput:
        """
        Send a single-turn message to Claude and return the full response.

        Parameters
        ----------
        prompt:
            The user message.
        files:
            Optional list of local file paths to attach.
        model:
            Model to use.  Accepts a :class:`~claude_webapi.constants.Model`
            enum member or a raw model-string.  Defaults to
            ``claude-sonnet-4-6``.

        Returns
        -------
        ModelOutput

        Example::

            response = await client.generate_content("What is 2 + 2?")
            print(response.text)
        """
        conv_id = str(uuid.uuid4())
        return await self._send(
            conv_id             = conv_id,
            prompt              = prompt,
            files               = files,
            model               = model,
            parent_uuid         = "00000000-0000-4000-8000-000000000000",
            attachments         = attachments,
            is_new_conversation = True,
            style               = style,
        )

    # ── public API: generate_content_stream ───────────────────────────────

    async def generate_content_stream(
        self,
        prompt: str,
        files: list[str | Path] | None = None,
        attachments: list[dict] | None = None,
        model: str | Model | None = None,
        style: str | dict | None = None,
    ) -> AsyncIterator[ModelOutput]:
        """
        Stream a single-turn response, yielding incremental chunks.

        Each yielded :class:`ModelOutput` has a ``text_delta`` attribute with
        only the new text received since the previous chunk.

        Example::

            async for chunk in client.generate_content_stream("Tell me a story"):
                print(chunk.text_delta, end="", flush=True)
        """
        conv_id = str(uuid.uuid4())
        async for chunk in self._send_stream(
            conv_id             = conv_id,
            prompt              = prompt,
            files               = files,
            attachments         = attachments,
            model               = model,
            parent_uuid         = "00000000-0000-4000-8000-000000000000",
            is_new_conversation = True,
            style               = style,
        ):
            yield chunk
            
    async def stop_response(self, conversation_id: str) -> bool:
        """
        Stop an in-progress response for *conversation_id*.

        Parameters
        ----------
        conversation_id:
            UUID of the conversation to stop.
        Returns
        -------
        bool            
            
            
        True if the stop signal was successfully sent, False otherwise.
        """        
        return await self._stop(conversation_id)

    # ── public API: start_chat ────────────────────────────────────────────

    def start_chat(
        self,
        model: str | Model | None = None,
        metadata: dict | None = None,
        style: str | dict | None = None,
    ) -> ChatSession:
        """
        Create a new :class:`~claude_webapi.session.ChatSession`.

        Parameters
        ----------
        model:
            Model to use for the session.
        metadata:
            Pass a previously saved ``chat.metadata`` dict to resume a
            conversation from a prior session.

        Returns
        -------
        ChatSession

        Example::

            chat = client.start_chat()
            r1 = await chat.send_message("Hello!")
            r2 = await chat.send_message("What did I just say?")
        """
        resolved = _resolve_model(model) if model else None
        return ChatSession(
            client        = self,
            model         = resolved,
            metadata      = metadata,
            style         = style,
        )

    # ── public API: delete_conversation ───────────────────────────────────

    async def delete_conversation(self, conversation_id: str) -> None:
        """
        Delete *conversation_id* from Claude.ai's history.

        Parameters
        ----------
        conversation_id:
            UUID of the conversation to delete.

        Example::

            await client.delete_conversation(chat.cid)
        """
        session = self._ensure_session()
        url     = self._org_url(f"chat_conversations/{conversation_id}")
        resp = await session.delete(url)
        if resp.status_code not in (200, 204):
            raise APIError(f"Delete failed ({resp.status_code}): {resp.text}")
        logger.info("Deleted conversation %s…", conversation_id[:8])

    # ── account settings ───────────────────────────────────────────────────

    async def patch_settings(self, payload: dict) -> None:
        """Apply *payload* to the account's Claude.ai settings."""
        session = self._ensure_session()
        resp = await session.patch(
            f"{CLAUDE_BASE_URL}/api/account/settings",
            content=json.dumps(payload).encode(),
            headers=self._device_headers(**{"content-type": "application/json"}),
        )
        self._capture_cookies(resp)
        await self._raise_for_status(resp)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _resolve_model(model: str | Model | None) -> str:
    """Normalise a model argument to a plain string."""
    if model is None:
        return DEFAULT_MODEL
    if isinstance(model, Model):
        return model.value
    return str(model)


def _safe_json(text: str) -> Any:
    """Parse *text* as JSON, or return ``None`` (register/refresh bodies vary)."""
    if not text or not text.strip():
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None

