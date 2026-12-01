"""
Model constants and other enumerations for claude_webapi.
"""
from __future__ import annotations

from enum import Enum


class Model(Enum):
    """
    Named Claude models available on Claude.ai.

    Pass any member to ``generate_content`` or ``start_chat`` via the
    ``model`` argument.  You can also pass a raw model-string directly
    (e.g. ``model="claude-opus-5-5"``).

    Example::

        from claude_webapi.constants import Model
        response = await client.generate_content("Hi", model=Model.SONNET)
    """

    # ── Claude 5.x ────────────────────────────────────────────────────────
    OPUS         = "claude-opus-5-5"
    SONNET       = "claude-sonnet-5-5"
    HAIKU        = "claude-haiku-5-5"
    FABLE        = "claude-fable-5-2"

    DEFAULT      = "claude-opus-5-5"

    @property
    def model_name(self) -> str:
        return self.value


#: Default model used when no model is specified.
DEFAULT_MODEL: str = Model.DEFAULT.value

CLAUDE_BASE_URL: str = "https://claude.ai"

#: User-Agent string sent with every request.  Match the browser that produced
#: your ``cf_clearance`` cookie — Cloudflare ties that cookie to the UA.
DEFAULT_USER_AGENT: str = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/156.0.0.0 Safari/537.36"
)
