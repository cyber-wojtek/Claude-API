"""
Agent Skills support for claude.ai.

A skill is a folder with a ``SKILL.md`` (plus any helper files) that teaches
Claude a repeatable task. claude.ai takes a skill as a **zip** whose single
top-level folder is the skill name, e.g.::

    tet-greeting-card/
        SKILL.md
        references/...

Uploading it (``POST /api/organizations/<org>/skills/upload-skill``) stores the
skill, enables it, and backs it with a generated plugin. Once enabled a skill
is offered to the model automatically on later completions — there is no
per-message field to attach one.

This module holds the archive builder and the :class:`Skill` view;
:class:`~claude_webapi.client.ClaudeClient` drives the HTTP side.
"""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SKILL_MANIFEST = "SKILL.md"

#: ``upload_source`` the claude.ai "customize → upload" button sends.
DEFAULT_UPLOAD_SOURCE = "customize_upload"

# Noise never worth shipping inside a skill archive.
_SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".idea", ".DS_Store"}


@dataclass
class Skill:
    """A skill as returned by ``list-skills`` / ``upload-skill``."""

    id: str
    name: str
    description: str = ""
    enabled: bool = False
    source: str | None = None
    creator_type: str | None = None
    backing_plugin_id: str | None = None
    skill_directory: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    raw: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Skill:
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            description=data.get("description") or "",
            enabled=bool(data.get("enabled")),
            source=data.get("source"),
            creator_type=data.get("creator_type"),
            backing_plugin_id=data.get("backing_plugin_id"),
            skill_directory=data.get("skill_directory"),
            created_at=data.get("created_at"),
            updated_at=data.get("updated_at"),
            raw=data,
        )

    def __repr__(self) -> str:
        state = "enabled" if self.enabled else "disabled"
        return f"<Skill {self.name!r} id={self.id!r} {state}>"


def _zip_bytes_has_manifest(data: bytes) -> bool:
    """True when *data* is a zip whose single top-level folder holds SKILL.md."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
    return any(Path(n).name == SKILL_MANIFEST for n in names)


def _zip_directory(root: Path) -> tuple[bytes, str]:
    """Zip *root* so entries are ``<root.name>/<relpath>``; requires SKILL.md."""
    if not (root / SKILL_MANIFEST).is_file():
        raise FileNotFoundError(f"{root} has no {SKILL_MANIFEST}; not a skill folder.")

    prefix = root.name
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(root.rglob("*")):
            if path.is_dir():
                continue
            if any(part in _SKIP_DIRS for part in path.relative_to(root).parts):
                continue
            arcname = f"{prefix}/{path.relative_to(root).as_posix()}"
            zf.write(path, arcname)
    return buf.getvalue(), f"{prefix}.zip"


def build_skill_archive(source: str | Path | bytes) -> tuple[bytes, str]:
    """
    Resolve *source* into ``(zip_bytes, filename)`` ready to upload.

    *source* may be:

    * a path to a skill **directory** (containing ``SKILL.md``) — zipped here;
    * a path to an existing ``.zip`` — read as-is (validated to hold SKILL.md);
    * raw ``bytes`` of a zip — validated and passed through.
    """
    if isinstance(source, bytes):
        if not _zip_bytes_has_manifest(source):
            raise ValueError(f"zip bytes contain no {SKILL_MANIFEST}.")
        return source, "skill.zip"

    path = Path(source)
    if path.is_dir():
        return _zip_directory(path)
    if not path.is_file():
        raise FileNotFoundError(f"skill source not found: {path}")
    if path.suffix.lower() != ".zip":
        raise ValueError(f"skill file must be a .zip or a directory, got: {path.name}")

    data = path.read_bytes()
    if not _zip_bytes_has_manifest(data):
        raise ValueError(f"{path.name} contains no {SKILL_MANIFEST} at a folder root.")
    return data, path.name
