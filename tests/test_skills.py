"""Tests for the skill archive builder and Skill model (claude_webapi.skills)."""
from __future__ import annotations

import io
import zipfile

import pytest

from claude_webapi import skills


def _make_skill_dir(tmp_path, name="tet-greeting-card", with_manifest=True):
    root = tmp_path / name
    (root / "references").mkdir(parents=True)
    if with_manifest:
        (root / "SKILL.md").write_text("# Tet greeting card\n")
    (root / "references" / "notes.md").write_text("notes")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "junk.pyc").write_bytes(b"\x00")
    return root


# ── archive from a directory ─────────────────────────────────────────────────

def test_build_archive_from_directory(tmp_path):
    root = _make_skill_dir(tmp_path)
    data, filename = skills.build_skill_archive(root)

    assert filename == "tet-greeting-card.zip"
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = set(zf.namelist())
    # single top-level folder == skill name, manifest included
    assert "tet-greeting-card/SKILL.md" in names
    assert "tet-greeting-card/references/notes.md" in names
    # junk dirs are skipped
    assert not any("__pycache__" in n for n in names)


def test_build_archive_directory_without_manifest(tmp_path):
    root = _make_skill_dir(tmp_path, with_manifest=False)
    with pytest.raises(FileNotFoundError):
        skills.build_skill_archive(root)


# ── archive from a .zip ──────────────────────────────────────────────────────

def test_build_archive_from_zip_passthrough(tmp_path):
    root = _make_skill_dir(tmp_path)
    data, _ = skills.build_skill_archive(root)
    zip_path = tmp_path / "packaged.zip"
    zip_path.write_bytes(data)

    out, filename = skills.build_skill_archive(zip_path)
    assert filename == "packaged.zip"
    assert out == data


def test_build_archive_from_zip_without_manifest(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("some/other.txt", "x")
    zip_path = tmp_path / "bad.zip"
    zip_path.write_bytes(buf.getvalue())
    with pytest.raises(ValueError):
        skills.build_skill_archive(zip_path)


def test_build_archive_from_bytes(tmp_path):
    root = _make_skill_dir(tmp_path)
    data, _ = skills.build_skill_archive(root)
    out, filename = skills.build_skill_archive(data)
    assert filename == "skill.zip"
    assert out == data


def test_build_archive_rejects_non_zip_file(tmp_path):
    f = tmp_path / "SKILL.md"
    f.write_text("# not a zip")
    with pytest.raises(ValueError):
        skills.build_skill_archive(f)


def test_build_archive_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        skills.build_skill_archive(tmp_path / "nope")


# ── Skill model ──────────────────────────────────────────────────────────────

def test_skill_from_dict():
    s = skills.Skill.from_dict({
        "id": "skill_019CrP1GjgDu7RRABkgp4xcy",
        "name": "tet-greeting-card",
        "description": "Playbook for the Tet greeting card video service.",
        "enabled": True,
        "source": "plugin",
        "creator_type": "user",
        "backing_plugin_id": "plugin_01Vi3c3Nb7KQDECmTd9znHJQ",
        "skill_directory": "skills/tet-greeting-card",
    })
    assert s.id == "skill_019CrP1GjgDu7RRABkgp4xcy"
    assert s.name == "tet-greeting-card"
    assert s.enabled is True
    assert s.backing_plugin_id == "plugin_01Vi3c3Nb7KQDECmTd9znHJQ"
    assert "tet-greeting-card" in repr(s)
    assert s.raw["skill_directory"] == "skills/tet-greeting-card"
