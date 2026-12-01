"""Client-level tests for the skill endpoints, via httpx.MockTransport (no network)."""
from __future__ import annotations

import httpx
import pytest

from claude_webapi import skills
from claude_webapi.client import ClaudeClient
from claude_webapi.constants import CLAUDE_BASE_URL

ORG = "org-1"


class SkillServer:
    def __init__(self, scan_sequence=None):
        self.requests: list[httpx.Request] = []
        self._scan = list(scan_sequence or [{"content_scan": None, "version": "0001"}])

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path.endswith("/skills/list-skills"):
            return httpx.Response(200, json={"skills": [
                {"id": "skill_1", "name": "tet-greeting-card", "enabled": True,
                 "source": "plugin", "backing_plugin_id": "plugin_1"},
                {"id": "google-workspace", "name": "google-workspace", "enabled": True,
                 "source": "anthropic-example"},
            ]})
        if "/skills/upload-skill" in path:
            return httpx.Response(200, json={
                "skill": {"id": "skill_1", "name": "tet-greeting-card", "enabled": True,
                          "source": "plugin", "backing_plugin_id": "plugin_1",
                          "skill_directory": "skills/tet-greeting-card"},
                "validation_errors": [],
                "scan_requested": False,
            })
        if path.endswith("/scan-status"):
            nxt = self._scan.pop(0) if len(self._scan) > 1 else self._scan[0]
            return httpx.Response(200, json=nxt)
        if "library/mine" in path:
            return httpx.Response(200, json={"items": [
                {"id": "plugin_1", "name": "tet-greeting-card", "presents_as": "skill"},
            ]})
        return httpx.Response(404, json={"error": "not found"})


def _client(server: SkillServer) -> ClaudeClient:
    client = ClaudeClient(session_key="sk", organization_id=ORG)
    client._session = httpx.AsyncClient(transport=httpx.MockTransport(server.handler))
    client._cookies = {"sessionKey": "sk"}
    client._sync_cookie_header()
    return client


@pytest.mark.asyncio
async def test_list_skills_parses_into_models():
    client = _client(SkillServer())
    result = await client.list_skills()
    assert len(result) == 2
    assert result[0].name == "tet-greeting-card"
    assert result[0].enabled is True
    assert all(isinstance(s, skills.Skill) for s in result)
    await client.close()


@pytest.mark.asyncio
async def test_upload_skill_from_directory(tmp_path):
    root = tmp_path / "tet-greeting-card"
    root.mkdir()
    (root / "SKILL.md").write_text("# Tet greeting card\n")

    server = SkillServer()
    client = _client(server)
    result = await client.upload_skill(root, overwrite=True)

    assert result["skill"]["id"] == "skill_1"
    req = next(r for r in server.requests if "upload-skill" in r.url.path)
    assert req.method == "POST"
    assert dict(req.url.params) == {"overwrite": "true", "upload_source": "customize_upload"}
    assert req.headers["content-type"].startswith("multipart/form-data")
    assert b"tet-greeting-card.zip" in req.content
    await client.close()


@pytest.mark.asyncio
async def test_list_library_skills():
    client = _client(SkillServer())
    items = await client.list_library_skills()
    assert items and items[0]["presents_as"] == "skill"
    await client.close()


@pytest.mark.asyncio
async def test_get_skill_scan_status():
    client = _client(SkillServer())
    status = await client.get_skill_scan_status("skill_1")
    assert status == {"content_scan": None, "version": "0001"}
    await client.close()


@pytest.mark.asyncio
async def test_wait_for_skill_scan_resolves_on_completion():
    seq = [
        {"content_scan": None, "version": "0001"},
        {"content_scan": {"status": "scanning"}, "version": "0001"},
        {"content_scan": {"status": "completed", "verdict": "clean"}, "version": "0001"},
    ]
    client = _client(SkillServer(scan_sequence=seq))
    final = await client.wait_for_skill_scan("skill_1", timeout=5, interval=0.01)
    assert final["content_scan"]["status"] == "completed"
    await client.close()
