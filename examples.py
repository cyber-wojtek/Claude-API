"""
claude_webapi — usage examples
"""
import asyncio
import json
from pathlib import Path

from claude_webapi import ClaudeClient, set_log_level
from claude_webapi.constants import Model
from claude_webapi.exceptions import QuotaExceededError, AuthenticationError

SESSION_KEY     = "sk-ant-..."
ORGANIZATION_ID = None
GOOGLE_AUTH_CODE = "..."
ARKOSE_SESSION_TOKEN = None
DBSC_BUNDLE     = "accounts/me/bundle.json"

# ─── 0. DBSC bundle (recommended) ─────────────────────────────────────────────

async def example_dbsc_bundle():
    client = await ClaudeClient.from_dbsc_bundle(DBSC_BUNDLE)
    async with client:
        response = await client.generate_content("What is the capital of France?")
        print(response.text)


# ─── 1. Basic single-turn generation (raw sessionKey) ────────────────────────

async def example_basic():
    async with ClaudeClient(SESSION_KEY, ORGANIZATION_ID) as client:
        response = await client.generate_content("What is the capital of France?", model=Model.SONNET)
        print(response.text)


# ─── 1b. Browser-based Google auth ───────────────────────────────────────────

async def example_browser_auth():
    client = await ClaudeClient.from_google_code(
        GOOGLE_AUTH_CODE,
        arkose_session_token=ARKOSE_SESSION_TOKEN,
        dbsc_private_key="accounts/me/private.pem",
    )
    async with client:
        response = await client.generate_content("What is the capital of France?", model=Model.SONNET)
        print(response.text)
        client.save_dbsc_bundle(DBSC_BUNDLE)  # reuse next time with from_dbsc_bundle


# ─── 2. Generation with a file attachment ────────────────────────────────────

async def example_with_file():
    async with ClaudeClient(SESSION_KEY, ORGANIZATION_ID) as client:
        response = await client.generate_content(
            "Summarise this document and list the three key takeaways.",
            files=["report.pdf"],
        )
        print(response.text)


# ─── 3. Multi-turn conversation ───────────────────────────────────────────────

async def example_chat():
    async with ClaudeClient(SESSION_KEY, ORGANIZATION_ID) as client:
        chat = client.start_chat()

        r1 = await chat.send_message("My favourite colour is indigo.")
        print("Claude:", r1.text)

        r2 = await chat.send_message("What did I just tell you?")
        print("Claude:", r2.text)   # Should mention indigo


# ─── 4. Resume a previous conversation ───────────────────────────────────────

async def example_resume():
    # First session
    async with ClaudeClient(SESSION_KEY, ORGANIZATION_ID) as client:
        chat = client.start_chat()
        await chat.send_message("The codeword is WATERMELON.")
        saved_metadata = chat.metadata

    with open("session.json", "w") as f:
        json.dump(saved_metadata, f)

    # Later session (e.g. after restarting the process)
    with open("session.json") as f:
        loaded_metadata = json.load(f)

    async with ClaudeClient(SESSION_KEY, ORGANIZATION_ID) as client:
        resumed_chat = client.start_chat(metadata=loaded_metadata)
        r = await resumed_chat.send_message("What was the codeword?")
        print(r.text)   # → WATERMELON


# ─── 5. Streaming output ─────────────────────────────────────────────────────

async def example_streaming():
    async with ClaudeClient(SESSION_KEY, ORGANIZATION_ID) as client:
        print("Claude: ", end="")
        async for chunk in client.generate_content_stream(
            "Write a haiku about the Python programming language."
        ):
            print(chunk.text_delta, end="", flush=True)
        print()


# ─── 6. Streaming in a chat session ──────────────────────────────────────────

async def example_chat_streaming():
    async with ClaudeClient(SESSION_KEY, ORGANIZATION_ID) as client:
        chat = client.start_chat(model=Model.SONNET)
        print("Claude: ", end="")
        async for chunk in chat.send_message_stream(
            "Explain how Python's GIL works in simple terms."
        ):
            print(chunk.text_delta, end="", flush=True)
        print()

        # Follow-up (context preserved)
        r2 = await chat.send_message("Give me a one-line analogy for it.")
        print("Claude:", r2.text)


# ─── 7. Model selection ──────────────────────────────────────────────────────

async def example_model_selection():
    async with ClaudeClient(SESSION_KEY, ORGANIZATION_ID) as client:
        # Fast and cheap
        r_haiku = await client.generate_content(
            "Give me a quick summary of TCP/IP in one sentence.",
            model=Model.HAIKU,
        )
        print(f"Haiku: {r_haiku.text}")

        # Most capable
        r_opus = await client.generate_content(
            "Design a microservices architecture for a ride-sharing app.",
            model=Model.OPUS,
        )
        print(f"Opus: {r_opus.text[:300]}…")


# ─── 8. Custom style (acts as a system prompt) ───────────────────────────────

async def example_custom_style():
    async with ClaudeClient(SESSION_KEY, ORGANIZATION_ID) as client:
        # claude.ai has no separate system prompt; a custom style string fills
        # that role (also accepts the "concise"/"explanatory"/… presets).
        chat = client.start_chat(
            style=(
                "You are a Socratic tutor. Never give direct answers. "
                "Only ask guiding questions."
            )
        )
        r = await chat.send_message("What is recursion?")
        print(r.text)


# ─── 9. File download from Claude's sandbox ──────────────────────────────────

async def example_file_download():
    async with ClaudeClient(SESSION_KEY, ORGANIZATION_ID) as client:
        chat = client.start_chat()
        await chat.send_message(
            "Write a Python script that prints the first 10 primes "
            "and save it as primes.py"
        )
        local = await client.download_file(chat.cid, "primes.py", dest="./downloads")
        print(f"Downloaded to: {local}")


# ─── 10. Error handling ───────────────────────────────────────────────────────

async def example_error_handling():
    async with ClaudeClient(SESSION_KEY, ORGANIZATION_ID) as client:
        try:
            r = await client.generate_content("Hello!")
            print(r.text)
        except AuthenticationError:
            print("Bad sessionKey — please re-authenticate.")
        except QuotaExceededError:
            print("Message limit hit. Try again later.")


# ─── 11. Delete a conversation ───────────────────────────────────────────────

async def example_delete():
    async with ClaudeClient(SESSION_KEY, ORGANIZATION_ID) as client:
        chat = client.start_chat()
        await chat.send_message("Temporary chat.")
        print(f"Conversation ID: {chat.cid}")

        await chat.delete()
        print("Conversation deleted.")


# ─── 12. Logging ─────────────────────────────────────────────────────────────

async def example_logging():
    set_log_level("DEBUG")
    async with ClaudeClient(SESSION_KEY, ORGANIZATION_ID) as client:
        r = await client.generate_content("Hello!")
        print(r.text)


# ─── 13. Upload and use an Agent Skill ───────────────────────────────────────

async def example_skill_upload_and_use():
    async with ClaudeClient(SESSION_KEY, ORGANIZATION_ID) as client:
        # Upload a skill folder (must contain SKILL.md) — zipped automatically.
        result = await client.upload_skill("skills/tet-greeting-card", overwrite=True)
        skill = result["skill"]
        print(f"Uploaded {skill['name']} ({skill['id']}), enabled={skill['enabled']}")

        # Wait for the content scan to settle (no-op when nothing is scanned).
        await client.wait_for_skill_scan(skill["id"])

        # List what the account can use now.
        for s in await client.list_skills():
            print(" -", s.name, "(on)" if s.enabled else "(off)")

        # The enabled skill is offered to the model automatically.
        r = await client.generate_content(
            "Tạo thiệp chúc Tết cho ảnh chân dung này.",
            files=["portrait.jpg"],
        )
        print(r.text)


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Run whichever example you like:
    asyncio.run(example_basic())

