"""Offline test of the Find agent with a scripted stand-in for Gemini, the real data and the real tools:
    uv run python -m pytest tests/test_find.py -q

Checks: a search fills the page's cards; the claim inquiry stops for approval and does NOT run until the
owner approves; the owner's edits are what gets approved; cancelling means the tool never runs; a failed
embedding or rerank still returns matches, labeled 'possible' at most.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["SESSIONS_DB"] = str(Path(tempfile.mkdtemp()) / "test_find.db")
os.environ["FIND_METHOD"] = "hybrid"  # no LLM rerank offline
os.environ.setdefault("EMBEDDER", "spacy")

from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

import find_agent

TOOL_RUNS: list[str] = []  # names of tools that actually executed


def _call(name, args):
    return ResponseFunctionToolCall(type="function_call", call_id=f"c{time.time_ns()}", name=name,
                                    arguments=json.dumps(args), id=f"fc{time.time_ns()}", status="completed")


def _text(text):
    return ResponseOutputMessage(type="message", id=f"m{time.time_ns()}", role="assistant", status="completed",
                                 content=[ResponseOutputText(type="output_text", text=text, annotations=[])])


MONTHS = "january february march april may june july august september october november december".split()


def _search_args(text: str) -> dict | None:
    """A crude reading of the owner's message, standing in for the model's. None if there's no date."""
    import re

    t = text.lower()
    m = re.search(r"(" + "|".join(MONTHS) + r")\s+(\d{1,2})", t)
    if not m:
        return None
    month = MONTHS.index(m.group(1)) + 1
    zip_ = re.search(r"\b(7\d{4})\b", t)
    age = re.search(r"(?:about|is|he's|she's)\s+(?:a\s+)?(\d+|a year|one year)", t)
    words = [w for w in ("brindle", "white", "black", "gray", "brown", "tan") if w in t]
    breed = next((b for b in ("pit bull", "lab", "maltese", "husky", "chihuahua", "shepherd") if b in t), "")
    return {"species": "Cat" if "cat" in t else "Dog", "lost_date": f"2026-{month:02d}-{int(m.group(2)):02d}",
            "breed": breed, "colors": " and ".join(words),
            "sex": "Female" if re.search(r"\b(she|her)\b", t) else "Male" if re.search(r"\b(he|his)\b", t) else "unknown",
            "age_years": (1.0 if age and not age.group(1).isdigit() else float(age.group(1))) if age else None,
            "lost_zip": zip_.group(1) if zip_ else None}


class Scripted(Model):
    """Plays the Find agent: ask for a missing date, search on a description, prepare an inquiry for 'mine'."""

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs,
                           tracing, *, previous_response_id=None, conversation_id=None, prompt=None):
        items = [{"role": "user", "content": input}] if isinstance(input, str) else list(input)
        users = [i["content"] for i in items if isinstance(i, dict) and i.get("role") == "user"]
        last_user = str(users[-1])
        outputs = [i for i in items if isinstance(i, dict) and i.get("type") == "function_call_output"]
        last = items[-1] if items else {}
        say = lambda text: ModelResponse(output=[_text(text)], usage=Usage(), response_id=None)
        call = lambda name, args: ModelResponse(output=[_call(name, args)], usage=Usage(), response_id=None)
        if isinstance(last, dict) and last.get("type") == "function_call_output":
            out = last["output"] if isinstance(last["output"], str) else json.dumps(last["output"])
            if "rejected" in out.lower() or "cancel" in out.lower():
                return say("No problem, I won't prepare it. Tell me if another one looks like your pet.")
            data = json.loads(out) if out.startswith("{") else {}
            if "inquiry" in data:
                return say("Your inquiry is ready below. Call or email the shelter soon: strays are held for 72 hours.")
            if data.get("matches"):
                n = len(data["matches"])
                return say(f"I found {n} possible match{'es' if n > 1 else ''} in {data['searched']}. The first one looks "
                           "closest. Strays are held for 72 hours, so call the shelter soon if one looks right.")
            return say("I didn't find a reliable match. I can widen the search window, and the shelter's live "
                       "found-pet list may have newer animals.")
        if "could be mine" in last_user or "mine" in last_user:
            search = json.loads(next(o["output"] for o in reversed(outputs) if "matches" in str(o["output"])))
            rid = next((m["record_id"] for m in search["matches"] if m["record_id"] in last_user), search["matches"][0]["record_id"])
            details = last_user.split("How to tell it's mine:")[-1].split(".")[0].strip() if "How to tell" in last_user \
                else "red collar, white patch on chest"
            import re

            name = re.search(r"My name is ([^.]+)\.", last_user)
            contact = re.search(r"Contact me at (.+?)\.?$", last_user)
            return call("prepare_claim_inquiry", {"record_id": rid, "identifying_details": details,
                                                  "owner_name": name.group(1) if name else "",
                                                  "owner_contact": contact.group(1) if contact else ""})
        if "widen" in last_user:
            first = next((u for u in users if _search_args(str(u))), None)
            return call("search_shelter", {**_search_args(str(first)), "window": "expanded"})
        args = _search_args(last_user) or next((_search_args(str(u) + " " + last_user) for u in users[:-1] if _search_args(str(u) + " " + last_user)), None)
        if args is None:
            return say("I'm sorry. When did your pet go missing, and is it a dog or a cat?")
        return call("search_shelter", args)

    def stream_response(self, *a, **k):
        raise NotImplementedError


find_agent.find_agent.model = Scripted()
for t in find_agent.find_agent.tools:  # record which tools really execute
    original = t.on_invoke_tool

    async def wrapped(ctx, args, _name=t.name, _orig=original):
        TOOL_RUNS.append(_name)
        return await _orig(ctx, args)

    t.on_invoke_tool = wrapped

app = FastAPI()
app.include_router(find_agent.router)
client = TestClient(app)


def test_search_then_approve_with_edits():
    TOOL_RUNS.clear()
    r = client.post("/find/chat", json={"message": "My black lab went missing on March 1 near 78704"}).json()
    sid = r["session_id"]
    assert r["matches"] and all(m["match"] in ("strong", "possible") for m in r["matches"])
    assert all(m["match"] == "possible" for m in r["matches"]), "no LLM check ran, so nothing may be 'strong'"
    assert r["approval"] is None and TOOL_RUNS == ["search_shelter"]

    r = client.post("/find/chat", json={"message": "the first one is mine", "session_id": sid}).json()
    assert r["approval"] and "Animal ID" in r["approval"]["draft"]
    assert "prepare_claim_inquiry" not in TOOL_RUNS, "the tool must not run before the owner approves"
    assert r["inquiry"] is None

    edited = r["approval"]["draft"].replace("[your name]", "Bo")
    r = client.post("/find/approve", json={"session_id": sid, "approve": True, "inquiry": edited}).json()
    assert TOOL_RUNS.count("prepare_claim_inquiry") == 1
    assert r["inquiry"]["text"] == edited, "the owner's edited draft is what was approved"
    assert r["approval"] is None


def test_cancel_never_runs_the_tool():
    TOOL_RUNS.clear()
    sid = client.post("/find/chat", json={"message": "My black lab went missing March 1"}).json()["session_id"]
    r = client.post("/find/chat", json={"message": "that one is mine", "session_id": sid}).json()
    assert r["approval"]
    r = client.post("/find/approve", json={"session_id": sid, "approve": False}).json()
    assert "prepare_claim_inquiry" not in TOOL_RUNS and r["inquiry"] is None


def test_missing_date_gets_one_question():
    r = client.post("/find/chat", json={"message": "I lost my dog, please help"}).json()
    assert "?" in r["response"] and not r["matches"]


def test_search_survives_a_dead_embedding_service(monkeypatch):
    monkeypatch.setattr(find_agent.finder, "load_store", lambda *a: (None, "semantic search unavailable (test)"))
    TOOL_RUNS.clear()
    r = client.post("/find/chat", json={"message": "My black lab went missing on March 1"}).json()
    assert r["matches"] and r["search"]["method_used"] == "bm25" and r["search"]["fallback"]


def install():
    """For tests/demo_server.py: the scripted model is already in place once this module is imported."""


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))
