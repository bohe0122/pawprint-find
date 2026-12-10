"""The Find agent: an owner describes a lost pet in their own words, and the agent searches the shelter's
intake records, explains the closest matches, and drafts a claim inquiry the owner must approve.

    owner's message
        -> Find agent (one agent, three tools)
             search_shelter         hybrid search + LLM rerank over intake records (finder.py)
             get_animal_details     one record, with its last known status
             prepare_claim_inquiry  needs the owner's approval before it runs (human in the loop)
        -> reply + match cards for the page

Human in the loop. prepare_claim_inquiry is declared with needs_approval=True, so the Agents SDK stops the run
before the tool executes and returns an interruption instead. The page shows the owner the draft; the run
only continues (and the tool only runs) after the owner approves it in a second request, /find/approve.
Rejecting it tells the agent the owner said no. PawPrint never sends anything: an approved inquiry is
text for the owner to send or bring to the shelter, with the shelter's official contact details.
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal

from agents import (Agent, ModelSettings, RunContextWrapper, Runner, RunState, SQLiteSession, function_tool,
                    set_tracing_disabled)
from agents.extensions.models.litellm_model import LitellmModel
from fastapi import APIRouter
from pydantic import BaseModel

import finder
import live_data

set_tracing_disabled(True)  # the SDK's default tracing uploads to OpenAI; we use Gemini (as in app.py)

# Same model setup as the research agents in app.py (Gemini on Vertex AI, or an AI Studio key in .env)
MODEL_NAME = os.environ.get("FIND_MODEL", os.environ.get("MODEL", "vertex_ai/gemini-3.5-flash"))
MODEL = LitellmModel(model=MODEL_NAME, api_key=None if not MODEL_NAME.startswith("vertex_ai/") else "unused")
SETTINGS = ModelSettings(extra_args={"timeout": 60, "num_retries": 1}
                         | ({"vertex_location": "global"} if MODEL_NAME.startswith("vertex_ai/") else {}))
SESSIONS_DB = os.environ.get("SESSIONS_DB", "conversations.db")
SEARCH_METHOD = os.environ.get("FIND_METHOD", "hybrid+rerank")
MAX_MATCHES = 5

# From austintexas.gov (Lost & Found and Reclaim Your Pet pages), checked Dec 4, 2026
SHELTER = {
    "name": "Austin Animal Center",
    "address": "7201 Levander Loop, Building A, Austin, TX 78702",
    "reclaim_phone": "512-978-0556",
    "reclaim_email": "animal.reclaim@austintexas.gov",
    "hours": "Reclaim desk daily from 11 a.m. (the city's pages list 6 p.m. and 7 p.m. closing; call to confirm)",
    "hold": "Stray pets are held for 72 hours, then released for adoption or transfer.",
    "bring": "Proof the pet is yours (vet records or photos) and your photo ID.",
    "search_online": "https://austintexaslostandfound.shelterbuddy.com/search/?s=found&newsearch=yes",
    "lost_and_found": "https://www.austintexas.gov/animal-services/lost-and-found-pets",
}


@dataclass
class FindContext:
    """One owner's search, shared by the tools and the page. The model never sees it directly."""

    cards: dict[str, dict] = field(default_factory=dict)  # record_id -> the card the page shows
    last_search: dict = field(default_factory=dict)  # method used, fallback, window, pool size
    edited_inquiry: str | None = None  # the owner's edits to the draft, set before approval
    inquiry: dict | None = None  # the approved inquiry
    searches: list[dict] = field(default_factory=list)  # every search this session ran, for evals and cost
    today: datetime | None = None  # None = now; the agent eval sets it to replay old cases ("yesterday")
    turn_searches: int = 0  # searches since the owner's last message: one per message, so the cards match the reply


# Turning records into words an owner can use


def status_text(r) -> str:
    """The last known status, worded so it never claims more than the records say."""
    latest = finder.latest_intake_date()
    outcome, when = r.get("last_outcome"), r.get("last_outcome_date")
    if not isinstance(outcome, str):
        return (f"No outcome recorded as of {latest:%b %-d, %Y} (the latest record we have). "
                "It may still be at the shelter: call to check.")
    date = f" on {when:%b %-d, %Y}" if isinstance(when, datetime) else ""
    words = {"Return to Owner": "returned to an owner", "Adoption": "adopted",
             "Transfer": "transferred to a partner organization", "Died": "having died",
             "Euthanasia": "euthanized"}
    return f"Recorded as {words.get(outcome, outcome.lower())}{date}. Call the shelter to ask about it."


def display_name(descriptor: str) -> str:
    # "Maltese, White and White" reads oddly, so drop a repeated color (display only, search text unchanged)
    head, _, colors = descriptor.rpartition(", ")
    if not head:
        return descriptor
    parts = list(dict.fromkeys(colors.split(" and ")))
    return f"{head}, {' and '.join(parts)}"


def age_text(age) -> str:
    if not isinstance(age, float) or age != age:
        return "age unknown"
    if age >= 1.5:
        return f"about {age:.0f} years"
    months = max(1, round(age * 12))
    return f"about {months} month" + ("" if months == 1 else "s")


def card(r, label: dict | None) -> dict:
    age = r["age_years"]
    return {
        "record_id": r["record_id"],
        "animal_id": r["animal_id"],
        "match": (label or {}).get("match", "possible"),
        "shelter_description": display_name(r["descriptor"]),
        "sex": r["sex"] if isinstance(r["sex"], str) else "Unknown",
        "age": age_text(age),
        "found_zip": r["found_zip"] if isinstance(r["found_zip"], str) else None,
        "intake_date": f"{r['intake_date']:%b %-d, %Y}",
        "why": (label or {}).get("why", ""),
        "differences": (label or {}).get("differences", ""),
        "last_known_status": status_text(r),
    }


def inquiry_text(c: dict, details: str, owner_name: str, owner_contact: str) -> str:
    """The draft the owner reviews. Built by code from the record, so the ID and dates are always right."""
    return (
        f"Hello Austin Animal Center,\n\n"
        f"I think the animal in your intake records as Animal ID {c['animal_id']} "
        f"({c['shelter_description']}, {c['sex'].lower()}, {c['age']}), taken in on {c['intake_date']}"
        f"{' near ZIP ' + c['found_zip'] if c['found_zip'] else ''}, may be my lost pet.\n\n"
        f"How to tell it's mine: {details.strip()}\n\n"
        f"Could you tell me whether this animal is still in your care, and what I need to bring to reclaim it? "
        f"I can bring photos and vet records.\n\n"
        f"Thank you,\n{owner_name.strip() or '[your name]'}\n{owner_contact.strip() or '[your phone or email]'}"
    )


# Tools


@function_tool
def search_shelter(
    ctx: RunContextWrapper[FindContext],
    species: Literal["Dog", "Cat"],
    lost_date: str,
    breed: str = "",
    colors: str = "",
    sex: Literal["Male", "Female", "unknown"] = "unknown",
    age_years: float | None = None,
    lost_zip: str | None = None,
    notes: str = "",
    window: Literal["default", "expanded", "wide"] = "default",
) -> str:
    """Search the shelter's intake records for animals that could be the owner's lost pet.

    Args:
        species: Dog or Cat. The shelter's records for other animals aren't searched.
        lost_date: The day the pet went missing, YYYY-MM-DD. Work it out from what the owner said using
            today's date in your instructions. "On Tuesday" and "last Tuesday" both mean the most recent
            Tuesday before today (within the past 7 days), not the one a week earlier.
        breed: The breed in the owner's own words, e.g. 'black lab mix', 'pittie', 'fluffy cat'. Don't translate it.
        colors: Colors and markings in the owner's words, e.g. 'black with a white chest'.
        sex: Male, Female, or unknown if the owner didn't say.
        age_years: The owner's estimate in years (0.5 for six months). Leave empty if not given.
        lost_zip: The 5-digit ZIP code where the pet went missing, if the owner gave one or a place you're sure of.
        notes: Anything else: collar, tags, scars, name. Used to explain matches, not to filter.
        window: 'default' searches intakes from 2 days before to 14 days after lost_date; 'expanded' to 30
            days after; 'wide' 7 days before to 60 after. Start with default; widen only if the owner agrees.
    """
    if ctx.context.turn_searches:
        return json.dumps({"error": "You already searched for this message, and its matches are on the page.",
                           "what_to_do": "Answer the owner from that result. If another search would help "
                                         "(a different date or a wider window), ask the owner first."})
    try:
        when = datetime.fromisoformat(lost_date)
    except ValueError:
        return json.dumps({"error": f"lost_date '{lost_date}' isn't YYYY-MM-DD.", "what_to_do": "Ask the owner which day, then retry."})
    ctx.context.turn_searches += 1
    latest = finder.latest_intake_date()
    q = finder.LostPet(species=species, lost_date=when, breed=breed, colors=colors,
                       sex=None if sex == "unknown" else sex, age_years=age_years,
                       lost_zip=(lost_zip or "")[:5] or None, notes=notes)
    store, store_warning = finder.load_store()
    ranked = finder.rank(q, SEARCH_METHOD, store=store, window=window)
    ctx.context.last_search = {"method_asked": ranked.method, "method_used": ranked.method_used,
                               "fallback": ranked.fallback or store_warning, "window": window,
                               "pool": len(ranked.pool), "ms": round(ranked.ms), "rerank_tokens": ranked.rerank_tokens}
    ctx.context.searches.append({**ctx.context.last_search, "args": {
        "species": species, "lost_date": lost_date, "breed": breed, "colors": colors, "sex": sex,
        "age_years": age_years, "lost_zip": lost_zip, "window": window}})
    labels = ranked.rerank_reasons
    top = ranked.pool.head(MAX_MATCHES)
    ctx.context.cards = {}  # a new search replaces the cards on the page
    matches = []
    for r in top.to_dict("records"):
        label = labels.get(r["record_id"])
        if label and label["match"] == "unlikely":
            continue
        c = card(r, label)
        if not label:  # the LLM check didn't run: never call anything strong without it
            c["match"] = "possible"
            c["why"] = c["why"] or "Ranked high on breed, color, sex, age, place and timing."
        ctx.context.cards[c["record_id"]] = c
        matches.append(c)
    before, after = finder.WINDOWS[window]
    out = {
        "searched": f"{len(ranked.pool)} {species.lower()}s taken in between "
                    f"{when - timedelta(days=before):%b %-d} and {when + timedelta(days=after):%b %-d, %Y}",
        "latest_record": f"{latest:%b %-d, %Y}",
        "count": len(matches),  # the number to tell the owner; earlier searches' animals are off the page
        "matches": matches,
        "no_reliable_match": not matches,
        "shelter_contact": {k: SHELTER[k] for k in ("name", "reclaim_phone", "reclaim_email", "address", "hold")},
    }
    earliest = finder.corpus().intake_date.min().to_pydatetime()
    # Even the widest window can't reach the records: don't offer the owner a wider search
    ctx.context.last_search["can_widen"] = (when + timedelta(days=finder.WINDOWS["wide"][1]) >= earliest
                                            and when - timedelta(days=finder.WINDOWS["wide"][0]) <= latest)
    if when < earliest:
        out["note"] = (f"The shelter records we have start on {earliest:%b %-d, %Y}, after this pet went missing, "
                       "so there's nothing to search. Tell the owner to call the shelter.")
    if when > latest:
        out["note"] = (f"The shelter records we have end on {latest:%b %-d, %Y}, before this pet went missing. "
                       "Tell the owner to search the shelter's live list and call.")
    if ranked.fallback:
        out["note"] = (out.get("note", "") + " The AI double-check was unavailable, so matches are "
                       "labeled 'possible' at most.").strip()
    return json.dumps(out, default=str)


@function_tool
def get_animal_details(ctx: RunContextWrapper[FindContext], record_id: str) -> str:
    """Get one intake record with its last known status. Use the record_id from search_shelter.

    Args:
        record_id: e.g. '22136@202602281106'.
    """
    df = finder.corpus()
    rows = df[df.record_id == record_id]
    if rows.empty:
        return json.dumps({"error": f"No record '{record_id}'.", "what_to_do": "Use a record_id from search_shelter."})
    r = rows.iloc[0].to_dict()
    c = ctx.context.cards.get(record_id) or card(r, None)
    return json.dumps({**c, "intake_source": r["intake_source"], "breed": r["breed"],
                       "primary_color": r["primary_color"], "secondary_color": r["secondary_color"]}, default=str)


@function_tool(needs_approval=True)
def prepare_claim_inquiry(
    ctx: RunContextWrapper[FindContext],
    record_id: str,
    identifying_details: str,
    owner_name: str = "",
    owner_contact: str = "",
) -> str:
    """Prepare a claim inquiry to the shelter about one animal the owner thinks is theirs. The owner reviews
    and must approve it before this runs. It doesn't send anything: it gives the owner the text and the
    shelter's official contact details.

    Args:
        record_id: The record_id of the animal, from search_shelter.
        identifying_details: What would show it's the owner's pet: markings, collar, microchip, behavior.
        owner_name: The owner's name, if they gave it.
        owner_contact: The owner's phone or email, if they gave it.
    """
    c = ctx.context.cards.get(record_id)
    if c is None:
        return json.dumps({"error": f"'{record_id}' wasn't in this search's matches.", "what_to_do": "Search first."})
    text = ctx.context.edited_inquiry or inquiry_text(c, identifying_details, owner_name, owner_contact)
    ctx.context.inquiry = {"record_id": record_id, "animal_id": c["animal_id"], "text": text}
    return json.dumps({"status": "approved by the owner, not sent", "inquiry": text, "shelter": SHELTER})


def instructions(ctx: RunContextWrapper[FindContext], agent) -> str:
    """Dynamic instructions: today's date (for 'yesterday') and how far the records go. The dated line goes
    last, so everything before it is the same on every call and stays cacheable (KV-cache lecture)."""
    return f"""You help someone whose pet is missing check Austin Animal Center's intake records.

1. Read what the owner wrote. You need the species (dog or cat) and roughly when the pet went missing.
   If either is missing, ask for it in one short question and nothing else. Everything else is optional:
   don't ask for it, search with what you have.
2. Call search_shelter once, with breed and colors in the owner's own words.
3. Reply in at most 4 short sentences. The page shows each match as a card, so don't repeat the cards:
   say how many possible matches there are, which one looks closest and why, and what to do next.
   Talk only about the animals in your latest search's "matches" and give its "count" as the number;
   an animal from an earlier search isn't on the page anymore.
   The search covers a window of days around the loss (see "searched"), so when you mention a date,
   use that animal's own intake_date instead of assuming it's the day the pet went missing. If the
   owner gave no colors or breed, ask for them so you can narrow the list.
   Remind them that strays are held for 72 hours, so they should call or visit soon.
4. If there's no reliable match, say so plainly. Offer to widen the search window, and point them to the
   shelter's live found-pet search and phone line.
5. If the owner says one could be theirs, call prepare_claim_inquiry for that record. The owner sees the
   draft and approves it; don't ask them to confirm first. Ask for their name and phone if they want them in.

Refer to an animal by its Animal ID (animal_id), never by its record_id.
Never say an animal IS their pet or that it's still at the shelter: you only know what the records say.
Never invent details that aren't in a tool result. Give only the phone, email and address in
shelter_contact; never a number from memory.

Today is {(ctx.context.today or datetime.now()):%A, %B %-d, %Y}. The records we have run through {finder.latest_intake_date():%B %-d, %Y}."""


find_agent = Agent[FindContext](
    name="Pet Finder",
    instructions=instructions,
    model=MODEL,
    model_settings=SETTINGS,
    tools=[search_shelter, get_animal_details, prepare_claim_inquiry],
)


# Web endpoints. One instance (as in Project 2), so per-session state can live in memory.

def warm() -> None:
    """Load the intake records and the descriptor index before the first owner arrives, so the first
    search after a Cloud Run cold start doesn't also pay for reading them."""
    try:
        finder.corpus()
        finder.load_store()
    except Exception as e:  # never block startup: the first search will load them (or fall back) instead
        print(f"Find warm-up skipped: {type(e).__name__}: {e}")
    live_data.maybe_refresh()  # fetch newer records in the background; the snapshot serves meanwhile


router = APIRouter(prefix="/find", on_startup=[warm])
contexts: dict[str, FindContext] = {}  # session_id -> the search state the page shows
pending: dict[str, str] = {}  # session_id -> a run paused for approval (RunState as a string)


class FindRequest(BaseModel):
    message: str
    session_id: str | None = None


class ApproveRequest(BaseModel):
    session_id: str
    approve: bool
    inquiry: str | None = None  # the owner's edited draft


def response(session_id: str, result, ctx: FindContext) -> dict:
    """What the page needs: the reply, the cards, and a draft waiting for approval, if any."""
    approval = None
    if result.interruptions:
        pending[session_id] = result.to_state().to_string()
        item = result.interruptions[0]
        args = json.loads(item.raw_item.arguments or "{}")
        c = ctx.cards.get(args.get("record_id"))
        if c:
            approval = {"record_id": c["record_id"], "card": c, "draft": inquiry_text(
                c, args.get("identifying_details", ""), args.get("owner_name", ""), args.get("owner_contact", ""))}
    return {
        "session_id": session_id,
        "response": str(result.final_output or "") if not result.interruptions
                    else "Here's a draft inquiry for the shelter. Read it, edit anything, then approve or cancel.",
        "matches": [ctx.cards[i] for i in _shown(ctx)],
        "new_search": ctx.turn_searches > 0,  # False: the cards are from an earlier message
        "approval": approval,
        "inquiry": ctx.inquiry,
        "search": ctx.last_search,
        "shelter": SHELTER,
    }


def _shown(ctx: FindContext) -> list[str]:
    return list(ctx.cards)[-MAX_MATCHES:]


@router.post("/chat")
async def find_chat(req: FindRequest):
    session_id = req.session_id or str(uuid.uuid4())
    live_data.maybe_refresh()
    if session_id in pending:  # a new message instead of a decision: treat the draft as cancelled
        await _decide(session_id, approve=False, inquiry=None)
    ctx = contexts.setdefault(session_id, FindContext())
    ctx.turn_searches = 0
    try:
        result = await Runner.run(find_agent, req.message, context=ctx,
                                  session=SQLiteSession(f"find-{session_id}", SESSIONS_DB), max_turns=8)
    except Exception as e:  # auth, quota, a model error: say so on the page, not as a 500
        return {"session_id": session_id, "response": f"Search failed: {type(e).__name__}: {str(e)[:300]}",
                "matches": [], "approval": None, "inquiry": None, "search": {}, "shelter": SHELTER}
    return response(session_id, result, ctx)


async def _decide(session_id: str, approve: bool, inquiry: str | None):
    ctx = contexts.setdefault(session_id, FindContext())
    ctx.turn_searches = 0
    state = await RunState.from_string(find_agent, pending.pop(session_id), context_override=ctx)
    ctx.edited_inquiry = inquiry if approve and inquiry and inquiry.strip() else None
    for item in state.get_interruptions():
        if approve:
            state.approve(item)
        else:
            state.reject(item, rejection_message="The owner cancelled the inquiry. Don't prepare it again "
                                                 "unless they ask.")
    result = await Runner.run(find_agent, state, session=SQLiteSession(f"find-{session_id}", SESSIONS_DB), max_turns=4)
    return response(session_id, result, ctx)


@router.post("/approve")
async def find_approve(req: ApproveRequest):
    if req.session_id not in pending:
        return {"session_id": req.session_id, "response": "There's no draft waiting for approval.",
                "matches": [], "approval": None, "inquiry": None, "search": {}, "shelter": SHELTER}
    try:
        return await _decide(req.session_id, req.approve, req.inquiry)
    except Exception as e:
        return {"session_id": req.session_id, "response": f"Couldn't finish: {type(e).__name__}: {str(e)[:300]}",
                "matches": [], "approval": None, "inquiry": None, "search": {}, "shelter": SHELTER}


@router.get("/info")
def find_info():
    live_data.maybe_refresh()
    return {"latest_intake_record": f"{finder.latest_intake_date():%b %-d, %Y}", "shelter": SHELTER,
            "data_refresh": live_data.status}


@router.post("/clear")
async def find_clear(session_id: str):
    contexts.pop(session_id, None)
    pending.pop(session_id, None)
    await SQLiteSession(f"find-{session_id}", SESSIONS_DB).clear_session()
    return {"status": "ok"}
