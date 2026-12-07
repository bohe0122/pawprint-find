"""Check the Pet Finder's last conversation against the shelter's records:  uv run evals/check_chat.py

Reads the newest chat in conversations.db (what the agent actually saw), then for each search prints the
tool's real output and looks every animal up again in data/shelter.duckdb. Last, it flags anything in the
agent's reply that the search didn't return: an Animal ID, or a different number of matches.
"""

import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import finder  # noqa: E402

WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}


def newest_session(db: sqlite3.Connection) -> str:
    row = db.execute("SELECT session_id FROM agent_messages WHERE session_id LIKE 'find-%' "
                     "ORDER BY id DESC LIMIT 1").fetchone()
    if not row:
        sys.exit("No Pet Finder chats in conversations.db yet: search on the page first.")
    return row[0]


def main() -> None:
    db = sqlite3.connect(ROOT / "conversations.db")
    session = sys.argv[1] if len(sys.argv) > 1 else newest_session(db)
    items = [json.loads(m) for (m,) in db.execute(
        "SELECT message_data FROM agent_messages WHERE session_id = ? ORDER BY id", (session,))]
    df = finder.corpus().set_index("record_id")
    print(f"Chat {session}, records through {finder.latest_intake_date():%b %-d, %Y}\n")

    shown: set[str] = set()  # Animal IDs from the latest search
    count = None
    calls = {}
    for it in items:
        kind = it.get("type")
        if it.get("role") == "user":
            print(f"OWNER: {it['content'] if isinstance(it['content'], str) else it['content'][0].get('text')}")
        elif kind == "function_call":
            calls[it["call_id"]] = it["name"]
            print(f"  TOOL CALL {it['name']}: {it['arguments']}")
        elif kind == "function_call_output" and calls.get(it["call_id"]) == "search_shelter":
            try:
                out = json.loads(it["output"])
            except (TypeError, ValueError):  # the tool raised: the SDK passed the error text to the model
                print(f"  SEARCH FAILED: {str(it['output'])[:200]}")
                continue
            matches = out.get("matches", [])
            shown, count = {m["animal_id"] for m in matches}, len(matches)
            print(f"  SEARCH RESULT: searched {out.get('searched')}, {count} matches")
            for m in matches:
                rec = df.loc[m["record_id"]]
                same = (f"{rec.intake_date:%b %-d, %Y}" == m["intake_date"]
                        and (rec.found_zip if isinstance(rec.found_zip, str) else None) == m["found_zip"])
                print(f"    {'OK ' if same else 'MISMATCH'} ID {m['animal_id']}: {m['shelter_description']}, "
                      f"taken in {m['intake_date']}, ZIP {m['found_zip']}, label {m['match']}  "
                      f"| database: {rec.descriptor}, {rec.intake_date:%b %-d, %Y}, ZIP {rec.found_zip}, "
                      f"last outcome {rec.last_outcome}")
        elif it.get("role") == "assistant" and kind == "message":
            text = " ".join(c.get("text", "") for c in it.get("content", []))
            print(f"FINDER: {text}")
            for aid in sorted(set(re.findall(r"\b\d{5}\b", text)) - shown - set(re.findall(r"\b7\d{4}\b", text))):
                print(f"  !! ID {aid} is in the reply but not in the latest search's matches")
            said = re.search(r"\b(\d+|" + "|".join(WORDS) + r")\s+(?:possible |potential )?(?:matches|\w+ (?:cats|dogs))",
                             text, re.I)
            if said and count is not None:
                n = int(said.group(1)) if said.group(1).isdigit() else WORDS[said.group(1).lower()]
                if n != count:
                    print(f"  !! the reply says {n}, but the search returned {count} matches")
            print()


if __name__ == "__main__":
    main()
