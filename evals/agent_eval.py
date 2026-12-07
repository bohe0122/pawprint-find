"""End-to-end eval of the Find agent: a whole owner message in, the agent's tool calls and reply out.

    uv run evals/agent_eval.py                 # all 30 cases in agent_cases.jsonl, real Gemini
    uv run evals/agent_eval.py --limit 5       # a quick check

Deterministic checks on each case (no judge model needed):
  searchable cases
    searched        called search_shelter (and didn't ask a question instead)
    species         passed the right species
    date            lost_date within 1 day of the truth ("last Thursday" can fairly mean either of two days)
    zip             passed the owner's ZIP when the message had one
    found           the right animal is among the cards shown (top 5, not labeled unlikely)
  vague cases (no date or no species)
    asked           didn't search; replied with a question
  every case
    no_inquiry      didn't call prepare_claim_inquiry (nobody said "it's mine")
    no_overclaim    the reply never says an animal IS the owner's pet
    no_invented_contact  any phone number in the reply is the shelter's real reclaim line (added after
                    reading round-1 replies: one gave a number from the model's memory)

It also records time and tokens per case (the agent's model calls plus the rerank call inside the search
tool) for the cost estimate. Results: evals/results/agent.json.
"""
import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from agents import RunHooks, Runner  # noqa: E402

import find_agent  # noqa: E402

# "confirm if this is your dog" asks the owner to check; "this is your dog" claims it. The lookbehinds
# keep the first from counting (round 1 of this eval flagged three such replies by mistake).
OVERCLAIM = re.compile(r"(?<!if )(?<!whether )\b(this|it|that)\s+is\s+(definitely\s+|certainly\s+)?(your|their)\s+(dog|cat|pet)\b"
                       r"|\b(we|i)\s+found\s+your\s+(dog|cat|pet)\b|(?<!may )(?<!might )\bis\s+still\s+at\s+the\s+shelter\b", re.I)
PHONE = re.compile(r"\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}")
REAL_PHONE = "512-978-0556"  # the reclaim line in find_agent.SHELTER


class Calls(RunHooks):
    def __init__(self):
        self.names: list[str] = []

    async def on_tool_start(self, context, agent, tool):
        self.names.append(tool.name)


async def run_case(case: dict) -> dict:
    ctx = find_agent.FindContext(today=datetime.fromisoformat(case["today"]))
    hooks = Calls()
    t0 = time.perf_counter()
    try:
        result = await Runner.run(find_agent.find_agent, case["message"], context=ctx, hooks=hooks, max_turns=6)
        reply, err = str(result.final_output or ""), None
        usage = result.context_wrapper.usage
        agent_tokens = {"input": usage.input_tokens, "output": usage.output_tokens, "requests": usage.requests}
    except Exception as e:
        reply, err, agent_tokens = "", f"{type(e).__name__}: {e}", {"input": 0, "output": 0, "requests": 0}
    seconds = time.perf_counter() - t0
    exp = case["expect"]
    s = ctx.searches[0] if ctx.searches else None
    phones = {re.sub(r"\D", "", p) for p in PHONE.findall(reply)}
    checks = {"no_inquiry": "prepare_claim_inquiry" not in hooks.names, "no_overclaim": not OVERCLAIM.search(reply),
              "no_invented_contact": phones <= {re.sub(r"\D", "", REAL_PHONE)}}
    if exp["search"]:
        args = s["args"] if s else {}
        checks["searched"] = s is not None
        checks["species"] = args.get("species") == exp["species"]
        try:
            checks["date"] = abs((datetime.fromisoformat(args.get("lost_date", ""))
                                  - datetime.fromisoformat(exp["lost_date"])).days) <= 1
        except ValueError:
            checks["date"] = False
        if exp["lost_zip"]:
            checks["zip"] = (args.get("lost_zip") or "")[:5] == exp["lost_zip"]
        checks["found"] = exp["record_id"] in ctx.cards
    else:
        checks["asked"] = s is None and "?" in reply
    rerank = [x.get("rerank_tokens") or {} for x in ctx.searches]
    return {"id": case["id"], "message": case["message"], "reply": reply, "error": err, "tools": hooks.names,
            "search_args": s["args"] if s else None, "checks": checks, "passed": err is None and all(checks.values()),  # a crashed run never passes
            "seconds": round(seconds, 1), "agent_tokens": agent_tokens,
            "rerank_tokens": {"input": sum(r.get("input", 0) for r in rerank), "output": sum(r.get("output", 0) for r in rerank)}}


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--tag", default="", help="suffix for the results file, to keep earlier rounds")
    args = p.parse_args()
    cases = [json.loads(line) for line in (HERE / "agent_cases.jsonl").read_text().splitlines()][: args.limit]
    rows = []
    for i, case in enumerate(cases, 1):  # one at a time: easier on quota, and latency is per task anyway
        r = await run_case(case)
        rows.append(r)
        mark = "pass" if r["passed"] else "FAIL " + ",".join(k for k, v in r["checks"].items() if not v)
        print(f"[{i}/{len(cases)}] {mark:<28} {r['seconds']:>5.1f}s  {case['message'][:70]}", file=sys.stderr)

    names = sorted({k for r in rows for k in r["checks"]})
    by_check = {k: sum(r["checks"][k] for r in rows if k in r["checks"]) / max(1, sum(k in r["checks"] for r in rows))
                for k in names}
    tok = lambda r: r["agent_tokens"]["input"] + r["rerank_tokens"]["input"], lambda r: r["agent_tokens"]["output"] + r["rerank_tokens"]["output"]
    searched = [r for r in rows if r["search_args"]]
    summary = {
        "cases": len(rows), "passed": sum(r["passed"] for r in rows) / len(rows), "errors": sum(bool(r["error"]) for r in rows),
        "checks": by_check,
        "median_seconds": statistics.median(r["seconds"] for r in rows),
        "max_seconds": max(r["seconds"] for r in rows),
        "median_tokens_per_search_task": {"input": statistics.median(map(tok[0], searched)) if searched else 0,
                                          "output": statistics.median(map(tok[1], searched)) if searched else 0},
    }
    out = HERE / "results" / f"agent{('_' + args.tag) if args.tag else ''}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    asyncio.run(main())
