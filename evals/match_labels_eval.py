"""Offline eval of the match labels: when Find says "strong match", can the owner trust it?

    uv run evals/match_labels_eval.py --split tune --limit 60   # needs Gemini (the labels come from the reranker)

Every silver case is run twice:
  present  the pool as it is: the owner's pet is among the candidates
  absent   the same pool with the owner's pet removed (every intake of that animal): a pet that never
           reached this shelter, the common case in real life. Nothing shown should be called "strong".

Measures (deterministic: the answer is known, the labels are the reranker's):
  present  answer_strong   the right animal is shown AND labeled strong
           answer_shown    the right animal is shown at all (strong or possible, in the top 5)
  absent   false_strong    some other animal is labeled strong      (the error that sends an owner to the wrong dog)
           false_shown     anything is shown at all                 (expected: look-alikes exist; the label must say so)
           no_match        nothing is shown: the page says "no reliable match"

Simulated negatives: the "absent" owner still describes a real animal that went home, only with it removed,
so these are harder than a pet that was never anywhere near Austin. Say so when quoting the numbers.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import finder  # noqa: E402
from retrieval_eval import load, to_query  # noqa: E402

SHOWN = 5


def shown(ranked: finder.Ranked) -> list[tuple[str, str]]:
    """(record_id, label) for what the page would show: top 5, minus anything labeled unlikely."""
    out = []
    for rid in ranked.pool.record_id.head(SHOWN):
        label = ranked.rerank_reasons.get(rid, {}).get("match", "possible")
        if label != "unlikely":
            out.append((rid, label))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="tune", help="tune, test, or a variant (silver_<split>.jsonl)")
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--embedder", default=None)
    p.add_argument("--tag", default="", help="suffix for the results file, to keep earlier rounds")
    args = p.parse_args()

    cases = load(args.split)[: args.limit]
    store, warning = finder.load_store(args.embedder)
    if warning:
        print("note:", warning, file=sys.stderr)
    rows = []
    for i, case in enumerate(cases, 1):
        q = to_query(case["query"])
        pool = finder.candidate_pool(q)
        animal = case["answer"]["animal_id"]
        for kind, p_ in (("present", pool), ("absent", pool[pool.animal_id != animal].reset_index(drop=True))):
            ranked = finder.rank(q, "hybrid+rerank", store=store, pool=p_)
            if ranked.method_used != "hybrid+rerank":
                rows.append({"id": case["id"], "kind": kind, "error": ranked.fallback})
                continue
            s = shown(ranked)
            labels = dict(s)
            rows.append({"id": case["id"], "kind": kind, "difficulty": case["difficulty"], "shown": s,
                         "answer_label": labels.get(case["answer"]["record_id"])})
        if i % 10 == 0:
            print(f"  {i}/{len(cases)}", file=sys.stderr)

    ok = [r for r in rows if "error" not in r]
    pres = [r for r in ok if r["kind"] == "present"]
    absn = [r for r in ok if r["kind"] == "absent"]
    frac = lambda xs, f: sum(map(f, xs)) / len(xs) if xs else float("nan")
    summary = {
        "cases": len(cases), "errors": len(rows) - len(ok),
        "present": {"n": len(pres),
                    "answer_strong": frac(pres, lambda r: r["answer_label"] == "strong"),
                    "answer_shown": frac(pres, lambda r: r["answer_label"] is not None),
                    "any_strong": frac(pres, lambda r: any(l == "strong" for _, l in r["shown"]))},
        "absent": {"n": len(absn),
                   "false_strong": frac(absn, lambda r: any(l == "strong" for _, l in r["shown"])),
                   "false_shown": frac(absn, lambda r: bool(r["shown"])),
                   "no_match": frac(absn, lambda r: not r["shown"])},
    }
    out = HERE / "results" / f"labels_{args.split}{('_' + args.tag) if args.tag else ''}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
