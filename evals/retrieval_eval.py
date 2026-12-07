"""Offline eval: does each retrieval method put the right animal near the top?

    uv run evals/retrieval_eval.py                                  # test split, all methods, Vertex embeddings
    uv run evals/retrieval_eval.py --split tune                     # tune on this one, never on test
    uv run evals/retrieval_eval.py --methods attributes bm25 --embedder spacy   # offline, no credentials
    uv run evals/retrieval_eval.py --methods hybrid+rerank --runs 3 # pass@3 / pass^3 for the LLM reranker

Deterministic checks only: the answer is a known intake record, so no judge is needed.
  top1      the right animal is ranked first
  recall@5  it is in the first five (what the page shows the owner)
  mrr       mean of 1 / rank
  ms        median time to rank one case
A case "passes" when the right animal is in the top 5. The LLM reranker is the only nondeterministic
method, so --runs k repeats it and reports pass@k (any run passes) and pass^k (every run passes),
as defined in the Evaluations lecture.

Results go to evals/results/<split>_<embedder>.json and print as a markdown table.
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import finder  # noqa: E402

PASS_AT = 5


def load(split: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / f"silver_{split}.jsonl").read_text().splitlines()]


def to_query(q: dict) -> finder.LostPet:
    return finder.LostPet(species=q["species"], lost_date=datetime.fromisoformat(q["lost_date"]),
                          breed=q["breed"] or "", colors=q["colors"] or "", sex=q["sex"],
                          age_years=q["age_years"], lost_zip=q["lost_zip"])


def rank_of_answer(ranked: finder.Ranked, answer: dict) -> int | None:
    """1-based rank of the answer's intake record, or None if it isn't in the pool."""
    hits = ranked.pool.index[ranked.pool.record_id == answer["record_id"]]
    return int(hits[0]) + 1 if len(hits) else None


def summarize(rows: list[dict]) -> dict:
    ranks = [r["rank"] for r in rows]
    n = len(rows)
    return {
        "n": n,
        "top1": sum(r == 1 for r in ranks if r) / n,
        "recall@5": sum(r <= 5 for r in ranks if r) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "ms": statistics.median(r["ms"] for r in rows),
        "pool": statistics.median(r["pool"] for r in rows),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", help="tune, test, or a variant such as tune_slow (silver_<split>.jsonl)")
    p.add_argument("--methods", nargs="+", default=list(finder.METHODS))
    p.add_argument("--embedder", default=None, help="vertex (default) or spacy")
    p.add_argument("--runs", type=int, default=1, help="repeat nondeterministic methods k times")
    p.add_argument("--limit", type=int, default=None, help="first N cases only, for a quick check")
    p.add_argument("--tag", default="", help="suffix for the results file, for ablations (e.g. no_hints)")
    args = p.parse_args()

    cases = load(args.split)[: args.limit]
    needs_vectors = any(m in ("semantic", "hybrid", "hybrid+rerank") for m in args.methods)
    embedder = finder.make_embedder(args.embedder) if needs_vectors else None
    store = finder.VectorStore(embedder) if embedder else None

    per_case = defaultdict(list)  # method -> rows
    for i, case in enumerate(cases, 1):
        q = to_query(case["query"])
        pool = finder.candidate_pool(q)
        for method in args.methods:
            runs = args.runs if method == "hybrid+rerank" else 1
            results = []
            for _ in range(runs):
                ranked = finder.rank(q, method, store=store, pool=pool)
                # A run that fell back (a failed model call) is scored as a miss for the method asked
                # for, never credited to it: the fallback's rank is kept separately.
                r = rank_of_answer(ranked, case["answer"])
                results.append((r if ranked.method_used == method else None, ranked.ms, r, ranked.fallback))
            per_case[method].append({
                "id": case["id"], "difficulty": case["difficulty"], "rank": results[0][0], "ms": results[0][1],
                "pool": len(pool), "run_ranks": [x[0] for x in results],
                "fallback_rank": results[0][2] if results[0][3] else None, "fallback": results[0][3],
            })
        if i % 50 == 0:
            print(f"  {i}/{len(cases)} cases", file=sys.stderr)

    summary = {}
    for method, rows in per_case.items():
        s = summarize(rows)
        for d in ("easy", "medium", "hard"):
            sub = [r for r in rows if r["difficulty"] == d]
            if sub:
                s[f"recall@5_{d}"] = summarize(sub)["recall@5"]
        s["fallbacks"] = sum(bool(r["fallback"]) for r in rows)
        if args.runs > 1 and method == "hybrid+rerank":
            passes = [[bool(r) and r <= PASS_AT for r in row["run_ranks"]] for row in rows]
            s[f"pass@{args.runs}"] = sum(any(p) for p in passes) / len(passes)
            s[f"pass^{args.runs}"] = sum(all(p) for p in passes) / len(passes)
        summary[method] = s

    name = embedder.name if embedder else "none"
    out = HERE / "results" / f"{args.split}_{name}{('_' + args.tag) if args.tag else ''}.json"
    out.parent.mkdir(exist_ok=True)
    # Merge with earlier runs of the same split and embedder: running one method doesn't erase the others
    if out.exists() and args.limit is None:
        old = json.loads(out.read_text())
        if old.get("cases") == len(cases):
            summary = {**old.get("summary", {}), **summary}
            per_case = {**old.get("per_case", {}), **per_case}
    out.write_text(json.dumps({"split": args.split, "embedder": name, "cases": len(cases),
                               "summary": summary, "per_case": per_case}, indent=1, default=str))

    print(f"\n{args.split} split, {len(cases)} cases, embedder={name}, median pool "
          f"{statistics.median(r['pool'] for r in next(iter(per_case.values())))} candidates\n")
    print("| Method | Top-1 | Recall@5 | MRR | R@5 easy / medium / hard | Median ms |")
    print("|---|---|---|---|---|---|")
    for m, s in sorted(summary.items(), key=lambda kv: finder.METHODS.index(kv[0]) if kv[0] in finder.METHODS else 99):
        diff = " / ".join(f"{s.get(f'recall@5_{d}', 0):.2f}" for d in ("easy", "medium", "hard"))
        print(f"| {m} | {s['top1']:.3f} | {s['recall@5']:.3f} | {s['mrr']:.3f} | {diff} | {s['ms']:.0f} |"
              + (f"  ({s['fallbacks']} runs fell back)" if s["fallbacks"] else ""))
        for k in (f"pass@{args.runs}", f"pass^{args.runs}"):
            if k in s:
                print(f"|  {k} (top-{PASS_AT}) | | {s[k]:.3f} | | | |")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
