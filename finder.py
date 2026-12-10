"""
Find: help owners find their lost pets using shelter records.

Owners and shelter staff may describe the same animal differently.
For example, an owner might say "black lab mix with a white chest",
while the shelter records it as "Labrador Retriever Mix, Black/White".
A simple keyword search might miss this match.

To solve this problem, we compare four search methods:

    bm25          matches breed and color keywords
    semantic      finds descriptions with similar meanings using embeddings
    hybrid        combines BM25 and semantic search using RRF
    hybrid+rerank uses an LLM to reorder the top results from hybrid search

All four methods use the same candidate pool and consider other
information, such as sex, age, ZIP code, and the number of days
between the pet going missing and entering the shelter.

We first filter animals by species, intake source, and date range.
The search window can be expanded if the owner cannot find a match.

Other information is used for scoring rather than filtering.
For example, owners may estimate their pet's age incorrectly,
shelter records may have missing information, and a pet may be
found far from where it went missing. These differences should
lower the ranking rather than completely remove a candidate.

We use record_id (animal_id + intake time) instead of animal_id
because the same animal can enter the shelter more than once.
In the current dataset, there are 151 cases of repeated intake
within 16 days.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
DB_PATH = DATA / "shelter.duckdb"
VECTORS_PATH = DATA / "descriptor_vectors.npz"

# Intake sources a lost pet can arrive through. Owner surrenders, returns after adoption and
# animals born in care are left out: nobody is looking for them.
LOST_PET_SOURCES = (
    "Stray", "ACO - Impound", "Abandoned", "Agency", "Ambulance",
    "Community Animal - Program", "Community Animal - Field Services",
)
SPECIES = ("Dog", "Cat")

# Candidate window around the day the pet went missing. A pet can be picked up the day before the
# owner notices (a yard escape overnight), and most strays reach the shelter within two weeks.
DAYS_BEFORE = 2
DAYS_AFTER = 14

RRF_K = 60  # the lecture's smoothing constant
# Widened windows the agent can offer when the default finds nothing reliable.
WINDOWS = {"default": (DAYS_BEFORE, DAYS_AFTER), "expanded": (DAYS_BEFORE, 30), "wide": (7, 60)}


# The query


@dataclass
class LostPet:
    """What the owner knows. Only species and lost_date are required."""

    species: str  # "Dog" or "Cat"
    lost_date: datetime
    breed: str = ""  # in the owner's words: "black lab mix"
    colors: str = ""  # in the owner's words: "black with a white chest"
    sex: str | None = None  # "Male", "Female" or None if not given
    age_years: float | None = None
    lost_zip: str | None = None
    notes: str = ""  # anything else: collar, markings, name

    def text(self) -> str:
        """The words the text retrievers read: breed and color, as the owner said them."""
        return f"{self.breed} {self.colors}".strip()


# The corpus


@lru_cache(maxsize=1)
def corpus() -> pd.DataFrame:
    """Every dog and cat that came in through a lost-pet source. Read once, kept in memory (~16K rows).
    live_data.py points DB_PATH at a fresher download while the app runs and clears this cache."""
    return read_corpus(DB_PATH)


def read_corpus(path: Path) -> pd.DataFrame:
    """The corpus from one DuckDB file, uncached: live_data.py checks a new download with it before swapping."""
    db = duckdb.connect(str(path), read_only=True, config={"enable_external_access": False})
    sources = ", ".join(f"'{s}'" for s in LOST_PET_SOURCES)
    # last_outcome is the first outcome recorded after this intake, for the page to show as the
    # "last known status". It is never a ranking signal: in the eval every answer went home, so ranking
    # on it would leak the answer.
    df = db.execute(f"""
        SELECT i.animal_id, i.intake_date, i.intake_source, i.animal_type, i.sex, i.age_years, i.breed,
               i.primary_color, i.secondary_color, i.found_zip,
               o.outcome_type AS last_outcome, o.outcome_date AS last_outcome_date
        FROM recent_intakes i
        LEFT JOIN LATERAL (
            SELECT outcome_type, outcome_date FROM recent_stays s
            WHERE s.animal_id = i.animal_id AND s.intake_date = i.intake_date
            ORDER BY outcome_date LIMIT 1
        ) o ON true
        WHERE i.animal_type IN ('Dog', 'Cat') AND i.intake_source IN ({sources})
    """).fetchdf()
    db.close()
    df["animal_id"] = df.animal_id.astype(str)
    df["record_id"] = df.animal_id + "@" + df.intake_date.dt.strftime("%Y%m%d%H%M")
    df["descriptor"] = [record_text(r) for r in df.itertuples()]
    return df


def latest_intake_date() -> datetime:
    """The newest intake in the data. The page says "Latest intake record: <date>", not "updated on":
    the download date is not stored, and the newest record can be older than the download."""
    return corpus().intake_date.max().to_pydatetime()


def record_text(r) -> str:
    """How the shelter describes an animal, as one string: 'Labrador Retriever, Black and White'."""
    colors = " and ".join(c for c in (r.primary_color, r.secondary_color) if isinstance(c, str) and c)
    return f"{r.breed}, {colors}" if colors else str(r.breed)


def candidate_pool(q: LostPet, df: pd.DataFrame | None = None, window: str = "default") -> pd.DataFrame:
    """The hard filters: species, and intake inside the window around the loss date."""
    df = corpus() if df is None else df
    before, after = WINDOWS[window]
    start = q.lost_date - timedelta(days=before)
    end = q.lost_date + timedelta(days=after)
    pool = df[(df.animal_type == q.species) & (df.intake_date >= start) & (df.intake_date <= end)]
    return pool.reset_index(drop=True)


# Text retriever 1: BM25 (sparse)

TOKEN = re.compile(r"[a-z]+")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def bm25_scores(q: LostPet, pool: pd.DataFrame, k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    """Okapi BM25 over the pool's descriptors. IDF comes from the pool, so a word every candidate
    shares ("domestic", "shorthair") counts for little and a rare one ("husky") for a lot."""
    docs = [tokens(d) for d in pool.descriptor]
    n = len(docs)
    if n == 0:
        return np.zeros(0)
    avgdl = sum(map(len, docs)) / n or 1.0
    df_counts: dict[str, int] = {}
    for d in docs:
        for t in set(d):
            df_counts[t] = df_counts.get(t, 0) + 1
    scores = np.zeros(n)
    for t in set(tokens(q.text())):
        nt = df_counts.get(t, 0)
        if not nt:
            continue
        idf = math.log(1 + (n - nt + 0.5) / (nt + 0.5))
        for i, d in enumerate(docs):
            f = d.count(t)
            if f:
                scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avgdl))
    return scores


# Text retriever 2: embeddings (dense)


class Embedder:
    """Turns texts into unit vectors. Descriptors are a closed set (a few thousand breed x color
    strings), so build_index.py embeds them once, offline; only the owner's words are embedded live."""

    name = "base"

    def model_id(self) -> str:
        return getattr(self, "model", self.name)

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class VertexEmbedder(Embedder):
    """Production: Vertex AI text embeddings through LiteLLM, authenticated by gcloud / the service account."""

    name = "vertex"

    def __init__(self, model: str = os.environ.get("EMBED_MODEL", "vertex_ai/text-embedding-005")):
        self.model = model

    def embed(self, texts: list[str]) -> np.ndarray:
        import litellm

        out = []
        for i in range(0, len(texts), 200):  # the API takes a batch of at most 250 inputs
            resp = litellm.embedding(model=self.model, input=texts[i : i + 200],
                                     vertex_location=os.environ.get("EMBED_LOCATION", "us-central1"))
            out += [d["embedding"] for d in resp.data]
        v = np.array(out, dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class SpacyEmbedder(Embedder):
    """Offline stand-in for tests and development without credentials: averaged GloVe-style word
    vectors (spaCy en_core_web_md). Much weaker than a real embedding model; never used in production."""

    name = "spacy"

    def __init__(self):
        import spacy

        self.model = "spacy/en_core_web_md"
        self.nlp = spacy.load("en_core_web_md", exclude=["parser", "ner", "lemmatizer", "tagger", "attribute_ruler"])

    def embed(self, texts: list[str]) -> np.ndarray:
        v = np.array([d.vector for d in self.nlp.pipe(texts)], dtype=np.float32)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.where(norms == 0, 1, norms)


def make_embedder(name: str | None = None) -> Embedder:
    name = name or os.environ.get("EMBEDDER", "vertex")
    return SpacyEmbedder() if name == "spacy" else VertexEmbedder()


class VectorStore:
    """Descriptor -> vector, loaded from the file build_index.py writes. Unknown descriptors (new
    breed/color combinations since the last build) are embedded on first use and kept in memory."""

    def __init__(self, embedder: Embedder, path: Path = VECTORS_PATH):
        self.embedder = embedder
        self.vectors: dict[str, np.ndarray] = {}
        self.warning: str | None = None  # shown to the owner and logged, e.g. an index older than the data
        p = path.with_name(f"{path.stem}_{embedder.name}{path.suffix}")
        if p.exists():
            z = np.load(p, allow_pickle=False)
            # Vectors from another model live in another space: mixing them would quietly break search.
            if "model" in z and str(z["model"]) != embedder.model_id():
                raise RuntimeError(f"{p.name} was built with {z['model']}, not {embedder.model_id()}. "
                                   "Rerun build_index.py.")
            self.vectors = dict(zip(z["texts"].tolist(), z["vectors"]))
            # An index older than the data still works (new descriptors are embedded on first use),
            # but it means build_index.py wasn't rerun after a refresh: say so.
            if "snapshot" in z and str(z["snapshot"]) != latest_intake_date().isoformat():
                self.warning = (f"descriptor index built for data through {str(z['snapshot'])[:10]}, data now runs "
                                f"through {latest_intake_date():%Y-%m-%d}; rerun build_index.py")

    def get(self, texts: list[str]) -> np.ndarray:
        missing = sorted({t for t in texts if t not in self.vectors})
        if missing:
            for t, v in zip(missing, self.embedder.embed(missing)):
                self.vectors[t] = v
        return np.stack([self.vectors[t] for t in texts]) if texts else np.zeros((0, 1))

    @lru_cache(maxsize=2048)
    def query(self, text: str) -> np.ndarray:
        return self.embedder.embed([text])[0]


def load_store(embedder_name: str | None = None) -> tuple[VectorStore | None, str | None]:
    """The VectorStore, or (None, why) when it can't load (wrong model in the index, no credentials).
    Callers then rank with BM25 + attributes instead of failing: rank() treats store=None as a fallback.
    The store is cached: the index (2,300 x 768 floats) loads once per process, and query vectors stay
    cached in it. Its warning is read on every call, since a live data refresh clears it."""
    store = _store(embedder_name)
    if isinstance(store, str):
        return None, store
    return store, store.warning


@lru_cache(maxsize=2)
def _store(embedder_name: str | None) -> VectorStore | str:
    try:
        return VectorStore(make_embedder(embedder_name))
    except Exception as e:
        return f"semantic search unavailable ({type(e).__name__}: {e})"


def semantic_scores(q: LostPet, pool: pd.DataFrame, store: VectorStore) -> np.ndarray:
    if len(pool) == 0 or not q.text():
        return np.zeros(len(pool))
    return store.get(pool.descriptor.tolist()) @ store.query(q.text())


# Attributes: the soft filters every method shares


@lru_cache(maxsize=4096)
def zip_point(z: str | None) -> tuple[float, float] | None:
    import zipcodes

    if not z:
        return None
    try:
        m = zipcodes.matching(str(z)[:5])
    except (ValueError, TypeError):
        return None
    return (float(m[0]["lat"]), float(m[0]["long"])) if m else None


def km_between(a: str | None, b: str | None) -> float | None:
    pa, pb = zip_point(a), zip_point(b)
    if not pa or not pb:
        return None
    lat1, lon1, lat2, lon2 = map(math.radians, (*pa, *pb))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


@dataclass
class AttributeWeights:
    sex: float = 1.0
    age: float = 1.0
    place: float = 1.0
    timing: float = 1.0


def attribute_scores(q: LostPet, pool: pd.DataFrame, w: AttributeWeights | None = None) -> pd.DataFrame:
    """Each attribute scored 0..1; 0.5 means 'can't tell' (a field missing on either side)."""
    w = w or AttributeWeights()
    out = pd.DataFrame(index=pool.index)

    def sex(s):
        if not q.sex or not isinstance(s, str) or s == "Unknown":
            return 0.5
        return 1.0 if s == q.sex else 0.0

    def age(a):
        if q.age_years is None or a is None or pd.isna(a):
            return 0.5
        # Owners and staff both guess; the guesses diverge more for older animals.
        return math.exp(-abs(a - q.age_years) / (0.75 + 0.3 * q.age_years))

    def place(z):
        km = km_between(q.lost_zip, z)
        return 0.5 if km is None else math.exp(-km / 8)

    def timing(d):
        days = (d - q.lost_date).total_seconds() / 86400
        return math.exp(-max(days, 0) / 5) if days >= -1 else 0.3

    out["sex"] = pool.sex.map(sex)
    out["age"] = pool.age_years.map(age)
    out["place"] = pool.found_zip.map(place)
    out["timing"] = pool.intake_date.map(timing)
    total = w.sex + w.age + w.place + w.timing
    out["score"] = (w.sex * out.sex + w.age * out.age + w.place * out.place + w.timing * out.timing) / total
    return out


# Fusion


def ranks(scores: np.ndarray | pd.Series) -> np.ndarray:
    """1 = best. Ties share their average rank, so a tie never favors whichever row came first."""
    return pd.Series(np.asarray(scores, dtype=float)).rank(ascending=False, method="average").to_numpy()


def rrf(*score_lists, weights=None, k: int = RRF_K) -> np.ndarray:
    """Reciprocal Rank Fusion: sum of w / (k + rank) over the ranked lists. Equal weights (the default)
    is the lecture's standard RRF; other weights are an experiment, tuned on the tune split only."""
    weights = weights or [1.0] * len(score_lists)
    return sum(w / (k + ranks(s)) for w, s in zip(weights, score_lists))


@dataclass
class FusionWeights:
    """Weight of each ranked list in RRF. 1/1/1 is standard RRF."""

    attributes: float = 1.0
    bm25: float = 1.0
    semantic: float = 1.0


METHODS = ("attributes", "bm25", "semantic", "hybrid", "hybrid+rerank")


@dataclass
class Ranked:
    method: str  # what was asked for
    method_used: str  # what actually ran: differs when a model call failed and search fell back
    pool: pd.DataFrame  # candidates, best first, with per-signal scores
    ms: float
    rerank_reasons: dict = field(default_factory=dict)  # record_id -> {"match", "why", "differences"}, top 5
    fallback: str | None = None  # why method_used differs, if it does
    rerank_tokens: dict = field(default_factory=dict)  # {"input", "output"} of the rerank call, for cost


def rank(q: LostPet, method: str = "hybrid", store: VectorStore | None = None,
         weights: AttributeWeights | None = None, fusion: FusionWeights | None = None,
         pool: pd.DataFrame | None = None, window: str = "default", rerank_top: int = 15) -> Ranked:
    """Rank the candidate pool with one of METHODS.

    A failed embedding or rerank call never fails the search: it falls back to the methods that need no
    model (BM25 + attributes, or hybrid without the rerank) and says so in method_used and fallback, so
    the page can tell the owner and the eval doesn't credit a fallback to the method that failed."""
    t0 = time.perf_counter()
    fusion = fusion or FusionWeights()
    pool = candidate_pool(q, window=window) if pool is None else pool.copy()
    used, fallback = method, None
    if pool.empty:  # no intakes in the window (e.g. a date before the records start): nothing to rank
        return Ranked(method, method, pool, (time.perf_counter() - t0) * 1000)
    pool["attribute_score"] = attribute_scores(q, pool, weights).score.values
    lists, w = [pool.attribute_score.values], [fusion.attributes]
    if method in ("bm25", "hybrid", "hybrid+rerank"):
        pool["bm25"] = bm25_scores(q, pool)
        lists.append(pool.bm25.values)
        w.append(fusion.bm25)
    if method in ("semantic", "hybrid", "hybrid+rerank"):
        try:
            if store is None:
                raise RuntimeError("no VectorStore loaded")
            pool["semantic"] = semantic_scores(q, pool, store)
            lists.append(pool.semantic.values)
            w.append(fusion.semantic)
        except Exception as e:  # the embedding service is down: keep searching without it
            fallback = f"embedding failed ({type(e).__name__}); ranked without semantic search"
            used = "bm25"  # what actually runs below: BM25 + attributes
            if "bm25" not in pool:
                pool["bm25"] = bm25_scores(q, pool)
                lists.append(pool.bm25.values)
                w.append(fusion.bm25)
    pool["fused"] = rrf(*lists, weights=w)
    pool = pool.sort_values("fused", ascending=False, kind="stable").reset_index(drop=True)
    reasons, tokens = {}, {}
    if method == "hybrid+rerank" and used == method and len(pool):
        head = pool.head(rerank_top)
        try:
            order, reasons, tokens = llm_rerank(q, head)
            reasons = guard_labels(q, head, reasons)
            top = head.set_index("record_id").loc[order].reset_index()
            pool = pd.concat([top, pool.iloc[rerank_top:]], ignore_index=True)
        except Exception as e:  # timeout, quota, a bad reply: hybrid's order still stands
            used, fallback = "hybrid", f"rerank failed ({type(e).__name__}); showing hybrid order"
    return Ranked(method, used, pool, (time.perf_counter() - t0) * 1000, reasons, fallback, tokens)


# Guarding "strong": the label an owner acts on gets a check in code, not only the model's word.
# Hill-climbing round 1 (tune split, labels eval): with the model alone, 25% of searches for a pet that wasn't
# in the pool still showed a "strong" look-alike. A candidate keeps "strong" only if no hard fact disagrees.

STRONG_MAX_KM = 15  # found farther than this from where the pet was lost
STRONG_MAX_DAYS = 10  # taken in this long after the loss
STRONG_MAX_AGE_GAP = 0.5  # |age difference| as a fraction of the owner's estimate (and at least 1.5 years)


def strong_conflicts(q: LostPet, r: dict) -> list[str]:
    """Hard facts that rule out 'strong' for one candidate. Missing data never counts against it."""
    out = []
    sex = r.get("sex")
    if q.sex and isinstance(sex, str) and sex in ("Male", "Female") and sex != q.sex:
        out.append(f"recorded as {sex.lower()}")
    age = r.get("age_years")
    if q.age_years is not None and age is not None and age == age:
        if abs(age - q.age_years) > max(1.5, STRONG_MAX_AGE_GAP * q.age_years):
            out.append(f"recorded age {age:.0f} vs. about {q.age_years:g}")
    km = km_between(q.lost_zip, r.get("found_zip"))
    if km is not None and km > STRONG_MAX_KM:
        out.append(f"found {km:.0f} km from where it was lost")
    days = (r["intake_date"] - q.lost_date).total_seconds() / 86400
    if days > STRONG_MAX_DAYS:
        out.append(f"taken in {days:.0f} days after it went missing")
    return out


def guard_labels(q: LostPet, pool: pd.DataFrame, labels: dict) -> dict:
    """Downgrade 'strong' to 'possible' when a hard fact disagrees, and say why in 'differences'."""
    rows = pool.set_index("record_id")
    for rid, label in labels.items():
        if label.get("match") != "strong" or rid not in rows.index:
            continue
        conflicts = strong_conflicts(q, rows.loc[rid].to_dict())
        if conflicts:
            label["match"] = "possible"
            note = "; ".join(conflicts)
            label["differences"] = f"{label.get('differences', '')} ({note})".strip() if label.get("differences") else note.capitalize()
    return labels


# Reranking: an LLM reads the owner's description and the top candidates

RERANK_MODEL = os.environ.get("RERANK_MODEL", "vertex_ai/gemini-3.5-flash-lite")

# The examples in RERANK_HINTS are common knowledge about shelter records, but they overlap with how
# evals/make_silver.py words its simulated owners, which could flatter the eval. RERANK_HINTS=0 drops them,
# to measure how much the score depends on them.
HINTS = os.environ.get("RERANK_HINTS", "1") != "0"
RERANK_HINTS = ("Shelter staff record breed and color by eye, often differently from how an owner would say it "
                '("Labrador Retriever, Black" for "black lab"; "Blue" for a gray dog; "Brown Tabby" for a striped cat).'
                if HINTS else "Shelter staff record breed and color by eye, often differently from how an owner would say it.")

RERANK_PROMPT = """An owner lost a pet. Below is the owner's description and a numbered list of animals the
shelter took in. {hints}
Owners misjudge ages and staff sometimes record sex as Unknown.

Order ALL candidates from most to least likely to be the owner's pet. Judge by appearance first (breed and
color as the owner would see them), then sex, age, place and timing.

Then judge each of your top 5 on its own, not relative to the others: being the best of a weak list doesn't
make a candidate a match. Most owners' pets are NOT in this list: many lost pets never reach this shelter, and
look-alikes are common (Austin's shelter takes in many black pit bull mixes and brown tabby cats every week).
- "strong": breed and color both fit, sex and age don't disagree, and it stands out: no other candidate here
  fits about as well. If two or more fit equally well, none of them is strong.
- "possible": the look partly fits, one detail disagrees (sex, a big age gap, a second color), or it fits
  but so does another candidate
- "unlikely": the look doesn't fit (a different kind of dog or cat, or a different main color)
Never claim a candidate IS the pet: only the owner, at the shelter, can confirm that.

<owner>
{owner}
</owner>

<candidates>
{candidates}
</candidates>

Reply with JSON: {{"order": [candidate numbers, best first, every number exactly once],
"top": [{{"number": <n>, "match": "strong" | "possible" | "unlikely",
          "why": "<one short sentence on what fits>", "differences": "<one short sentence on what doesn't, or ''>"}},
        ... your top 5, in order]}}"""


def describe_owner(q: LostPet) -> str:
    parts = [f"Species: {q.species}", f"Breed (owner's words): {q.breed or 'not given'}",
             f"Colors (owner's words): {q.colors or 'not given'}", f"Sex: {q.sex or 'not given'}",
             f"Age: {q.age_years if q.age_years is not None else 'not given'}",
             f"Lost: {q.lost_date:%Y-%m-%d}", f"Lost near ZIP: {q.lost_zip or 'not given'}"]
    if q.notes:
        parts.append(f"Notes: {q.notes}")
    return "\n".join(parts)


def describe_candidate(i: int, r) -> str:
    age = f"{r.age_years:.1f}y" if r.age_years is not None and not pd.isna(r.age_years) else "age unknown"
    return (f"[{i}] {r.descriptor}; {r.sex}; {age}; found ZIP {r.found_zip or 'unknown'}; "
            f"intake {r.intake_date:%Y-%m-%d}")


def llm_rerank(q: LostPet, top: pd.DataFrame) -> tuple[list, dict, dict]:
    """Returns the top candidates' record_ids in the LLM's order. A reply that doesn't parse raises, and
    rank() keeps the hybrid order; a reply that leaves candidates out keeps them, after the ones it ranked.
    The LLM sees numbers, never record or animal IDs, and never the outcome."""
    import litellm

    ids = top.record_id.tolist()
    listing = "\n".join(describe_candidate(i, r) for i, r in enumerate(top.itertuples(), 1))
    resp = litellm.completion(
        model=RERANK_MODEL,
        messages=[{"role": "user", "content": RERANK_PROMPT.format(hints=RERANK_HINTS, owner=describe_owner(q), candidates=listing)}],
        response_format={"type": "json_object"},
        vertex_location="global",
        timeout=60,
        num_retries=2,
    )
    reply = json.loads(resp.choices[0].message.content)  # raises on a bad reply: rank() falls back
    order = [int(n) for n in reply["order"]]
    seen = [n for i, n in enumerate(order) if 1 <= n <= len(ids) and n not in order[:i]]
    seen += [n for n in range(1, len(ids) + 1) if n not in seen]  # anything left out keeps its place at the end
    reasons = {}
    for t in reply.get("top") or []:
        if not isinstance(t, dict) or not str(t.get("number", "")).isdigit():
            continue
        n = int(t["number"])
        if 1 <= n <= len(ids) and t.get("match") in ("strong", "possible", "unlikely"):
            reasons[ids[n - 1]] = {"match": t["match"], "why": str(t.get("why", "")),
                                   "differences": str(t.get("differences", ""))}
    u = getattr(resp, "usage", None)
    tokens = {"input": getattr(u, "prompt_tokens", 0) or 0, "output": getattr(u, "completion_tokens", 0) or 0}
    return [ids[n - 1] for n in seen], reasons, tokens
