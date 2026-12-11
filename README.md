# PawPrint Find: is my lost pet at the shelter?

**Live agent:** https://pawprint-find-git-255494031083.europe-west1.run.app


*Access: the app is behind Google Cloud Identity-Aware Proxy (IAP). Sign in with a Columbia University Google
account (@columbia.edu).*

When a dog or cat goes missing in Austin, the first place to check is Austin Animal Center, and the clock is
short: strays are held for 72 hours before they can be adopted or transferred. The shelter publishes every
intake, but as rows of breed codes, colors and dates. An owner who writes "my brindle pit bull got out on
Saturday near 78702, she's about 5" can't easily tell which of the ~170 dogs taken in that fortnight to ask about.

PawPrint Find takes that one message and:

1. **asks one question** if it can't search yet (no species, or no idea when the pet went missing);
2. **searches the shelter's intake records** with hybrid retrieval (attribute match + BM25 + embeddings, fused
   with reciprocal rank fusion), then has an LLM **rerank** the top 15 and label each as a *strong* or
   *possible* match, with what fits and what's different;
3. shows up to 5 match cards with the record's facts, its last known status, and how to see a photo;
4. when the owner says "this could be my pet", **drafts a claim inquiry that the owner must approve** before it
   is produced. Nothing is ever sent: the owner copies or downloads the text and contacts the shelter.

It never says an animal *is* the owner's pet, and gives only the shelter's official contact details.

Project 2's research agent is still in this repo, unchanged, at **/explore** (the "Explore shelter data" tab).

## Grader tasks

Start each task from the home page; Task 2 continues from Task 1. Each finishes in well under a minute (median
reply about 8 s when measured locally; the first request after the service has been idle can take longer). The
records refresh from the city's open data while the app runs (see Data), so the tasks use fixed dates that
stay in the records.

### Task 1: find matches for a described pet

1. Click the first example: *"My brindle pit bull went missing on October 25 near ZIP 78702. She's about 5 and
   has some white on her chest."*
2. **Expected:** a reply of a few sentences, then up to 5 match cards, closest first. The top card should be
   **Animal ID 37191** (American Pit Bull Terrier, Brown Brindle and White, female, about 5 years, taken in on
   Oct 27, 2026 near ZIP 78702), labeled STRONG MATCH or POSSIBLE MATCH. Each card shows *Why it fits*, *What's
   different*, the last known status, and a link to the shelter's live found-pet list. The reply mentions the
   72-hour hold and gives the shelter's real phone number, 512-978-0556. Open **how did we search?** in the
   sidebar to see the method, the window and how many records were searched.

### Task 2: human-in-the-loop approval of a claim inquiry

1. Do Task 1 first (or click its example again). Click **THIS COULD BE MY PET** on the top card. Type something identifying (e.g. *"blue collar,
   small scar on her left ear, microchipped"*), optionally a name and email, and click **DRAFT AN INQUIRY**.
2. **Expected:** a **CHECK THIS INQUIRY / NEEDS YOUR OK** panel with an editable draft that names the Animal ID,
   the record's details and what you typed. At this point the tool has *not* run.
3. Edit a word in the draft, then click **APPROVE**.
4. **Expected:** a green **YOUR INQUIRY / READY TO SEND** panel with your edited text and **COPY** /
   **DOWNLOAD .TXT** buttons. Nothing is sent anywhere.
5. To see the other branch: click **new search**, repeat steps 1 and 2 of Task 1 and step 1 here, then click
   **CANCEL**. **Expected:** the draft disappears, no READY TO SEND panel appears, and the finder replies that no inquiry was prepared.

### Task 3: a vague message gets one question, not a guess

1. Click the dashed example **"I lost my dog, please help"**.
2. **Expected:** no search and no cards; one short question asking when the dog went missing.
3. Answer in the reply box at the bottom: *"November 1, near 78744. He's a little white maltese, about 2."*
4. **Expected:** the finder searches without asking again and shows match cards; the top one should be
   **Animal ID 37465** (Maltese Terrier, White, male, about 2 years, taken in on Nov 2, 2026 near ZIP 78744).
   Relative dates work too ("yesterday", "last Tuesday"). For a date after the newest record (shown at the
   bottom of the sidebar), the finder says the records don't reach that day yet instead of showing cards.

Other edge cases worth trying: a date before the records start (*"My dog went missing on March 1, 2024"*: no
cards, told to call the shelter), a future date (asks which date you meant), or a parrot (only dogs and cats
are in the data).

## Class concepts and where they are

| Concept (group) | What it does here | Where |
|---|---|---|
| **Hybrid search** (RAG) | Three rankers over the candidates in the date window: attribute similarity (sex, age, ZIP distance, timing), hand-written BM25, and cosine similarity on Vertex `text-embedding-005` vectors. Fused with RRF, k = 60. | `finder.py`: `attribute_scores`, `bm25_scores`, `VectorStore`, `semantic_scores`, `rrf`, `rank`; `build_index.py` builds `data/descriptor_vectors_vertex.npz` |
| **Reranking** (RAG) | Gemini Flash-Lite reorders the hybrid top 15 and labels the top 5 strong / possible / unlikely with reasons (JSON output). Code then downgrades any *strong* label that has a hard conflict (sex mismatch, big age gap, > 15 km, intake > 10 days after the loss). If the call fails, search falls back to hybrid and says so. | `finder.py`: `RERANK_PROMPT`, `llm_rerank`, `strong_conflicts`, `guard_labels` |
| **Human-in-the-loop approval** (Tools) | `prepare_claim_inquiry` is declared with `needs_approval=True`. The run stops at the interruption, the page shows the draft, and the owner's decision (with any edits) resumes the saved `RunState` with `approve` or `reject`. | `find_agent.py`: `prepare_claim_inquiry`, `response`, `_decide`, `POST /find/approve`; approval panel in `find.html` |
| **Offline eval suite** (Evaluation) | A silver set built from real return-to-owner records (simulated owner descriptions, time-split tune / test). Retrieval eval compares five methods on Top-1, Recall@5 and MRR; a label eval measures false *strong* labels when the pet isn't there; an agent eval runs 30 conversations against deterministic checks (date parsing, no over-claiming, no invented phone numbers, asks when it should). | `evals/make_silver.py`, `evals/retrieval_eval.py`, `evals/match_labels_eval.py`, `evals/make_agent_cases.py`, `evals/agent_eval.py`; results in `evals/results/` |
| **Dynamic instructions** (Tools & harnesses) | The finder's instructions are a function: today's date and the newest record date are filled in per call (so "yesterday" and "last Tuesday" resolve), placed last so the static part stays cacheable. | `find_agent.py`: `instructions` |

Limits are enforced in code, not only in the prompt: one search per owner message, the reply's count comes
from the tool result, strong labels are checked by `guard_labels`, and the inquiry tool cannot run without
approval. `evals/check_chat.py` replays the newest chat from `conversations.db` and checks every card against
the database and every Animal ID and count in the reply against the search the agent actually ran.

## Results (test split, run once)

400 held-out cases, intake records through Dec 6, 2026:

| Method | Top-1 | Recall@5 | MRR |
|---|---|---|---|
| attributes | 0.347 | 0.672 | 0.497 |
| bm25 | 0.580 | 0.865 | 0.704 |
| semantic | 0.695 | 0.925 | 0.793 |
| hybrid (RRF) | 0.690 | 0.897 | 0.788 |
| **hybrid + rerank** | **0.843** | **0.932** | **0.880** |

Match labels (60 test cases): when the pet is *not* in the records, 2 of 60 searches (3.3%) still labeled
something strong. Agent eval (30 conversations, final version): 29 of 30 passed, with no errors. The one failure was a
retrieval miss: a 7-month-old gray striped and white cat whose record didn't make the top 5. Median reply
8.2 s, slowest 12.2 s (`evals/results/agent_round3.json`; rounds 1 and 2 are kept alongside it). The design, evaluation, cost and risks are
discussed in [DESIGN.md](DESIGN.md).

## Data

[Austin Animal Center intakes and outcomes](https://data.austintexas.gov/) (City of Austin open data), loaded
into `data/shelter.duckdb` by `build_db.py`. That file is a snapshot, so `live_data.py` keeps the finder
current: at startup, and on the first request more than 6 hours after the last try, it downloads the two
current exports in the background, rebuilds the finder's tables, checks the result (no fewer records, nothing
older) and swaps it in. A failed download keeps the records it had and retries after 30 minutes. The evals and
Project 2's research page read the committed snapshot, so their numbers stay reproducible. The open data has no photos, so each card links to the shelter's
[live found-pet search](https://austintexaslostandfound.shelterbuddy.com/search/?s=found&newsearch=yes) with
the Animal ID. Shelter contact details come from
[austintexas.gov](https://www.austintexas.gov/animal-services/lost-and-found-pets).

## Run it locally

```bash
uv sync
gcloud auth application-default login      # Gemini and embeddings on Vertex AI
uv run uvicorn app:app --port 8000         # http://localhost:8000
uv run python -m pytest tests -q           # offline tests, scripted model, no credentials
uv run tests/demo_server.py                # the page with scripted agents, no credentials
```

## Files

| File | What it is |
|---|---|
| `find_agent.py` | The Pet Finder agent, its three tools, and the `/find/*` endpoints |
| `finder.py` | Retrieval: candidate pool, BM25, embeddings, attribute scores, RRF, LLM rerank, label guard |
| `live_data.py` | Keeps the finder's records current: background download, rebuild, check, swap |
| `find.html` | The page: chat, match cards, approval panel, shelter sidebar |
| `build_index.py` | Embeds the record descriptors once into `data/descriptor_vectors_vertex.npz` |
| `evals/` | Silver data, the three evals, `check_chat.py`, and every result file |
| `tests/` | Offline tests and a demo server with scripted agents |
| `app.py`, `index.html`, `shelter.py`, `context_panel.py`, ... | Project 2's research agent at `/explore` ([its README](docs/project2_README.md)) |
