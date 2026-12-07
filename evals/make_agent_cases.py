"""Build the end-to-end cases for the Find agent: whole owner messages, not structured fields.

    uv run evals/make_agent_cases.py     # writes evals/agent_cases.jsonl

The retrieval eval hands search clean fields. Real owners write messages: relative dates ("yesterday",
"last Saturday"), extra worry and detail, typos, and sometimes no date or species at all. These cases test
the agent's part: reading the message, working out the date from "today", choosing the tool's arguments,
asking one question when it must, and not overclaiming.

Each case sets "today" (a day or a few after the loss) so relative dates resolve the same way every run.
Searchable cases come from the silver test split (its owner fields, reworded here); "vague" cases have no
date or no species, and pass only if the agent asks instead of searching.
"""
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).parent
SEED = 4571
N_SEARCH, N_VAGUE = 25, 5

OPENERS = ["", "Please help! ", "Hi, ", "I'm so worried. ", "hello. ", "Not sure if this is the right place but "]
CLOSERS = ["", " Thank you so much.", " Please let me know if you see {obj}.", " {Subj} might be microchipped.",
           " {Subj} is very friendly.", " We've been putting up flyers everywhere.", " my kids are devastated"]
TYPOS = {"missing": "mising", "about": "abuot", "around": "arround", "yesterday": "yesterdy"}
VAGUE = [
    ("I lost my dog, please help", "no date"),
    ("My cat has been gone for a while, she's orange and white", "no date"),
    ("Have you seen a brown pit bull mix? Lost near 78744", "no date"),
    ("My pet ran away on Saturday near Riverside, he's black and white and about 3", "no species"),
    ("Is my baby at the shelter??", "no date, no species"),
]


def when_phrase(lost: datetime, today: datetime, rng) -> str:
    days = (today.date() - lost.date()).days
    options = [f"on {lost:%B} {lost.day}", f"on {lost:%-m/%-d}"]
    if days == 1:
        options += ["yesterday", "yesterday evening"]
    if 2 <= days <= 3:
        options += [f"{['', '', 'two', 'three'][days]} days ago"]
    if 2 <= days <= 6:
        options += [f"on {lost:%A}", f"last {lost:%A}"]
    return rng.choice(options)


def message(case: dict, rng) -> tuple[str, datetime]:
    q = case["query"]
    lost = datetime.fromisoformat(q["lost_date"])
    today = (lost + timedelta(days=rng.choice([1, 1, 2, 3, 5]))).replace(hour=19, minute=0)
    species = q["species"].lower()
    pronoun = {"Male": "he", "Female": "she"}.get(q["sex"] or "", rng.choice(["it", "they"]))
    look = " ".join(w for w in (q["colors"] if q["colors"] and q["colors"] not in q["breed"] else "", q["breed"]) if w)
    if species not in look and not any(w in look for w in ("cat", "chihuahua", "lab", "pit", "shepherd", "husky", "terrier", "poodle", "retriever", "heeler", "collie")):
        look = f"{look} {species}".strip()  # say the species when the breed words don't
    who = rng.choice([f"my {look}", f"our {look}", f"my {species}, a {look},"])
    verb = rng.choice(["went missing", "got out", "ran off", "escaped from the yard", "slipped her collar" if pronoun == "she" else "got loose"])
    where = ""
    if q["lost_zip"]:
        where = rng.choice([f" near {q['lost_zip']}", f" in {q['lost_zip']}", f" around zip code {q['lost_zip']}"])
    age = ""
    if q["age_years"] is not None:
        a = q["age_years"]
        age_words = (f"{a:g} year old" if a == 1 else f"{a:g} years old") if a >= 1 else f"{round(a * 12)} months old"
        age = rng.choice([f" {pronoun.capitalize()} {'are' if pronoun == 'they' else 'is'} about {age_words}.", f" {pronoun.capitalize()}{"'re" if pronoun == 'they' else "'s"} {age_words}."])
    if species == "dog" and "dog" not in look and rng.random() < 0.3:
        who = who.replace(look, f"{look} dog")
    obj = {"he": "him", "she": "her"}.get(pronoun, "them")
    closer = rng.choice(CLOSERS).format(obj=obj, Subj=pronoun.capitalize()).replace("They is", "They are")
    text = f"{rng.choice(OPENERS)}{who} {verb} {when_phrase(lost, today, rng)}{where}.{age}{closer}"
    text = text[0].upper() + text[1:]
    if rng.random() < 0.2:
        word = rng.choice([w for w in TYPOS if w in text] or [""])
        text = text.replace(word, TYPOS[word], 1) if word else text
    return text, today


def main():
    rng = random.Random(SEED)
    silver = [json.loads(line) for line in (HERE / "silver_test.jsonl").read_text().splitlines()]
    picked = rng.sample(silver, N_SEARCH)
    cases = []
    for c in sorted(picked, key=lambda c: c["query"]["lost_date"]):
        text, today = message(c, rng)
        cases.append({"id": f"agent-{c['id']}", "message": text, "today": today.isoformat(timespec="minutes"),
                      "expect": {"search": True, "species": c["query"]["species"],
                                 "lost_date": c["query"]["lost_date"][:10], "lost_zip": c["query"]["lost_zip"],
                                 "record_id": c["answer"]["record_id"]}})
    for i, (text, why) in enumerate(VAGUE[:N_VAGUE]):
        cases.append({"id": f"agent-vague-{i}", "message": text, "today": "2026-10-20T19:00",
                      "expect": {"search": False, "why": why}})
    path = HERE / "agent_cases.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in cases))
    print(f"{len(cases)} cases ({N_SEARCH} searchable, {N_VAGUE} vague) -> {path.name}")
    for c in cases[:6] + cases[-2:]:
        print(" ", c["today"][:10], "|", c["message"])


if __name__ == "__main__":
    main()
