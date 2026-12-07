"""Build the silver eval set for Find from real reunions.

    uv run evals/make_silver.py            # writes evals/silver_tune.jsonl and evals/silver_test.jsonl

Gold would be real lost-pet reports paired with the animal that turned out to be the pet. We don't have
those. We do have every animal the shelter returned to its owner ("Return to Owner"): real animals that
really were someone's lost pet. For each one, this script writes what an owner might have said, by
rewriting the shelter's record the way owners talk, with the mistakes owners make. The answer is the
animal's intake record. That makes the set silver: real targets, simulated descriptions.

Leakage rules, enforced here:
- The owner's fields are rewritten from the record, never copied wholesale: breed and color go through
  owner vocabulary, the second color is often dropped, age is a guess, sex is sometimes left out or wrong,
  and the ZIP is often a neighbor's or missing.
- animal_id and the outcome are only in "answer"; the search never sees them, and the corpus holds every
  lost-pet intake, not only the ones that went home.
- Tune and test are split by time: weights are only ever adjusted on intakes before 2026-02-01, and the
  test set (2026-02-01 on) is run once per change we keep. The split is also grouped by animal: an animal
  that has a tune case (it came in and went home more than once) never appears in test.

Each case also has a natural-language "message", for end-to-end runs of the agent, and a "difficulty":
the number of distortions applied (0-1 easy, 2-3 medium, 4+ hard).
"""
import json
import random
import sys
from datetime import timedelta
from pathlib import Path

import duckdb

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import finder  # noqa: E402

SPLIT_DATE = "2026-02-01"
# Days between the loss and the intake. 0-3 is the default; --max-delay 10 writes a stress variant
# (silver_<split>_slow.jsonl) to check the timing score isn't just rewarding its own assumption.
MAX_DELAY = 3
N_TUNE, N_TEST = 200, 400
SEED = 4570

# How owners name breeds. Several options each; one is picked at random. "{c}" is the owner's color word,
# for owners who fold color into breed ("black lab", "blue heeler").
BREED_WORDS = {
    "American Pit Bull Terrier": ["pitbull", "pit bull mix", "pittie", "bully mix", "{c} pit"],
    "American Staffordshire Terrier": ["pitbull", "staffy", "amstaff mix", "pit mix"],
    "Labrador Retriever": ["lab", "lab mix", "{c} lab", "labrador mix", "retriever mix"],
    "German Shepherd": ["german shepherd", "shepherd mix", "GSD", "shepherd"],
    "Chihuahua - Smooth": ["chihuahua", "chi", "chihuahua mix", "small chihuahua"],
    "Chihuahua - Long-hair": ["long haired chihuahua", "chihuahua", "fluffy chihuahua"],
    "Mixed Breed": ["mutt", "mixed breed", "mix", "medium sized mix"],
    "Australian Cattle Dog": ["heeler", "{c} heeler", "cattle dog", "heeler mix"],
    "Siberian Husky": ["husky", "husky mix", "siberian husky"],
    "Great Pyrenees": ["great pyrenees", "pyr", "big white fluffy dog", "pyrenees mix"],
    "Border Collie": ["border collie", "collie mix"],
    "Boxer": ["boxer", "boxer mix"],
    "American Bulldog": ["bulldog", "american bulldog", "bulldog mix"],
    "French Bulldog": ["frenchie", "french bulldog"],
    "Yorkshire Terrier": ["yorkie", "yorkshire terrier"],
    "Poodle - Miniature": ["mini poodle", "poodle", "poodle mix"],
    "Poodle - Standard": ["poodle", "standard poodle", "doodle"],
    "Anatolian Shepherd": ["anatolian", "big shepherd mix", "livestock guardian dog"],
    "Maltese Terrier": ["maltese", "little white fluffy dog", "maltese mix"],
    "Shih Tzu": ["shih tzu", "shih tzu mix"],
    "Jack Russell Terrier": ["jack russell", "JRT", "terrier mix"],
    "Shepherd": ["shepherd mix", "shepherd"],
    "Australian Shepherd": ["aussie", "australian shepherd"],
    "Rottweiler": ["rottie", "rottweiler", "rottweiler mix"],
    "Catahoula Leopard Dog": ["catahoula", "leopard dog mix"],
    "Schnauzer - Miniature": ["schnauzer", "mini schnauzer"],
    "Doberman Pinscher": ["doberman", "dobie"],
    "Golden Retriever": ["golden", "golden retriever", "golden mix"],
    "Dachshund": ["doxie", "wiener dog", "dachshund"],
    "Dachshund - Smooth": ["doxie", "wiener dog", "dachshund"],
    "Rat Terrier": ["rat terrier", "terrier", "small terrier mix"],
    "Black Mouth Cur": ["cur", "black mouth cur", "yellow mutt"],
    "Belgian Shepherd Dog - Malinois": ["malinois", "mali", "shepherd mix"],
    "Domestic Shorthair": ["", "short-haired cat", "regular house cat", "domestic shorthair", "cat"],
    "Domestic Medium Hair": ["medium-haired cat", "fluffy cat", "", "cat"],
    "Domestic Long Hair": ["long-haired cat", "fluffy cat", "longhair"],
    "Siamese": ["siamese", "siamese mix", "cat with a dark face"],
}

# How owners name colors.
COLOR_WORDS = {
    "Black": ["black"], "White": ["white"], "Brown": ["brown", "chocolate", "dark brown"],
    "Blue": ["gray", "grey", "blue", "silver"], "Grey": ["gray", "grey"], "Tan": ["tan", "light brown", "yellow", "fawn"],
    "Brown Tabby": ["brown tabby", "tiger striped", "striped", "brown striped"],
    "Orange Tabby": ["orange", "ginger", "orange tabby", "orange striped"],
    "Grey Tabby": ["gray tabby", "gray striped", "silver tabby"], "BLUE TABBY": ["gray tabby", "gray striped"],
    "Calico": ["calico", "white orange and black"], "Torbie": ["tortie", "brown and orange striped"],
    "Tortoiseshell": ["tortie", "black and orange"], "Cream": ["cream", "white", "beige"],
    "Red": ["red", "reddish", "ginger"], "Brown Brindle": ["brindle", "striped brown", "tiger striped"],
    "Brindle": ["brindle"], "Tri Color": ["tricolor", "black white and brown"],
    "Cream Ginger Tabby": ["orange", "light orange"], "Chocolate": ["brown", "chocolate"],
    "Seal Point": ["cream with a dark face", "siamese colored"], "Buff": ["tan", "beige"], "Fawn": ["tan", "fawn"],
    "Sable": ["brown", "sable"], "Blue Merle": ["merle", "gray spotted"], "Gold": ["golden", "yellow"],
    "Blonde": ["blonde", "yellow"], "Black Brindle": ["dark brindle", "black"], "Tabby": ["tabby", "striped"],
    "Orange": ["orange"], "Silver Tabby": ["silver tabby", "gray striped"],
}


def owner_color(color, rng):
    if not isinstance(color, str) or not color or color.lower() == "unknown":
        return ""
    return rng.choice(COLOR_WORDS.get(color, [color.lower()]))


def owner_breed(breed, color_word, rng):
    options = BREED_WORDS.get(breed)
    if options is None:  # a breed without an entry: the name, lowercased, minus " - variety", often + " mix"
        base = breed.split(" - ")[0].lower()
        options = [base, f"{base} mix"]
    word = rng.choice(options)
    return word.replace("{c}", color_word or "").strip() if "{c}" in word else word


def nearby_zip(z, rng):
    """A different ZIP within ~10 km of z: the owner lives a few neighborhoods from where the pet was found."""
    import zipcodes

    p = finder.zip_point(z)
    if not p:
        return None
    near = [m["zip_code"] for m in zipcodes.filter_by(state="TX")
            if m["zip_code"] != z and (finder.km_between(z, m["zip_code"]) or 99) < 10]
    return rng.choice(near) if near else None


def make_case(row, rng) -> dict:
    distortions = []
    primary = owner_color(row["primary_color"], rng)
    secondary = owner_color(row["secondary_color"], rng)
    if secondary and rng.random() < 0.4:
        secondary, _ = "", distortions.append("dropped second color")
    colors = " and ".join(c for c in (primary, secondary) if c)
    breed = owner_breed(row["breed"], primary, rng)
    if breed.lower() != str(row["breed"]).lower():
        distortions.append("breed in owner's words")
    if primary and primary not in str(row["primary_color"]).lower():
        distortions.append("color in owner's words")

    sex = row["sex"] if row["sex"] in ("Male", "Female") else None
    roll = rng.random()
    if sex and roll < 0.15:
        sex, _ = None, distortions.append("sex not given")
    elif sex and roll < 0.20:
        sex, _ = ("Female" if sex == "Male" else "Male"), distortions.append("sex wrong")

    age = row["age_years"]
    if age is None or rng.random() < 0.2:
        age, _ = None, distortions.append("age not given")
    else:
        guess = age * rng.uniform(0.6, 1.5)
        age = round(guess * 2) / 2 if guess >= 1 else round(guess, 1)
        if abs(age - row["age_years"]) > 0.75:
            distortions.append("age off")

    lost_date = row["intake_date"] - timedelta(days=rng.randint(0, MAX_DELAY), hours=rng.randint(0, 12))
    if (row["intake_date"] - lost_date).days > 5:
        distortions.append("slow to reach the shelter")
    z = row["found_zip"]
    roll = rng.random()
    if not z or roll < 0.15:
        lost_zip = None
        distortions.append("no ZIP")
    elif roll < 0.40:
        lost_zip = nearby_zip(z, rng)
        distortions.append("nearby ZIP")
    else:
        lost_zip = z

    species = row["animal_type"]
    pronoun = {"Male": "He", "Female": "She"}.get(sex or "", "They")
    msg = f"My {species.lower()} went missing on {lost_date:%B %-d, %Y}"
    msg += f" near ZIP {lost_zip}." if lost_zip else "."
    # Owners who fold color into breed ("black lab") don't say the color twice ("black black lab")
    lead = "" if primary and primary in breed.lower() else colors
    desc = " ".join(w for w in (lead, breed) if w) or species.lower()
    msg += f" {pronoun} {'is' if pronoun != 'They' else 'are'} a {desc}"
    msg += f", about {age:g} years old." if age is not None else "."

    return {
        "id": f"rto-{row['animal_id']}-{row['intake_date']:%Y%m%d}",
        "query": {
            "species": species, "lost_date": lost_date.isoformat(timespec="minutes"),
            "breed": breed, "colors": colors, "sex": sex, "age_years": age, "lost_zip": lost_zip,
        },
        "message": msg,
        "answer": {"record_id": f"{row['animal_id']}@{row['intake_date']:%Y%m%d%H%M}",
                   "animal_id": str(row["animal_id"]), "intake_date": row["intake_date"].isoformat(timespec="minutes")},
        "record": {k: (None if row[k] is None else str(row[k])) for k in
                   ("breed", "primary_color", "secondary_color", "sex", "age_years", "found_zip")},
        "distortions": distortions,
        "difficulty": "easy" if len(distortions) <= 1 else "medium" if len(distortions) <= 3 else "hard",
    }


def main():
    global MAX_DELAY
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--max-delay", type=int, default=3)
    MAX_DELAY = p.parse_args().max_delay
    suffix = "" if MAX_DELAY == 3 else "_slow"
    db = duckdb.connect(str(finder.DB_PATH), read_only=True)
    sources = ", ".join(f"'{s}'" for s in finder.LOST_PET_SOURCES)
    rows = db.execute(f"""
        SELECT i.* FROM recent_stays s
        JOIN recent_intakes i ON s.animal_id = i.animal_id AND s.intake_date = i.intake_date
        WHERE s.outcome_type = 'Return to Owner' AND i.animal_type IN ('Dog', 'Cat')
          AND i.intake_source IN ({sources}) AND i.intake_date >= '2025-05-08'
        ORDER BY i.intake_date, i.animal_id
    """).fetchdf().to_dict("records")
    # pandas reads SQL NULL as NaN, which is truthy and serializes as invalid JSON: make it None
    rows = [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in rows]
    rng = random.Random(SEED)
    tune = [r for r in rows if str(r["intake_date"]) < SPLIT_DATE]
    test = [r for r in rows if str(r["intake_date"]) >= SPLIT_DATE]
    picked_tune = rng.sample(tune, min(N_TUNE, len(tune)))
    tune_animals = {r["animal_id"] for r in picked_tune}
    test = [r for r in test if r["animal_id"] not in tune_animals]  # grouped by animal
    for name, part, n in (("tune", tune, N_TUNE), ("test", test, N_TEST)):
        sample = picked_tune if name == "tune" else rng.sample(part, min(n, len(part)))
        picked = sorted(sample, key=lambda r: r["intake_date"])
        cases = [make_case(r, rng) for r in picked]
        path = HERE / f"silver_{name}{suffix}.jsonl"
        path.write_text("".join(json.dumps(c) + "\n" for c in cases))
        by = {d: sum(c["difficulty"] == d for c in cases) for d in ("easy", "medium", "hard")}
        dogs = sum(c["query"]["species"] == "Dog" for c in cases)
        print(f"{name}: {len(cases)} cases of {len(part)} available ({dogs} dogs), {by} -> {path.name}")


if __name__ == "__main__":
    main()
