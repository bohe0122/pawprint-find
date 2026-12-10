"""The live data refresh, offline: writes CSVs in the city's export format from the committed snapshot,
adds one newer intake, and checks that a refresh swaps it in and that a bad download changes nothing.
    uv run python -m pytest tests/test_live_data.py -q
"""
import sys
from datetime import timedelta
from pathlib import Path

import duckdb
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import finder  # noqa: E402
import live_data  # noqa: E402

DAY = "%m/%d/%Y %I:%M:%S %p"  # intakes export
OUT = "%Y %b %d %I:%M:%S %p"  # outcomes export


def export_csvs(dest: Path, extra_days: int | None = None) -> None:
    """recent_intakes.csv and recent_outcomes.csv as the city publishes them, rebuilt from the snapshot.
    extra_days adds one stray dog that many days after the newest intake."""
    con = duckdb.connect(str(finder.DB_PATH), read_only=True)
    i = con.execute("SELECT * FROM recent_intakes").fetchdf()
    o = con.execute("SELECT * FROM recent_stays WHERE intake_date IS NOT NULL").fetchdf()
    con.close()
    if extra_days is not None:
        row = i[(i.animal_type == "Dog") & (i.intake_source == "Stray")].iloc[[-1]].copy()
        row["animal_id"] = "99999"
        row["intake_date"] = i.intake_date.max() + timedelta(days=extra_days)
        i = pd.concat([i, row], ignore_index=True)
    dob = i.intake_date - (i.age_years.fillna(1) * 365.25).astype("timedelta64[D]")
    i_out = {
        "Animal ID": i.animal_id, "Source Date": i.intake_date.dt.strftime(DAY), "Date of Birth": dob.dt.strftime(DAY),
        "Source Name": i.intake_source, "Type": i.type_detail, "Name": i.has_name.map({True: "Rex", False: None}),
        "Sex": i.sex, "IsPreviouslySpayedNeutered": i.fixed_at_intake, "Primary Breed": i.breed,
        "Primary Color": i.primary_color, "Secondary Color": i.secondary_color,
        "Intake Health Condition": i.intake_health,
        "Found Address": i.found_zip.map(lambda z: f"100 Main St, Austin TX {z}" if isinstance(z, str) else None),
    }
    o_dob = o.intake_date - (o.age_years.fillna(1) * 365.25).astype("timedelta64[D]")
    o_out = {
        "Animal ID": o.animal_id, "Outcome Date": o.outcome_date.dt.strftime(OUT),
        "Intake Date": o.intake_date.dt.strftime(OUT), "Date of Birth": o_dob.dt.strftime(OUT),
        "Days in Shelter": o.days_in_shelter, "Outcome Status": o.outcome_status,
        "Euthanasia Reason": o.euthanasia_reason, "Type": o.type_detail,
        "Name": o.has_name.map({True: "Rex", False: None}), "Sex": o.sex,
        "Spayed/Neutered": o.fixed_at_outcome.map({True: "Yes", False: "No"}), "Primary Breed": o.breed,
        "Primary Color": o.primary_color, "Secondary Color": o.secondary_color,
    }
    pd.DataFrame(i_out).to_csv(dest / "recent_intakes.csv", index=False)
    pd.DataFrame(o_out).to_csv(dest / "recent_outcomes.csv", index=False)


@pytest.fixture
def restore_snapshot():
    saved = finder.DB_PATH
    yield
    finder.DB_PATH = saved
    finder.corpus.cache_clear()
    live_data.status.update(error=None, last_success=None)


def test_refresh_swaps_in_newer_records(restore_snapshot, monkeypatch):
    monkeypatch.setattr(finder, "load_store", lambda *a: (None, "no store in this test"))
    before = finder.latest_intake_date()
    n_before = len(finder.corpus())
    assert live_data.refresh(fetch=lambda dest: export_csvs(dest, extra_days=3))
    assert finder.DB_PATH != Path(finder.DATA / "shelter.duckdb")
    after = finder.corpus()
    assert finder.latest_intake_date() == before + timedelta(days=3)
    assert len(after) == n_before + 1
    assert "99999" in set(after.animal_id)
    assert live_data.status["error"] is None and live_data.status["last_success"]


def test_bad_download_keeps_the_records(restore_snapshot, monkeypatch):
    monkeypatch.setattr(finder, "load_store", lambda *a: (None, "no store in this test"))
    path, before = finder.DB_PATH, finder.latest_intake_date()

    def broken(dest):
        (dest / "recent_intakes.csv").write_text("<html>Service unavailable</html>")
        (dest / "recent_outcomes.csv").write_text("")

    assert not live_data.refresh(fetch=broken)
    assert finder.DB_PATH == path and finder.latest_intake_date() == before
    assert live_data.status["error"]
