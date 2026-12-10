"""Keeps the Pet Finder's shelter records current while the app runs.

The committed data/shelter.duckdb is a snapshot, so a pet lost after it was built can't be found. At
startup, and on the first request more than REFRESH_HOURS after the last attempt, this downloads Austin
Animal Center's two current exports (intakes and outcomes since May 2025, a few MB), rebuilds the two
tables the finder reads into a new DuckDB file, checks it, and swaps it in. It runs in a background
thread, so no request waits for it, and any failure keeps the records the app already had.

New breed/color descriptors are embedded as part of the refresh; the vector index file stays as built.
Project 2's research agent (/explore) keeps reading the committed snapshot. The evals read the snapshot
too, so their numbers stay reproducible.

Settings: DATA_REFRESH=0 turns it off (the tests do), REFRESH_HOURS sets the interval (default 6).
"""

import os
import shutil
import tempfile
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import duckdb

import build_db
import finder

ENABLED = os.environ.get("DATA_REFRESH", "1") != "0"
REFRESH_HOURS = float(os.environ.get("REFRESH_HOURS", "6"))
RETRY_MINUTES = 30  # after a failed attempt, try again sooner than REFRESH_HOURS
FILES = ("recent_intakes.csv", "recent_outcomes.csv")
DOWNLOAD_TIMEOUT = 120  # seconds per file

_lock = threading.Lock()
status = {"last_attempt": None, "last_success": None, "error": None, "running": False}
_last_attempt = 0.0  # time.time() of the last start, whether it worked or not


def download(dest: Path) -> None:
    """The two current exports from data.austintexas.gov, into dest."""
    for name in FILES:
        with urllib.request.urlopen(build_db.DOWNLOADS[name], timeout=DOWNLOAD_TIMEOUT) as r, \
                open(dest / name, "wb") as f:
            shutil.copyfileobj(r, f)


def rebuild(raw: Path, out: Path) -> None:
    """recent_intakes and recent_stays from the CSVs in raw, with build_db's own parsing, into out."""
    saved = build_db.RAW
    build_db.RAW = raw  # build_db's readers take their folder from this module global
    try:
        intakes = build_db.build_recent_intakes()
        stays = build_db.build_recent_stays(intakes)
    finally:
        build_db.RAW = saved
    con = duckdb.connect(str(out))
    for name, frame in (("recent_intakes", intakes), ("recent_stays", stays)):
        con.register("frame", frame.convert_dtypes())  # NULL rather than NaN, as build_db does
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM frame")
        con.unregister("frame")
    con.close()


def refresh(fetch=download) -> bool:
    """One refresh. True if newer records were swapped in. Never raises: a failure is kept in status."""
    global _last_attempt
    if not _lock.acquire(blocking=False):
        return False  # one is already running
    _last_attempt = time.time()
    status.update(running=True, last_attempt=datetime.now().isoformat(timespec="seconds"))
    work = Path(tempfile.mkdtemp(prefix="pawprint-live-"))
    try:
        fetch(work)
        new_db = work / "live.duckdb"
        rebuild(work, new_db)
        new = finder.read_corpus(new_db)
        old = finder.corpus()
        # A short or older download (a partial file, an outage page) must not replace good data
        if len(new) < 0.9 * len(old):
            raise ValueError(f"download has {len(new):,} records, fewer than the {len(old):,} we have")
        if new.intake_date.max() < old.intake_date.max():
            raise ValueError("download is older than the records we have")
        _embed_new_descriptors(new, old)
        previous = finder.DB_PATH
        finder.DB_PATH = new_db
        finder.corpus.cache_clear()
        finder.corpus()  # load it now, not in the next owner's search
        store, _ = finder.load_store()
        if store is not None:
            store.warning = None  # the index is older than the data on purpose: new descriptors are embedded
        if previous.parent.name.startswith("pawprint-live-"):
            shutil.rmtree(previous.parent, ignore_errors=True)  # the last refresh's files
        status.update(last_success=datetime.now().isoformat(timespec="seconds"), error=None)
        print(f"Live data: records now run through {finder.latest_intake_date():%Y-%m-%d} ({len(new):,} records)")
        return True
    except Exception as e:
        shutil.rmtree(work, ignore_errors=True)
        status["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        print(f"Live data refresh failed, keeping records through {finder.latest_intake_date():%Y-%m-%d}: "
              f"{status['error']}")
        return False
    finally:
        status["running"] = False
        _lock.release()


def _embed_new_descriptors(new, old) -> None:
    """Embed descriptors the index doesn't have yet, so the first search after the swap doesn't wait on
    Vertex. Best effort: if it fails, VectorStore embeds them on first use instead."""
    store, _ = finder.load_store()
    if store is None:
        return
    fresh = sorted(set(new.descriptor) - set(store.vectors))
    if fresh:
        try:
            store.get(fresh)
        except Exception as e:
            print(f"Live data: embedding {len(fresh)} new descriptors deferred ({type(e).__name__})")


def maybe_refresh() -> None:
    """Start a background refresh if it's on and one is due: REFRESH_HOURS after the last attempt, or
    RETRY_MINUTES after a failed one."""
    global _last_attempt
    wait = RETRY_MINUTES * 60 if status["error"] else REFRESH_HOURS * 3600
    if not ENABLED or status["running"] or time.time() - _last_attempt < wait:
        return
    _last_attempt = time.time()  # here too, so two requests at once start one thread
    threading.Thread(target=refresh, name="live-data-refresh", daemon=True).start()
