"""The Prepare stage: an acquired database -> a prepared one.

Runs on the range-map engine (:mod:`ngramprep.rangemap`): the source's keys
are split into work units, worker processes put each unit's n-grams through
the kernel and hand it over as one sorted SST file, and the parent adopts
that file together with the unit's marker. The destination is then
compacted and its counts checked. A 1-gram run ends by applying the
frequency rule to the database it made (:mod:`.vocabulary`).
"""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Optional

from ngramprep.common_db.api import open_db
from ngramprep.ngram_acquire.progress import ProgressReporter
from ngramprep.ngram_acquire.verify import scan_totals, verify_database
from ngramprep.rangemap import RangeMapConfig, UNIT_MARKER_PREFIX, run_rangemap
from ngramprep.utilities.display import format_banner

from . import vocabulary as vocab
from .config import PrepareConfig, RunConfig
from .mapper import PivotMapper, PrepareMapper
from .sequences import clean_entries

logger = logging.getLogger(__name__)

# How a run made its lemmas, as recorded in its progress document and provenance.
LEMMAS_BY_TAG = "by part-of-speech tag, else lookup table"
LEMMAS_LOOKUP = "lookup table"
LEMMAS_TABLE = "lemma table"                 # followed by the table's file name and digest

__all__ = ["run_prepare", "PrepareError", "describe_verification", "run_inputs", "LEMMAS_BY_TAG", "LEMMAS_LOOKUP", "LEMMAS_TABLE"]


class PrepareError(RuntimeError):
    """Raised when a run cannot vouch for its output: the source is not a
    finished database, or the counts do not add up."""


def run_inputs(config: PrepareConfig, run: RunConfig) -> dict:
    """What decides a run's output, for the engine to record in the
    destination and compare on a resume: the two lists, how tokens are
    transformed, the exclusion rules, the vocabulary by its words, and a
    1-gram run's frequency rule. Not the workers or anything else that
    changes only how the work is done."""
    rule = run.vocabulary_rule
    # named only where it applies: a database of another language says nothing of it
    spelling = {"respell": [list(pair) for pair in config.respell]} if config.respell else {}
    if config.lowercase and config.lower_every_letter:
        spelling["lower_every_letter"] = True
    return {
        "combine": clean_entries(config.combine),
        "keep": sorted(clean_entries(config.keep)),
        "transform": {"lowercase": config.lowercase, "lemmatize": config.lemmatize, "lemmas": run.lemmas,
                      "bin_size": config.bin_size, **spelling},
        "exclude": {"alpha_only": config.alpha_only, "ascii_alpha_only": config.ascii_alpha_only,
                    "min_len": config.min_len, "min_context_tokens": config.min_context_tokens,
                    "stopwords": sorted(config.stop_set) if config.stop_set is not None else None},
        "vocabulary": run.vocabulary_digest,
        "frequency": ({"size": rule.size, "year_range": list(rule.year_range) if rule.year_range else None,
                       "spell_check": rule.spell_check_language if rule.spell_check else None}
                      if rule else None),
        "pivot": bool(run.pivot),
    }


def _require_compacted_source(src_db, read_profile: str) -> None:
    """Refuse a source database that was never compacted.

    An acquisition that did not finish (a file failed, or the job ended
    before compaction) leaves one SST file per downloaded file, every one
    overlapping the others: counts of an n-gram that arrived from several
    files are not summed yet, and a range of keys touches nearly every file.
    The stage's partition and its workers assume a compacted source."""
    try:
        with open_db(str(src_db), mode="r", profile=read_profile) as db:
            level0 = int(db.get_property("rocksdb.num-files-at-level0") or 0)
    except Exception:
        return                                   # not openable: the run reports that itself
    if level0 > 0:
        raise PrepareError(
            f"The source database {src_db} has not been compacted ({level0:,} files still waiting to be "
            f"folded in): the run that made it did not finish. Run that stage again; it resumes, and "
            f"compacts when every file is in.")


def _check_source(ledger: dict, source_totals: Optional[dict]) -> dict:
    """What the work units read, against what the source is known to hold.

    Every data record of the source lies in exactly one unit's key range, so
    the units' totals of everything they read (kept or not) must equal the
    source's own. A difference means the partition skipped keys or gave some
    to two units. ``unknown`` when the source's totals were never verified."""
    read = {"match_total": int(ledger.get("source_match", 0)), "volume_total": int(ledger.get("source_volume", 0))}
    out = {"status": "unknown", "read": read, "expected": None,
           "disordered": int(ledger.get("source_disordered", 0))}
    if out["disordered"]:
        out["status"] = "mismatch"               # the source itself holds values the merge operator cannot sum
    if not source_totals:
        return out
    out["expected"] = {"match_total": int(source_totals["match_total"]),
                       "volume_total": int(source_totals["volume_total"])}
    if out["status"] != "mismatch":
        out["status"] = "verified" if read == out["expected"] else "mismatch"
    return out


def _check_balance(ledger: dict) -> dict:
    """What the work units read, against what they emitted plus what they dropped.

    Preparing only moves counts: a kept n-gram goes out with every count it
    came in with (combined, lowercased, lemmatized, binned, split into one
    record per year, but not a count more or less), and a dropped one goes
    nowhere. The three totals are taken separately, the dropped one from the
    dropped records themselves, so read = emitted + dropped is a test and
    not a definition. It fails if the mapper loses or invents a count, or a
    record is neither emitted nor dropped."""
    read = (int(ledger.get("source_match", 0)), int(ledger.get("source_volume", 0)))
    emitted = (int(ledger.get("match_total", 0)), int(ledger.get("volume_total", 0)))
    dropped = (int(ledger.get("dropped_match", 0)), int(ledger.get("dropped_volume", 0)))
    out = {"read": {"match_total": read[0], "volume_total": read[1]},
           "emitted": {"match_total": emitted[0], "volume_total": emitted[1]},
           "dropped": {"match_total": dropped[0], "volume_total": dropped[1]},
           "difference": {"match_total": emitted[0] + dropped[0] - read[0],
                          "volume_total": emitted[1] + dropped[1] - read[1]}}
    out["status"] = "verified" if out["difference"] == {"match_total": 0, "volume_total": 0} else "mismatch"
    return out


def _check_frequency(found: dict, ledger: dict, record: dict) -> dict:
    """What a 1-gram database holds once the frequency rule has been
    applied, against what the work units emitted less what the rule
    removed. The rule's own totals were taken from the records it was about
    to delete, so this too is a test: a token deleted that should have
    stayed, or left that should have gone, shows as a difference."""
    removed = record.get("removed") or {}
    held = {"match_total": int(found.get("match_total", 0)), "volume_total": int(found.get("volume_total", 0))}
    expected = {"match_total": int(ledger.get("match_total", 0)) - int(removed.get("match_total", 0)),
                "volume_total": int(ledger.get("volume_total", 0)) - int(removed.get("volume_total", 0))}
    ok = held == expected and not (found.get("disordered") or found.get("malformed"))
    return {"status": "verified" if ok else "mismatch", "held": held, "expected": expected,
            "removed": {k: int(removed.get(k, 0)) for k in ("tokens", "match_total", "volume_total")},
            "tokens": int(found.get("records", 0))}


def describe_verification(v: dict) -> list:
    """A run's verification record in sentences."""
    ledger, found, source = v.get("ledger") or {}, v.get("database") or {}, v.get("source") or {}
    lines = []
    units = int(ledger.get("shards", 0))
    emitted_ok = (found.get("match_total"), found.get("volume_total")) == (ledger.get("match_total"),
                                                                           ledger.get("volume_total"))
    if v.get("emitted_checked", True):
        if emitted_ok and not (found.get("disordered") or found.get("malformed")):
            lines.append(f"Counts verified: the database's {int(found.get('records', 0)):,} records hold "
                         f"{int(found.get('match_total', 0)):,} occurrences in {int(found.get('volume_total', 0)):,} "
                         f"volume counts, exactly what the {units:,} work units emitted.")
        else:
            lines.append("COUNTS DO NOT MATCH what the work units emitted:")
            for name, label in (("match_total", "occurrences:  "), ("volume_total", "volume counts:")):
                lines.append(f"  {label} database {int(found.get(name, 0)):,}   units {int(ledger.get(name, 0)):,}"
                             f"   difference {int(found.get(name, 0)) - int(ledger.get(name, 0)):+,}")
            if found.get("disordered") or found.get("malformed"):
                lines.append(f"  {int(found.get('disordered', 0)) + int(found.get('malformed', 0)):,} values are "
                             f"malformed or have years out of order")
    read, expected = source.get("read") or {}, source.get("expected")
    if source.get("status") == "verified":
        lines.append(f"Source read in full: the units read {int(read.get('match_total', 0)):,} occurrences, "
                     f"exactly what the source database holds.")
    elif source.get("status") == "mismatch" and expected:
        lines.append(f"THE SOURCE WAS NOT READ EXACTLY ONCE: the units read {int(read.get('match_total', 0)):,} "
                     f"occurrences and the source holds {int(expected['match_total']):,} "
                     f"(difference {int(read.get('match_total', 0)) - int(expected['match_total']):+,}).")
    elif source.get("status") == "unknown":
        lines.append(f"Source total not known (its own run did not verify its counts): the units read "
                     f"{int(read.get('match_total', 0)):,} occurrences; nothing to compare that with.")
    if source.get("disordered"):
        lines.append(f"{int(source['disordered']):,} values in the SOURCE have years out of order.")
    balance = v.get("balance") or {}
    if balance.get("status") == "verified":
        r, e, d = (int(balance[k]["match_total"]) for k in ("read", "emitted", "dropped"))
        lines.append(f"Accounted for: of {r:,} occurrences read, {e:,} were kept and {d:,} dropped "
                     f"({100.0 * d / r:.1f}%), and the two add up." if r else "Accounted for: nothing was read.")
    elif balance.get("status") == "mismatch":
        r, e, d = (int(balance[k]["match_total"]) for k in ("read", "emitted", "dropped"))
        lines.append(f"KEPT AND DROPPED DO NOT ADD UP TO WHAT WAS READ: read {r:,} occurrences, kept {e:,}, dropped "
                     f"{d:,} (difference {int(balance['difference']['match_total']):+,}; volume counts "
                     f"{int(balance['difference']['volume_total']):+,}). Counts were lost or made inside the stage.")
    frequency = v.get("frequency") or {}
    if frequency.get("status") == "verified":
        gone = frequency["removed"]
        lines.append(f"Frequency rule accounted for: it removed {gone['tokens']:,} tokens holding "
                     f"{gone['match_total']:,} occurrences, and the database's {frequency['tokens']:,} tokens hold "
                     f"exactly the rest.")
    elif frequency.get("status") == "mismatch":
        lines.append(f"THE VOCABULARY DOES NOT HOLD WHAT THE FREQUENCY RULE LEFT: the database holds "
                     f"{frequency['held']['match_total']:,} occurrences and should hold "
                     f"{frequency['expected']['match_total']:,} "
                     f"(difference {frequency['held']['match_total'] - frequency['expected']['match_total']:+,}).")
    if ledger.get("reordered"):
        lines.append(f"{int(ledger['reordered']):,} emitted values had years out of order and were put in order.")
    return lines


def _required_years(run: RunConfig, config: PrepareConfig, progress) -> Optional[set]:
    """The years a token must occur in to pass the frequency rule's year
    range: those of the range the corpus has text for."""
    yr = run.vocabulary_rule.year_range
    if not yr:
        return None
    bins = int(config.bin_size or 1)
    wanted = vocab.range_years(yr, bins)
    required = vocab.years_held(run.dst_db, yr, bins)
    unit = "bins" if bins > 1 else "years"
    if not required:
        progress.finish("failed", f"no data in the vocabulary's year range {yr[0]}-{yr[1]}")
        raise PrepareError(
            f"The vocabulary's year range {yr[0]}-{yr[1]} holds no data: the database has no record in any of "
            f"those {unit}, so no token could qualify. Set vocabulary_year_range to years the corpus covers, or "
            f"clear it, and run again with mode: restart.")
    missing = wanted - required
    if missing:
        print(f"  Years: tokens present in every one of the {len(required):,} {unit} of {yr[0]}-{yr[1]} the corpus "
              f"has text for ({vocab.describe_years(required, bins)}); {vocab.describe_years(missing, bins)} "
              f"{'has' if len(missing) == 1 else 'have'} none and {'is' if len(missing) == 1 else 'are'} not required")
        logger.warning("Vocabulary year range %s-%s: the corpus has no data for %s; tokens are required in the "
                       "%d %s it has (%s)", yr[0], yr[1], vocab.describe_years(missing, bins), len(required), unit,
                       vocab.describe_years(required, bins))
    else:
        print(f"  Years: tokens present in every one of the {len(required):,} {unit} of {yr[0]}-{yr[1]}")
    return required


def _apply_frequency_rule(config: PrepareConfig, run: RunConfig, progress) -> dict:
    """Rank the finished 1-gram database, delete what the rule excludes, and
    write the list of what is left. Returns the rule's record."""
    from .sequences import keep_tables
    rule = run.vocabulary_rule
    print(format_banner("Frequency rule"))
    required = _required_years(run, config, progress)
    keep_exact, _folded = keep_tables(config.keep, config.lowercase)
    selection = vocab.select(run.dst_db, rule, bin_size=config.bin_size, keep=keep_exact or (),
                             required_years=required)
    record = vocab.apply_rule(run.dst_db, selection, write_profile=run.write_profile)
    n, asked = len(selection.words), selection.requested
    if asked:
        names = [w.decode("utf-8", "replace") for w, _ in selection.words[-asked:]]
        shown = ", ".join(names[:20]) + (f" and {asked - 20} more" if asked > 20 else "")
        print(f"  {n:,} tokens: the {n - asked:,} most frequent and {asked} kept by request below them ({shown})")
        logger.info("Vocabulary: %d tokens, the %d most frequent and %d kept by request that rank below them: %s",
                    n, n - asked, asked, shown)
    else:
        print(f"  {n:,} tokens")
        logger.info("Vocabulary: %d tokens", n)
    removed = record.get("removed") or {}
    print(f"  Removed: {int(removed.get('tokens', 0)):,} tokens holding {int(removed.get('match_total', 0)):,} "
          f"occurrences")
    ranked = n - asked
    if rule.size and ranked < min(rule.size, 100):
        # far fewer than asked for: something in the settings excludes nearly everything
        why = " and ".join(w for w in ("the year range" if rule.year_range else "",
                                       "the spell check" if rule.spell_check else "") if w)
        text = (f"Only {ranked:,} token{'s' if ranked != 1 else ''} qualified for a vocabulary of {rule.size:,}"
                + (f" (besides {asked} kept by request)" if asked else "") + (f": check {why}" if why else "") + ".")
        print("  Warning: " + text)
        logger.warning("%s", text)
    if run.vocabulary_export:
        vocab.write_export(run.vocabulary_export, selection)
        print(f"  List: {run.vocabulary_export}")
    return record


def run_prepare(config: PrepareConfig, run: RunConfig, *, progress_path: Optional[str] = None) -> str:
    """Prepare ``run.src_db`` into ``run.dst_db``. Returns the destination's path."""
    t0 = time.perf_counter()
    rule = run.vocabulary_rule
    if rule and run.pivot:
        raise ValueError("the frequency rule applies to a database keyed by token, not a pivoted one")
    print(format_banner("Preparing" + (" and pivoting" if run.pivot else "")))
    print(f"Source:       {run.src_db}")
    print(f"Destination:  {run.dst_db}" + ("  (keyed year-first)" if run.pivot else ""))
    print(f"Mode:         {run.mode}")
    print(f"Workers:      {run.workers}")

    _require_compacted_source(run.src_db, run.read_profile)
    dst = Path(run.dst_db)
    if run.mode == "restart" and dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Log to a file next to the database unless the caller configured
    # logging (a notebook); the unit-by-unit lines go there, warnings to the
    # console, and the UI's Progress tab shows the file's tail.
    log_file = None
    if not logging.getLogger().hasHandlers():
        from ngramprep.ngram_acquire.logger import setup_logger
        log_file = setup_logger(dst.parent / "logs", filename_prefix="prepare",
                                console=True, console_level=logging.WARNING)
        print(f"Log file:     {log_file}")
    logger.info("Source %s -> destination %s (mode %s, %s workers)", run.src_db, dst, run.mode, run.workers)

    progress = ProgressReporter(progress_path, stage="prepare", db_path=dst, log_path=log_file,
                                unit_label="work units",
                                inputs={"source": run.src_db, "vocabulary": run.vocabulary_source,
                                        "lemmas": run.lemmas,
                                        "keep": ", ".join(sorted(clean_entries(config.keep))) or None,
                                        "combine": ", ".join(clean_entries(config.combine)) or None})
    progress.set_plan(["ingesting", "compacting"] + (["verifying"] if run.verify_counts else [])
                      + (["vocabulary"] if rule else []))
    progress.set_checks(verify_counts=bool(run.verify_counts), source_known=bool(run.source_totals))

    cfg = RangeMapConfig(
        src_db=Path(run.src_db), dst_db=dst, inputs=run_inputs(config, run),
        mapper=PivotMapper(config) if run.pivot else PrepareMapper(config),
        output="sst", num_units=run.num_units or max(4 * run.workers, 64), workers=run.workers,
        mode="restart" if run.mode == "restart" else "resume",
        read_profile=run.read_profile, write_profile=run.write_profile,
        chunk_entries=run.chunk_entries, spool_dir=Path(run.spool_dir) if run.spool_dir else None,
        compact_after=True, progress=progress,
    )
    result = run_rangemap(cfg)
    year_records = f" ({result.produced:,} year records)" if run.pivot else ""
    print(f"Prepared {result.scanned:,} records -> {result.kept:,} kept{year_records} in "
          f"{result.units_done} work units ({result.units_skipped} already done) "
          f"in {result.seconds / 60:.1f} min")

    # A 1-gram database on which an earlier run began the frequency rule no
    # longer holds everything the units emitted: it is checked after the rule.
    with open_db(str(dst), mode="r", profile=run.read_profile) as db:
        begun = vocab.read_rule_record(db) if rule else None

    verification = None
    if run.verify_counts:
        with progress.long_phase("verifying"):
            print(format_banner("Count Verification"))
            logger.info("Verifying the counts: reading the whole destination once with up to %d processes and "
                        "comparing its totals with the work units' recorded totals", run.workers)
            t_verify = time.perf_counter()
            verification = verify_database(str(dst), run.workers, marker_prefix=UNIT_MARKER_PREFIX)
            verification["emitted_checked"] = begun is None
            if begun is not None and verification["status"] == "mismatch" \
                    and not (verification["database"]["disordered"] or verification["database"]["malformed"]):
                verification["status"] = "verified"          # judged below, against what the rule removed
            verification["source"] = _check_source(verification["ledger"], run.source_totals)
            verification["balance"] = _check_balance(verification["ledger"])
            if "mismatch" in (verification["source"]["status"], verification["balance"]["status"]):
                verification["status"] = "mismatch"
            verification["seconds"] = round(time.perf_counter() - t_verify, 1)
        if verification["status"] == "mismatch":
            _fail(verification, progress)
    else:
        print("Count verification skipped (verify_counts is off).")
        logger.info("Count verification skipped (verify_counts is off)")

    if rule:
        with progress.long_phase("vocabulary"):
            record = _apply_frequency_rule(config, run, progress)
            if verification is not None:
                found = scan_totals(str(dst), run.workers, profile=run.read_profile)
                verification["frequency"] = _check_frequency(found, verification["ledger"], record)
                if verification["frequency"]["status"] == "mismatch":
                    verification["status"] = "mismatch"
        with open_db(str(dst), mode="r", profile=run.read_profile) as db:
            progress.set_database(db, compacted=True, bookkeeping=result.units_total + 3)   # markers, partition, inputs, rule

    if verification is not None:
        for line in describe_verification(verification):
            print(line)
            logger.info("%s", line)
        logger.info("Verification took %.0fs; outcome: %s", verification["seconds"], verification["status"])
        progress.set_verification(verification)
        if verification["status"] == "mismatch":
            _fail(verification, progress, described=True)
    else:
        progress.set_verification({"status": "skipped"})

    progress.finish("done")
    logger.info("Prepare finished in %.1f min: %s", (time.perf_counter() - t0) / 60, dst)
    print(f"Done in {(time.perf_counter() - t0) / 60:.1f} min: {dst}")
    return str(dst)


def _fail(verification: dict, progress, described: bool = False) -> None:
    if not described:
        for line in describe_verification(verification):
            print(line)
            logger.info("%s", line)
        progress.set_verification(verification)
    progress.finish("failed", "the counts in the database do not match what the work units recorded")
    logger.error("Stopping: the counts do not match. The database should not be used")
    raise PrepareError(
        "The prepared database's counts do not match what the run recorded (figures above, and in the "
        "log). The database should not be used. Nothing was deleted: run again with mode: restart to "
        "build it again, and please report this.")
