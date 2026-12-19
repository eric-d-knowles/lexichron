"""``lexichron`` command line.

    lexichron acquire lexichron.yaml [--set acquire.ngram_size=2] [--dry-run] [--yes]

Each subcommand reads the project file, merges any ``--set`` overrides, builds
the keyword arguments for the stage's Python entry point, and calls it. With
``--dry-run`` it prints the call instead. When the settings make the stage
delete earlier output (``acquire.overwrite_db``, ``prepare.mode = restart``,
``tune.mode = restart``, ``train.mode = restart``) it says what and how much and asks first; ``--yes``
answers for a batch job, which otherwise stops there.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Dict

from lexichron import __version__
from lexichron.config import ConfigError, apply_overrides, build_call, corpus_source, load_project

__all__ = ["main"]


# ---------------------------------------------------------------------------
# Stage registry: name -> (import path, description)
# Imports are deferred so that `lexichron --help` stays fast and so that a
# stage's heavy dependencies load only when that stage runs.
# ---------------------------------------------------------------------------
STAGES: Dict[str, tuple[str, str]] = {
    "acquire": (
        "ngramprep.ngram_acquire:download_and_ingest_to_rocksdb",
        "Download Google Books n-gram files and ingest them into RocksDB",
    ),
    "prepare": (
        "lexichron.stages.prepare:prepare_ngrams",
        "Prepare an acquired database: transform its tokens, exclude by rule and vocabulary",
    ),
    "tune": (
        "lexichron.stages.tune:tune_models",
        "Hyperparameter search: train a grid of word2vec models on sampled years and score their stability and quality",
    ),
    "train": (
        "lexichron.stages.train:train_models",
        "Final models: a replicate ensemble (corpus resamples x seeds) of one cell for every year of the study",
    ),
    "measure": (
        "lexichron.stages.measure:measure_series",
        "A time series with its error: your words measured inside every model of an ensemble "
        "(a projection onto your axis, a similarity, a frequency)",
    ),
}


# Stages whose entry point depends on the kind of corpus (corpus.source).
# Only acquire differs: where the text comes from.
STAGES_BY_SOURCE: Dict[str, Dict[str, tuple[str, str]]] = {
    "ngrams": STAGES,
    "davies": {
        "acquire": (
            "lexichron.stages.acquire_davies:acquire_davies",
            "Read a Davies corpus's own files (COHA) into a raw database of text units by year",
        ),
        # the same functions as for n-grams: they are told the kind of corpus
        "prepare": STAGES["prepare"],
        "tune": STAGES["tune"],
        "train": STAGES["train"],
        "measure": STAGES["measure"],
    },
}


def stage_entry(stage: str, source: str = "ngrams") -> str:
    """The entry point of ``stage`` for a corpus of kind ``source``."""
    try:
        return STAGES_BY_SOURCE[source][stage][0]
    except KeyError:
        raise ConfigError(f"the {stage} stage does not handle corpus.source: {source} yet") from None


def _resolve(dotted: str) -> Callable[..., Any]:
    module_name, _, attr = dotted.partition(":")
    module = __import__(module_name, fromlist=[attr])
    return getattr(module, attr)


def _format_call(func: Callable[..., Any], kwargs: Dict[str, Any]) -> str:
    lines = [f"{func.__module__}.{func.__name__}("]
    for key, value in kwargs.items():
        lines.append(f"    {key}={value!r},")
    lines.append(")")
    return "\n".join(lines)


def _confirm_overwrite(stage: str, kwargs: Dict[str, Any], *, assume_yes: bool = False) -> bool:
    """Before a stage deletes earlier output (see lexichron.safeguards), say
    what and how much, and ask. In a terminal the answer is typed; a batch
    job has nobody to ask, so it needs ``--yes`` and otherwise stops here,
    before any work is lost."""
    from lexichron.safeguards import overwrite_risk
    risk = overwrite_risk(stage, kwargs)
    if risk is None:
        return True
    print(risk.describe(), file=sys.stderr, flush=True)
    if assume_yes:
        print("Going ahead (--yes).", file=sys.stderr, flush=True)
        return True
    if not sys.stdin.isatty():
        print(f"lexichron {stage}: not deleting it without confirmation; run again with --yes "
              f"to go ahead, or {risk.keep_hint} to keep it.", file=sys.stderr, flush=True)
        return False
    try:
        answer = input("Delete it and start over? [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() in ("y", "yes"):
        return True
    print(f"lexichron {stage}: nothing deleted, nothing run.", file=sys.stderr, flush=True)
    return False


def _record_failure(progress_path, stage: str, exc: BaseException) -> None:
    """Make sure a run that ended in an error says so in its progress record.

    A stage checks its inputs before it starts its own progress reporting
    (a vocabulary lemmatized another way, a source that was never compacted,
    a missing file), so a run refused there left no record at all: in the UI
    a submitted job simply vanished from the queue, and the reason was only
    in the batch job's error file. This writes the record, or completes one
    the stage left as running, with the error as its message. A record the
    stage itself already closed keeps its own message. Advisory: it never
    raises."""
    if not progress_path:
        return
    try:
        from ngramprep.ngram_acquire.progress import ProgressReporter, read_progress
        expected = isinstance(exc, (ValueError, RuntimeError, OSError))
        text = str(exc).strip() or type(exc).__name__
        if not expected:
            text = f"{type(exc).__name__}: {text}"
        doc = read_progress(progress_path)
        if doc and doc.get("state") != "running" and doc.get("message"):
            return
        reporter = ProgressReporter(progress_path, stage=stage)
        if doc:
            reporter.doc.update(doc)
        else:
            reporter.doc["before_start"] = True      # nothing had begun: the UI shows the reason, not empty meters
        reporter.finish("failed", text)
    except Exception:
        pass


def _run_stage(stage: str, args: argparse.Namespace) -> int:
    config = load_project(args.project)
    apply_overrides(config, args.set or [])
    func = _resolve(stage_entry(stage, corpus_source(config)))
    kwargs = build_call(func, config, stage)

    if args.dry_run:
        print(_format_call(func, kwargs))
        return 0

    if not _confirm_overwrite(stage, kwargs, assume_yes=getattr(args, "yes", False)):
        return 2

    # Progress document for this run, next to the project file, so that
    # `lexichron ui` and other tools can watch it.
    import inspect
    from datetime import datetime
    if "progress_path" in inspect.signature(func).parameters and "progress_path" not in kwargs:
        # the tasks of a job array start in the same second: each gets its own
        # run directory, named by its task
        from lexichron.arrays import array_task
        try:
            task = array_task(kwargs.get("array_task"), kwargs.get("array_count"))
        except ValueError:
            task = None                                  # the stage reports it
        run_dir = (Path(args.project).resolve().parent / ".lexichron" / "runs"
                   / f"{datetime.now():%Y%m%d_%H%M%S}_{stage}{'_' + task.suffix if task else ''}")
        kwargs["progress_path"] = str(run_dir / "progress.json")
        print(f"Progress: {kwargs['progress_path']}", flush=True)

    # Logging is left to the stage: each pipeline writes a log file next to
    # its output and keeps the console to its banner, progress and warnings.
    print(f"lexichron {__version__}: running stage '{stage}'", flush=True)
    try:
        # A list kept in a file is read here as well as by the stage, so that the record of
        # the run holds the entries used and not only where they were read from.
        from ngramprep.utilities.lists import merge_list_files
        kwargs = merge_list_files(kwargs)
        func(**kwargs)
    except Exception as exc:
        _record_failure(kwargs.get("progress_path"), stage, exc)
        raise
    if kwargs.get("progress_path"):
        # The database carries its own record of how it was made (see
        # lexichron.provenance); `lexichron inspect` shows it.
        from lexichron.provenance import record_run
        try:
            written = record_run(stage, kwargs, kwargs["progress_path"])
        except Exception as exc:                        # never fail a finished run over this
            print(f"lexichron {stage}: could not write the provenance record: {exc}", file=sys.stderr)
        else:
            if written:
                print(f"Provenance: {written}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _inspect(args: argparse.Namespace) -> int:
    from lexichron.inspection import describe, format_summary, rows, year_series
    from lexichron.provenance import format_provenance
    info = describe(args.path)
    print(format_summary(info))
    if info.get("error"):
        return 1
    if args.info:
        prov = info.get("provenance")
        if not prov:
            print("(no provenance record: made before lexichron 0.6, or not by lexichron)")
            return 0
        for line in format_provenance(prov):
            print(line)
        return 0
    if info["kind"] in ("ensemble", "measure"):        # an ensemble or a measure: its per-year table (printed above)
        return 0
    if info["kind"] == "search":                       # a tuning search: its per-cell table
        from lexichron.inspection import cell_detail, search_table
        headings, grid, stems = search_table(info["search"])
        if not grid:
            print("(no cells scored yet)")
            return 0
        widths = [max(len(headings[i]), *(len(r[i]) for r in grid)) for i in range(len(headings))]
        for row in [headings] + grid:
            print("  ".join(f"{c:<{w}}" for c, w in zip(row, widths)).rstrip())
        if args.key:                                   # a cell stem: its per-year rows
            for line in cell_detail(info["search"], args.key):
                print(line)
        return 0
    mode = "key" if args.key is not None else "prefix" if args.prefix is not None else "head"
    try:
        layout, found = rows(args.path, mode, args.key or args.prefix or "", args.rows, args.layout, raw=True)
    except ValueError as exc:
        print(f"lexichron inspect: {exc}", file=sys.stderr)
        return 2
    if not found:
        print("(no records)")
        return 0
    if layout == "table":
        grid = [[k] + v.split("\t") if v else k.split("\t") for k, v, _rk, _rv in found]
        widths = [max(len(row[i]) if i < len(row) else 0 for row in grid) for i in range(max(len(r) for r in grid))]
        for row in grid:
            print("  ".join(f"{c:<{w}}" for c, w in zip(row, widths)).rstrip())
        return 0
    width = min(max(len(k) for k, _, _, _ in found), 60)
    for k, v, _rk, rv in found:
        print(f"{k:<{width}}  {v}")
        if args.series and layout == "ngram":
            for year, count, volumes in year_series(rv):
                print(f"{'':<{width}}    {year}: {count:,} in {volumes:,} volumes")
    return 0


def _lemmas(args: argparse.Namespace) -> int:
    from lexichron.lemma_table import make_lemma_table
    try:
        record = make_lemma_table(
            args.language, args.directory, name=args.name, comparatives=args.comparatives,
            gendered_nouns=args.gendered_nouns, participles=args.participles, frequencies=args.frequencies,
            additions=args.additions, source=args.source, refresh=args.refresh,
            progress=lambda line, done=None, total=None: print(line, flush=True) if done is None else None)
    except (ValueError, OSError) as exc:
        print(f"lexichron lemmas: {exc}", file=sys.stderr)
        return 1
    counts = record["counts"]
    print(f"Wrote {record['table']}")
    print("  rows: " + ", ".join(f"{tag} {n:,}" for tag, n in counts["rows"].items()))
    tied, settled = counts["words_with_several_headwords"], counts["settled_by_frequency"]
    print(f"  words with several possible headwords: {tied:,} ({settled:,} settled by corpus frequency)")
    if tied > settled and not args.frequencies:
        print("  (give --frequencies a raw 1-gram database to settle these by use; without it the shortest "
              "headword is taken)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lexichron",
        description="Run lexichron pipeline stages from a project file.",
    )
    parser.add_argument("--version", action="version", version=f"lexichron {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="STAGE")
    sub.required = True

    ui = sub.add_parser("ui", help="Open the terminal user interface",
                        description="Open the terminal user interface (requires the 'ui' extra).")
    ui.add_argument("ui_args", nargs=argparse.REMAINDER, help="arguments for the UI (project file, --stage)")
    ui.set_defaults(stage=None, command="ui")

    ins = sub.add_parser(
        "inspect", help="Show records of a database or vocabulary file",
        description="Show a few records of a database (opened read-only) or a vocabulary file: the "
                    "first ones, those from a key onwards, or those with a prefix. Keys are decoded "
                    "for the file's layout: [2011] nuclear for a pivoted database, the n-gram for "
                    "an n-gram-keyed one, [fic][2000] text for a Davies corpus.")
    ins.add_argument("path", help="database directory or vocabulary file")
    which = ins.add_mutually_exclusive_group()
    which.add_argument("--key", metavar="KEY", help="records from this key onwards (for a tuning search: a cell, for its per-year rows)")
    which.add_argument("--prefix", metavar="PREFIX", help="records whose key starts with this")
    ins.add_argument("--rows", type=int, default=20, metavar="N", help="how many records (default 20)")
    ins.add_argument("--layout", choices=("auto", "pivoted", "ngram", "davies", "raw"), default="auto",
                     help="key layout (default: sniffed from the first records)")
    ins.add_argument("--series", action="store_true",
                     help="for n-gram-keyed records, print the full year series under each row")
    ins.add_argument("--info", action="store_true",
                     help="print the database's provenance record (how it was made) and exit")
    ins.set_defaults(stage=None, command="inspect")

    from lexichron.lemma_table import CHOICES, LANGUAGES
    lem = sub.add_parser(
        "lemmas", help="Make a lemma table for a language from Wiktionary",
        description="Download the Wiktionary extract for a language (once) and make from it a table of "
                    "word, part of speech and dictionary form. The table and a record of how it was made "
                    "are written to DIRECTORY.")
    lem.add_argument("language", choices=sorted(LANGUAGES), help="language code")
    lem.add_argument("directory", help="where tables are kept (the download goes in its sources folder)")
    lem.add_argument("--name", help="the table's name (default: the language code)")
    lem.add_argument("--comparatives", choices=CHOICES["comparatives"], default=CHOICES["comparatives"][0],
                     help="fold: better goes under good (default); keep: each its own lemma")
    lem.add_argument("--gendered-nouns", choices=CHOICES["gendered_nouns"], default=CHOICES["gendered_nouns"][0],
                     help="apart: a feminine noun is its own lemma (default); merge: under the masculine")
    lem.add_argument("--participles", choices=CHOICES["participles"], default=CHOICES["participles"][0],
                     help="adjective: a participle tagged as an adjective is its own lemma (default); "
                          "verb: it goes to its verb")
    lem.add_argument("--frequencies", metavar="DATABASE",
                     help="a raw 1-gram database acquired with tags: a word with several possible "
                          "headwords takes the one most used in it")
    lem.add_argument("--additions", metavar="FILE", help="lines of 'word TAG lemma' added last")
    lem.add_argument("--source", metavar="FILE", help="an extract already on disk, instead of downloading")
    lem.add_argument("--refresh", action="store_true", help="download the extract again")
    lem.set_defaults(stage=None, command="lemmas")

    for stage, (_, help_text) in STAGES.items():
        p = sub.add_parser(stage, help=help_text, description=help_text)
        p.add_argument("project", help="settings YAML file (e.g. lexichron.yaml)")
        p.add_argument(
            "--set", action="append", metavar="SECTION.KEY=VALUE",
            help="override a setting from the project file (repeatable)",
        )
        p.add_argument(
            "--dry-run", action="store_true",
            help="print the resolved call and exit without running it",
        )
        p.add_argument(
            "--yes", "-y", action="store_true",
            help="go ahead without asking when the settings delete earlier output "
                 "(acquire.overwrite_db, prepare.mode = restart, tune.mode = restart, train.mode = restart); "
                 "a batch job cannot be asked and stops without this",
        )
        p.set_defaults(stage=stage)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ui":
        try:
            from lexichron.ui.app import main as ui_main
        except ImportError as exc:  # textual missing
            parser.exit(1, f"lexichron ui: the terminal UI needs the 'ui' extra "
                           f"(pip install 'lexichron[ui]'): {exc}\n")
        return ui_main(args.ui_args)
    if args.command == "inspect":
        return _inspect(args)
    if args.command == "lemmas":
        return _lemmas(args)
    try:
        return _run_stage(args.stage, args)
    except ConfigError as exc:
        parser.exit(2, f"lexichron {args.stage}: {exc}\n")
    except KeyboardInterrupt:
        return 130
    except RuntimeError as exc:
        # A stage reporting failure (e.g. AcquisitionError): message, not a traceback
        print(f"lexichron {args.stage}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
