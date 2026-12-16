"""``lexichron train``: the final models, as a replicate ensemble per year.

One hyperparameter cell (the one a tuning search suggested, or any other)
is trained for every year of the study: ``corpus_replicates`` Poisson
resamples of the year's corpus, each fitted with ``seeds_per_corpus``
seeds (see :mod:`lexichron.training.ensemble`). The per-replicate models
are the product, written as ``<corpus>/models/<name>/y1990/c03_s1.npz``
with a ``train.json`` manifest and, per year, a ``year.json`` of the
corpus and model facts and the year's noise profile: the valence
yardstick's projections measured across the replicates and decomposed
into their seed and corpus variance (the error of anything measured the
same way on these models). Nothing in the stage assumes a research
question; projecting your own words onto your own axis is a later stage.

A run this size spans jobs: ``mode: resume`` trains only the models not on
disk, and ``array_task`` / ``array_count`` (the Submit tab's *Jobs*) split
the ensemble over the tasks of a job array. The unit of the split is a
year's corpus resample with the models fitted to it (``seeds_per_corpus``
of them): a study of 120 years and 20 resamples is 2,400 units, and so up
to 2,400 tasks. Each task writes a small record of its units
(``y1990/c03.json``), and a year's ``year.json`` is written by whichever
task finds all the year's models on disk.
"""
from __future__ import annotations

import json
import logging
import multiprocessing
import os
import shutil
import statistics
import time
from concurrent.futures import Future, ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from lexichron.arrays import task_share
from lexichron.arrays import array_task as _array_task
from lexichron.resources import available_cpus
from lexichron.training import axis, benchmarks, stability
from lexichron.training.corpus import UNK_MODES, CorpusStats, study_years, write_corpus
from ngramprep.ngram_prepare.year_binning import get_bin_start
from lexichron.training.ensemble import (RESAMPLINGS, ReplicaTask, plan_replicas, projection_cube,
                                         resample_seed, variance_components)
from lexichron.training.grid import AXIS_BY_NAME, Cell
from lexichron.training.scheduler import train_across_years
from lexichron.training.scores import write_json
from lexichron.training.trainer import TrainFn, load_vectors, load_words
from ngramprep.ngram_acquire.progress import ProgressReporter
from lexichron.corpora import training_layout

__all__ = ["train_models", "MANIFEST_FILE", "YEAR_FILE"]

logger = logging.getLogger(__name__)

MANIFEST_FILE = "train.json"
YEAR_FILE = "year.json"


def train_models(
    ngram_size: int,
    repo_release_id: str,
    repo_corpus_id: str,
    db_path_stub: str,
    years: Tuple[int, int] = (1968, 2019),
    vector_size: int = 100,
    window: int = 2,
    min_count: int = 5,
    epochs: int = 10,
    approach: str = "skip-gram",
    weight_by: str = "none",
    corpus_replicates: int = 20,
    seeds_per_corpus: int = 2,
    resampling: str = "poisson",
    noise_seed: int = 0,
    unk_mode: str = "strip",
    axis_lexicon: Optional[str] = None,
    axis_poles: Optional[str] = None,
    neighbours: int = 10,
    probes_per_decile: int = 100,
    similarity_dataset: Optional[str] = None,
    name: Optional[str] = None,
    mode: str = "resume",
    workers: Optional[int] = None,
    workers_per_model: int = 4,
    corpus_writers: int = 2,
    temp_dir: Optional[str] = None,
    array_task: Optional[int] = None,
    array_count: Optional[int] = None,
    progress_path: Optional[str] = None,
    train_fn: Optional[TrainFn] = None,
    source: str = "ngrams",
    unit: str = "sentences",
    treatment: Optional[str] = None,
) -> str:
    """
    Train the final models: a replicate ensemble of one cell for every year.

    Args:
        ngram_size: N-gram size of the pivoted database to train on (2-5)
        repo_release_id: Release date in YYYYMMDD format (e.g., "20200217")
        repo_corpus_id: Corpus identifier (e.g., "eng-us")
        db_path_stub: Base directory of the corpora
        years: The study period, [first, last]: every year of it with data
            in the database gets an ensemble. A database prepared with year
            bins holds each bin under its first year; every bin the period
            touches gets one (1968-2009 in five-year bins: 1965 ... 2005)
        vector_size: Dimensions of the vectors
        window: Context words on each side
        min_count: Words seen fewer times in a year's corpus are left out
        epochs: Passes over the corpus
        approach: skip-gram or cbow
        weight_by: freq (repeat an n-gram log5 of its count times), doc_freq
            (the same on its volume count) or none (once)
        corpus_replicates: Resamples of each year's corpus (1 with resampling
            none)
        seeds_per_corpus: Models trained on each resample, with different
            seeds; 2 or more separate the fit's noise from the text's
        resampling: poisson (every n-gram's repeat count redrawn from a
            Poisson with that mean: another same-sized sample of books) or
            none (the corpus as it is; the seeds are the only replicates)
        noise_seed: Seed every replicate's seeds derive from, so the ensemble
            is reproducible from this number
        unk_mode: What to do with <UNK> tokens: strip (drop them, keep the
            n-gram if two real tokens remain), reject (drop the n-gram) or
            retain (keep <UNK> as a token)
        axis_lexicon: Valence ratings (word, rating per line) for the noise
            profile (default: the VADER lexicon the image carries; "none"
            skips it)
        axis_poles: Two lines of pole words, pleasant then unpleasant
            (default: the implicit-association lists)
        neighbours: Nearest neighbours per probe word compared between
            replicates, for the neighbourhood noise profile (0 skips it)
        probes_per_decile: Probe words sampled from each frequency decile
            of the year's common vocabulary
        similarity_dataset: A word-pair similarity file scored on every
            replicate, for the benchmark profile (default: WordSim-353 and
            SimLex-999 where bundled, for an English corpus; none found
            skips it)
        name: Name of this ensemble; its directory is <corpus>/models/<name>/
            (default: a timestamp)
        mode: "resume" keeps models already trained; "restart" deletes the
            directory first
        workers: CPUs to use in total (default: all)
        workers_per_model: Threads per model, at least: workers /
            workers_per_model models train at once; the last few get the
            spare CPUs
        corpus_writers: Processes writing corpus resamples ahead of training
        temp_dir: Where corpus files are written (default: inside the
            directory; a job's $TMPDIR is faster, and may be written as "$TMPDIR")
        array_task: This run's task in a job array (0-based), with
            array_count: of the ensemble's corpus resamples (every year's,
            in year order) it takes every array_count-th from this one, and
            trains the models fitted to them. Set by the batch script from
            Slurm's $SLURM_ARRAY_TASK_ID; blank outside an array
        array_count: How many tasks the job array has
        progress_path: Progress document for the UI
        source: The kind of corpus: ``ngrams`` (Google Books) or ``davies``.
            A Davies corpus has no ngram_size or repo_release_id (pass None).
        unit: For a Davies corpus, ``sentences``: models are trained on its
            running text (its tokens exist to give the vocabulary).
        treatment: The named version of the prepared corpus to train on (see the
            Prepare stage): its pivoted database is read, and the ensemble is
            written under ``treatments/<treatment>/models/``. None: the
            corpus directory's own.
    """
    layout = training_layout(db_path_stub, ngram_size, repo_release_id, repo_corpus_id, source, unit, treatment)
    db_path = layout.training_db
    if not db_path.is_dir():
        raise FileNotFoundError(f"pivoted database not found: {db_path} (run the Prepare stage first)")
    if unk_mode not in UNK_MODES:
        raise ValueError(f"unk_mode must be one of {UNK_MODES}")
    if resampling not in RESAMPLINGS:
        raise ValueError(f"resampling must be one of {RESAMPLINGS}")
    cell = Cell(vector_size=AXIS_BY_NAME["vector_size"].parse(vector_size)[0],
                window=AXIS_BY_NAME["window"].parse(window)[0],
                min_count=AXIS_BY_NAME["min_count"].parse(min_count)[0],
                epochs=AXIS_BY_NAME["epochs"].parse(epochs)[0],
                approach=AXIS_BY_NAME["approach"].parse(approach)[0],
                weight_by=AXIS_BY_NAME["weight_by"].parse(weight_by)[0])
    corpora, seeds = int(corpus_replicates), int(seeds_per_corpus)
    if corpora < 1 or seeds < 1:
        raise ValueError("corpus_replicates and seeds_per_corpus must be at least 1")
    if resampling == "none" and corpora != 1:
        logger.info("resampling is none: one corpus per year (corpus_replicates %d ignored)", corpora)
        corpora = 1
    first, last = int(years[0]), int(years[1])
    if last < first:
        raise ValueError("years must be [first, last] with first <= last")
    task = _array_task(array_task, array_count)
    if mode not in ("resume", "restart"):
        raise ValueError("mode must be 'resume' or 'restart'")
    if mode == "restart" and task is not None:
        raise ValueError("an ensemble cannot be restarted by the tasks of a job array (each would delete what the "
                         "others are writing): delete the directory first, then run the array in resume mode, "
                         "or run the restart as one job")
    corpus_dir = db_path.parent
    if task is not None and not (name and str(name).strip()):
        raise ValueError("the tasks of a job array need a name for the ensemble (name): an unnamed ensemble is "
                         "named by the time it starts, so every task would start its own under models/ and "
                         "none would see the others' models")
    name = name or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = corpus_dir / "models" / name
    if mode == "restart" and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spool = Path(os.path.expandvars(os.path.expanduser(temp_dir))) if temp_dir else out_dir / "corpus"
    spool.mkdir(parents=True, exist_ok=True)

    total_cpus = workers or available_cpus()
    per_model = max(1, int(workers_per_model))
    parallel = max(1, total_cpus // per_model)

    def threads_for(n_models: int) -> int:
        return max(per_model, total_cpus // max(1, min(n_models, parallel)))

    english = benchmarks.corpus_is_english(repo_corpus_id)
    lexicon = benchmarks.yardstick_files(axis_lexicon, axis_poles, english)
    if lexicon and not Path(lexicon).is_file():
        raise FileNotFoundError(f"axis lexicon not found: {lexicon}")
    if axis_poles and not Path(axis_poles).is_file():
        raise FileNotFoundError(f"axis poles file not found: {axis_poles}")
    yard = axis.load_axis(lexicon, axis_poles)
    if yard is None and english:
        logger.warning("no valence lexicon (axis_lexicon unset and none bundled): the axis profile is skipped")
    sim_sets = benchmarks.similarity_sets(similarity_dataset, english)
    for label, path in list(sim_sets.items()):
        if not Path(path).is_file():
            if similarity_dataset:
                raise FileNotFoundError(f"similarity dataset not found: {path}")
            sim_sets.pop(label)
    if not english and not (sim_sets or yard):
        print("Benchmark and valence profiles: skipped (the bundled tests are in English, the corpus is not)")
    elif not sim_sets:
        logger.warning("no similarity dataset (none given and none bundled): the benchmark profile is skipped")
    profile = {"neighbours": max(0, int(neighbours)), "probes_per_decile": max(0, int(probes_per_decile)),
               "sim_sets": sim_sets}

    log_dir = out_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"train_{datetime.now():%Y%m%d_%H%M%S}{'_' + task.suffix if task else ''}.log"
    _setup_log(log_file)
    inputs: Dict[str, Any] = {"source": str(db_path)}
    if yard is not None:
        inputs["axis_lexicon"] = yard.lexicon_path
        inputs["axis_poles"] = yard.poles_path or "built-in pleasant/unpleasant lists"
    for label, path in sim_sets.items():
        inputs[f"{label}_dataset"] = path
    progress = ProgressReporter(progress_path, stage="train", db_path=out_dir, log_path=log_file,
                                unit_label="models", inputs=inputs)

    # a database prepared with year bins holds each bin under its first year
    step, all_years = study_years(str(db_path), first, last)
    skipped = len(range(get_bin_start(first, step), last + 1, step)) - len(all_years)
    if not all_years:
        progress.finish("failed", f"no year of {first}-{last} has data in {db_path}")
        raise ValueError(f"no year of {first}-{last} has data in {db_path}")
    # an array is split by corpus resample: the unit is one corpus file and the models fitted to it
    units = task_share([(y, c) for y in all_years for c in range(corpora)], task)
    mine = sorted({y for y, _ in units})
    manifest = {"cell": cell.as_dict(), "cell_stem": cell.stem, "years": [first, last], "year_step": step, "years_with_data": all_years,
                "corpus_replicates": corpora, "seeds_per_corpus": seeds, "resampling": resampling,
                "noise_seed": int(noise_seed), "unk_mode": unk_mode,
                "axis_lexicon": yard.lexicon_path if yard else None, "axis_poles": yard.poles_path if yard else None,
                "layout": "y<year>/c<corpus>_s<seed>.npz"}
    write_json(out_dir / MANIFEST_FILE, manifest)
    if task is not None:
        progress.doc["array"] = {"task": task.index, "count": task.count, "years": mine, "corpora": len(units)}
    mine_units = set(units)
    tasks = [t for t in plan_replicas(cell, mine, corpora, seeds, int(noise_seed)) if t.corpus_key in mine_units]
    for y in mine:
        (out_dir / f"y{y}").mkdir(exist_ok=True)
    existing = {t.stem for t in tasks if (out_dir / f"{t.stem}.npz").exists()}
    progress.set_totals(len(tasks), files_skipped=len(existing))
    progress.doc["counters"]["years"] = len(mine)
    # The ensemble as the Progress tab shows it: the design, how many of each
    # year's models exist so far ("in_hand", earlier runs' models included),
    # and the noise profile of every year completed (from its record).
    ensemble: Dict[str, Any] = {"corpora": corpora, "seeds": seeds, "per_year": corpora * seeds,
                                "in_hand": {}, "years": {}}
    for t in tasks:
        if t.stem in existing:
            ensemble["in_hand"][str(t.year)] = ensemble["in_hand"].get(str(t.year), 0) + 1
    progress.doc["ensemble"] = ensemble
    share = (f" ({task.label}: {len(units)} of the {len(all_years) * corpora} corpus resamples, in "
             f"{len(mine)} year{'s' if len(mine) != 1 else ''})" if task else "")
    bins = f" in {step}-year bins, each under its first year" if step > 1 else ""
    print(f"Ensemble '{name}': {cell.stem}; years {first}-{last}{bins} ({len(all_years)} with data"
          f"{f', {skipped} without' if skipped else ''}){share}; {corpora} corpus x {seeds} seed replicates "
          f"= {corpora * seeds} models per year -> {len(tasks)} models ({len(existing)} already trained); "
          f"{parallel} at a time x {per_model} threads")
    logger.info("cell %s; years %s%s; %d models; %d already trained", cell.stem, mine, share, len(tasks),
                len(existing))
    if task is not None and not units:
        progress.finish("done", f"{task.label}: no corpus resample falls to this task")
        print(f"{task.label}: no corpus resample falls to this task (there are {len(all_years) * corpora}); "
              f"nothing to do")
        return str(out_dir)

    t_start = time.perf_counter()
    corpus_stats: Dict[Tuple[int, int], CorpusStats] = {}
    model_facts: Dict[str, Dict[str, Any]] = {}                     # stem -> seconds, vocab
    inline = parallel == 1 or (train_fn is not None and _pool is _process_pool)
    writer = None if (train_fn is not None and _pool is _process_pool) else _pool(max(1, int(corpus_writers)))
    pending: Dict[Hashable, List[Future]] = {}

    def corpus_path(key: Tuple[int, int]) -> Path:
        year, c = key
        return spool / f"corpus_y{year}_wb{cell.weight_by}_{unk_mode}_c{c:02d}.txt"

    def submit_corpus(key: Tuple[int, int]) -> None:
        year, c = key
        path = corpus_path(key)
        if path.exists():
            pending[key] = []
            return
        rs = resample_seed(int(noise_seed), year, c) if resampling == "poisson" else None
        args = (str(db_path), year, str(path))
        kw = dict(weight_by=cell.weight_by, unk_mode=unk_mode, resample_seed=rs)
        if writer is None:
            fut: Future = Future()
            fut.set_result(write_corpus(*args, **kw))
            pending[key] = [fut]
        else:
            pending[key] = [writer.submit(write_corpus, *args, **kw)]

    def corpus_written(key: Tuple[int, int], results: List[CorpusStats]) -> None:
        for st in results:
            corpus_stats[key] = st
            logger.info("corpus y%s c%02d: %s", key[0], key[1], st.as_dict())
            progress.doc["counters"]["corpus_lines"] = progress.doc["counters"].get("corpus_lines", 0) + st.lines

    def on_trained(t: ReplicaTask, secs: float, n: int) -> None:
        model_facts[t.stem] = {"model": t.name, "corpus": t.corpus, "seed": t.seed_index, "vocab_size": n,
                               "seconds": round(secs, 1)}
        ensemble["in_hand"][str(t.year)] = ensemble["in_hand"].get(str(t.year), 0) + 1
        progress.file_done(t.stem, entries=n, chunks=0, uncompressed_bytes=0, counters={"models": 1})

    def on_corpus_done(key: Tuple[int, int]) -> None:
        """A resample's models are all in: what this run knows of it goes
        on disk (the year's record is written by whichever task completes
        the year, which did not train most of it), then the corpus goes."""
        year, c = key
        path = out_dir / f"y{year}" / UNIT_FILE.format(c=c)
        unit = _read_json(path)
        models = {m["model"]: m for m in unit.get("models", [])}
        models.update({f["model"]: f for stem, f in model_facts.items()
                       if stem.startswith(f"y{year}/") and f["corpus"] == c})
        if key in corpus_stats:
            unit["corpus"] = corpus_stats[key].as_dict()
        unit["models"] = [models[name] for name in sorted(models)]
        write_json(path, unit)
        if not temp_dir:
            corpus_path(key).unlink(missing_ok=True)

    def year_complete(year: int) -> bool:
        return all((out_dir / f"y{year}" / f"c{c:02d}_s{s_}.npz").exists()
                   for c in range(corpora) for s_ in range(seeds))

    def record_current(year: int) -> bool:
        """Whether the year's record is there, has every profile this run
        measures, and is newer than all the year's models, so made from them."""
        path = out_dir / f"y{year}" / YEAR_FILE
        if _record_stale(path, yard, profile):
            return False
        try:
            made = path.stat().st_mtime_ns
            return all(m.stat().st_mtime_ns <= made for m in (out_dir / f"y{year}").glob("c*_s*.npz"))
        except OSError:
            return False

    def record_year(year: int) -> bool:
        """Write the year's record if its models are all on disk and no
        current record is: once, though every task of an array that
        finishes the year's last models finds it complete. The record reads
        every model of the year, so the first task to get here says so with
        a claim file and the others leave it alone; a claim an hour old is a
        task that died, and is taken over."""
        if not year_complete(year) or record_current(year):
            return False
        claim = out_dir / f"y{year}" / (YEAR_FILE + ".claim")
        for attempt in range(2):
            try:
                os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                break
            except FileExistsError:
                try:
                    stale = time.time() - claim.stat().st_mtime > CLAIM_SECONDS
                except OSError:
                    stale = True                         # released just now
                if not stale or attempt:
                    logger.info("year %s: another task is writing its record", year)
                    return False
                claim.unlink(missing_ok=True)
        try:
            if not record_current(year):                 # not written while this task was getting the claim
                finish_year(year)
        finally:
            claim.unlink(missing_ok=True)
        return True

    def finish_year(year: int) -> None:
        """A year's models are all in: its record, with the noise profile
        measured across them."""
        progress.file_ingesting(f"y{year}")
        record = _year_record(out_dir, year, cell, corpora, seeds, corpus_stats, model_facts, yard, profile)
        write_json(out_dir / f"y{year}" / YEAR_FILE, record)
        progress.doc["counters"]["years_done"] = progress.doc["counters"].get("years_done", 0) + 1
        ensemble["in_hand"].pop(str(year), None)
        ensemble["years"][str(year)] = {k: record.get(k) for k in PROFILE_KEYS}
        logger.info("year %s: %s", year, {k: v for k, v in record.items() if k.startswith("axis_") or k == "models_on_disk"})

    years_done: List[int] = []
    partial, note = False, ""
    try:
        todo = [t for t in tasks if t.stem not in existing]
        for t in todo:
            progress.file_started(t.stem)
        for year in mine:
            if not any(t.year == year for t in todo):
                record_year(year)     # complete from an earlier run: its record missing, or short of a profile

        def year_done(year: int) -> None:
            """This run's models of the year are in; the year is done when
            every task's are."""
            if record_year(year):
                years_done.append(year)

        if todo:
            with progress.long_phase("training"):
                train_across_years(todo, models_dir=out_dir, parallel=parallel, threads_for=threads_for,
                                   corpus_file=lambda t: corpus_path(t.corpus_key),
                                   submit_corpus=submit_corpus, pending=pending, on_corpus_written=corpus_written,
                                   on_trained=on_trained, on_corpus_done=on_corpus_done, on_year_done=year_done,
                                   progress=progress, train_fn=train_fn, pool_factory=_pool, inline=inline,
                                   corpus_ahead=max(2, int(corpus_writers) + 1))
        done_all = sorted(int(p.parent.name[1:]) for p in out_dir.glob("y*/" + YEAR_FILE))
        partial = task is not None and len(done_all) < len(all_years)
        note = (f"{len(done_all)} of {len(all_years)} years complete" + (" so far" if partial else ""))
        progress.finish("done", note)
    except BaseException as exc:
        progress.finish("failed", str(exc))
        raise
    finally:
        if writer is not None:
            writer.shutdown(wait=False, cancel_futures=True)
    minutes = (time.perf_counter() - t_start) / 60
    print(f"Done in {minutes:.1f} min: {out_dir}" + (f"; {note}, other tasks may still be running" if partial else ""))
    return str(out_dir)


# ---------------------------------------------------------------- per year
UNIT_FILE = "c{c:02d}.json"      # a corpus resample's record: its corpus and its models, from the task that made them
CLAIM_SECONDS = 3600             # a claim on a year's record older than this is a task that died


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


# The part of a year's record the Progress tab shows while the run is going.
PROFILE_KEYS = ("models_on_disk", "vocab_size", "axis_words", "axis_var_corpus", "axis_var_seed",
                "axis_var_replicate", "axis_se_mean", "axis_noise_share", "axis_note",
                "neigh_seed_overlap", "neigh_corpus_overlap", "neigh_probes",
                "simlex_rho", "simlex_se_mean", "wordsim_rho", "wordsim_se_mean")


def _record_stale(path: Path, yard: Optional[axis.Axis], profile: Dict[str, Any]) -> bool:
    """Whether a year's record is missing, or was written before a profile
    this run measures existed (a resume then rewrites it from the models on
    disk, which is cheap next to training them)."""
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return True
    if yard is not None and "axis_words" not in record and "axis_note" not in record:
        return True
    if profile.get("neighbours") and profile.get("probes_per_decile") and "neigh_probes" not in record:
        return True
    return any(f"{label}_rho" not in record for label in (profile.get("sim_sets") or {}))


def _year_record(out_dir: Path, year: int, cell: Cell, corpora: int, seeds: int,
                 corpus_stats: Dict[Tuple[int, int], CorpusStats], model_facts: Dict[str, Dict[str, Any]],
                 yard: Optional[axis.Axis], profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The year's ``year.json``: what was trained and the noise profile in
    three families, each a scalar measured inside every replicate and
    decomposed across them (``variance_components``): the valence axis
    (a word's projection, per word), the neighbourhoods (nearest-neighbour
    overlap between replicates, probe words within the year's common
    vocabulary) and the benchmarks (a similarity correlation per
    replicate). The models are loaded one at a time from disk (a resume's
    earlier models included) and dropped; a first pass over their word
    lists finds the common vocabulary the probes are drawn from."""
    profile = profile or {}
    k = int(profile.get("neighbours") or 0)
    per_decile = int(profile.get("probes_per_decile") or 0)
    sim_sets: Dict[str, str] = dict(profile.get("sim_sets") or {})
    year_dir = out_dir / f"y{year}"
    models = sorted(year_dir.glob("c*_s*.npz"))
    # facts of the models: this run's, else the earlier record's, else from the model itself
    earlier: Dict[str, Dict[str, Any]] = {}
    try:
        earlier = {m["model"]: m for m in json.loads((year_dir / YEAR_FILE).read_text()).get("models", [])}
    except (OSError, ValueError, TypeError, KeyError):
        pass

    # and what the tasks that trained the year's resamples each wrote down
    units: Dict[int, Dict[str, Any]] = {}
    for path in year_dir.glob("c[0-9][0-9].json"):
        units[int(path.stem[1:])] = _read_json(path)
    by_task = {m["model"]: m for unit in units.values() for m in unit.get("models", []) if "model" in m}

    def coords(p: Path) -> Tuple[int, int]:
        return int(p.stem[1:3]), int(p.stem.split("_s")[1])

    in_design = [p for p in models if coords(p)[0] < corpora and coords(p)[1] < seeds]
    # pass 1: the vocabulary every replicate has, in the first replicate's
    # frequency order (only the word lists are read, not the matrices)
    probes: List[str] = []
    within: List[str] = []
    if k > 0 and per_decile > 0 and in_design:
        common: Optional[set] = None
        order: List[str] = []
        for p in in_design:
            ws = load_words(str(p))
            if not order:
                order = ws
            common = set(ws) if common is None else common & set(ws)
        within = [w for w in order if w in (common or set())]
        probes = stability.probe_sample(within, per_decile=per_decile, seed=year)
    # pass 2: the facts and the three families' per-replicate measurements
    facts: List[Dict[str, Any]] = []
    proj: Dict[Tuple[int, int], Dict[str, float]] = {}
    nsets: Dict[Tuple[int, int], Dict[str, frozenset]] = {}
    rhos: Dict[str, Dict[Tuple[int, int], float]] = {label: {} for label in sim_sets}
    coverage: Dict[str, float] = {}
    need_vectors = yard is not None or probes or sim_sets
    for p in models:
        c, s_ = coords(p)
        fact = dict(model_facts.get(f"y{year}/{p.stem}") or by_task.get(p.stem) or earlier.get(p.stem)
                    or {"model": p.stem, "corpus": c, "seed": s_})
        if need_vectors or "vocab_size" not in fact:
            v = load_vectors(str(p))
            fact.setdefault("vocab_size", len(v))
            if c < corpora and s_ < seeds:                                  # not a model of a larger earlier design
                if yard is not None:
                    ax = axis.axis_vector(v, yard.pleasant, yard.unpleasant)
                    if ax is not None:
                        proj[(c, s_)] = axis.projections(v, ax, yard.targets)
                if probes:
                    nsets[(c, s_)] = stability.neighbour_sets(v, probes, k, within=within)
                for label, path in sim_sets.items():
                    rho, cov = benchmarks.similarity_score(v, path)
                    rhos[label][(c, s_)] = rho
                    coverage.setdefault(label, cov)
            del v
        facts.append(fact)
    by_corpus = {c: unit["corpus"] for c, unit in units.items() if unit.get("corpus")}
    by_corpus.update({c: st.as_dict() for (y, c), st in corpus_stats.items() if y == year})
    corpora_now = [by_corpus[c] for c in sorted(by_corpus)]
    if not corpora_now:
        try:
            corpora_now = json.loads((year_dir / YEAR_FILE).read_text()).get("corpora", [])
        except (OSError, ValueError, AttributeError):
            corpora_now = []
    record: Dict[str, Any] = {"year": year, "cell": cell.stem, "corpus_replicates": corpora, "seeds_per_corpus": seeds,
                              "models_on_disk": len(models), "models": facts, "corpora": corpora_now}
    vocab = [f["vocab_size"] for f in facts if f.get("vocab_size") is not None]
    secs = [f["seconds"] for f in facts if f.get("seconds") is not None]
    record["vocab_size"] = round(statistics.fmean(vocab)) if vocab else None
    record["train_seconds"] = round(sum(secs)) if secs else None
    if not models:
        return record
    nan = float("nan")
    # the valence axis: a projection per word, decomposed across the design
    if yard is not None:
        if len(proj) == corpora * seeds:
            words, cube = projection_cube(proj, corpora, seeds)
            record.update(variance_components(cube).as_dict("axis_"))
        else:
            record["axis_note"] = f"{len(proj)} of {corpora * seeds} models could build the axis"
    # the neighbourhoods: overlap between seeds of one resample (the fit) and
    # between consecutive resamples (the text and the fit together), as in tune
    if probes:
        def mean_overlap(pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]]) -> float:
            vals = [stability.set_overlaps(nsets[a], nsets[b]) for a, b in pairs if a in nsets and b in nsets]
            vals = [x.mean() for x in vals if x.size]
            return float(statistics.fmean(vals)) if vals else nan
        seed_pairs = [((c, a), (c, b)) for c in range(corpora) for a in range(seeds) for b in range(a + 1, seeds)]
        corpus_pairs = [((c, 0), (c + 1, 0)) for c in range(corpora - 1)]
        record["neigh_probes"] = len(probes)
        record["neigh_neighbours"] = k
        record["neigh_seed_overlap"] = mean_overlap(seed_pairs)
        record["neigh_corpus_overlap"] = mean_overlap(corpus_pairs)
    # the benchmarks: one correlation per replicate, decomposed the same way
    for label in sim_sets:
        got = rhos[label]
        cube = np.full((corpora, seeds, 1), nan)
        for (c, s_), rho in got.items():
            cube[c, s_, 0] = rho
        vals = [r for r in got.values() if r == r]
        record[f"{label}_rho"] = float(statistics.fmean(vals)) if vals else nan
        record[f"{label}_coverage"] = coverage.get(label, nan)
        if len(got) == corpora * seeds and vals and len(vals) == len(got):
            vc = variance_components(cube).as_dict(f"{label}_")
            record.update({key: vc[key] for key in (f"{label}_var_seed", f"{label}_var_corpus",
                                                      f"{label}_var_replicate", f"{label}_se_mean")})
    return record


def _process_pool(n: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=n, mp_context=multiprocessing.get_context("spawn"))


_pool = _process_pool      # tests swap in a thread pool to run the scheduler with a stand-in trainer


def _setup_log(path: Path) -> None:
    root = logging.getLogger("lexichron.stages.train")
    root.setLevel(logging.INFO)
    if not any(isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", "") == str(path) for h in root.handlers):
        h = logging.FileHandler(path)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        root.addHandler(h)
