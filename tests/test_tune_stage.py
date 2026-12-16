"""lexichron tune: a grid on sampled years, scored, with a stand-in trainer."""
import json
import random
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import fake_rocks                                      # noqa: E402
from ngramprep.common_db import api as dbapi            # noqa: E402
from ngramprep.ngram_acquire.progress import read_progress   # noqa: E402
from corpus_paths import derive_paths   # noqa: E402
from lexichron.stages import tune                      # noqa: E402
from lexichron.training.trainer import Vectors         # noqa: E402


@pytest.fixture
def rocks(monkeypatch):
    fake_rocks.reset()
    monkeypatch.setattr(dbapi, "rs", fake_rocks)
    return fake_rocks


def fake_train(corpus_file, cell, seed, workers):
    """Deterministic stand-in for gensim: vocabulary from the corpus file in
    frequency order (min_count applied), vectors from a seeded generator so
    two seeds disagree a little and two halves disagree a little more."""
    counts = {}
    with open(corpus_file, encoding="utf-8") as fh:
        for line in fh:
            for tok in line.split():
                counts[tok] = counts.get(tok, 0) + 1
    words = [w for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= cell.min_count]
    base = np.random.default_rng(1234)                        # shared structure
    structure = {w: base.normal(size=cell.vector_size) for w in words}
    rng = np.random.default_rng(seed + 17 * cell.window)
    m = np.array([structure[w] + 0.3 * rng.normal(size=cell.vector_size) for w in words], dtype=np.float32)
    return Vectors(words=words, matrix=m, counts=np.array([counts[w] for w in words]))


def _datasets(tmp_path, monkeypatch=None):
    """Tiny similarity and analogy files, named as the image's copies are;
    with monkeypatch they become the bundled datasets via LEXICHRON_DATA_DIR."""
    d = tmp_path / "data"
    d.mkdir(exist_ok=True)
    (d / "simlex999.txt").write_text("word1\tword2\tPOS\tSimLex999\nw01\tw02\tN\t8.0\nw03\tw04\tN\t2.0\nw05\tw06\tN\t5.0\nw07\tw08\tN\t1.0\n")
    (d / "wordsim353.tsv").write_text("# Word 1\tWord 2\tHuman (mean)\nw01\tw02\t9\nw03\tw04\t3\nw05\tw06\t6\n")
    (d / "questions-words.txt").write_text(": test\nw01 w02 w03 w04\nw05 w06 w07 w08\n")
    # a valence lexicon over the corpus words (VADER's layout) and pole lists
    (d / "vader_lexicon.txt").write_text("".join(f"w{i:02d}\t{(i - 25) / 5:.1f}\t0.5\t[0]\n" for i in range(10, 40)))
    (d / "poles.txt").write_text("w00 w01 w02 w03 w04\nw05 w06 w07 w08 w09\n")
    if monkeypatch is not None:
        monkeypatch.setenv("LEXICHRON_DATA_DIR", str(d))
    return d


def _corpus(stub, years, corpus="eng"):
    paths = derive_paths(str(stub), 5, "20200217", corpus)
    db = fake_rocks.open(str(paths["pivoted_db"]), mode="rw", create_if_missing=True)
    words = [f"w{i:02d}" for i in range(40)]
    rng = np.random.default_rng(0)
    with db.write_batch() as wb:
        for y in years:
            for i in range(300):
                toks = list(rng.choice(words, size=5))
                if i % 3 == 0:
                    toks[rng.integers(5)] = "<UNK>"
                wb.put(struct.pack(">I", y) + " ".join(toks).encode(), struct.pack("<QQQ", y, int(rng.integers(1, 200)), 3))
    uni = derive_paths(str(stub), 1, "20200217", corpus)
    uni["dst_db"].mkdir(parents=True, exist_ok=True)
    uni["vocabulary"].write_text("\n".join(words[:30]) + "\n")
    return paths


def test_sampled_years_are_adjacent_pairs_over_the_range():
    assert tune.sample_years_in((1968, 2019), 4) == [1968, 1969, 1985, 1986, 2001, 2002, 2018, 2019]
    assert tune.sample_years_in((2000, 2001), 3) == [2000, 2001]
    assert tune.sample_years_in((1990, 1990), 2) == [1990]
    assert tune.sample_years_in((1900, 2000), 1) == [1949, 1950]


def test_tune_trains_scores_and_summarizes(rocks, tmp_path):
    stub = tmp_path / "corpora"
    paths = _corpus(stub, [1990, 1991, 2010, 2011])
    progress = tmp_path / "p.json"
    out = tune.tune_models(5, "20200217", "eng", str(stub), years=(1990, 2011), year_pairs=2,
                           vector_size=[8, 16], window=[2], min_count=[2], epochs=[1], approach=["skip-gram"],
                           weight_by=["freq"], seeds=2, split_half=True, name="t1", mode="restart",
                           workers=1, workers_per_model=1, probes_per_decile=3,
                           similarity_dataset=str(_datasets(tmp_path) / "simlex999.txt"),
                           analogy_dataset=str(tmp_path / "data" / "questions-words.txt"),
                           axis_lexicon=str(tmp_path / "data" / "vader_lexicon.txt"),
                           axis_poles=str(tmp_path / "data" / "poles.txt"),
                           progress_path=str(progress), train_fn=fake_train)
    out = Path(out)
    assert out == paths["pivoted_db"].parent / "tuning" / "t1"
    # 2 cells x 4 years x (2 seeds + 2 halves) = 32 models
    models = sorted(p.name for p in (out / "models").glob("*.npz"))
    assert len(models) == 32 and "y1990_vs8_w2_mc2_e1_sg1_wbfreq_s1.npz" in models and "y2011_vs16_w2_mc2_e1_sg1_wbfreq_hb.npz" in models
    results = (out / "results.tsv").read_text().splitlines()
    assert results[0].split("\t")[:3] == ["cell", "year", "vector_size"] and len(results) == 1 + 8
    header = results[0].split("\t")
    row = dict(zip(header, results[1].split("\t")))
    assert row["year"] == "1990" and 0 < float(row["seed_overlap"]) <= 1 and 0 < float(row["split_half_overlap"]) <= 1
    assert float(row["coverage"]) > 0.5 and int(row["vocab_size"]) > 20
    assert "simlex_rho" in header and "analogy_accuracy" in header           # a user's simlex999.txt is SimLex
    # the valence-axis yardstick: validity, coverage of the rated words, and reliability of the projections
    assert -1 <= float(row["axis_rho"]) <= 1 and float(row["axis_coverage"]) > 0.5
    assert -1 <= float(row["axis_seed"]) <= 1 and -1 <= float(row["axis_split_half"]) <= 1
    pairs = (out / "pairs.tsv").read_text().splitlines()
    kinds = [l.split("\t")[3] for l in pairs[1:]]
    # per cell: 2 adjacent pairs, 1 period pair (1990 vs 2010), and the first-vs-last pair for reference
    assert kinds.count("adjacent") == 4 and kinds.count("period") == 2 and kinds.count("distant") == 2
    assert "seed_overlap_se" in header and 0 < float(row["seed_overlap_se"]) < 0.5
    summary = json.loads((out / "summary.json").read_text())
    assert len(summary["cells"]) == 2 and summary["best_cell"] in {c["cell"] for c in summary["cells"]}
    assert "axis measurement" in summary["best_rule"]                       # overall: the axis family's pick
    assert "most stable" in summary["suggestions"]["neighbourhoods"]["rule"]
    assert "SimLex" in summary["suggestions"]["benchmarks"]["rule"]
    for c in summary["cells"]:
        assert c["years"] == 4 and c["adjacent_overlap"] == c["adjacent_overlap"]
        assert c["period_overlap"] == c["period_overlap"] and c["change_ratio"] > 0
        assert c["seed_overlap_sd"] >= 0 and c["adjacent_overlap_sd"] >= 0            # spread across years / pairs
        assert c["axis_rho"] == c["axis_rho"] and c["axis_adjacent"] == c["axis_adjacent"]
        assert c["axis_period"] == c["axis_period"] and c["axis_change_ratio"] == c["axis_change_ratio"]
    pair_header = pairs[0].split("\t")
    assert "axis" in pair_header                                                  # agreement per year pair
    assert (out / "summary.tsv").read_text().startswith("cell\t")
    search_json = json.loads((out / "search.json").read_text())
    assert search_json["sample_years"] == [1990, 1991, 2010, 2011]
    assert search_json["axis_lexicon"].endswith("vader_lexicon.txt") and search_json["axis_poles"].endswith("poles.txt")
    assert not list((out / "corpus").glob("*.txt"))                              # corpus files cleaned up
    doc = read_progress(progress)
    assert doc["state"] == "done" and doc["files_total"] == 32 and doc["files_done"] == 32
    assert doc["unit_label"] == "models" and doc["counters"]["models"] == 32 and doc["counters"]["cells"] == 2
    assert doc["inputs"]["vocabulary"].endswith("vocabulary.txt")

    # resume: nothing retrained, the tables rebuilt
    (out / "results.tsv").unlink()
    tune.tune_models(5, "20200217", "eng", str(stub), years=(1990, 2011), year_pairs=2,
                     vector_size=[8, 16], window=[2], min_count=[2], epochs=[1], seeds=2, name="t1",
                     workers=1, probes_per_decile=3, progress_path=str(tmp_path / "p2.json"), train_fn=fake_train,
                     similarity_dataset=str(tmp_path / "data" / "simlex999.txt"))
    doc2 = read_progress(tmp_path / "p2.json")
    assert doc2["files_skipped"] == 32 and doc2["files_done"] == 0 and (out / "results.tsv").exists()
    # growing the grid trains only the new cell
    tune.tune_models(5, "20200217", "eng", str(stub), years=(1990, 2011), year_pairs=2,
                     vector_size=[8, 16], window=[2, 5], min_count=[2], epochs=[1], seeds=2, name="t1",
                     workers=1, probes_per_decile=3, progress_path=str(tmp_path / "p3.json"), train_fn=fake_train,
                     similarity_dataset=str(tmp_path / "data" / "simlex999.txt"))
    doc3 = read_progress(tmp_path / "p3.json")
    assert doc3["files_total"] == 64 and doc3["files_skipped"] == 32 and doc3["files_done"] == 32
    assert len(json.loads((out / "summary.json").read_text())["cells"]) == 4


def test_cells_are_scored_as_their_models_finish_and_resume_keeps_scores(rocks, tmp_path):
    stub = tmp_path / "corpora"
    _corpus(stub, [1990, 1991])
    out = stub / "20200217" / "eng" / "5gram_files" / "tuning" / "t2"
    seen = []                                  # (model being trained, result rows so far, pair rows so far)

    def watching_train(corpus_file, cell, seed, workers):
        def n_rows(name):
            p = out / name
            return max(0, len(p.read_text().splitlines()) - 1) if p.exists() else 0
        seen.append((Path(corpus_file).name, cell.stem, n_rows("results.tsv"), n_rows("pairs.tsv"),
                     n_rows("summary.tsv")))
        return fake_train(corpus_file, cell, seed, workers)

    tune.tune_models(5, "20200217", "eng", str(stub), sample_years=[1990, 1991], vector_size=[8, 16],
                     window=[2], min_count=[2], epochs=[1], seeds=2, name="t2", mode="restart", workers=1,
                     probes_per_decile=3, similarity_dataset=str(_datasets(tmp_path) / "simlex999.txt"),
                     train_fn=watching_train)
    # the costlier cell (16 dimensions) trains first in each year. Its row was written before the
    # other cell's models were trained, within the year; the 1990-1991 pairs were written before
    # 1991's second cell trained
    assert [s[1][:4] for s in seen if "y1990" in s[0]][0] == "vs16"
    first_of_second_cell_1990 = next(s for s in seen if s[1].startswith("vs8") and "y1990" in s[0])
    assert first_of_second_cell_1990[2] == 1 and first_of_second_cell_1990[4] == 1     # summary follows at once
    first_of_second_cell_1991 = next(s for s in seen if s[1].startswith("vs8") and "y1991" in s[0])
    assert first_of_second_cell_1991[2] == 3 and first_of_second_cell_1991[3] == 1
    assert len((out / "pairs.tsv").read_text().splitlines()) == 3                 # header + adjacent x 2 cells
    # resume: scores are read back, not recomputed (the file is untouched); the summary is rebuilt
    before = (out / "results.tsv").stat().st_mtime_ns
    (out / "summary.json").unlink()
    tune.tune_models(5, "20200217", "eng", str(stub), sample_years=[1990, 1991], vector_size=[8, 16],
                     window=[2], min_count=[2], epochs=[1], seeds=2, name="t2", workers=1,
                     probes_per_decile=3, similarity_dataset=str(tmp_path / "data" / "simlex999.txt"),
                     train_fn=watching_train)
    assert (out / "results.tsv").stat().st_mtime_ns == before and (out / "summary.json").exists()
    rows = tune._read_results(out / "results.tsv", [1990, 1991])
    assert len(rows) == 4 and isinstance(rows[("vs8_w2_mc2_e1_sg1_wbfreq", 1990)]["seed_overlap"], float)
    assert tune._read_results(out / "results.tsv", [1990]) and not tune._read_results(out / "results.tsv", [2000])


def test_tune_refuses_without_the_pivoted_database(rocks, tmp_path):
    with pytest.raises(FileNotFoundError):
        tune.tune_models(5, "20200217", "eng", str(tmp_path / "none"), train_fn=fake_train)


def test_tune_refuses_without_a_similarity_dataset(rocks, tmp_path, monkeypatch):
    stub = tmp_path / "corpora"
    _corpus(stub, [1990, 1991])
    monkeypatch.setenv("LEXICHRON_DATA_DIR", str(tmp_path / "nowhere"))
    import lexichron.training.benchmarks as bm
    monkeypatch.setattr(bm, "bundled_dataset", lambda name: None)
    with pytest.raises(FileNotFoundError, match="similarity dataset"):
        tune.tune_models(5, "20200217", "eng", str(stub), sample_years=[1990, 1991], train_fn=fake_train, workers=1)


def test_bundled_datasets_come_from_the_image_directory(tmp_path, monkeypatch):
    from lexichron.training.benchmarks import bundled_dataset
    _datasets(tmp_path, monkeypatch)
    assert bundled_dataset("simlex999.txt") == str(tmp_path / "data" / "simlex999.txt")
    assert bundled_dataset("nothing.txt") is None or not bundled_dataset("nothing.txt").startswith(str(tmp_path))


def test_check_datasets_script_verifies_shape_and_records_checksums(tmp_path):
    import subprocess
    d = _datasets(tmp_path)
    script = Path(__file__).parent.parent / "scripts" / "check_datasets.py"
    r = subprocess.run([sys.executable, str(script), str(d)], capture_output=True, text=True)
    assert r.returncode == 1 and "only 4 records" in r.stderr                # the tiny files are too small
    assert (d / "SOURCES.md").read_text().count("sha256") == 4


def test_cli_runs_tune_from_a_settings_file(rocks, tmp_path, monkeypatch):
    stub = tmp_path / "corpora"
    _corpus(stub, [1990, 1991])
    _datasets(tmp_path, monkeypatch)                                           # the image's copies
    import lexichron.training.trainer as trainer_mod
    monkeypatch.setattr(trainer_mod, "gensim_train", fake_train)
    # the corpus writer process cannot see the fake store: run it inline
    from concurrent.futures import Future

    class Inline:
        def __init__(self, *a, **k): pass
        def submit(self, fn, *a, **k):
            f = Future(); f.set_result(fn(*a, **k)); return f
        def shutdown(self, *a, **k): pass
    import lexichron.stages.tune as tune_mod
    monkeypatch.setattr(tune_mod, "ProcessPoolExecutor", Inline)
    proj = tmp_path / "lexichron.yaml"
    proj.write_text(f"corpus:\n  release: '20200217'\n  name: eng\n  ngram_size: 5\n  db_path_stub: {stub}\n"
                    "tune:\n  years: [1990, 1991]\n  sample_years: [1990, 1991]\n  vector_size: [8]\n  window: 2\n"
                    "  min_count: 2\n  epochs: 1\n  seeds: 2\n  split_half: false\n  name: cli\n  workers: 1\n"
                    "  probes_per_decile: 2\n")
    from lexichron.cli import main
    assert main(["tune", str(proj)]) == 0
    out = stub / "20200217" / "eng" / "5gram_files" / "tuning" / "cli"
    assert (out / "summary.tsv").exists() and (out / "lexichron.json").exists()     # provenance too
    rec = json.loads((out / "lexichron.json").read_text())
    assert rec["stage"] == "tune" and rec["settings"]["vector_size"] == [8]
    assert rec["inputs"]["simlex_dataset"]["path"].endswith("simlex999.txt") and len(rec["inputs"]["simlex_dataset"]["sha256"]) == 64
    assert "analogy_dataset" in rec["inputs"]


def test_threads_per_model_grow_when_a_year_has_few_models(rocks, tmp_path):
    stub = tmp_path / "corpora"
    _corpus(stub, [1990, 1991])
    threads = []

    def counting_train(corpus_file, cell, seed, workers):
        threads.append(workers)
        return fake_train(corpus_file, cell, seed, workers)

    # one cell, 4 models a year over 2 years, 64 "CPUs" at 4 threads minimum: the 8 models
    # train side by side (years are not a barrier), 8 threads each
    tune.tune_models(5, "20200217", "eng", str(stub), sample_years=[1990, 1991], vector_size=[8], window=[2],
                     min_count=[2], epochs=[1], seeds=2, name="t3", mode="restart", workers=64, workers_per_model=4,
                     probes_per_decile=3, similarity_dataset=str(_datasets(tmp_path) / "simlex999.txt"),
                     train_fn=counting_train)
    assert threads == [8] * 8
    # four cells, 16 models a year: the slots are full, so the minimum applies
    threads.clear()
    tune.tune_models(5, "20200217", "eng", str(stub), sample_years=[1990], vector_size=[8, 16], window=[2, 3],
                     min_count=[2], epochs=[1], seeds=2, name="t4", mode="restart", workers=64, workers_per_model=4,
                     probes_per_decile=3, similarity_dataset=str(tmp_path / "data" / "simlex999.txt"),
                     train_fn=counting_train)
    assert threads == [4] * 16


def test_temp_dir_expands_environment_variables(rocks, tmp_path, monkeypatch):
    stub = tmp_path / "corpora"
    _corpus(stub, [1990])
    monkeypatch.setenv("LEXICHRON_TEST_TMP", str(tmp_path / "local"))
    seen = []

    def noting_train(corpus_file, cell, seed, workers):
        seen.append(Path(corpus_file).parent)
        return fake_train(corpus_file, cell, seed, workers)

    tune.tune_models(5, "20200217", "eng", str(stub), sample_years=[1990], vector_size=[8], window=[2],
                     min_count=[2], epochs=[1], seeds=1, split_half=False, name="t5", mode="restart", workers=1,
                     probes_per_decile=3, similarity_dataset=str(_datasets(tmp_path) / "simlex999.txt"),
                     temp_dir="$LEXICHRON_TEST_TMP/spool", train_fn=noting_train)
    assert seen and seen[0] == tmp_path / "local" / "spool"


def test_suggestion_compares_cells_on_equal_years_only():
    base = {"coverage": 0.9, "simlex_rho": 0.3, "seed_overlap": 0.5, "split_half_overlap": 0.4,
            "adjacent_overlap": 0.4}
    cells = [dict(base, cell="old_a", years=8), dict(base, cell="old_b", years=8, seed_overlap=0.55),
             dict(base, cell="new", years=2, seed_overlap=0.7)]           # added later, early years only
    best, rule = tune._suggest(cells)
    assert best == "old_b" and "scored on 8 year(s)" in rule


def test_summary_keeps_cells_outside_a_narrowed_grid():
    rows = {("vs8_w2_mc2_e1_sg1_wbfreq", 1990): {"cell": "vs8_w2_mc2_e1_sg1_wbfreq", "year": 1990, "coverage": 0.9,
                                                 "simlex_rho": 0.3, "seed_overlap": 0.5},
            ("vs8_w2_mc2_e1_sg1_wbnone", 1990): {"cell": "vs8_w2_mc2_e1_sg1_wbnone", "year": 1990, "coverage": 0.9,
                                                 "simlex_rho": 0.3, "seed_overlap": 0.6}}
    grid = tune.Grid.from_settings({"vector_size": [8], "window": [2], "min_count": [2], "epochs": [1],
                                    "weight_by": ["freq"]})
    summary = tune.summarize_results(rows, [], grid.cells())
    assert [c["cell"] for c in summary["cells"]] == ["vs8_w2_mc2_e1_sg1_wbfreq", "vs8_w2_mc2_e1_sg1_wbnone"]
    assert summary["best_cell"] == "vs8_w2_mc2_e1_sg1_wbnone"                 # the earlier cell still competes


def test_years_train_side_by_side_in_the_pool(rocks, tmp_path, monkeypatch):
    """With a real pool, a slot freed by one year's model takes the next
    year's model: the tail of a year no longer idles the node. Run with a
    thread pool and a stand-in trainer whose models take unequal times."""
    import threading
    import time as _time
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(tune, "_pool", lambda n: ThreadPoolExecutor(max_workers=n))
    stub = tmp_path / "corpora"
    _corpus(stub, [1990, 1991, 1992])
    out = stub / "20200217" / "eng" / "5gram_files" / "tuning" / "t5"
    events = []                                # (what, year, cell, time)
    lock = threading.Lock()

    def slow_train(corpus_file, cell, seed, workers):
        year = int(Path(corpus_file).name.split("_")[1].lstrip("y"))      # corpus_y1990_wbfreq_strip.txt
        with lock:
            events.append(("start", year, cell.stem, _time.monotonic()))
        # one straggler per year (the bigger cell's second-half model, queued last for its year)
        _time.sleep(0.5 if cell.vector_size == 16 and corpus_file.endswith("_b.txt") else 0.05)
        res = fake_train(corpus_file, cell, seed, workers)
        with lock:
            events.append(("end", year, cell.stem, _time.monotonic()))
        return res

    tune.tune_models(5, "20200217", "eng", str(stub), sample_years=[1990, 1991, 1992], vector_size=[8, 16],
                     window=[2], min_count=[2], epochs=[1], seeds=2, name="t5", mode="restart", workers=8,
                     workers_per_model=4, probes_per_decile=3,
                     similarity_dataset=str(_datasets(tmp_path) / "simlex999.txt"), train_fn=slow_train)
    last_end_1990 = max(t for what, y, _, t in events if what == "end" and y == 1990)
    first_start_1991 = min(t for what, y, _, t in events if what == "start" and y == 1991)
    assert first_start_1991 < last_end_1990                  # 1991 began while 1990's straggler ran
    assert len([e for e in events if e[0] == "start"]) == 2 * 3 * 4
    # never more than the two slots at once
    running = 0
    for what, *_ in sorted(events, key=lambda e: e[3]):
        running += 1 if what == "start" else -1
        assert 0 <= running <= 2
    # everything scored: 2 cells x 3 years, adjacent pairs x 2 cells, the distant pair x 2 cells
    rows = tune._read_results(out / "results.tsv", [1990, 1991, 1992])
    assert len(rows) == 6 and all(isinstance(r["seed_overlap"], float) for r in rows.values())
    pairs = tune._read_pairs(out / "pairs.tsv", [1990, 1991, 1992])
    assert sorted(pairs) == sorted([(c, a, b) for c in ("vs8_w2_mc2_e1_sg1_wbfreq", "vs16_w2_mc2_e1_sg1_wbfreq")
                                    for a, b in ((1990, 1991), (1991, 1992), (1990, 1992))])
    assert {p["kind"] for p in pairs.values()} == {"adjacent", "distant"}       # three consecutive years: one period
    summary = json.loads((out / "summary.json").read_text())
    assert {c["cell"]: c["years"] for c in summary["cells"]} == {"vs8_w2_mc2_e1_sg1_wbfreq": 3,
                                                                  "vs16_w2_mc2_e1_sg1_wbfreq": 3}
    # the corpora were cleaned up as each year finished
    assert not list((out / "corpus").glob("*.txt"))


def test_year_pairs_of_a_search():
    # four adjacent pairs: 4 adjacent, 6 period (first years crossed), and first-vs-last for reference
    pairs = tune.year_pairs_of([1968, 1969, 1985, 1986, 2001, 2002, 2018, 2019])
    assert [p for p in pairs if p[2] == "adjacent"] == [(1968, 1969, "adjacent"), (1985, 1986, "adjacent"),
                                                        (2001, 2002, "adjacent"), (2018, 2019, "adjacent")]
    assert [p[:2] for p in pairs if p[2] == "period"] == [(1968, 1985), (1968, 2001), (1968, 2018), (1985, 2001),
                                                          (1985, 2018), (2001, 2018)]
    assert (1968, 2019, "distant") in pairs
    # two adjacent years only: nothing but the adjacent pair
    assert tune.year_pairs_of([1990, 1991]) == [(1990, 1991, "adjacent")]
    # lone years are periods of their own
    assert [p[:2] for p in tune.year_pairs_of([1990, 2000, 2010]) if p[2] == "period"] == [(1990, 2000), (1990, 2010), (2000, 2010)]


def test_change_ratio_is_period_over_adjacent_dissimilarity():
    from lexichron.training.grid import Cell
    cell = Cell(vector_size=8, window=2, min_count=2, epochs=1, approach="skip-gram", weight_by="none")
    rows = {(cell.stem, y): {"cell": cell.stem, "year": y, "seed_overlap": v, "split_half_overlap": 0.5}
            for y, v in ((1990, 0.60), (1991, 0.62), (2010, 0.58), (2011, 0.60))}
    pairs = [{"cell": cell.stem, "year_a": 1990, "year_b": 1991, "kind": "adjacent", "overlap": 0.80},
             {"cell": cell.stem, "year_a": 2010, "year_b": 2011, "kind": "adjacent", "overlap": 0.70},
             {"cell": cell.stem, "year_a": 1990, "year_b": 2010, "kind": "period", "overlap": 0.50},
             {"cell": cell.stem, "year_a": 1990, "year_b": 2011, "kind": "distant", "overlap": 0.45}]
    c = tune.summarize_results(rows, pairs, [cell])["cells"][0]
    assert abs(c["adjacent_overlap"] - 0.75) < 1e-9 and abs(c["period_overlap"] - 0.5) < 1e-9
    assert abs(c["change_ratio"] - 0.5 / 0.25) < 1e-9                     # (1-0.5) / (1-0.75)
    assert abs(c["seed_overlap"] - 0.6) < 1e-9 and abs(c["seed_overlap_sd"] - 0.01632993) < 1e-6
    assert "signal_to_noise" not in c


def test_resume_scores_missing_pairs_for_every_cell_with_models(rocks, tmp_path):
    """A search scored by a version without period pairs, resumed on a grid
    narrowed to one of its cells: the resume scores the period pairs of
    every cell whose seed-0 models are on disk, the other grid's included,
    and retrains nothing."""
    stub = tmp_path / "corpora"
    _corpus(stub, [1990, 1991, 2010, 2011])
    out = stub / "20200217" / "eng" / "5gram_files" / "tuning" / "t6"
    common = dict(sample_years=[1990, 1991, 2010, 2011], window=[2], min_count=[2], epochs=[1], seeds=2,
                  name="t6", workers=1, probes_per_decile=3,
                  similarity_dataset=str(_datasets(tmp_path) / "simlex999.txt"))
    tune.tune_models(5, "20200217", "eng", str(stub), vector_size=[8, 16], mode="restart", train_fn=fake_train, **common)
    # as the old version left it: no period rows
    lines = (out / "pairs.tsv").read_text().splitlines()
    (out / "pairs.tsv").write_text("\n".join(l for l in lines if "\tperiod\t" not in l) + "\n")
    assert "period" not in (out / "pairs.tsv").read_text()
    trained = []
    tune.tune_models(5, "20200217", "eng", str(stub), vector_size=[16], mode="resume",
                     train_fn=lambda *a: trained.append(a) or fake_train(*a), **common)
    assert trained == []
    pairs = tune._read_pairs(out / "pairs.tsv", [1990, 1991, 2010, 2011])
    assert {k for k, p in pairs.items() if p["kind"] == "period"} == {
        ("vs8_w2_mc2_e1_sg1_wbfreq", 1990, 2010), ("vs16_w2_mc2_e1_sg1_wbfreq", 1990, 2010)}
    summary = json.loads((out / "summary.json").read_text())
    ratios = {c["cell"]: c["change_ratio"] for c in summary["cells"]}
    assert set(ratios) == {"vs8_w2_mc2_e1_sg1_wbfreq", "vs16_w2_mc2_e1_sg1_wbfreq"}
    assert all(r == r and r > 0 for r in ratios.values())


def test_resume_adds_axis_scores_to_rows_scored_before_them(rocks, tmp_path):
    """Rows and pairs from a run without a valence lexicon are rescored, from
    the models on disk, by a resume that has one; nothing retrains."""
    stub = tmp_path / "corpora"
    _corpus(stub, [1990, 1991])
    out = stub / "20200217" / "eng" / "5gram_files" / "tuning" / "t7"
    d = _datasets(tmp_path)
    common = dict(sample_years=[1990, 1991], vector_size=[8], window=[2], min_count=[2], epochs=[1], seeds=2,
                  name="t7", workers=1, probes_per_decile=3, similarity_dataset=str(d / "simlex999.txt"))
    tune.tune_models(5, "20200217", "eng", str(stub), mode="restart", axis_lexicon="none", train_fn=fake_train,
                     **common)                                          # 'none': even where a lexicon is bundled
    assert "axis_rho" not in (out / "results.tsv").read_text().splitlines()[0]
    trained = []
    tune.tune_models(5, "20200217", "eng", str(stub), mode="resume", axis_lexicon=str(d / "vader_lexicon.txt"),
                     axis_poles=str(d / "poles.txt"), train_fn=lambda *a: trained.append(a) or fake_train(*a), **common)
    assert trained == []
    rows = tune._read_results(out / "results.tsv", [1990, 1991])
    assert len(rows) == 2 and all(r["axis_coverage"] == r["axis_coverage"] for r in rows.values())
    pairs = tune._read_pairs(out / "pairs.tsv", [1990, 1991])
    assert all(isinstance(p.get("axis"), float) for p in pairs.values())
    assert "axis_adjacent" in json.loads((out / "summary.json").read_text())["cells"][0]
    # a third run has nothing left to do: the tables are untouched
    before = (out / "results.tsv").stat().st_mtime_ns
    tune.tune_models(5, "20200217", "eng", str(stub), mode="resume", axis_lexicon=str(d / "vader_lexicon.txt"),
                     axis_poles=str(d / "poles.txt"), train_fn=fake_train, **common)
    assert (out / "results.tsv").stat().st_mtime_ns == before


def test_bundled_lexicon_is_the_default(rocks, tmp_path, monkeypatch):
    """With the lexicon bundled (LEXICHRON_DATA_DIR) and axis_lexicon unset,
    the axis scores are computed; 'none' switches them off."""
    stub = tmp_path / "corpora"
    _corpus(stub, [1990, 1991])
    out = stub / "20200217" / "eng" / "5gram_files" / "tuning" / "t8"
    _datasets(tmp_path, monkeypatch)                                  # bundles vader_lexicon.txt too
    common = dict(sample_years=[1990, 1991], vector_size=[8], window=[2], min_count=[2], epochs=[1], seeds=2,
                  name="t8", workers=1, probes_per_decile=3, axis_poles=str(tmp_path / "data" / "poles.txt"))
    tune.tune_models(5, "20200217", "eng", str(stub), mode="restart", train_fn=fake_train, **common)
    header = (out / "results.tsv").read_text().splitlines()[0]
    assert "axis_rho" in header and "axis_seed" in header
    assert json.loads((out / "search.json").read_text())["axis_lexicon"].endswith("vader_lexicon.txt")
    tune.tune_models(5, "20200217", "eng", str(stub), mode="restart", axis_lexicon="none", train_fn=fake_train,
                     **common)
    assert "axis_rho" not in (out / "results.tsv").read_text().splitlines()[0]


def test_the_bundled_tests_score_english_corpora_only(rocks, tmp_path, monkeypatch, capsys):
    """They would give a French corpus a number from the words it shares with
    English; files named in the settings are used whatever the language."""
    from lexichron.inspection import read_search
    from lexichron.training import benchmarks
    assert all(benchmarks.corpus_is_english(c) for c in ("eng", "eng-us", "eng-fiction", "coha"))
    assert not any(benchmarks.corpus_is_english(c) for c in ("fre", "ger", "ita", "spa", "rus", "heb", "chi-sim"))
    stub = tmp_path / "corpora"
    _corpus(stub, [1990, 1991], "fre")
    data = _datasets(tmp_path, monkeypatch)
    out = stub / "20200217" / "fre" / "5gram_files" / "tuning" / "f"
    common = dict(sample_years=[1990, 1991], vector_size=[8], window=[2], min_count=[2], epochs=[1, 2], seeds=2,
                  name="f", mode="restart", workers=1, probes_per_decile=3, train_fn=fake_train)
    tune.tune_models(5, "20200217", "fre", str(stub), **common)
    assert "bundled tests are in English" in capsys.readouterr().out
    header = (out / "results.tsv").read_text().splitlines()[0].split("\t")
    assert "seed_overlap" in header and "coverage" in header
    assert not [c for c in header if c.endswith("_rho") or c.startswith(("analogy", "axis"))]
    summary = json.loads((out / "summary.json").read_text())
    assert list(summary["suggestions"]) == ["neighbourhoods"] and summary["best_cell"]
    assert read_search(str(out))["best_cell"] == summary["best_cell"]
    tune.tune_models(5, "20200217", "fre", str(stub), similarity_dataset=str(data / "simlex999.txt"), **common)
    header = (out / "results.tsv").read_text().splitlines()[0]
    assert "simlex_rho" in header and "wordsim_rho" not in header and "axis_rho" not in header
    with pytest.raises(ValueError, match="pole words are English"):
        tune.tune_models(5, "20200217", "fre", str(stub), axis_lexicon=str(data / "vader_lexicon.txt"), **common)


def test_suggestions_per_family():
    from lexichron.training.grid import Cell
    def cell(vs, e, **scores):
        c = Cell(vector_size=vs, window=5, min_count=1, epochs=e, approach="skip-gram", weight_by="none")
        return {"cell": c.stem, **c.as_dict(), "years": 8, "coverage": 0.999, **scores}
    # the search's picture: 300 dims wins the benchmarks, 200/30 the neighbourhoods, 100 dims the axis
    cells = [cell(100, 10, simlex_rho=0.356, wordsim_rho=0.64, analogy_accuracy=0.48, seed_overlap=0.567,
                  split_half_overlap=0.348, adjacent_overlap=0.404, axis_rho=0.725, axis_split_half=0.968,
                  axis_split_half_sd=0.004, axis_adjacent=0.974, axis_adjacent_sd=0.007),
             cell(100, 30, simlex_rho=0.359, wordsim_rho=0.66, analogy_accuracy=0.47, seed_overlap=0.606,
                  split_half_overlap=0.357, adjacent_overlap=0.413, axis_rho=0.725, axis_split_half=0.969,
                  axis_split_half_sd=0.005, axis_adjacent=0.977, axis_adjacent_sd=0.006),
             cell(200, 30, simlex_rho=0.395, wordsim_rho=0.67, analogy_accuracy=0.53, seed_overlap=0.60,
                  split_half_overlap=0.352, adjacent_overlap=0.422, axis_rho=0.722, axis_split_half=0.956,
                  axis_split_half_sd=0.007, axis_adjacent=0.968, axis_adjacent_sd=0.010),
             cell(300, 30, simlex_rho=0.411, wordsim_rho=0.665, analogy_accuracy=0.54, seed_overlap=0.59,
                  split_half_overlap=0.342, adjacent_overlap=0.412, axis_rho=0.721, axis_split_half=0.946,
                  axis_split_half_sd=0.009, axis_adjacent=0.960, axis_adjacent_sd=0.013)]
    picks = tune.suggest_by_family(cells)
    assert picks["benchmarks"]["cell"].startswith("vs300_") and "SimLex" in picks["benchmarks"]["rule"]
    assert picks["neighbourhoods"]["cell"].startswith("vs200_") and "most stable" in picks["neighbourhoods"]["rule"]
    # 100/30 is best on the axis score but within one SE of 100/10, which is cheaper
    assert picks["axis"]["cell"] == "vs100_w5_mc1_e10_sg1_wbnone" and "cheapest" in picks["axis"]["rule"]
    summary = tune.summarize_results({(c["cell"], 1990): dict(c, year=1990) for c in cells}, [], [])
    assert summary["best_cell"].startswith("vs100_") and "axis" in summary["best_rule"]   # overall: the axis pick
    assert set(summary["suggestions"]) == {"benchmarks", "neighbourhoods", "axis"}
    # without axis scores: the neighbourhood pick is the overall one, and there is no axis family
    bare = [{k: v for k, v in c.items() if not k.startswith("axis_")} for c in cells]
    picks = tune.suggest_by_family(bare)
    assert "axis" not in picks and picks["neighbourhoods"]["cell"].startswith("vs200_")


def test_a_job_array_shares_the_models_and_the_scores_between_tasks(rocks, tmp_path):
    """The tasks of an array each train a run of the search's models into
    one search; a cell's row and a year pair are scored by whichever task
    finds their models on disk, the score files are the truth, and the
    tables are rebuilt from them."""
    stub = tmp_path / "corpora"
    _corpus(stub, [1990, 1991, 2010, 2011])
    out = stub / "20200217" / "eng" / "5gram_files" / "tuning" / "arr"
    d = _datasets(tmp_path)
    common = dict(years=(1990, 2011), year_pairs=2, vector_size=[8], window=[2], min_count=[2], epochs=[1],
                  seeds=2, name="arr", workers=1, probes_per_decile=3, train_fn=fake_train,
                  similarity_dataset=str(d / "simlex999.txt"), axis_lexicon="none")
    with pytest.raises(ValueError, match="restart"):
        tune.tune_models(5, "20200217", "eng", str(stub), mode="restart", array_task=0, array_count=2, **common)
    # an unnamed search would be named by each task's own start time: refused before anything is written
    with pytest.raises(ValueError, match="need a name for the search"):
        tune.tune_models(5, "20200217", "eng", str(stub), array_task=0, array_count=2, **dict(common, name=None))
    assert not (stub / "20200217" / "eng" / "5gram_files" / "tuning").exists()
    # task 0 of 2: the first half of the 16 models, which is the first two years'
    tune.tune_models(5, "20200217", "eng", str(stub), array_task=0, array_count=2,
                     progress_path=str(tmp_path / "t0.json"), **common)
    doc0 = read_progress(tmp_path / "t0.json")
    assert doc0["array"] == {"task": 0, "count": 2, "years": [1990, 1991], "models": 8} and doc0["files_total"] == 8
    rows = tune._read_results(out / "results.tsv", [1990, 1991, 2010, 2011])
    assert {y for _, y in rows} == {1990, 1991}
    pairs = tune._read_pairs(out / "pairs.tsv", [1990, 1991, 2010, 2011])
    assert {(a, b) for _, a, b in pairs} == {(1990, 1991)}              # the one pair whose models are both in
    assert "so far" in doc0["message"] and "2 of 4 years" in doc0["message"]
    assert (out / "scores").is_dir() and len(list((out / "scores").glob("*.json"))) == 2
    # task 1 of 2: 2010 and 2011; the pairs that reach across are now its to score
    tune.tune_models(5, "20200217", "eng", str(stub), array_task=1, array_count=2,
                     progress_path=str(tmp_path / "t1.json"), **common)
    doc1 = read_progress(tmp_path / "t1.json")
    assert doc1["files_total"] == 8 and doc1["files_done"] == 8 and "so far" not in doc1["message"]
    rows = tune._read_results(out / "results.tsv", [1990, 1991, 2010, 2011])
    assert {y for _, y in rows} == {1990, 1991, 2010, 2011}
    pairs = tune._read_pairs(out / "pairs.tsv", [1990, 1991, 2010, 2011])
    assert {(a, b) for _, a, b in pairs} == {(1990, 1991), (2010, 2011), (1990, 2010), (1990, 2011)}
    assert len((out / "results.tsv").read_text().splitlines()) == 5          # the export has every task's rows
    summary = json.loads((out / "summary.json").read_text())
    assert summary["cells"][0]["years"] == 4
    # a task past the models has nothing to do, and says so
    tune.tune_models(5, "20200217", "eng", str(stub), array_task=16, array_count=17,
                     progress_path=str(tmp_path / "t16.json"), **common)
    doc16 = read_progress(tmp_path / "t16.json")
    assert doc16["state"] == "done" and "no model" in doc16["message"] and doc16["files_total"] == 0
    # a plain resume over the whole range finds everything done
    assert len(list((out / "models").glob("*.npz"))) == 16
    tune.tune_models(5, "20200217", "eng", str(stub), progress_path=str(tmp_path / "all.json"), **common)
    assert read_progress(tmp_path / "all.json")["files_skipped"] == 16


def test_an_array_with_a_task_per_model_trains_one_model_in_each(rocks, tmp_path, monkeypatch):
    """As many tasks as models: each trains one, in any order, with corpus
    files of its own; the task that lands a cell's last model for a year
    scores it, and with keep_models off removes the models only that row
    needed. The scores are those of the search run as one job."""
    stub = tmp_path / "corpora"
    _corpus(stub, [1990, 1991, 2010, 2011])
    tuning = stub / "20200217" / "eng" / "5gram_files" / "tuning"
    d = _datasets(tmp_path)
    common = dict(years=(1990, 2011), year_pairs=2, vector_size=[8, 12], window=[2], min_count=[2], epochs=[1],
                  seeds=2, workers=1, probes_per_decile=3, train_fn=fake_train, keep_models=False,
                  similarity_dataset=str(d / "simlex999.txt"), axis_lexicon="none")
    years = [1990, 1991, 2010, 2011]
    n = 2 * 4 * 4                                                      # cells x years x (2 seeds + 2 halves)
    order = list(range(n))
    random.Random(3).shuffle(order)
    scored_pairs = []
    real_pair = tune._score_pair
    monkeypatch.setattr(tune, "_score_pair", lambda cell, a, b, *args, **kw: (
        scored_pairs.append((cell.stem, a, b)), real_pair(cell, a, b, *args, **kw))[1])
    for i in order:
        tune.tune_models(5, "20200217", "eng", str(stub), name="each", array_task=i, array_count=n,
                         progress_path=str(tmp_path / f"e{i}.json"), **common)
        doc = read_progress(tmp_path / f"e{i}.json")
        assert doc["files_total"] == 1 and doc["files_done"] == 1 and doc["array"]["models"] == 1, i
    out = tuning / "each"
    # a pair is scored once, by the task whose model completes it, not again by every task after
    assert len(scored_pairs) == len(set(scored_pairs)) == 8, len(scored_pairs)
    assert not (out / "corpus").exists() or not any((out / "corpus").iterdir())     # each task removed its own
    assert len(list((out / "models").glob("*.npz"))) == 8                            # seed 0 of each cell and year
    tune.tune_models(5, "20200217", "eng", str(stub), name="one", mode="restart", **common)
    whole = tuning / "one"
    for table, reader in (("results.tsv", tune._read_results), ("pairs.tsv", tune._read_pairs)):
        a, b = reader(out / table, years), reader(whole / table, years)
        assert a.keys() == b.keys() and len(a) == (8 if table == "results.tsv" else 8)
        for key in a:
            for column, value in a[key].items():
                other = b[key][column]
                assert value == other or (value != value and other != other) or \
                    (isinstance(value, float) and abs(value - other) < 1e-9), (table, key, column)
    # a task that comes back after its cell was scored has nothing to train, though its model is gone
    assert sorted({f.name.rsplit("_", 1)[1] for f in (out / "models").glob("*.npz")}) == ["s0.npz"]
    for i in range(4):                                                   # the first cell and year: s0, s1, ha, hb
        tune.tune_models(5, "20200217", "eng", str(stub), name="each", array_task=i, array_count=n,
                         progress_path=str(tmp_path / "again.json"), **common)
        assert read_progress(tmp_path / "again.json")["files_skipped"] == 1, i
    assert len(list((out / "models").glob("*.npz"))) == 8


def test_two_tasks_that_complete_a_cell_together_leave_one_row(rocks, tmp_path, monkeypatch):
    """The cell's last two models land at once in two tasks, and both find
    the cell complete. The one that loses the race finds the other's row
    and the models gone (keep_models off): it takes the row and goes on."""
    import shutil
    from lexichron.training.scores import ScoreStore
    stub = tmp_path / "corpora"
    _corpus(stub, [1990, 1991])
    tuning = stub / "20200217" / "eng" / "5gram_files" / "tuning"
    d = _datasets(tmp_path)
    common = dict(sample_years=[1990, 1991], vector_size=[8], window=[2], min_count=[2], epochs=[1], seeds=2,
                  workers=1, probes_per_decile=3, train_fn=fake_train, keep_models=False,
                  similarity_dataset=str(d / "simlex999.txt"), axis_lexicon="none")
    tune.tune_models(5, "20200217", "eng", str(stub), name="ref", **{**common, "keep_models": True})
    for i in range(3):                                                   # 1990's s0, s1 and ha
        tune.tune_models(5, "20200217", "eng", str(stub), name="race", array_task=i, array_count=8, **common)
    out, row_name = tuning / "race", ScoreStore.row_name("vs8_w2_mc2_e1_sg1_wbfreq", 1990)
    assert not (out / "scores" / row_name).exists()
    real, calls = tune.load_vectors, []

    def load(path):
        if not calls:                                                    # the sibling gets there first
            (out / "scores").mkdir(exist_ok=True)
            shutil.copy(tuning / "ref" / "scores" / row_name, out / "scores" / row_name)
            for kind in ("s1", "ha", "hb"):
                (out / "models" / f"y1990_vs8_w2_mc2_e1_sg1_wbfreq_{kind}.npz").unlink()
        calls.append(path)
        return real(path)

    monkeypatch.setattr(tune, "load_vectors", load)
    tune.tune_models(5, "20200217", "eng", str(stub), name="race", array_task=3, array_count=8,
                     progress_path=str(tmp_path / "r3.json"), **common)   # hb: the cell is complete
    doc = read_progress(tmp_path / "r3.json")
    assert doc["state"] == "done" and doc["files_done"] == 1 and len(calls) == 2      # s0 loaded, s1 gone
    assert json.loads((out / "scores" / row_name).read_text()) == json.loads(
        (tuning / "ref" / "scores" / row_name).read_text())
    assert {y for _, y in tune._read_results(out / "results.tsv", [1990, 1991])} == {1990}


def test_an_array_is_cut_into_runs_of_about_equal_cost():
    from lexichron.arrays import ArrayTask, task_chunk
    items = list(range(10))
    assert task_chunk(items, None) == items
    cut = lambda n, cost=None: [task_chunk(items, ArrayTask(i, n), cost) for i in range(n)]
    assert cut(2) == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
    assert cut(3) == [[0, 1, 2], [3, 4, 5, 6], [7, 8, 9]]
    assert cut(10) == [[i] for i in items]                               # a task per item
    assert cut(12) == [[i] for i in items] + [[], []]                    # more tasks than items
    # by cost: the dear items get tasks to themselves, and nothing is lost or repeated
    cost = lambda i: 9 if i < 2 else 1
    assert cut(4, cost) == [[0], [1], [2, 3, 4, 5], [6, 7, 8, 9]]
    for n in range(1, 14):
        for c in (None, cost, lambda i: i % 3):
            assert [x for part in cut(n, c) for x in part] == items, (n, c)
            assert all(part for part in cut(n, c)[:min(n, 10)]), (n, c)


def test_a_search_from_before_the_score_files_is_imported(rocks, tmp_path):
    """A search with only its tables (versions before the per-score files)
    gets one file per row on its next run, and nothing is rescored."""
    stub = tmp_path / "corpora"
    _corpus(stub, [1990, 1991])
    out = stub / "20200217" / "eng" / "5gram_files" / "tuning" / "old"
    d = _datasets(tmp_path)
    common = dict(sample_years=[1990, 1991], vector_size=[8], window=[2], min_count=[2], epochs=[1], seeds=2,
                  name="old", workers=1, probes_per_decile=3, similarity_dataset=str(d / "simlex999.txt"),
                  axis_lexicon="none", train_fn=fake_train)
    tune.tune_models(5, "20200217", "eng", str(stub), mode="restart", **common)
    import shutil
    shutil.rmtree(out / "scores"); shutil.rmtree(out / "pairs")               # as an older version left it
    from lexichron.inspection import read_search
    before = read_search(str(out))
    assert len(before["results"]) == 2 and len(before["pairs"]) == 1           # read from the tables
    trained = []
    tune.tune_models(5, "20200217", "eng", str(stub), **{**common, "train_fn": lambda *a: trained.append(a) or fake_train(*a)})
    assert trained == [] and len(list((out / "scores").glob("*.json"))) == 2 and len(list((out / "pairs").glob("*.json"))) == 1
    after = read_search(str(out))
    assert len(after["results"]) == 2 and after["best_cell"] == before["best_cell"]


def test_within_a_year_the_costliest_cells_are_queued_first():
    """A fixed number of models train at a time. In the grid's own order the
    dearest cells started last and the end of each year was a few long
    models on a fraction of the node; costliest first lets the short ones
    fill the slots as they free up. A cell's models stay together (it is
    scored when its last one lands) and the set of models is unchanged."""
    from lexichron.training.grid import Cell
    cells = [Cell(vs, 5, 5, ep, "skip-gram", "none") for ep in (10, 30) for vs in (100, 200, 300)]
    tasks = tune.plan_models(cells, [1990, 1991], seeds=2, split_half=True)
    assert [t.year for t in tasks] == [1990] * 24 + [1991] * 24                 # years stay in order
    for year in (1990, 1991):
        of_year = [t for t in tasks if t.year == year]
        order = [(t.cell.vector_size, t.cell.epochs) for t in of_year[::4]]
        # 300 x 10 and 100 x 30 cost the same: the grid lists the first earlier, and it stays ahead
        assert order == [(300, 30), (200, 30), (300, 10), (100, 30), (200, 10), (100, 10)]
        for i in range(0, 24, 4):                                               # four models of one cell, together
            assert len({t.cell.stem for t in of_year[i:i + 4]}) == 1
            assert [t.kind for t in of_year[i:i + 4]] == ["s0", "s1", "ha", "hb"]
        assert sorted(t.stem for t in of_year) == sorted(
            f"y{year}_{c.stem}_{k}" for c in cells for k in ("s0", "s1", "ha", "hb"))
    # CBOW's cost does not grow with the window; equal costs keep the grid's order
    sg, cbow = Cell(100, 5, 5, 10, "skip-gram", "none"), Cell(100, 5, 5, 10, "cbow", "none")
    assert tune.relative_cost(cbow) == tune.relative_cost(sg) / 5
    same = [Cell(100, 5, mc, 10, "skip-gram", "none") for mc in (1, 5, 10)]
    assert [t.cell.min_count for t in tune.plan_models(same, [1990], 1, False)] == [1, 5, 10]


def _record_bins(db_dir, bin_size):
    """The provenance record a filter run given bin_size leaves in its database."""
    Path(db_dir).mkdir(parents=True, exist_ok=True)
    (Path(db_dir) / "lexichron.json").write_text(json.dumps({"format": 1, "stage": "prepare",
                                                              "settings": {"bin_size": bin_size}}))


def test_binned_years_are_sampled_and_paired_by_bin():
    # five-year bins held under their first years: the period 1968-2009 starts with the 1965 bin
    assert tune.sample_years_in((1968, 2009), 3, step=5) == [1965, 1970, 1985, 1990, 2000, 2005]
    assert tune.sample_years_in((1968, 1972), 4, step=5) == [1965, 1970]
    assert tune.sample_years_in((1968, 1969), 2, step=5) == [1965]
    pairs = tune.year_pairs_of([1965, 1970, 1985, 1990], step=5)
    assert [p for p in pairs if p[2] == "adjacent"] == [(1965, 1970, "adjacent"), (1985, 1990, "adjacent")]
    assert [p[:2] for p in pairs if p[2] == "period"] == [(1965, 1985)]
    assert (1965, 1990, "distant") in pairs


def test_study_years_follow_the_recorded_bins(rocks, tmp_path):
    from lexichron.training.corpus import study_years
    stub = tmp_path / "corpora"
    paths = _corpus(stub, [1965, 1970, 1975])
    db = str(paths["pivoted_db"])
    # no record: annual, so 1968-1979 holds 1970 and 1975 and the 1965 bin is outside it
    assert study_years(db, 1968, 1979) == (1, [1970, 1975])
    _record_bins(db, 5)
    assert study_years(db, 1968, 1979) == (5, [1965, 1970, 1975])


def test_tune_samples_bins_and_refuses_a_year_inside_one(rocks, tmp_path):
    stub = tmp_path / "corpora"
    paths = _corpus(stub, [1965, 1970, 1975, 1980])
    _record_bins(paths["pivoted_db"], 5)
    common = dict(vector_size=[8], window=[2], min_count=[2], epochs=[1], approach=["skip-gram"], weight_by=["none"],
                  seeds=2, split_half=False, mode="restart", workers=1, workers_per_model=1, probes_per_decile=3,
                  similarity_dataset=str(_datasets(tmp_path) / "simlex999.txt"),
                  analogy_dataset=str(tmp_path / "data" / "questions-words.txt"),
                  axis_lexicon=str(tmp_path / "data" / "vader_lexicon.txt"),
                  axis_poles=str(tmp_path / "data" / "poles.txt"), train_fn=fake_train)
    out = Path(tune.tune_models(5, "20200217", "eng", str(stub), years=(1968, 1984), year_pairs=2, name="b1",
                                **common))
    search = json.loads((out / "search.json").read_text())
    assert search["year_step"] == 5 and search["sample_years"] == [1965, 1970, 1975, 1980]
    lines = (out / "pairs.tsv").read_text().splitlines()
    rows = [dict(zip(lines[0].split("\t"), line.split("\t"))) for line in lines[1:]]
    kinds = {(r["year_a"], r["year_b"]): r["kind"] for r in rows}
    assert kinds.get(("1965", "1970")) == "adjacent" and kinds.get(("1975", "1980")) == "adjacent"
    with pytest.raises(ValueError, match="1968 is not one.*1965"):
        tune.tune_models(5, "20200217", "eng", str(stub), years=(1968, 1984), sample_years=[1968, 1970],
                         name="b2", **common)
