"""The Prepare stage end to end on the range-map engine, with the real
Cython kernel and an in-memory database."""
import json
import struct

import pytest

core = pytest.importorskip("ngramprep.ngram_prepare.kernel_cy")

import fake_rocks  # noqa: E402
from corpus_paths import derive_paths  # noqa: E402
from ngramprep.common_db import api as dbapi  # noqa: E402
from ngramprep.ngram_acquire.progress import read_progress  # noqa: E402
from ngramprep.ngram_prepare import vocabulary as vocab  # noqa: E402
from ngramprep.ngram_prepare.config import PrepareConfig, RunConfig, VocabularyRule  # noqa: E402
from ngramprep.ngram_prepare.pipeline import PrepareError, run_prepare  # noqa: E402


def _packed(*triples):
    flat = [x for t in triples for x in t]
    return struct.pack(f"<{len(flat)}Q", *flat)


def _unpack(blob):
    n = len(blob) // 8
    v = struct.unpack(f"<{n}Q", blob)
    return [tuple(v[i:i + 3]) for i in range(0, n, 3)]


class FakeLemmatizer:
    def lemmatize(self, word, pos="NOUN"):
        return {"women": "woman", "cats": "cat", "running": "run", "boys": "boy"}.get(word, word)


@pytest.fixture
def rocks(monkeypatch):
    fake_rocks.reset()
    monkeypatch.setattr(dbapi, "rs", fake_rocks)
    return fake_rocks


def _raw_unigrams(path):
    db = fake_rocks.open(path, mode="rw", create_if_missing=True)
    rows = {
        b"Cats_NOUN": _packed((1990, 10, 2), (2000, 5, 1)),
        b"cats_NOUN": _packed((1990, 1, 1)),
        b"cat_NOUN": _packed((1990, 7, 3)),
        b"the_DET": _packed((1990, 100, 50)),          # stopword
        b"women_NOUN": _packed((1995, 3, 1)),
        b"running_VERB": _packed((1990, 2, 1)),
        b"a1_NUM": _packed((1990, 1, 1)),              # not alphabetic
        b"ox_NOUN": _packed((1990, 1, 1)),             # too short
        b"__processed__/1-00000-of-00001.gz": b"1",    # bookkeeping
    }
    with db.write_batch() as wb:
        for k, v in rows.items():
            wb.put(k, v)
    return db


def _data(path):
    """The database's records, without the engine's and the rule's own."""
    return {k: v for k, v in fake_rocks.dump(path).items() if not k.startswith(b"__")}


def _config(**kw):
    kw.setdefault("stop_set", frozenset({"the"}))
    return PrepareConfig(lemma_gen=FakeLemmatizer(), min_len=3, min_context_tokens=1, **kw)


def _run(paths, tmp_path, progress=None, config=None, size=None, **run):
    """Prepare the 1-grams: ``size`` is the frequency rule's N (None: no limit)."""
    run.setdefault("mode", "restart")
    run.setdefault("vocabulary_rule", VocabularyRule(size=size))
    return run_prepare(config or _config(),
                       RunConfig(src_db=paths["src_db"], dst_db=paths["dst_db"], workers=2, num_units=4,
                                 vocabulary_export=paths["vocabulary"], spool_dir=tmp_path, **run),
                       progress_path=str(progress) if progress else None)


@pytest.fixture
def paths(rocks, tmp_path):
    p = derive_paths(tmp_path / "corpora", 1, "20200217", "eng")
    _raw_unigrams(str(p["src_db"]))
    return p


# what _raw_unigrams holds: occurrences and volume counts of every record, and of those the rules keep
SOURCE = {"match_total": 10 + 5 + 1 + 7 + 100 + 3 + 2 + 1 + 1, "volume_total": 2 + 1 + 1 + 3 + 50 + 1 + 1 + 1 + 1}
KEPT = (10 + 5 + 1 + 7 + 3 + 2, 2 + 1 + 1 + 3 + 1 + 1)


def test_prepare_end_to_end(paths, tmp_path):
    progress_path = tmp_path / "progress.json"
    out = _run(paths, tmp_path, progress_path, size=3)
    assert out == str(paths["dst_db"])
    data = _data(paths["dst_db"])
    # Cats_NOUN + cats_NOUN + cat_NOUN -> "cat", summed per year
    assert _unpack(data[b"cat"]) == [(1990, 18, 6), (2000, 5, 1)]
    assert _unpack(data[b"woman"]) == [(1995, 3, 1)] and _unpack(data[b"run"]) == [(1990, 2, 1)]
    assert set(data) == {b"cat", b"woman", b"run"}        # stopword, number, short word excluded
    # the list of the vocabulary is an export of the database, ranked by total frequency
    lines = paths["vocabulary"].read_text().splitlines()
    assert [l.split("\t") for l in lines] == [["cat", "23"], ["woman", "3"], ["run", "2"]]
    doc = read_progress(progress_path)
    assert doc["state"] == "done" and doc["stage"] == "prepare" and doc["unit_label"] == "work units"
    assert doc["files_total"] == 4 and doc["counters"]["scanned"] == 8 and doc["counters"]["kept"] == 5
    c = doc["counters"]
    assert c["tokens"] == 8 and c["tokens_kept"] == 5
    assert (c["tokens_stopword"], c["tokens_not_alpha"], c["tokens_too_short"], c["tokens_not_in_vocab"]) == (1, 1, 1, 0)
    assert c["ngrams"] == 8 and c["ngrams_dropped_context"] == 3
    assert doc["database"]["records"] == 3 and doc["database"]["compacted"] is True
    assert doc["steps"] == ["ingesting", "compacting", "verifying", "vocabulary"]

    # a second run in resume mode does nothing and leaves the result alone
    before = fake_rocks.dump(paths["dst_db"])
    _run(paths, tmp_path, size=3, mode="resume")
    assert fake_rocks.dump(paths["dst_db"]) == before


def test_the_frequency_rule_deletes_from_the_database_and_is_checked(paths, tmp_path, capsys):
    """The vocabulary is the database: the tokens below the cut are deleted
    from it, and what is left must be what was emitted less what went."""
    progress = tmp_path / "p.json"
    _run(paths, tmp_path, progress, size=2, source_totals=SOURCE)
    assert set(_data(paths["dst_db"])) == {b"cat", b"woman"}                  # 'run' (2) is below the cut
    assert vocab.database_vocabulary(paths["dst_db"]) == {b"cat", b"woman"}
    v = read_progress(progress)["verification"]
    assert v["status"] == "verified" and v["emitted_checked"] is True
    assert (v["database"]["match_total"], v["database"]["volume_total"]) == KEPT     # before the rule: all emitted
    assert v["frequency"] == {"status": "verified", "held": {"match_total": 26, "volume_total": 8},
                              "expected": {"match_total": 26, "volume_total": 8},
                              "removed": {"tokens": 1, "match_total": 2, "volume_total": 1}, "tokens": 2}
    with dbapi.open_db(str(paths["dst_db"]), mode="r") as db:
        assert vocab.read_rule_record(db) == {"state": "done", "tokens": 2,
                                              "removed": {"tokens": 1, "match_total": 2, "volume_total": 1}}
    out = capsys.readouterr().out
    assert "Frequency rule accounted for: it removed 1 tokens holding 2 occurrences" in out

    # a resume of the finished database: it holds less than was emitted, and is judged by the rule's record
    _run(paths, tmp_path, progress, size=2, source_totals=SOURCE, mode="resume")
    v = read_progress(progress)["verification"]
    assert v["status"] == "verified" and v["emitted_checked"] is False
    assert v["frequency"]["status"] == "verified" and v["frequency"]["removed"]["tokens"] == 1
    assert set(_data(paths["dst_db"])) == {b"cat", b"woman"}

    # another size is another vocabulary: a resume is refused, a restart builds it
    from ngramprep.rangemap.engine import InputsChanged
    with pytest.raises(InputsChanged, match="mode restart"):
        _run(paths, tmp_path, size=3, mode="resume")
    _run(paths, tmp_path, size=None)
    assert set(_data(paths["dst_db"])) == {b"cat", b"woman", b"run"}


def test_a_vocabulary_that_lost_a_token_fails_the_frequency_check(paths, tmp_path, monkeypatch, capsys):
    """A rule that deleted a token it counted as staying: the database holds
    less than emitted less removed."""
    real = vocab.apply_rule

    def lossy(db_path, selection, **kw):
        record = real(db_path, selection, **kw)
        with dbapi.open_db(str(db_path), mode="rw") as db:
            db.delete(b"woman")
        return record
    monkeypatch.setattr(vocab, "apply_rule", lossy)
    progress = tmp_path / "p.json"
    with pytest.raises(PrepareError, match="counts do not match"):
        _run(paths, tmp_path, progress, size=2)
    v = read_progress(progress)["verification"]
    assert v["status"] == "mismatch" and v["frequency"]["status"] == "mismatch"
    assert v["frequency"]["held"]["match_total"] == 23 and v["frequency"]["expected"]["match_total"] == 26
    assert "THE VOCABULARY DOES NOT HOLD WHAT THE FREQUENCY RULE LEFT" in capsys.readouterr().out


def test_a_database_whose_rule_did_not_finish_is_not_a_vocabulary(paths, tmp_path, monkeypatch):
    """Killed between the record and the last deletion: longer n-grams must
    not be held to it, and running again finishes the rule with the totals
    it first recorded."""
    _run(paths, tmp_path, size=None, vocabulary_rule=None)        # prepared, the rule never applied
    with pytest.raises(ValueError, match="not a finished vocabulary"):
        vocab.database_vocabulary(paths["dst_db"])
    with dbapi.open_db(str(paths["dst_db"]), mode="rw") as db:    # the rule began: recorded, one deletion made
        vocab._write_rule_record(db, {"state": "removing", "tokens": 2,
                                      "removed": {"tokens": 1, "match_total": 2, "volume_total": 1}})
    with pytest.raises(ValueError, match="not a finished vocabulary"):
        vocab.database_vocabulary(paths["dst_db"])
    with dbapi.open_db(str(paths["dst_db"]), mode="rw") as db:
        db.delete(b"run")
    selection = vocab.select(paths["dst_db"], VocabularyRule(size=2))
    assert selection.removed == {"tokens": 0, "match_total": 0, "volume_total": 0}       # nothing left to remove
    record = vocab.apply_rule(paths["dst_db"], selection)
    assert record == {"state": "done", "tokens": 2, "removed": {"tokens": 1, "match_total": 2, "volume_total": 1}}
    assert vocab.database_vocabulary(paths["dst_db"]) == {b"cat", b"woman"}


def test_tokens_kept_as_written_are_in_the_vocabulary_whatever_the_rules(paths, tmp_path, capsys):
    """One list: an entry is the token as it should appear. It is exempt
    from the transforms that would change it, from the stopword, letters and
    length rules, and from the frequency rule."""
    def run(keep, size):
        _run(paths, tmp_path, config=_config(keep=tuple(keep)), size=size)
        return [line.split("\t") for line in paths["vocabulary"].read_text().splitlines()]

    # 'the' is a stopword and 'ox' is short: both kept. 'women' stays apart from its lemma. 'absent' never
    # occurs and is not invented. The cut is 1 ('the', 100), and the listed tokens below it stay.
    rows = run(["the", "ox", "women", "absent"], 1)
    assert rows == [["the", "100"], ["women", "3"], ["ox", "1"]]
    assert set(_data(paths["dst_db"])) == {b"the", b"women", b"ox"}
    assert "kept by request below them (women, ox)" in capsys.readouterr().out
    # a lowercase entry takes every capitalization and is not lemmatized: Cats and cats, not cat
    rows = run(["cats"], None)
    assert rows == [["cats", "16"], ["cat", "7"], ["woman", "3"], ["run", "2"]]
    # an entry with a capital is that spelling alone, written as it is
    rows = run(["Cats"], None)
    assert rows == [["Cats", "15"], ["cat", "8"], ["woman", "3"], ["run", "2"]]
    # an entry that is what the transforms make anyway changes nothing but its place below a cut
    assert run(["run"], 1) == [["cat", "23"], ["run", "2"]]
    assert run([], 1) == [["cat", "23"]]


def test_an_entry_with_a_tag_has_its_own_record_and_its_place(rocks, tmp_path):
    """kind_ADJ: the adjective's counts go under that key, the frequency
    rule leaves it in below the cut, and the noun's stay under kind."""
    p = derive_paths(tmp_path / "corpora", 1, "20200217", "eng")
    db = fake_rocks.open(str(p["src_db"]), mode="rw", create_if_missing=True)
    with db.write_batch() as wb:
        for key, value in {b"kind_NOUN": _packed((1990, 90, 9)), b"kind_ADJ": _packed((1990, 4, 2)),
                           b"Kind_ADJ": _packed((1990, 2, 1), (2000, 1, 1)), b"women_ADJ": _packed((1990, 5, 1)),
                           b"__processed__/1-00000-of-00001.gz": b"1"}.items():
            wb.put(key, value)
    _run(p, tmp_path, config=_config(keep=("kind_ADJ",)), size=1)
    data = _data(p["dst_db"])
    assert set(data) == {b"kind", b"kind_ADJ"}                               # woman (5) is below the cut and not listed
    assert _unpack(data[b"kind_ADJ"]) == [(1990, 6, 3), (2000, 1, 1)] and _unpack(data[b"kind"]) == [(1990, 90, 9)]
    assert p["vocabulary"].read_text().splitlines() == ["kind\t90", "kind_ADJ\t7"]


def _raw_bigrams(path):
    db = fake_rocks.open(path, mode="rw", create_if_missing=True)
    rows = {
        b"Working_ADJ Class_NOUN": _packed((1990, 4, 2)),
        b"working_ADJ class_NOUN": _packed((1990, 6, 3)),
        b"the_DET cats_NOUN": _packed((1990, 9, 4)),
        b"women_NOUN running_VERB": _packed((1991, 5, 2)),
        b"New_ADJ York_NOUN": _packed((1990, 8, 1)),
        b"new_ADJ york_NOUN": _packed((1990, 2, 1)),
    }
    with db.write_batch() as wb:
        for k, v in rows.items():
            wb.put(k, v)
    return db


def test_sequences_are_combined_in_prepare_and_the_tokens_come_through_as_made(rocks, tmp_path):
    """Combining is a transform of the treatment: the raw database holds the
    words apart, and the prepared one holds the token."""
    p = derive_paths(tmp_path / "corpora", 2, "20200217", "eng")
    _raw_bigrams(str(p["src_db"]))
    config = _config(combine=("working class", "New York => NYC"), vocabulary=frozenset({b"cat", b"woman", b"run"}))
    progress = tmp_path / "p.json"
    run_prepare(config, RunConfig(src_db=p["src_db"], dst_db=p["dst_db"], workers=2, num_units=4, mode="restart",
                                  spool_dir=tmp_path), progress_path=str(progress))
    data = _data(p["dst_db"])
    # a lowercase entry folds case; one with capitals matches that spelling alone ('new york' is left, and
    # neither word is in the vocabulary); the tokens are not in the vocabulary and come through as made
    assert _unpack(data[b"working-class"]) == [(1990, 10, 5)] and _unpack(data[b"NYC"]) == [(1990, 8, 1)]
    assert _unpack(data[b"<UNK> cat"]) == [(1990, 9, 4)] and _unpack(data[b"woman run"]) == [(1991, 5, 2)]
    assert set(data) == {b"working-class", b"NYC", b"<UNK> cat", b"woman run"}
    doc = read_progress(progress)
    assert doc["counters"]["sequences_combined"] == 3
    assert doc["inputs"]["combine"] == "working class, New York => NYC"
    assert doc["verification"]["status"] == "verified" and "frequency" not in doc["verification"]
    assert doc["steps"] == ["ingesting", "compacting", "verifying"]
    assert not p["vocabulary"].exists()


def test_a_run_leaves_no_temporary_directories(rocks, tmp_path):
    """The engine spools under the spool directory and keeps its partition
    in the destination; nothing else appears beside the databases."""
    src = tmp_path / "corpus" / "1grams.db"
    src.parent.mkdir(parents=True)
    db = fake_rocks.open(str(src), mode="rw", create_if_missing=True)
    with db.write_batch() as wb:
        for i in range(300):
            wb.put(f"word{i}".encode(), _packed((1990, 1, 1)))
    db.close()
    spool = tmp_path / "spool"; spool.mkdir()
    run_prepare(PrepareConfig(min_len=1, alpha_only=False, lemmatize=False, min_context_tokens=1),
                RunConfig(src_db=src, dst_db=src.parent / "1grams_processed.db", mode="restart", workers=2,
                          num_units=8, spool_dir=spool))
    # only the databases, plus the log directory when the stage set up its own
    # log file (it does not under pytest, whose capture handler is already on
    # the root logger; it does in a Slurm job)
    left = {p.name for p in src.parent.iterdir()} - {"logs"}
    assert left == {"1grams.db", "1grams_processed.db"}
    assert list(spool.iterdir()) == []


# ---- the checks a run makes of its own output ---------------------------------------------

def test_a_run_verifies_its_counts_and_that_it_read_the_whole_source(paths, tmp_path, capsys):
    progress = tmp_path / "p.json"
    _run(paths, tmp_path, progress, source_totals=SOURCE)
    doc = read_progress(progress)
    v = doc["verification"]
    assert doc["state"] == "done" and v["status"] == "verified"
    assert (v["database"]["match_total"], v["database"]["volume_total"]) == KEPT
    assert (v["ledger"]["match_total"], v["ledger"]["volume_total"]) == KEPT
    assert v["source"] == {"status": "verified", "read": SOURCE, "expected": SOURCE, "disordered": 0}
    # read = kept + dropped, each counted on its own: 'the', 'a1' and 'ox' were dropped
    dropped = {"match_total": 100 + 1 + 1, "volume_total": 50 + 1 + 1}
    assert v["balance"]["status"] == "verified" and v["balance"]["dropped"] == dropped
    assert v["balance"]["emitted"] == {"match_total": KEPT[0], "volume_total": KEPT[1]} and v["balance"]["read"] == SOURCE
    assert doc["phase"] == "vocabulary" and doc["checks"] == {"verify_counts": True, "source_known": True}
    out = capsys.readouterr().out
    assert "Counts verified" in out and "Source read in full" in out
    assert "of 130 occurrences read, 28 were kept and 102 dropped (78.5%)" in out
    store = fake_rocks._REGISTRY[str(paths["dst_db"])]
    assert store.compactions >= 1 and store.ingests >= 1
    assert paths["vocabulary"].exists()

    # the source's own total is not known (a database whose counts were never verified): said, not an error
    _run(paths, tmp_path, progress)
    v = read_progress(progress)["verification"]
    assert v["status"] == "verified" and v["source"]["status"] == "unknown" and v["source"]["read"] == SOURCE
    assert "Source total not known" in capsys.readouterr().out

    _run(paths, tmp_path, progress, verify_counts=False)
    assert read_progress(progress)["verification"] == {"status": "skipped"}
    assert read_progress(progress)["steps"] == ["ingesting", "compacting", "vocabulary"]


def test_a_source_not_read_exactly_once_fails_the_run(paths, tmp_path, capsys):
    """What a partition that skipped a key range, or gave one to two units,
    would cause: the units' total of everything they read is not the source's."""
    progress = tmp_path / "p.json"
    wrong = dict(SOURCE, match_total=SOURCE["match_total"] + 40)
    with pytest.raises(PrepareError, match="counts do not match"):
        _run(paths, tmp_path, progress, source_totals=wrong)
    doc = read_progress(progress)
    assert doc["state"] == "failed" and doc["verification"]["status"] == "mismatch"
    assert doc["verification"]["source"]["status"] == "mismatch"
    out = capsys.readouterr().out
    assert "THE SOURCE WAS NOT READ EXACTLY ONCE" in out and "(difference -40)" in out
    assert "Counts verified" in out                               # the destination itself is what the units emitted
    # the frequency rule is not applied to a database that failed its check
    assert not paths["vocabulary"].exists()
    with dbapi.open_db(str(paths["dst_db"]), mode="r") as db:
        assert vocab.read_rule_record(db) is None


def test_a_source_that_was_never_compacted_is_refused(rocks, tmp_path):
    p = derive_paths(tmp_path / "corpora", 1, "20200217", "eng")
    src = _raw_unigrams(str(p["src_db"]))
    src.finalize_bulk()                                           # flushed, never compacted: an unfinished acquisition
    with pytest.raises(PrepareError, match="has not been compacted.*Run that stage again"):
        _run(p, tmp_path)
    assert not p["dst_db"].exists()
    src.compact_all()
    _run(p, tmp_path)
    assert set(_data(p["dst_db"])) == {b"cat", b"woman", b"run"}


def test_counts_lost_inside_the_stage_fail_the_run(paths, tmp_path, monkeypatch, capsys):
    """Binning and pivoting rewrite every kept value. A count lost there would
    pass the other checks: the source is read in full and the destination holds
    what was emitted. Kept plus dropped no longer equals read, and the run fails."""
    from ngramprep.ngram_prepare import mapper as mapper_mod
    monkeypatch.setattr(mapper_mod, "bin_year_records", lambda value, bin_size: value[:24])    # loses every later year
    progress = tmp_path / "p.json"
    with pytest.raises(PrepareError, match="counts do not match"):
        _run(paths, tmp_path, progress, config=_config(bin_size=5), source_totals=SOURCE)
    v = read_progress(progress)["verification"]
    assert v["status"] == "mismatch" and v["source"]["status"] == "verified"
    assert v["balance"]["status"] == "mismatch" and v["balance"]["difference"] == {"match_total": -5, "volume_total": -1}
    out = capsys.readouterr().out
    assert "KEPT AND DROPPED DO NOT ADD UP TO WHAT WAS READ" in out and "(difference -5; volume counts -1)" in out
    assert "Counts verified" in out and not paths["vocabulary"].exists()


def test_a_resume_after_the_vocabulary_changed_is_refused(rocks, tmp_path):
    """A resume finishes only the units not yet done. With another
    vocabulary those units would keep different words from the ones already
    in the destination; the run must be restarted instead."""
    from ngramprep.rangemap.engine import InputsChanged
    p = derive_paths(tmp_path / "corpora", 2, "20200217", "eng")
    _raw_bigrams(str(p["src_db"]))

    def run(mode, words):
        return run_prepare(_config(vocabulary=frozenset(words)),
                           RunConfig(src_db=p["src_db"], dst_db=p["dst_db"], workers=2, num_units=4, mode=mode,
                                     vocabulary_digest=vocab.digest(words), spool_dir=tmp_path))

    run("restart", {b"cat", b"woman"})
    run("resume", {b"woman", b"cat"})                 # the same words: a resume is fine
    with pytest.raises(InputsChanged, match="vocabulary.*mode restart"):
        run("resume", {b"cat", b"woman", b"run"})
    run("restart", {b"cat", b"woman", b"run"})        # and a restart takes the new one
