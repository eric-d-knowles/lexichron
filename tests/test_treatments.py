"""Treatments: named versions of one acquired corpus, filtered differently.

The raw database is acquired once and shared. What Filter and the stages
after it write, and the settings file, are under
``<corpus directory>/treatments/<name>/``; with no name the paths are the
ones they always were.
"""
import asyncio
from pathlib import Path

import pytest

from lexichron.config import ConfigError, build_call
from lexichron.corpora import (check_treatment, corpus_info, corpus_layout, list_treatments, scan_corpora,
                               stage_prerequisites, training_layout)
from lexichron.safeguards import overwrite_risk


def _db(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "CURRENT").write_text("MANIFEST-000001\n")
    return path


# ------------------------------------------------------------ the layout
def test_without_a_treatment_the_paths_are_what_they_were(tmp_path):
    for n in (1, 5):
        plain, blank = corpus_layout(tmp_path, n, "20200217", "eng-us"), corpus_layout(tmp_path, n, "20200217", "eng-us",
                                                                                       treatment="  ")
        d = tmp_path / "20200217" / "eng-us" / f"{n}gram_files"
        assert plain == blank and plain.treatment is None and plain.dir == plain.raw_dir == d
        assert plain.training_db == d / f"{n}grams_pivoted.db" and plain.tmp_dir == d / "processing_tmp"
        assert plain.shared_vocabulary == tmp_path / "20200217/eng-us/1gram_files/1grams_processed.db/whitelist.txt"


def test_a_treatment_moves_everything_but_the_raw_database(tmp_path):
    base = tmp_path / "20200217" / "eng-us"
    five = corpus_layout(tmp_path, 5, "20200217", "eng-us", treatment="occfem")
    t = base / "5gram_files" / "treatments" / "occfem"
    assert five.treatment == "occfem" and five.dir == t and five.raw_dir == base / "5gram_files"
    assert five.raw_db == base / "5gram_files" / "5grams.db"                      # shared: acquired once
    assert five.training_db == t / "5grams_pivoted.db" and five.processed_db == t / "5grams_processed.db"
    assert five.tmp_dir == t / "processing_tmp" and five.tuning == t / "tuning" and five.models == t / "models"
    # its default vocabulary is the same treatment's, of the unigrams: never the corpus's own, or another's
    one = corpus_layout(tmp_path, 1, "20200217", "eng-us", treatment="occfem")
    assert one.vocabulary == base / "1gram_files/treatments/occfem/1grams_processed.db/whitelist.txt"
    assert five.shared_vocabulary == one.vocabulary == one.shared_vocabulary
    assert one.raw_db == base / "1gram_files" / "1grams.db"
    assert training_layout(tmp_path, 5, "20200217", "eng-us", treatment="occfem") == five
    # two treatments share nothing but the raw database
    other = corpus_layout(tmp_path, 5, "20200217", "eng-us", treatment="traits")
    assert other.raw_db == five.raw_db
    assert not {other.dir, other.training_db, other.tmp_dir, other.shared_vocabulary} & {five.dir, five.training_db,
                                                                                         five.tmp_dir, five.shared_vocabulary}


def test_a_davies_corpus_has_treatments_too(tmp_path):
    sentences = corpus_layout(tmp_path, None, None, "coha", source="davies", unit="sentences", treatment="t1")
    tokens = corpus_layout(tmp_path, None, None, "coha", source="davies", unit="tokens", treatment="t1")
    assert sentences.raw_db == tmp_path / "coha/sentence_files/sentences.db"
    assert sentences.dir == tmp_path / "coha/sentence_files/treatments/t1"
    assert sentences.training_db == sentences.dir / "sentences_pivoted.db"
    assert tokens.vocabulary == tmp_path / "coha/token_files/treatments/t1/tokens_processed.db/whitelist.txt"
    assert sentences.shared_vocabulary == tokens.vocabulary


def test_a_treatment_s_name_is_a_directory_name(tmp_path):
    assert check_treatment(None) is None and check_treatment("") is None and check_treatment(" occ-fem_2 ") == "occ-fem_2"
    for bad in ("a/b", "..", "two words", "-lead", "é"):
        with pytest.raises(ValueError, match="names a directory"):
            check_treatment(bad)
        with pytest.raises(ValueError):
            corpus_layout(tmp_path, 5, "20200217", "eng-us", treatment=bad)


# ------------------------------------------------------------ what a directory holds
def test_the_scan_lists_each_treatment_after_its_corpus(tmp_path):
    root = tmp_path / "corpora"
    d = root / "20200217" / "eng-us" / "5gram_files"
    _db(d / "5grams.db")
    _db(d / "treatments" / "occfem" / "5grams_pivoted.db")
    (d / "treatments" / "occfem" / "lexichron.yaml").write_text("corpus: {}\n")
    (d / "treatments" / "occfem" / "models" / "e1").mkdir(parents=True)
    (d / "treatments" / "occfem" / "models" / "e1" / "train.json").write_text("{}")
    (d / "treatments" / "traits").mkdir()                            # saved or started, nothing filtered yet
    (d / "treatments" / "not a name").mkdir()
    assert list_treatments(d) == ["occfem", "traits"] and list_treatments(root / "nowhere") == []
    found = scan_corpora(root)
    assert [i.label for i in found] == ["eng-us · 20200217 · 5-grams · raw corpus", "eng-us · 20200217 · 5-grams · treatment occfem",
                                        "eng-us · 20200217 · 5-grams · treatment traits"]
    base, occ, traits = found
    # the corpus's own entry holds nothing filtered: it is the raw database the treatments share, and says so
    assert base.treatment is None and base.dir == d and base.raw_only and base.treatments == ("occfem", "traits")
    assert base.state == "acquired · the raw database of 2 treatments (occfem, traits)"
    assert not occ.raw_only and occ.treatments == ()
    assert occ.dir == d / "treatments" / "occfem" and occ.settings == occ.dir / "lexichron.yaml"
    assert occ.database and occ.pivoted and occ.ensembles == 1          # the database is the corpus's
    assert traits.database and not traits.pivoted and not traits.vocabulary
    assert "under treatment traits" in traits.state                  # which unigram filter it is waiting for
    pre = stage_prerequisites(traits)
    assert pre["filter"] is None and "5grams_pivoted.db of treatment traits" in pre["tune"]
    assert all(v is None for v in stage_prerequisites(occ).values())
    assert corpus_info(root, "20200217", "eng-us", 5, treatment="occfem") == occ


# ------------------------------------------------------------ deletions
def test_a_restart_under_one_treatment_deletes_nothing_of_another_s(tmp_path):
    corpus = dict(ngram_size=5, repo_release_id="20200217", repo_corpus_id="eng-us", db_path_stub=str(tmp_path))
    d = tmp_path / "20200217" / "eng-us" / "5gram_files"
    raw, base = _db(d / "5grams.db"), _db(d / "5grams_pivoted.db")
    occ, traits = _db(d / "treatments/occfem/5grams_pivoted.db"), _db(d / "treatments/traits/5grams_pivoted.db")
    (d / "treatments/occfem/tuning/s1").mkdir(parents=True); (d / "treatments/occfem/tuning/s1/x").write_text("x")
    assert overwrite_risk("filter", dict(corpus, mode="restart")).path == base
    assert overwrite_risk("filter", dict(corpus, mode="restart", treatment="occfem")).path == occ
    assert overwrite_risk("filter", dict(corpus, mode="restart", treatment="traits")).path == traits
    assert overwrite_risk("filter", dict(corpus, mode="restart", treatment="new")) is None
    assert overwrite_risk("tune", dict(corpus, mode="restart", name="s1", treatment="occfem")).path == occ.parent / "tuning/s1"
    assert overwrite_risk("tune", dict(corpus, mode="restart", name="s1")) is None
    # the raw database is the one thing every treatment was made from, and the prompt says so
    r = overwrite_risk("acquire", dict(corpus, overwrite_db=True))
    assert r.path == raw and "which 2 treatments (occfem, traits) were filtered from" in r.what


# ------------------------------------------------------------ the settings file
def test_the_setting_reaches_the_stages_that_have_treatments(tmp_path):
    from lexichron.cli import STAGES, _resolve
    config = {"corpus": {"db_path_stub": str(tmp_path), "release": "20200217", "name": "eng-us", "ngram_size": 5,
                         "treatment": "occfem"},
              "measure": {"ensemble": "e1", "name": "m", "kind": "frequency", "words": ["a"]}}
    for stage in ("filter", "tune", "train", "measure"):
        assert build_call(_resolve(STAGES[stage][0]), config, stage)["treatment"] == "occfem"
    # Acquire is the corpus's, not a treatment's: run from a treatment's file it is refused, saying where it belongs
    with pytest.raises(ConfigError, match="Acquire is not part of a treatment"):
        build_call(_resolve(STAGES["acquire"][0]), config, "acquire")
    plain = {"corpus": {k: v for k, v in config["corpus"].items() if k != "treatment"}}
    assert "treatment" not in build_call(_resolve(STAGES["acquire"][0]), plain, "acquire")      # one raw database
    config["corpus"]["treatment"] = ""                                 # an emptied field is no treatment
    assert build_call(_resolve(STAGES["filter"][0]), config, "filter")["treatment"] is None
    config["corpus"]["treatment"] = "../elsewhere"
    with pytest.raises(ConfigError, match="corpus.treatment"):
        build_call(_resolve(STAGES["filter"][0]), config, "filter")


# ------------------------------------------------------------ the filter
core = pytest.importorskip("ngramprep.ngram_filter.filters.core_cy")
import fake_rocks  # noqa: E402
from ngramprep.common_db import api as dbapi  # noqa: E402
from lexichron.stages import filter as stage  # noqa: E402
from test_filter_stage import FakeLemmatizer, _packed, _raw_unigrams  # noqa: E402


@pytest.fixture
def rocks(monkeypatch):
    import ngramprep.ngram_filter.stopwords as sw
    import ngramprep.ngram_filter.lemmatizer as lm
    fake_rocks.reset()
    monkeypatch.setattr(dbapi, "rs", fake_rocks)
    monkeypatch.setattr(sw, "load_stopwords", lambda lang: ({"the", "of"}, lang))
    monkeypatch.setattr(lm, "CachedSpacyLemmatizer", lambda language=None, **kw: FakeLemmatizer())
    return fake_rocks


def test_two_treatments_of_one_raw_database_keep_their_own_output(rocks, tmp_path, capsys):
    stub = tmp_path / "corpora"
    plain = corpus_layout(stub, 1, "20200217", "eng")
    _raw_unigrams(str(plain.raw_db))
    run = lambda **kw: stage.filter_ngrams(1, "20200217", "eng", str(stub), workers=2, spool_dir=str(tmp_path), **kw)
    words = lambda layout: [l.split("\t")[0] for l in layout.vocabulary.read_text().splitlines()]
    a, b = (corpus_layout(stub, 1, "20200217", "eng", treatment=t) for t in ("a", "b"))
    out_a = run(treatment="a", output_vocabulary_top_n=2)
    assert Path(out_a) == a.processed_db and f"Treatment:    a ({a.dir})" in capsys.readouterr().out
    out_b = run(treatment="b", always_include=["the"])
    assert Path(out_b) == b.processed_db and out_a != out_b
    assert words(a) == ["cat", "woman"] and words(b) == ["the", "cat", "woman", "run"]
    assert set(fake_rocks.dump(out_a)) == {b"cat", b"woman", b"run"} and b"the" in fake_rocks.dump(out_b)
    # nothing was written where an untreated corpus keeps its files, and nothing is left of the work
    assert not plain.processed_db.exists() and not plain.vocabulary.exists()
    assert sorted(p.name for p in plain.dir.iterdir()) == ["1grams.db", "treatments"]
    assert list_treatments(plain.dir) == ["a", "b"]
    # a resume of one treatment does not see the other's settings as its own having changed
    assert Path(run(treatment="a", output_vocabulary_top_n=2, mode="resume")) == a.processed_db


def test_a_treatment_s_ngrams_want_its_own_vocabulary(rocks, tmp_path):
    stub = tmp_path / "corpora"
    one = corpus_layout(stub, 1, "20200217", "eng")
    _raw_unigrams(str(one.raw_db))
    stage.filter_ngrams(1, "20200217", "eng", str(stub), workers=2, spool_dir=str(tmp_path))      # the corpus's own
    assert one.vocabulary.is_file()
    two = corpus_layout(stub, 2, "20200217", "eng", treatment="occfem")
    db = fake_rocks.open(str(two.raw_db), mode="rw", create_if_missing=True)
    with db.write_batch() as wb:
        wb.put(b"cat_NOUN running_VERB", _packed((1990, 4, 2)))
    # the untreated vocabulary exists, and is not taken for this treatment's
    with pytest.raises(FileNotFoundError) as err:
        stage.filter_ngrams(2, "20200217", "eng", str(stub), workers=2, spool_dir=str(tmp_path), treatment="occfem")
    message = str(err.value)
    assert str(two.shared_vocabulary) in message and "under the same treatment (occfem)" in message
    assert "give its whitelist.txt in vocabulary" in message
    # naming a vocabulary made elsewhere is the user's to do, and works
    out = stage.filter_ngrams(2, "20200217", "eng", str(stub), workers=2, spool_dir=str(tmp_path), treatment="occfem",
                              vocabulary=str(one.vocabulary))
    assert Path(out) == two.training_db and two.training_db.parent == two.dir


# ------------------------------------------------------------ the UI
textual = pytest.importorskip("textual")
from textual.widgets import Input, Select  # noqa: E402
from lexichron.ui.app import LexichronApp  # noqa: E402


@pytest.fixture
def ui_state(tmp_path, monkeypatch):
    monkeypatch.setenv("LEXICHRON_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr("lexichron.ui.app.slurm_backend", lambda: None)


def test_new_treatment_on_the_corpus_bar_and_acquire_on_the_raw_corpus(tmp_path, ui_state):
    """The corpus bar's New treatment names one, writes its settings file and
    opens Filter. Acquire is the raw corpus's: pressed on a treatment it
    shows the corpus's own settings, and another stage goes back."""
    import yaml
    from textual.widgets import Button
    from lexichron.ui.app import NewTreatment
    root = tmp_path / "corpora"
    d = root / "20200217" / "eng" / "5gram_files"
    (d / "lexichron.yaml").parent.mkdir(parents=True)
    (d / "lexichron.yaml").write_text(yaml.safe_dump({
        "corpus": {"db_path_stub": str(root), "release": "20200217", "name": "eng", "ngram_size": 5},
        "acquire": {"workers": 7}}))

    async def new_treatment(app, pilot, name):
        app.query_one("#treatment-new", Button).press()
        await pilot.pause()
        assert isinstance(app.screen, NewTreatment)
        app.screen.query_one("#nt-name", Input).value = name
        app.screen.query_one("#nt-create", Button).press()
        await pilot.pause()

    async def scenario():
        app = LexichronApp(str(d / "lexichron.yaml"), stage="acquire")
        async with app.run_test(size=(150, 50)) as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            # nothing acquired yet: there is nothing to treat
            assert app.query_one("#treatment-new", Button).disabled
            _db(d / "5grams.db")
            app._refresh_corpus_state()
            assert not app.query_one("#treatment-new", Button).disabled
            # a name a directory cannot have is refused in the dialog
            await new_treatment(app, pilot, "occ fem")
            assert isinstance(app.screen, NewTreatment) and "names a directory" in str(app.screen.query_one("#nt-error").content)
            app.screen.query_one("#nt-name", Input).value = "occfem"
            app.screen.query_one("#nt-create", Button).press()
            await pilot.pause()
            t = d / "treatments" / "occfem"
            assert app.stage == "filter" and app.project_path == t / "lexichron.yaml"
            saved = yaml.safe_load((t / "lexichron.yaml").read_text())
            assert saved["corpus"]["treatment"] == "occfem" and "acquire" not in saved      # Acquire's are the corpus's
            assert "treatment='occfem'" in str(app.query_one("#call").content)
            # its Filter settings are its own
            app.query_one("#f-filter-min_len").value = "4"
            await pilot.pause()
            app.action_save()
            await pilot.pause()
            assert yaml.safe_load((t / "lexichron.yaml").read_text())["filter"]["min_len"] == 4
            # Acquire on a treatment: the raw corpus's settings, where they were saved
            app.query_one("#stage-btn-acquire", Button).press()
            await pilot.pause()
            assert app.stage == "acquire" and app.project_path == d / "lexichron.yaml"
            assert app.query_one("#f-acquire-workers").value == "7"
            assert "raw corpus" in str(app.query_one("#corpus-state").content)
            assert "the raw database of 1 treatment (occfem)" in str(app.query_one("#corpus-state").content)
            assert "treatment=" not in str(app.query_one("#call").content)
            # ... and any other stage goes back to the treatment
            app.query_one("#stage-btn-filter", Button).press()
            await pilot.pause()
            assert app.stage == "filter" and app.project_path == t / "lexichron.yaml"
            assert app.query_one("#f-filter-min_len").value == "4"
            # a second treatment made while one is in view starts as its copy
            await new_treatment(app, pilot, "traits")
            t2 = d / "treatments" / "traits"
            copy = yaml.safe_load((t2 / "lexichron.yaml").read_text())
            assert copy["corpus"]["treatment"] == "traits" and copy["filter"]["min_len"] == 4
            assert app.project_path == t2 / "lexichron.yaml"
            # the name of one that exists opens it, and writes nothing
            before = (t / "lexichron.yaml").read_text()
            await new_treatment(app, pilot, "occfem")
            assert app.project_path == t / "lexichron.yaml" and (t / "lexichron.yaml").read_text() == before
            # the bar lists the raw corpus and both treatments; picking one while on Acquire opens it on Filter
            app.query_one("#corpus-root", Input).value = str(root)
            await pilot.pause()
            sel = app.query_one("#corpus-select", Select)
            labels = [str(label) for label, _ in sel._options if _ is not Select.NULL]
            assert [l for l in labels if "eng" in l] == ["eng · 20200217 · 5-grams · raw corpus",
                                                         "eng · 20200217 · 5-grams · treatment occfem",
                                                         "eng · 20200217 · 5-grams · treatment traits"]
            sel.value = str(d)
            await pilot.pause()
            app.query_one("#stage-btn-acquire", Button).press()
            await pilot.pause()
            assert app.stage == "acquire" and app.project_path == d / "lexichron.yaml"
            sel.value = str(t2)
            await pilot.pause()
            assert app.stage == "filter" and app.project_path == t2 / "lexichron.yaml"
            # the corpus's own file still has Acquire's settings and no treatment
            own = yaml.safe_load((d / "lexichron.yaml").read_text())
            assert own["acquire"]["workers"] == 7 and "treatment" not in own["corpus"]
        assert getattr(app, "_exception", None) is None

    asyncio.run(scenario())
