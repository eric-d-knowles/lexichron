"""The UI's corpus bar: a dropdown for each part of a corpus's identity, and
the rule that every stage after Acquire works on a named treatment."""
import asyncio
from pathlib import Path

import pytest
import yaml

textual = pytest.importorskip("textual")
from textual.widgets import Button, Input, Select, Static  # noqa: E402

from lexichron.ui.app import (LexichronApp, NewTreatment, PICK_NEW, PICK_RAW, default_treatment,  # noqa: E402
                              has_own_output)
from lexichron.corpora import corpus_info  # noqa: E402
from ui_pick import choose, notice, options, shown  # noqa: E402


@pytest.fixture(autouse=True)
def ui_state(tmp_path, monkeypatch):
    monkeypatch.setenv("LEXICHRON_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr("lexichron.ui.app.slurm_backend", lambda: None)


def _db(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "CURRENT").write_text("MANIFEST-000001\n")
    return path


def _treatment(corpus_dir: Path, name: str, *made: str) -> Path:
    t = corpus_dir / "treatments" / name
    t.mkdir(parents=True)
    ident = {"release": corpus_dir.parent.parent.name, "name": corpus_dir.parent.name,
             "ngram_size": int(corpus_dir.name[0]), "db_path_stub": str(corpus_dir.parents[2]), "treatment": name}
    (t / "lexichron.yaml").write_text(yaml.safe_dump({"corpus": ident}))
    for db in made:
        _db(t / db)
    return t


async def _settle(app, pilot):
    await pilot.pause()
    await app.workers.wait_for_complete()
    await pilot.pause()


def _clean(app):
    assert getattr(app, "_exception", None) is None, app._exception
    assert app.return_code in (None, 0), app.return_code


@pytest.fixture
def corpora(tmp_path):
    """eng as 1-grams and 5-grams with treatments, eng-gb acquired only,
    eng-us prepared without a treatment, COHA's tokens, and a directory
    named like a release lexichron does not read."""
    root = tmp_path / "corpora"
    one, five = root / "20200217" / "eng" / "1gram_files", root / "20200217" / "eng" / "5gram_files"
    _db(one / "1grams.db")
    _db(five / "5grams.db")
    _treatment(one, "occfem", "1grams_processed.db")
    _treatment(five, "occfem", "5grams_pivoted.db")
    _treatment(five, "traits")
    _db(root / "20120701" / "eng" / "5gram_files" / "5grams.db")
    _db(root / "20200217" / "eng-gb" / "5gram_files" / "5grams.db")
    old = root / "20200217" / "eng-us" / "5gram_files"
    _db(old / "5grams.db")
    _db(old / "5grams_pivoted.db")
    _db(root / "coha" / "token_files" / "tokens.db")
    return root


def test_which_treatment_a_change_of_corpus_opens():
    # the one in view, where the other corpus has it too
    assert default_treatment(["occfem", "traits"], False, "traits") == "traits"
    # not there: the corpus's own entry (Prepare then offers the name), never another treatment
    assert default_treatment(["occfem"], False, "traits") is None
    assert default_treatment(["occfem"], True, "traits") is None
    # none in view: a corpus's only treatment, unless it has unnamed files of its own or several to choose from
    assert default_treatment(["occfem"], False, None) == "occfem"
    assert default_treatment(["occfem"], True, None) is None
    assert default_treatment(["occfem", "traits"], False, None) is None
    assert default_treatment([], False, None) is None


def test_each_part_of_a_corpus_is_a_dropdown_of_what_exists(corpora):
    root = corpora
    eng = root / "20200217" / "eng"

    async def scenario():
        app = LexichronApp(None)
        async with app.run_test(size=(160, 50)) as pilot:
            await _settle(app, pilot)
            app.query_one("#corpus-root", Input).value = str(root)
            await _settle(app, pilot)
            # nothing chosen: the corpora there, and nothing further to choose from yet
            assert options(app, "corpus") == ["COHA · Davies", "eng", "eng-gb", "eng-us"]
            assert shown(app) == {"corpus": None, "release": None, "size": None, "treatment": None}
            assert notice(app).startswith("No corpus chosen")
            assert not app.query_one("#pick-release", Select).display

            # a corpus: its smallest n-grams, and its only treatment there. The release is text: there is
            # one (the other directory is not a release the form can hold), so nothing to choose
            choose(app, "corpus", "ngrams:eng")
            await _settle(app, pilot)
            assert shown(app) == {"corpus": "ngrams:eng", "release": "20200217", "size": "1", "treatment": "occfem"}
            assert not app.query_one("#pick-release", Select).display
            assert options(app, "size") == ["1-grams", "5-grams"]
            assert options(app, "treatment") == ["raw corpus", "occfem · prepared", "New treatment…"]
            assert app.project_path == eng / "1gram_files" / "treatments" / "occfem" / "lexichron.yaml"
            assert app.stage == "prepare"                               # a treatment begins at Prepare

            # another size keeps the treatment: its 1-grams and its 5-grams are one choice apart
            choose(app, "size", "5")
            await _settle(app, pilot)
            assert shown(app)["size"] == "5" and shown(app)["treatment"] == "occfem"
            assert app.project_path == eng / "5gram_files" / "treatments" / "occfem" / "lexichron.yaml"
            assert notice(app) == ""                     # nothing in the way: the box says nothing
            assert not app.query("#corpus-state")        # and has no third row
            assert options(app, "treatment") == ["raw corpus", "occfem · prepared", "traits · not prepared",
                                                 "New treatment…"]
            assert app.stage == "prepare"
            choose(app, "treatment", "traits")
            await _settle(app, pilot)
            assert app.project_path == eng / "5gram_files" / "treatments" / "traits" / "lexichron.yaml"
            assert "treatment='traits'" in str(app.query_one("#call").content)
            # not prepared, and its 1-grams were never prepared under this name: said before Prepare is run
            assert notice(app) == "No vocabulary yet: prepare the 1-grams as treatment traits first, or set No vocabulary"

            # the 1-grams have no such treatment: the raw corpus, on Acquire, and Prepare offers the name
            choose(app, "size", "1")
            await _settle(app, pilot)
            assert shown(app)["treatment"] == PICK_RAW and app.stage == "acquire"
            assert app.project_path == eng / "1gram_files" / "lexichron.yaml"
            assert "treatment=" not in str(app.query_one("#call").content)
            app.query_one("#stage-btn-prepare", Button).press()
            await _settle(app, pilot)
            assert isinstance(app.screen, NewTreatment)
            assert app.screen.query_one("#nt-name", Input).value == "traits"
            assert "Prepare works on a treatment of eng · 20200217 · 1-grams" in str(
                app.screen.query_one("#nt-title", Static).content)
            app.screen.query_one("#nt-create", Button).press()
            await _settle(app, pilot)
            made = eng / "1gram_files" / "treatments" / "traits" / "lexichron.yaml"
            assert app.project_path == made and made.is_file() and app.stage == "prepare"
            assert yaml.safe_load(made.read_text())["corpus"]["treatment"] == "traits"
            assert shown(app)["treatment"] == "traits"
            assert options(app, "treatment") == ["raw corpus", "occfem · prepared", "traits · not prepared",
                                                 "New treatment…"]

            # a corpus with 5-grams only and nothing prepared: a part with one value is text
            choose(app, "corpus", "ngrams:eng-gb")
            await _settle(app, pilot)
            assert shown(app) == {"corpus": "ngrams:eng-gb", "release": "20200217", "size": "5-grams",
                                  "treatment": PICK_RAW}
            assert not app.query_one("#pick-size", Select).display
            assert app.stage == "acquire"
            assert notice(app) == "Prepare asks for a treatment's name"

            # a corpus prepared without a treatment is listed as unnamed, and works as it did
            choose(app, "corpus", "ngrams:eng-us")
            await _settle(app, pilot)
            assert shown(app) == {"corpus": "ngrams:eng-us", "release": "20200217", "size": "5-grams",
                                  "treatment": PICK_RAW}
            assert options(app, "treatment") == ["(unnamed) · prepared", "New treatment…"]
            app.query_one("#stage-btn-tune", Button).press()
            await _settle(app, pilot)
            assert app.stage == "tune" and not isinstance(app.screen, NewTreatment)
            assert app.project_path == root / "20200217" / "eng-us" / "5gram_files" / "lexichron.yaml"

            # a Davies corpus has no release, and tokens or sentences where n-grams have a size
            choose(app, "corpus", "davies:coha")
            await _settle(app, pilot)
            assert shown(app) == {"corpus": "davies:coha", "release": None, "size": "tokens", "treatment": PICK_RAW}
            assert not app.query_one("#pick-release", Select).display
            assert not app.query_one("#pick-release-text", Static).display
            assert app.config["corpus"]["source"] == "davies" and app.stage == "acquire"
        _clean(app)

    asyncio.run(scenario())


def test_the_stages_after_acquire_ask_for_a_treatment_on_the_raw_corpus(tmp_path):
    root = tmp_path / "corpora"
    d = root / "20200217" / "eng" / "5gram_files"
    _db(d / "5grams.db")
    (d / "lexichron.yaml").write_text(yaml.safe_dump({
        "corpus": {"db_path_stub": str(root), "release": "20200217", "name": "eng", "ngram_size": 5},
        "acquire": {"workers": 7}, "prepare": {"min_len": 4}}))
    assert not has_own_output(corpus_info(str(root), "20200217", "eng", 5))

    async def answer(app, pilot, *, name="", existing=None):
        assert isinstance(app.screen, NewTreatment)
        if existing:
            app.screen.query_one("#nt-existing", Select).value = existing
        app.screen.query_one("#nt-name", Input).value = name
        app.screen.query_one("#nt-create", Button).press()
        await _settle(app, pilot)

    async def scenario():
        # opened on Prepare, as `lexichron ui lexichron.yaml --stage prepare` does: the raw corpus is Acquire's
        app = LexichronApp(str(d / "lexichron.yaml"), stage="prepare")
        async with app.run_test(size=(160, 50)) as pilot:
            await _settle(app, pilot)
            assert app.stage == "acquire"
            assert options(app, "treatment") == ["raw corpus", "New treatment…"]
            tune = app.query_one("#stage-btn-tune", Button)
            assert tune.disabled and "run Prepare first" in tune.tooltip          # no treatment could be tuned yet
            prep = app.query_one("#stage-btn-prepare", Button)
            assert not prep.disabled and "asks for a name" in prep.tooltip
            # Prepare asks; with no treatments there is nothing to choose from, and no name is no answer
            prep.press()
            await _settle(app, pilot)
            assert isinstance(app.screen, NewTreatment) and not app.screen.query("#nt-existing")
            await answer(app, pilot)
            assert isinstance(app.screen, NewTreatment)
            assert "Give the treatment a name" in str(app.screen.query_one("#nt-error", Static).content)
            # cancelling leaves the raw corpus on Acquire, and nothing written
            app.screen.query_one("#nt-cancel", Button).press()
            await _settle(app, pilot)
            assert app.stage == "acquire" and not (d / "treatments").exists()
            prep.press()
            await _settle(app, pilot)
            await answer(app, pilot, name="occfem")
            t = d / "treatments" / "occfem"
            assert app.stage == "prepare" and app.project_path == t / "lexichron.yaml"
            saved = yaml.safe_load((t / "lexichron.yaml").read_text())
            # the corpus's own file had Prepare settings: the treatment starts from them, without Acquire's
            assert saved["corpus"]["treatment"] == "occfem" and saved["prepare"]["min_len"] == 4
            assert "acquire" not in saved

            # back on the raw corpus the later stages are live, and ask which treatment
            _db(t / "5grams_pivoted.db")
            choose(app, "treatment", PICK_RAW)
            await _settle(app, pilot)
            assert app.stage == "acquire" and app.project_path == d / "lexichron.yaml"
            assert options(app, "treatment") == ["raw corpus", "occfem · prepared", "New treatment…"]
            assert not tune.disabled and "asks which" in tune.tooltip
            tune.press()
            await _settle(app, pilot)
            assert [str(label) for label, v in app.screen.query_one("#nt-existing", Select)._options
                    if v is not Select.NULL] == ["occfem"]
            await answer(app, pilot)                                   # neither chosen nor named
            assert "Choose a treatment or give a new one a name" in str(app.screen.query_one("#nt-error", Static).content)
            await answer(app, pilot, existing="occfem")
            assert app.stage == "tune" and app.project_path == t / "lexichron.yaml"

            # New treatment… in the dropdown: a dialog, and the dropdown goes on showing what is in view
            choose(app, "treatment", PICK_NEW)
            await _settle(app, pilot)
            assert isinstance(app.screen, NewTreatment)
            assert "New treatment of eng · 20200217 · 5-grams" in str(app.screen.query_one("#nt-title", Static).content)
            app.screen.query_one("#nt-cancel", Button).press()
            await _settle(app, pilot)
            assert shown(app)["treatment"] == "occfem" and app.project_path == t / "lexichron.yaml"
            choose(app, "treatment", PICK_NEW)
            await _settle(app, pilot)
            await answer(app, pilot, name="traits")
            assert app.project_path == d / "treatments" / "traits" / "lexichron.yaml" and app.stage == "prepare"
            assert shown(app)["treatment"] == "traits"
            # the corpus's own file is as it was
            own = yaml.safe_load((d / "lexichron.yaml").read_text())
            assert own["acquire"]["workers"] == 7 and "treatment" not in own["corpus"]
        _clean(app)

    asyncio.run(scenario())


def test_run_and_submit_ask_too(tmp_path):
    """The form can be on a later stage of a raw corpus (the database
    arrived while it was open): Run, Write and Submit do not go ahead."""
    root = tmp_path / "corpora"
    d = root / "20200217" / "eng" / "5gram_files"
    d.mkdir(parents=True)
    (d / "lexichron.yaml").write_text(yaml.safe_dump({
        "corpus": {"db_path_stub": str(root), "release": "20200217", "name": "eng", "ngram_size": 5}}))

    async def scenario():
        app = LexichronApp(str(d / "lexichron.yaml"), stage="prepare")
        async with app.run_test(size=(160, 50)) as pilot:
            await _settle(app, pilot)
            assert app.stage == "prepare"                 # nothing acquired: there is no raw corpus to treat yet
            _db(d / "5grams.db")
            for button in ("#run", "#write-sbatch", "#submit"):
                app.query_one(button, Button).press()
                await _settle(app, pilot)
                assert isinstance(app.screen, NewTreatment), button
                app.screen.query_one("#nt-cancel", Button).press()
                await _settle(app, pilot)
            assert app.proc is None and not list(d.glob("*.sbatch"))
        _clean(app)

    asyncio.run(scenario())


def test_a_treatments_file_opens_on_prepare(tmp_path):
    """`lexichron ui <a treatment's lexichron.yaml>` starts on Acquire by
    default, and Acquire is the raw corpus's: the treatment opens on Prepare."""
    root = tmp_path / "corpora"
    d = root / "20200217" / "eng" / "5gram_files"
    _db(d / "5grams.db")
    t = _treatment(d, "occfem")

    async def scenario():
        app = LexichronApp(str(t / "lexichron.yaml"))
        async with app.run_test(size=(160, 50)) as pilot:
            await _settle(app, pilot)
            assert app.stage == "prepare" and app.project_path == t / "lexichron.yaml"
            assert shown(app) == {"corpus": "eng", "release": "20200217", "size": "5-grams", "treatment": "occfem"}
        _clean(app)

    asyncio.run(scenario())


def test_tab_accepts_the_suggested_directory(tmp_path, monkeypatch):
    """An empty directory field offers the usual place under the user's
    scratch directory, and Tab puts it in the field. With something typed,
    or nothing to offer, Tab goes to the next field as it always did."""
    from lexichron.ui.app import NewCorpus, SuggestInput, suggested_root
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("SCRATCH", str(scratch))
    assert suggested_root() == f"{scratch}/NLP_corpora/Google_Books"

    async def scenario():
        app = LexichronApp(None)
        async with app.run_test(size=(160, 50)) as pilot:
            await _settle(app, pilot)
            root = app.query_one("#corpus-root", SuggestInput)
            assert root.value == "" and root.placeholder == f"{scratch}/NLP_corpora/Google_Books  (Tab to accept)"
            root.focus()
            await pilot.pause()
            await pilot.press("tab")
            await _settle(app, pilot)
            assert root.value == f"{scratch}/NLP_corpora/Google_Books" and app.focused is root
            await pilot.press("tab")                     # filled in: Tab moves on
            await pilot.pause()
            assert app.focused is not root and root.value == f"{scratch}/NLP_corpora/Google_Books"
            # the New corpus dialog offers the place for the kind of corpus
            root.value = ""
            await pilot.pause()
            app._corpus_new_pressed()
            await _settle(app, pilot)
            assert isinstance(app.screen, NewCorpus)
            new = app.screen.query_one("#new-root", SuggestInput)
            app.screen.query_one("#new-source", Select).value = "davies"
            await pilot.pause()
            new.focus()
            await pilot.pause()
            await pilot.press("tab")
            await pilot.pause()
            assert new.value == f"{scratch}/NLP_corpora/Davies"
        _clean(app)

    asyncio.run(scenario())

    # no scratch directory: the hint stays a hint, and Tab is only Tab
    monkeypatch.delenv("SCRATCH")
    monkeypatch.setenv("USER", "nobody-here")
    assert suggested_root() is None

    async def without():
        app = LexichronApp(None)
        async with app.run_test(size=(160, 50)) as pilot:
            await _settle(app, pilot)
            root = app.query_one("#corpus-root", SuggestInput)
            assert "<you>" in root.placeholder
            root.focus()
            await pilot.pause()
            await pilot.press("tab")
            await pilot.pause()
            assert root.value == "" and app.focused is not root
        _clean(app)

    asyncio.run(without())
