"""The terminal UI with a Davies corpus (COHA): listed beside the n-gram
corpora, created from the New corpus dialog, its own Acquire form, and a
settings file that keeps what kind of corpus it describes."""
import asyncio

import pytest
import yaml

textual = pytest.importorskip("textual")

from textual.widgets import Button, Input, Select, Static  # noqa: E402

from lexichron.ui.app import LexichronApp, NewCorpus  # noqa: E402
from ui_pick import notice, options, pick, shown  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("LEXICHRON_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr("lexichron.ui.app.slurm_backend", lambda: None)


def _db(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "CURRENT").write_text("MANIFEST-000001\n")


def _clean(app):
    assert getattr(app, "_exception", None) is None, app._exception
    assert app.return_code in (None, 0), app.return_code


async def _settle(app, pilot):
    await pilot.pause()
    await app.workers.wait_for_complete()
    await pilot.pause()


def test_a_davies_corpus_is_listed_and_its_stages_follow_what_exists(tmp_path):
    """Tokens and sentences are two entries. The tokens offer Acquire and
    Prepare; the sentences need the tokens' vocabulary before Prepare, and the
    pivoted database before Tune and Train."""
    root = tmp_path / "corpora"
    tokens, sentences = root / "coha" / "token_files", root / "coha" / "sentence_files"
    _db(tokens / "tokens.db")
    _db(sentences / "sentences.db")
    (sentences / "lexichron.yaml").write_text(
        f"corpus:\n  source: davies\n  name: coha\n  db_path_stub: {root}\n"
        f"acquire:\n  source_dir: /data/COHA\n  ngram_type: untagged\n  genres: [fic, mag]\n"
        f"prepare:\n  min_len: 4\n")
    _db(root / "20200217" / "eng" / "5gram_files" / "5grams.db")

    async def scenario():
        app = LexichronApp(None)
        async with app.run_test(size=(160, 50)) as pilot:
            await _settle(app, pilot)
            app.query_one("#corpus-root", Input).value = str(root)
            await pilot.pause()
            assert options(app, "corpus") == ["COHA · Davies", "eng"]
            pick(app, sentences)
            await _settle(app, pilot)
            assert app.project_path == sentences / "lexichron.yaml"
            assert app.config["corpus"] == {"source": "davies", "name": "coha", "db_path_stub": str(root)}
            # the Acquire form is the Davies one, holding the file's acquire section
            assert app.query_one("#stage-acquire_davies").display and not app.query_one("#stage-acquire").display
            assert app.query_one("#f-acquire_davies-source_dir", Input).value == "/data/COHA"
            assert app.query_one("#f-acquire_davies-ngram_type", Select).value == "untagged"
            assert app.query_one("#f-acquire_davies-genres", Input).value == "fic, mag"
            assert app.query_one("#f-prepare-min_len", Input).value == "4"
            assert "your licensed" in str(app.query_one("#stage-desc", Static).content) or \
                "under licence" in str(app.query_one("#stage-desc", Static).content)
            # the resolved call is the Davies reader's
            call = str(app.query_one("#call").content)
            assert "acquire_davies(" in call and "source_dir='/data/COHA'" in call and "ngram_size" not in call
            # sentences are acquired but there is no vocabulary yet. Prepare is offered all the same, as
            # for n-grams: with No vocabulary the rules alone decide; the state line says which
            assert "COHA · Davies · sentences" in str(app.query_one("#corpus-line", Static).content)
            assert notice(app) == "Prepare asks for a treatment's name"       # the raw corpus: see test_corpus_picker
            assert not app.query_one("#stage-btn-prepare", Button).disabled
            assert app.query_one("#stage-btn-tune", Button).disabled
            # holding the text to a vocabulary that is not there is refused by the stage, which says what to do
            app._show_stage("prepare")
            await pilot.pause()
            app.query_one("#f-prepare-no_vocabulary").value = True
            await pilot.pause()
            assert "no_vocabulary=True" in str(app.query_one("#call").content)
            app.query_one("#f-prepare-no_vocabulary").value = False
            await pilot.pause()
            # the tokens: Prepare is live, the model stages point to the sentences
            pick(app, tokens)
            await _settle(app, pilot)
            assert app.config["corpus"] == {"source": "davies", "name": "coha", "unit": "tokens",
                                            "db_path_stub": str(root)}
            assert app.project_path == tokens / "lexichron.yaml"
            assert not app.query_one("#stage-btn-prepare", Button).disabled
            tune = app.query_one("#stage-btn-tune", Button)
            assert tune.disabled and "sentences" in tune.tooltip
            assert options(app, "treatment") == ["raw corpus", "New treatment…"]
            assert app.query_one("#f-acquire_davies-source_dir", Input).value == ""      # nothing carried over
            # once the tokens are prepared the sentences can be, and once pivoted, tuned
            _db(tokens / "tokens_processed.db")
            (tokens / "tokens_processed.db" / "vocabulary.txt").write_text("word\t1\n")
            _db(sentences / "sentences_pivoted.db")
            pick(app, sentences)
            await _settle(app, pilot)
            assert notice(app) == "" and options(app, "treatment")[0] == "(unnamed) · prepared"
            assert not app.query_one("#stage-btn-tune", Button).disabled
            assert app.query_one("#stage-btn-measure", Button).disabled
            # an n-gram corpus gets the n-gram Acquire form back
            pick(app, root / "20200217" / "eng" / "5gram_files")
            await _settle(app, pilot)
            assert app.query_one("#stage-acquire").display or app.stage != "acquire"
            app._show_stage("acquire")
            await pilot.pause()
            assert app.query_one("#stage-acquire").display and not app.query_one("#stage-acquire_davies").display
            assert app.config["corpus"] == {"db_path_stub": str(root), "release": "20200217", "name": "eng",
                                            "ngram_size": 5}
        _clean(app)

    asyncio.run(scenario())


def test_new_davies_corpus_and_its_settings_file(tmp_path):
    """The dialog asks what kind of corpus; a Davies corpus needs a name and
    whether it is the tokens or the sentences. What is saved says so, and
    has no release or n-gram size."""
    root = tmp_path / "corpora"
    root.mkdir()

    async def scenario():
        app = LexichronApp(None, "tune")
        async with app.run_test(size=(160, 50)) as pilot:
            await _settle(app, pilot)
            app.query_one("#corpus-root", Input).value = str(root)
            await pilot.pause()
            app._corpus_new_pressed()
            await pilot.pause()
            dialog = app.screen
            assert isinstance(dialog, NewCorpus)
            assert dialog.query_one("#new-row-size").display and not dialog.query_one("#new-row-unit").display
            dialog.query_one("#new-source", Select).value = "davies"
            await pilot.pause()
            assert not dialog.query_one("#new-row-size").display and not dialog.query_one("#new-row-release").display
            assert dialog.query_one("#new-row-unit").display
            assert dialog.query_one("#new-name", Select).value == "coha"            # the only one there is
            assert dialog.query_one("#new-unit", Select).value == "tokens"          # what is done first
            assert "read twice" in str(dialog.query_one("#new-note", Static).content)
            dialog._create()
            await _settle(app, pilot)
            assert not isinstance(app.screen, NewCorpus)
            assert app.stage == "acquire"
            assert app.config["corpus"] == {"source": "davies", "name": "coha", "unit": "tokens",
                                            "db_path_stub": str(root)}
            assert app.project_path == root / "coha" / "token_files" / "lexichron.yaml"
            assert app.query_one("#stage-acquire_davies").display
            assert app.query_one("#stage-btn-prepare", Button).disabled
            assert "COHA · Davies · tokens" in str(app.query_one("#corpus-line", Static).content)
            assert shown(app) == {"corpus": "COHA · Davies", "release": None, "size": "tokens", "treatment": ".raw"}
            # fill in the Acquire form and save
            app.query_one("#f-acquire_davies-source_dir", Input).value = "/data/english-corpora/COHA"
            app.query_one("#f-acquire_davies-workers", Input).value = "20"
            await pilot.pause()
            call = str(app.query_one("#call").content)
            assert "unit='tokens'" in call and "source='davies'" in call
            app.action_save()
            await _settle(app, pilot)
        _clean(app)

    asyncio.run(scenario())
    saved = yaml.safe_load((root / "coha" / "token_files" / "lexichron.yaml").read_text())
    assert saved["corpus"] == {"source": "davies", "name": "coha", "unit": "tokens", "db_path_stub": str(root)}
    # the stage being edited is written in full, its defaults included
    assert saved["acquire"] == {"source_dir": "/data/english-corpora/COHA", "workers": 20,
                                "ngram_type": "tagged", "overwrite_db": False}
    # and it runs from the command line as saved
    from lexichron.cli import _resolve, stage_entry
    from lexichron.config import build_call, corpus_source, load_project
    cfg = load_project(root / "coha" / "token_files" / "lexichron.yaml")
    call = build_call(_resolve(stage_entry("acquire", corpus_source(cfg))), cfg, "acquire")
    assert call["unit"] == "tokens" and call["repo_corpus_id"] == "coha" and call["workers"] == 20


def test_davies_form_fields_have_labels_and_help():
    from lexichron.cli import _resolve, stage_entry
    from lexichron.ui.schema import stage_sections
    corpus, sec = stage_sections(_resolve(stage_entry("acquire", "davies")), "acquire_davies")
    assert [f.name for f in corpus.fields] == ["source", "name", "unit", "db_path_stub"]
    names = [f.name for f in sec.fields]
    assert names[:6] == ["source_dir", "ngram_type", "genres", "file_range", "overwrite_db", "workers"]
    by = {f.name: f for f in sec.fields}
    assert by["ngram_type"].choices == ["tagged", "untagged"] and by["ngram_type"].title == "Edition"
    assert by["source_dir"].title == "Corpus files" and by["source_dir"].kind == "path" and by["source_dir"].required
    assert by["max_unit_tokens"].advanced and all(f.help for f in sec.fields)
    assert {f.name: f.title for f in corpus.fields}["unit"] == "Records"


def test_prepare_s_blank_fields_say_what_they_default_to_for_the_corpus(tmp_path):
    """Pivot by year and Min real tokens default by what the records are,
    and the frequency rule belongs to single tokens. A Davies corpus's
    tokens are prepared into the vocabulary (as 1-grams are) and nothing is
    pivoted; its sentences, and 5-grams, are held to it and pivoted. The
    stage decides; the form shows it."""
    root = tmp_path / "corpora"
    for unit in ("token", "sentence"):
        _db(root / "coha" / f"{unit}_files" / f"{unit}s.db")
    _db(root / "20200217" / "eng" / "1gram_files" / "1grams.db")
    _db(root / "20200217" / "eng" / "5gram_files" / "5grams.db")
    seen = {}

    def applies(app, key):
        return not app.query_one(f"#row-prepare-{key}").has_class("not-applicable")

    async def scenario():
        app = LexichronApp(None, "prepare")
        async with app.run_test(size=(160, 50)) as pilot:
            await _settle(app, pilot)
            assert app.query_one("#f-prepare-pivot", Select).prompt == "(default)"   # no corpus yet
            assert applies(app, "vocabulary_size") and applies(app, "combine")       # nothing is ruled out yet
            app.query_one("#corpus-root", Input).value = str(root)
            await pilot.pause()
            for label, where in (("tokens", root / "coha" / "token_files"),
                                 ("sentences", root / "coha" / "sentence_files"),
                                 ("1-grams", root / "20200217" / "eng" / "1gram_files"),
                                 ("5-grams", root / "20200217" / "eng" / "5gram_files")):
                pick(app, where)
                await _settle(app, pilot)
                app._show_stage("prepare")
                await pilot.pause()
                app._refresh_preview()
                await pilot.pause()
                seen[label] = (app.query_one("#f-prepare-pivot", Select).prompt,
                               app.query_one("#f-prepare-min_context_tokens", Input).placeholder,
                               applies(app, "vocabulary_size"), applies(app, "vocabulary_year_range"),
                               applies(app, "combine"), applies(app, "vocabulary"), applies(app, "no_vocabulary"),
                               not app.query_one("#group-prepare-keep").has_class("not-applicable"))
                assert app.query_one("#f-prepare-pivot", Select).value is Select.NULL   # still blank
                assert app.query_one("#f-prepare-vocabulary_size", Input).value == "30000"
        _clean(app)

    asyncio.run(scenario())
    # prompts; then the frequency rule's two settings, sequences, the vocabulary's two, the kept list
    single = ("(default: no)", "(default: 1)", True, True, False, False, False, True)
    text = ("(default: yes)", "(default: 2)", False, False, True, True, True, False)
    assert seen == {"tokens": single, "sentences": text, "1-grams": single, "5-grams": text}
    # and that is what the stage does with a blank
    from lexichron.safeguards import overwrite_target
    kw = {"source": "davies", "repo_corpus_id": "coha", "db_path_stub": str(root), "mode": "restart", "unit": "tokens"}
    assert overwrite_target("prepare", kw).name == "tokens_processed.db"


def test_what_a_run_writes_appears_in_inspect_and_opens_the_next_stage(tmp_path):
    """The corpus is open while Prepare runs. When the vocabulary is written
    it joins Inspect's list, the choice made there is kept, and the state
    line follows, without the corpus being chosen again."""
    root = tmp_path / "corpora"
    tokens = root / "coha" / "token_files"
    _db(tokens / "tokens.db")

    async def scenario():
        app = LexichronApp(None)
        async with app.run_test(size=(160, 50)) as pilot:
            await _settle(app, pilot)
            app.query_one("#corpus-root", Input).value = str(root)
            await pilot.pause()
            pick(app, tokens)
            await _settle(app, pilot)
            listed = app.query_one("#inspect-db", Select)
            assert [label for label, _ in listed._options if label] == ["tokens.db"]
            listed.value = str(tokens / "tokens.db")
            await pilot.pause()
            assert options(app, "treatment")[0] == "raw corpus"
            # the prepare run finishes
            _db(tokens / "tokens_processed.db")
            (tokens / "tokens_processed.db" / "vocabulary.txt").write_text("word\t1\n")
            app._apply_status(app._collect_status())          # what the 5-second refresh does
            await pilot.pause()
            assert [label for label, _ in listed._options if label] == [
                "tokens.db", "tokens_processed.db", "tokens_processed.db/vocabulary.txt"]
            assert listed.value == str(tokens / "tokens.db")                        # the choice is kept
            assert options(app, "treatment")[0] == "(unnamed) · prepared"       # the dropdown follows the run
            # nothing changed: the list is left alone
            before = app._inspect_listed
            app._apply_status(app._collect_status())
            assert app._inspect_listed is before
        _clean(app)

    asyncio.run(scenario())


def test_a_half_filled_range_is_named_with_its_stage(tmp_path):
    """Every range on every stage's form is read when settings are saved or
    submitted. One with only one end filled is refused, and the message
    names it and its stage (it said "file range" whichever it was)."""
    from lexichron.config import ConfigError
    from lexichron.ui.app import _range_from_widgets
    assert _range_from_widgets(" ", "") is None and _range_from_widgets("1968", "2019") == [1968, 2019]
    with pytest.raises(ConfigError, match="^File range: fill in both"):
        _range_from_widgets("3", "")
    root = tmp_path / "corpora"
    _db(root / "coha" / "token_files" / "tokens.db")

    async def scenario():
        app = LexichronApp(None, "prepare")
        async with app.run_test(size=(160, 50)) as pilot:
            await _settle(app, pilot)
            app.query_one("#corpus-root", Input).value = str(root)
            await pilot.pause()
            pick(app, root / "coha" / "token_files")
            await _settle(app, pilot)
            app.query_one("#f-prepare-vocabulary_year_range", Input).value = "1968"
            await pilot.pause()
            with pytest.raises(ConfigError, match="^Prepare, Vocabulary years: fill in both"):
                app._collect()
            assert "Prepare, Vocabulary years" in str(app.query_one("#status", Static).content)
            app.query_one("#f-prepare-vocabulary_year_range-end", Input).value = "2009"
            await pilot.pause()
            assert app._collect()["prepare"]["vocabulary_year_range"] == [1968, 2009]
        _clean(app)

    asyncio.run(scenario())


def test_submit_offers_davies_sized_resources_and_says_why(tmp_path):
    """A Davies corpus is gigabytes, not terabytes: the Submit tab starts
    from its own defaults per stage and unit, and says how to size the job
    (for acquire, from the archives the source directory holds)."""
    root = tmp_path / "corpora"
    _db(root / "coha" / "token_files" / "tokens.db")
    # Prepare works on a treatment of the tokens; Acquire on the corpus itself
    treated = root / "coha" / "token_files" / "treatments" / "proj"
    treated.mkdir(parents=True)
    (treated / "lexichron.yaml").write_text(yaml.safe_dump({"corpus": {
        "source": "davies", "name": "coha", "unit": "tokens", "db_path_stub": str(root), "treatment": "proj"}}))
    src = tmp_path / "COHA"
    (src / "wlp").mkdir(parents=True)
    for i in range(3):
        (src / "wlp" / f"wlp_{1990 + 10 * i}s.zip").write_bytes(b"")

    async def scenario():
        app = LexichronApp(None, "prepare")
        async with app.run_test(size=(160, 50)) as pilot:
            await _settle(app, pilot)
            app.query_one("#corpus-root", Input).value = str(root)
            await pilot.pause()
            pick(app, treated)
            await _settle(app, pilot)
            assert app.stage == "prepare"
            cpus, mem, time = (app.query_one(f"#f-slurm-{k}", Input) for k in ("cpus", "mem", "time"))
            assert (cpus.value, mem.value, time.value) == ("10", "8G", "00:30:00")
            assert "Davies tokens" in str(app.query_one("#submit-sources", Static).content)
            assert "preparing COHA's tokens took 30 seconds" in str(app.query_one("#submit-guide", Static).content)
            app.select_stage("acquire")                  # the raw corpus's: its settings, not the treatment's
            await _settle(app, pilot)
            assert app.project_path == root / "coha" / "token_files" / "lexichron.yaml"
            app.query_one("#f-acquire_davies-source_dir", Input).value = str(src)
            await _settle(app, pilot)
            app._show_stage("acquire")                   # the guide is worked out when a stage is shown
            await _settle(app, pilot)
            assert (cpus.value, mem.value) == ("20", "12G")
            assert "3 archives, so CPUs past 3 sit idle" in str(app.query_one("#submit-guide", Static).content)
            assert "memory" not in str(app.query_one("#submit-memory", Static).content).lower() or \
                "Slurm would kill it" not in str(app.query_one("#submit-memory", Static).content)
        _clean(app)

    asyncio.run(scenario())
