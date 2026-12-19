"""The Prepare form in parts: what is done to a token (Transform), the tokens
kept as written, what is dropped (Exclude, the frequency rule that makes the
vocabulary among it), and the run."""
import asyncio

import pytest
import yaml

textual = pytest.importorskip("textual")
from textual.widgets import Select, Static  # noqa: E402

from lexichron.cli import _resolve, stage_entry  # noqa: E402
from lexichron.ui.app import LexichronApp  # noqa: E402
from lexichron.ui.schema import GROUPS_BY_STAGE, stage_sections  # noqa: E402


@pytest.fixture(autouse=True)
def ui_state(tmp_path, monkeypatch):
    monkeypatch.setenv("LEXICHRON_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr("lexichron.ui.app.slurm_backend", lambda: None)


def test_every_prepare_setting_on_the_form_has_a_part():
    section = stage_sections(_resolve(stage_entry("prepare")), "prepare")[1]
    shown = [f.name for f in section.fields if not f.advanced]
    named = [n for _, _, _, names in GROUPS_BY_STAGE["prepare"] for n in names]
    assert sorted(named) == sorted(shown) and len(set(named)) == len(named)
    assert [key for key, _, _, _ in GROUPS_BY_STAGE["prepare"]] == ["transform", "keep", "exclude", "run"]
    parts = {key: names for key, _, _, names in GROUPS_BY_STAGE["prepare"]}
    assert parts["transform"][0] == "combine"                # sequences are joined before anything else
    assert parts["keep"] == ["keep"]                         # one list, exempt from the transforms and the rules
    # the frequency rule and the vocabulary are rules; the one about what is left of an n-gram is last
    assert {"vocabulary_size", "vocabulary_year_range", "vocabulary", "no_vocabulary"} <= set(parts["exclude"])
    assert parts["exclude"][-1] == "min_context_tokens"
    # the lists read from a file at run time are for the command line: Advanced, not in a part
    advanced = {f.name for f in section.fields if f.advanced}
    assert {"combine_file", "keep_file", "vocabulary_spell_check"} <= advanced


def _corpus(root, n, *made, settings=None):
    d = root / "20200217" / "eng" / f"{n}gram_files"
    for name in (f"{n}grams.db",) + made:
        (d / name).mkdir(parents=True, exist_ok=True)
        (d / name / "CURRENT").write_text("MANIFEST-000001\n")
    cfg = {"corpus": {"db_path_stub": str(root), "release": "20200217", "name": "eng", "ngram_size": n}}
    cfg.update(settings or {})
    (d / "lexichron.yaml").write_text(yaml.safe_dump(cfg))
    return d / "lexichron.yaml"


def _visible(app, wid):
    w = app.query_one(wid)
    return w.display and all(a.display for a in w.ancestors)


def test_the_form_is_in_parts_and_shows_what_applies_to_the_corpus(tmp_path):
    root = tmp_path / "corpora"
    one = _corpus(root, 1, "1grams_processed.db")
    five = _corpus(root, 5, "5grams_pivoted.db")

    async def look(path):
        app = LexichronApp(str(path), stage="prepare")
        async with app.run_test(size=(160, 60)) as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app.stage == "prepare"
            box = app.query_one("#stage-prepare")
            titles = [str(s.content) for s in box.query(".section")]
            order = [w.id[len("row-prepare-"):] for w in box.query(".row") if (w.id or "").startswith("row-prepare-")]
            seen = {key: _visible(app, f"#{wid}") for key, wid in (
                ("combine", "row-prepare-combine"),
                ("against", "row-prepare-vocabulary"), ("none", "row-prepare-no_vocabulary"),
                ("size", "row-prepare-vocabulary_size"), ("years", "row-prepare-vocabulary_year_range"),
                ("keep", "group-prepare-keep"), ("keep row", "row-prepare-keep"),
                ("pivot", "row-prepare-pivot"))}
            notes = {key: str(app.query_one(f"#group-prepare-{key} .group-note", Static).content)
                     for key in ("keep", "exclude")}
            assert getattr(app, "_exception", None) is None
            return titles, order, seen, notes

    titles, order, seen, notes = asyncio.run(look(one))
    assert titles == ["Transform", "Keep as written", "Exclude", "Output and run"]       # no bare "Prepare" line
    assert order == ["combine", "lowercase", "lemmatize", "lemmatize_by_tag", "lemma_table", "bin_size",
                     "keep",
                     "drop_stopwords", "alpha_only", "ascii_only", "min_len", "vocabulary_size",
                     "vocabulary_year_range", "vocabulary", "no_vocabulary", "min_context_tokens",
                     "pivot", "mode", "workers"]
    assert "no transform changes them and no rule excludes them" in notes["keep"]
    assert "what is left is the vocabulary" in notes["exclude"]
    # 1-grams are the vocabulary: the frequency rule and the list of tokens kept as written are theirs,
    # and there is nothing to combine and no vocabulary to hold them to
    assert seen == {"combine": False, "against": False, "none": False, "size": True, "years": True,
                    "keep": True, "keep row": True, "pivot": True}
    # 5-grams are held to it: sequences are combined, and the list and the frequency rule are the vocabulary's
    _, _, seen, _ = asyncio.run(look(five))
    assert seen == {"combine": True, "against": True, "none": True, "size": False, "years": False,
                    "keep": False, "keep row": False, "pivot": True}


def test_a_setting_that_was_asked_for_stays_in_view(tmp_path):
    """Hiding is for what does nothing. 5-grams held to a vocabulary of their
    own choosing, or to none, have a list of tokens to keep; a file that
    names one shows it."""
    root = tmp_path / "corpora"
    vocab = tmp_path / "v.txt"
    vocab.write_text("cat\n")

    async def keep_shown(settings):
        five = _corpus(root, 5, "5grams_pivoted.db", settings=settings)
        app = LexichronApp(str(five), stage="prepare")
        async with app.run_test(size=(160, 60)) as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert getattr(app, "_exception", None) is None
            assert not _visible(app, "#row-prepare-vocabulary_size")       # never a 5-gram's
            return _visible(app, "#group-prepare-keep")

    assert asyncio.run(keep_shown(None)) is False
    assert asyncio.run(keep_shown({"prepare": {"vocabulary": str(vocab)}})) is True
    assert asyncio.run(keep_shown({"prepare": {"no_vocabulary": True}})) is True
    assert asyncio.run(keep_shown({"prepare": {"keep": ["boys"]}})) is True
