"""The Filter form in parts: what is done to a token (Transform), what is
dropped (Exclude), the vocabulary written on the side, and the run."""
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


def test_every_filter_setting_on_the_form_has_a_part():
    section = stage_sections(_resolve(stage_entry("filter")), "filter")[1]
    shown = [f.name for f in section.fields if not f.advanced]
    named = [n for _, _, _, names in GROUPS_BY_STAGE["filter"] for n in names]
    assert sorted(named) == sorted(shown) and len(set(named)) == len(named)
    parts = {key: names for key, _, _, names in GROUPS_BY_STAGE["filter"]}
    # Always keep heads the rules it exempts from; the rule about what is left of an n-gram is last
    assert parts["exclude"][0] == "always_include" and parts["exclude"][-1] == "min_context_tokens"
    assert {"vocabulary", "no_vocabulary"} <= set(parts["exclude"])          # filtering against one is a rule
    assert parts["vocabulary"] == ["output_vocabulary", "output_vocabulary_top_n", "output_vocabulary_year_range"]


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


async def _open(path):
    app = LexichronApp(str(path), stage="filter")
    return app


def test_the_form_is_in_parts_and_shows_what_applies_to_the_corpus(tmp_path):
    root = tmp_path / "corpora"
    one = _corpus(root, 1, "1grams_processed.db")
    five = _corpus(root, 5, "5grams_pivoted.db")

    async def look(path):
        app = LexichronApp(str(path), stage="filter")
        async with app.run_test(size=(160, 60)) as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app.stage == "filter"
            box = app.query_one("#stage-filter")
            titles = [str(s.content) for s in box.query(".section")]
            order = [w.id[len("row-filter-"):] for w in box.query(".row") if (w.id or "").startswith("row-filter-")]
            seen = {key: _visible(app, f"#{wid}") for key, wid in (
                ("against", "row-filter-vocabulary"), ("none", "row-filter-no_vocabulary"),
                ("build", "group-filter-vocabulary"), ("size", "row-filter-output_vocabulary_top_n"),
                ("keep", "row-filter-always_include"), ("pivot", "row-filter-pivot"))}
            note = str(app.query_one("#group-filter-exclude .group-note", Static).content)
            assert getattr(app, "_exception", None) is None
            return titles, order, seen, note

    titles, order, seen, note = asyncio.run(look(one))
    assert titles == ["Transform", "Exclude", "Build vocabulary", "Output and run"]       # no bare "Filter" line
    assert order == ["lowercase", "lemmatize", "lemmatize_by_tag", "bin_size",
                     "always_include", "drop_stopwords", "alpha_only", "ascii_only", "min_len", "vocabulary",
                     "no_vocabulary", "min_context_tokens",
                     "output_vocabulary", "output_vocabulary_top_n", "output_vocabulary_year_range",
                     "pivot", "mode", "workers"]
    assert "exempt from the rules under it" in note
    # 1-grams build the vocabulary and are not filtered against one
    assert seen == {"against": False, "none": False, "build": True, "size": True, "keep": True, "pivot": True}
    # 5-grams are filtered against it and build none
    _, _, seen, _ = asyncio.run(look(five))
    assert seen == {"against": True, "none": True, "build": False, "size": False, "keep": True, "pivot": True}


def test_a_setting_that_was_asked_for_stays_in_view(tmp_path):
    """Hiding is for what does nothing. A file that filters 1-grams against a
    vocabulary, or has 5-grams write one, shows the setting it uses."""
    root = tmp_path / "corpora"
    vocab = tmp_path / "v.txt"
    vocab.write_text("cat\t1\n")
    one = _corpus(root, 1, "1grams_processed.db", settings={"filter": {"vocabulary": str(vocab)}})
    five = _corpus(root, 5, "5grams_pivoted.db", settings={"filter": {"output_vocabulary": True}})

    async def scenario():
        app = LexichronApp(str(one), stage="filter")
        async with app.run_test(size=(160, 60)) as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert _visible(app, "#row-filter-vocabulary") and _visible(app, "#row-filter-no_vocabulary")
        app = LexichronApp(str(five), stage="filter")
        async with app.run_test(size=(160, 60)) as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert _visible(app, "#group-filter-vocabulary")
            # set back to the default it does nothing here, and goes
            app.query_one("#f-filter-output_vocabulary", Select).value = Select.NULL
            await pilot.pause()
            await pilot.pause()
            assert not _visible(app, "#group-filter-vocabulary")

    asyncio.run(scenario())
