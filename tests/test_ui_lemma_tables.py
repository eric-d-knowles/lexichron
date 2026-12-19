"""The UI's lemma-table dialog: what it starts from, what it refuses, and that it makes a table."""
import asyncio
import gzip
import json

import pytest

textual = pytest.importorskip("textual")

from textual.widgets import Button, Input, Select, Static  # noqa: E402

from lexichron.lemma_table import load_table  # noqa: E402
from lexichron.ui.app import LemmaTables, LexichronApp  # noqa: E402
from test_lemma_table import SPANISH  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def test_the_dialog_makes_a_table(tmp_path):
    root = tmp_path / "corpora"
    held = root / "lemma_tables" / "sources"
    held.mkdir(parents=True)
    extract = held / "kaikki.org-dictionary-Spanish.jsonl.gz"          # already downloaded: nothing is fetched
    with gzip.open(extract, "wt", encoding="utf-8") as out:
        for entry in SPANISH:
            out.write(json.dumps(entry, ensure_ascii=False) + "\n")
    (held / (extract.name + ".json")).write_text(json.dumps({"url": "x", "bytes": 1, "sha256": "0" * 64}))

    async def scenario():
        app = LexichronApp(None, "acquire")
        async with app.run_test(size=(160, 60)) as pilot:
            await pilot.pause()
            app.query_one("#corpus-root", Input).value = str(root)
            await pilot.pause()
            app._lemma_tables_pressed()
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LemmaTables)
            assert screen.query_one("#lt-directory", Input).value == str(root / "lemma_tables")
            assert "No tables" in str(screen.query_one("#lt-held", Static).content)
            screen._make()                                               # no language yet
            await pilot.pause()
            assert "Choose the language" in str(screen.query_one("#lt-status", Static).content)
            said = lambda key: [str(label) for label, _ in screen.query_one(f"#lt-{key}", Select)._options]
            assert said("comparatives") == ["fold: better goes under good", "keep: better is its own lemma"]
            screen.query_one("#lt-participles", Select).value = "verb"
            screen.query_one("#lt-language", Select).value = "es"
            screen.query_one("#lt-frequencies", Input).value = str(tmp_path / "missing.db")
            await pilot.pause()
            assert said("comparatives")[0] == "fold: mejor goes under bueno"         # the language's own words
            assert said("gendered_nouns")[1] == "merge: muchacha goes under muchacho"
            assert "mujeres NOUN mujer" in str(screen.query_one("#lt-note", Static).content)
            assert screen.query_one("#lt-participles", Select).value == "verb"       # what was chosen stays chosen
            screen.query_one("#lt-participles", Select).value = "adjective"
            assert screen.settings() is None and "No database" in str(screen.query_one("#lt-status", Static).content)
            screen.query_one("#lt-frequencies", Input).value = ""
            screen.query_one("#lt-name", Input).value = "es-merged"
            screen.query_one("#lt-gendered_nouns", Select).value = "merge"
            await pilot.pause()
            assert screen.settings() == {
                "language": "es", "directory": str(root / "lemma_tables"), "name": "es-merged", "frequencies": None,
                "additions": None, "refresh": False, "comparatives": "fold", "gendered_nouns": "merge",
                "participles": "adjective"}
            screen._make()
            await app.workers.wait_for_complete()
            await pilot.pause()
            status = str(screen.query_one("#lt-status", Static).content)
            assert status.startswith("Wrote") and not screen.building
            assert not screen.query_one("#lt-make", Button).disabled
            assert "es-merged: es" in str(screen.query_one("#lt-held", Static).content)
            # one press names the table in the Prepare settings, as if its path had been typed
            screen._use()
            await pilot.pause()
            table = str(root / "lemma_tables" / "es-merged.tsv")
            assert f"Lemma table is now {table}" in str(screen.query_one("#lt-status", Static).content)
            assert app.screen_stack[0].query_one("#f-prepare-lemma_table", Input).value == table
            assert app._collect()["prepare"]["lemma_table"] == table            # and so in what Save writes
            screen.query_one("#lt-name", Input).value = "absent"
            screen._use()
            await pilot.pause()
            assert "No table at" in str(screen.query_one("#lt-status", Static).content)
            assert app.screen_stack[0].query_one("#f-prepare-lemma_table", Input).value == table
            screen.action_close()
            await pilot.pause()
            assert not isinstance(app.screen, LemmaTables)

    asyncio.run(scenario())
    assert load_table(root / "lemma_tables" / "es-merged.tsv")["muchachas", "NOUN"] == "muchacho"


def test_a_failure_is_shown_and_the_dialog_stays_usable(tmp_path):
    async def scenario():
        app = LexichronApp(None, "acquire")
        async with app.run_test(size=(160, 60)) as pilot:
            await pilot.pause()
            app.push_screen(LemmaTables(str(tmp_path / "t"), "de"))
            await pilot.pause()
            screen = app.screen
            assert "besser goes under gut" in str(screen.query_one("#lt-comparatives", Select)._options[0][0])
            assert set(LemmaTables.EXAMPLES) == set(__import__("lexichron.lemma_table").lemma_table.LANGUAGES)
            additions = tmp_path / "bad.txt"
            additions.write_text("one two\n")
            screen.query_one("#lt-additions", Input).value = str(additions)
            await pilot.pause()
            import lexichron.lemma_table as lt
            lt_download = lt.download_source
            lt.download_source = lambda *a, **k: (_ for _ in ()).throw(OSError("no network"))
            try:
                screen._make()
                await app.workers.wait_for_complete()
                await pilot.pause()
            finally:
                lt.download_source = lt_download
            assert "Not made: no network" in str(screen.query_one("#lt-status", Static).content)
            assert not screen.building and not screen.query_one("#lt-make", Button).disabled

    asyncio.run(scenario())


def test_a_table_being_made_can_be_cancelled(tmp_path, monkeypatch):
    import threading
    import lexichron.lemma_table as lt
    started, seen = threading.Event(), {}

    def slow(language, directory, progress=None, stop=None, **settings):
        progress("Reading the dictionary", None, None)
        progress("Reading the dictionary", 30_000_000, 120_000_000)
        started.set()
        while not stop():
            threading.Event().wait(0.01)
        seen["stopped"] = True
        raise lt.Cancelled("cancelled")

    monkeypatch.setattr(lt, "make_lemma_table", slow)

    async def scenario():
        app = LexichronApp(None, "acquire")
        async with app.run_test(size=(160, 60)) as pilot:
            await pilot.pause()
            app.push_screen(LemmaTables(str(tmp_path / "t"), "de"))
            await pilot.pause()
            screen = app.screen
            cancel, close = screen.query_one("#lt-cancel", Button), screen.query_one("#lt-close", Button)
            assert not cancel.display and close.display
            screen._make()
            while not started.is_set():
                await pilot.pause(0.01)
            await pilot.pause()
            assert screen.building and cancel.display and not close.display
            bar = screen.query_one("#lt-bar")
            assert bar.display and bar.percentage == 0.25
            assert str(screen.query_one("#lt-status", Static).content) == \
                "Step 1. Reading the dictionary: 30 MB of 120 MB (25%)"
            text = LemmaTables.progress_text
            assert text("Counting words in x", 1500, None) == "Counting words in x: 1,500"
            assert text("Counting words in x", 1500, 3000) == "Counting words in x: 1,500 of about 3,000 (50%)"
            assert text("Finding each word's lemma", 10, 40) == "Finding each word's lemma: 10 of 40 (25%)"
            screen.action_close()                                        # Escape cancels; the dialog stays
            await pilot.pause()
            assert isinstance(app.screen, LemmaTables)
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert "Cancelled" in str(screen.query_one("#lt-status", Static).content)
            assert not screen.building and close.display and not cancel.display and not bar.display
            assert not screen.query_one("#lt-make", Button).disabled
            screen._make()                                               # and it can be started again
            await pilot.pause()
            assert screen.building
            seen.clear()
            started.clear()

    asyncio.run(scenario())                                              # leaving the UI stops the second one too
    assert seen.get("stopped")
