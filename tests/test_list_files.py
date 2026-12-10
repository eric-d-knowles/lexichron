"""Long lists kept in files: keep_file and combine_file, the tokens the
Prepare stage keeps as written and the sequences it combines."""
import pytest

from ngramprep.utilities.lists import merge_list_files, read_list_file, with_list_file


def test_a_list_file_is_one_entry_per_line(tmp_path, monkeypatch):
    f = tmp_path / "keep.txt"
    # a byte order mark and Windows line ends, as a spreadsheet exports; a comment, a blank
    # line, a repeat, and a token holding the comment sign and a comma, which are not special
    f.write_bytes("\ufeff# pronouns\r\nhe\r\n\r\n  she  \r\nhe\r\nc#\r\n1,000\r\na . i . => A.I.\r\n".encode("utf-8"))
    assert read_list_file(f) == ["he", "she", "c#", "1,000", "a . i . => A.I."]
    monkeypatch.setenv("LISTS", str(tmp_path))
    assert read_list_file("$LISTS/keep.txt")[:2] == ["he", "she"]
    with pytest.raises(FileNotFoundError, match="keep_file: no file at"):
        read_list_file(tmp_path / "absent.txt", "keep_file")
    (tmp_path / "latin1.txt").write_bytes("caf\xe9\n".encode("latin-1"))
    with pytest.raises(ValueError, match="not UTF-8"):
        read_list_file(tmp_path / "latin1.txt")


def test_a_files_entries_are_added_to_the_list(tmp_path):
    f = tmp_path / "keep.txt"
    f.write_text("she\nthey\n")
    assert with_list_file(["he", "she"], str(f), "keep_file") == ["he", "she", "they"]
    assert with_list_file(None, str(f), "keep_file") == ["she", "they"]
    assert with_list_file(["he"], None, "keep_file") == ["he"] and with_list_file(None, None, "x") is None
    # what the command line records of a run holds the entries, not only the path; twice is once
    seqs = tmp_path / "combine.txt"
    seqs.write_text("# compounds\nworking class\na . i . => A.I.\n")
    call = {"keep": ["he"], "keep_file": str(f), "combine_file": str(seqs), "min_len": 3}
    merged = merge_list_files(call)
    assert merged == {"keep": ["he", "she", "they"], "keep_file": str(f),
                      "combine": ["working class", "a . i . => A.I."], "combine_file": str(seqs), "min_len": 3}
    assert merge_list_files(merged) == merged and call["keep"] == ["he"] and "combine" not in call
    assert merge_list_files({"min_len": 3}) == {"min_len": 3}


def test_prepare_keeps_the_tokens_of_a_file(tmp_path, monkeypatch):
    pytest.importorskip("ngramprep.ngram_prepare.kernel_cy")
    import fake_rocks
    from ngramprep.common_db import api as dbapi
    from corpus_paths import derive_paths
    import ngramprep.ngram_prepare.lemmatizer as lm
    import ngramprep.ngram_prepare.stopwords as sw
    from lexichron.stages import prepare as stage
    from test_prepare_stage import FakeLemmatizer, _data, _raw_unigrams
    fake_rocks.reset()
    monkeypatch.setattr(dbapi, "rs", fake_rocks)
    monkeypatch.setattr(sw, "load_stopwords", lambda lang: ({"the", "of"}, lang))
    monkeypatch.setattr(lm, "CachedSpacyLemmatizer", lambda language=None, **kw: FakeLemmatizer())

    stub = tmp_path / "corpora"
    paths = derive_paths(str(stub), 1, "20200217", "eng")
    _raw_unigrams(str(paths["src_db"]))
    keep = tmp_path / "keep.txt"
    keep.write_text("# kept for the project\nthe\n")
    common = dict(workers=2, spool_dir=str(tmp_path))
    out = stage.prepare_ngrams(1, "20200217", "eng", str(stub), keep=["women"], keep_file=str(keep),
                               mode="restart", **common)
    # women is on the list, so it is not made woman; the is in the file (a stopword, kept all the same)
    assert set(_data(out)) == {b"cat", b"run", b"women", b"the"}
    with pytest.raises(FileNotFoundError, match="keep_file"):
        stage.prepare_ngrams(1, "20200217", "eng", str(stub), keep_file=str(tmp_path / "absent.txt"),
                             mode="restart", **common)


def test_prepare_reads_its_sequences_from_a_file_before_anything_else(tmp_path):
    """The list is checked before anything is read or created, and a file's
    entries are checked with it."""
    from lexichron.stages.prepare import prepare_ngrams
    stub = tmp_path / "corpora"
    seqs = tmp_path / "combine.txt"
    seqs.write_text("# compounds\nworking class\na . i . => A.I.\n")
    with pytest.raises(ValueError, match="combine cannot apply to"):
        prepare_ngrams(1, "20200217", "eng", str(stub), combine_file=str(seqs))
    seqs.write_text("working class\none two three\n")
    with pytest.raises(ValueError, match="'one two three' has 3 words, which cannot occur in a 2-gram"):
        prepare_ngrams(2, "20200217", "eng", str(stub), combine_file=str(seqs))
    seqs.write_text("lonely\n")
    with pytest.raises(ValueError, match="two or more words"):
        prepare_ngrams(2, "20200217", "eng", str(stub), combine_file=str(seqs))
    with pytest.raises(FileNotFoundError, match="combine_file"):
        prepare_ngrams(2, "20200217", "eng", str(stub), combine_file=str(tmp_path / "absent.txt"))
    with pytest.raises(ValueError, match="keep: 'working class' holds a space"):
        prepare_ngrams(2, "20200217", "eng", str(stub), keep=["working class"])
    assert not stub.exists()


def test_the_file_settings_are_advanced_on_the_form():
    """In the UI a file is imported into the list; the settings that read
    one at run time are for the command line, and sit under Advanced (shown,
    so that a file which has one is saved with it)."""
    pytest.importorskip("textual")
    from lexichron.cli import _resolve, stage_entry
    from lexichron.ui.schema import stage_sections
    section = stage_sections(_resolve(stage_entry("prepare")), "prepare")[1]
    by_name = {f.name: f for f in section.fields}
    for key in ("combine_file", "keep_file"):
        assert by_name[key].kind == "path" and by_name[key].advanced
    assert by_name["keep_file"].label == "Keep-as-written file"
    assert not by_name["keep"].advanced and not by_name["combine"].advanced


def test_a_long_keep_list_is_searched_and_a_file_is_imported_into_it(tmp_path, monkeypatch):
    pytest.importorskip("textual")
    import asyncio
    from textual.widgets import Button, Input, Static
    from lexichron.ui.app import EDITOR_ROWS, KeepListEditor, KeepRow, LexichronApp
    monkeypatch.setenv("LEXICHRON_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr("lexichron.ui.app.slurm_backend", lambda: None)
    tokens = [f"word{i:03d}" for i in range(300)] + ["AI"]
    listed = tmp_path / "more.txt"
    listed.write_text("# pronouns\nhe\nshe\nword007\n")            # one is on the list already
    out = tmp_path / "out.txt"
    result = []

    async def scenario():
        app = LexichronApp(None)
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            app.push_screen(KeepListEditor(tokens), result.append)
            await pilot.pause()
            ed = app.screen
            count = lambda: str(ed.query_one(".le-count", Static).content)
            note = lambda: str(ed.query_one("#keep-error", Static).content)
            # a row is several widgets: only the first are made, and the count says so
            assert len(ed.query(KeepRow)) == EDITOR_ROWS
            assert count() == f"301 tokens · showing {EDITOR_ROWS}: search to find the others"
            # the search finds an entry far down the list; an edit made there is kept when the search changes
            ed.query_one(".le-search", Input).value = "word29"
            await pilot.pause()
            rows = list(ed.query(KeepRow))
            assert [r.entry() for r in rows] == [f"word29{i}" for i in range(10)] and count() == "301 tokens · 10 match"
            rows[3].query_one(".keep-token", Input).value = "changed"
            rows[4].query_one(".keep-remove", Button).press()
            await pilot.pause()
            ed.query_one(".le-search", Input).value = "AI"
            await pilot.pause()
            assert [r.entry() for r in ed.query(KeepRow)] == ["AI"] and count() == "300 tokens · 1 match"
            # Import adds a file's tokens to the list, less those on it already
            ed.query_one(".le-import", Button).press()
            await pilot.pause()
            assert "Give the file's path" in note()
            ed.query_one(".le-path", Input).value = str(tmp_path / "absent.txt")
            ed.query_one(".le-import", Button).press()
            await pilot.pause()
            assert "no file at" in note()
            ed.query_one(".le-path", Input).value = str(listed)
            ed.query_one(".le-import", Button).press()
            await pilot.pause()
            assert note() == "Imported 2 of 3 from more.txt; 1 were listed already. OK keeps them."
            assert count().startswith("302 tokens")
            # a file with a line that is no token is not taken in part
            bad = tmp_path / "bad.txt"
            bad.write_text("they\nworking class\n")
            ed.query_one(".le-path", Input).value = str(bad)
            ed.query_one(".le-import", Button).press()
            await pilot.pause()
            assert note().startswith("Nothing imported from bad.txt: 'working class' has a space") and count().startswith("302")
            # Export writes the list in the same form
            ed.query_one(".le-path", Input).value = str(out)
            ed.query_one(".le-export", Button).press()
            await pilot.pause()
            assert note() == f"Wrote 302 to {out}."
            ed.query_one(".le-export", Button).press()              # it exists now: asked once
            await pilot.pause()
            assert "Press Export again to replace it" in note()
            ed._ok()
            await pilot.pause()
            assert not isinstance(app.screen, KeepListEditor)

    asyncio.run(scenario())
    kept = result[0]
    assert len(kept) == 302 and "changed" in kept and "AI" in kept
    assert "word293" not in kept and "word294" not in kept                            # edited, and removed
    assert kept[-2:] == ["he", "she"]
    lines = out.read_text().splitlines()
    assert len(lines) == 302 and lines[0] == "word000" and lines[-2:] == ["he", "she"] and "AI" in lines
    from ngramprep.utilities.lists import read_list_file
    assert read_list_file(out) == lines                                              # what Import reads back


def test_sequences_are_imported_into_the_multigram_editor(tmp_path, monkeypatch):
    pytest.importorskip("textual")
    import asyncio
    from textual.widgets import Button, Input, Static
    from lexichron.ui.app import LexichronApp, MultigramEditor, MultigramRow
    monkeypatch.setenv("LEXICHRON_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr("lexichron.ui.app.slurm_backend", lambda: None)
    seqs = tmp_path / "combine.txt"
    seqs.write_text("# compounds\nworking class\na . i . => A.I.\nhuman beings => human-being\n")
    result = []

    async def scenario():
        app = LexichronApp(None)
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            app.push_screen(MultigramEditor(["working class", "US Army"]), result.append)
            await pilot.pause()
            ed = app.screen
            note = lambda: str(ed.query_one("#mg-error", Static).content)
            ed.query_one(".le-path", Input).value = str(seqs)
            ed.query_one(".le-import", Button).press()
            await pilot.pause()
            assert note() == "Imported 2 of 3 from combine.txt; 1 were listed already. OK keeps them."
            rows = list(ed.query(MultigramRow))
            assert [r.entry() for r in rows] == [(["working", "class"], "working-class"),
                                                 (["US", "Army"], "US-Army"),
                                                 (["a", ".", "i", "."], "A.I."),
                                                 (["human", "beings"], "human-being")]
            seqs.write_text("lonely\n")
            ed.query_one(".le-import", Button).press()
            await pilot.pause()
            assert "Nothing imported" in note() and "two or more words" in note()
            ed.query_one(".le-path", Input).value = str(tmp_path / "out.txt")
            ed.query_one(".le-export", Button).press()
            await pilot.pause()
            ed._ok()
            await pilot.pause()

    asyncio.run(scenario())
    assert result[0] == ["working class", "US Army", "a . i . => A.I.", "human beings => human-being"]
    assert (tmp_path / "out.txt").read_text().splitlines() == [
        "working class", "US Army", "a . i . => A.I.", "human beings => human-being"]


@pytest.mark.parametrize("height", [50, 40, 30, 24])
@pytest.mark.parametrize("editor", ["keep", "mg"])
def test_an_editor_s_buttons_stay_on_screen_whatever_the_terminal_s_height(editor, height):
    """0.17.1 gave the rows a fixed 24 lines: on a terminal under 47 lines a
    long list pushed OK and Cancel off the bottom, with no way to scroll to them."""
    pytest.importorskip("textual")
    import asyncio
    from textual.app import App
    from lexichron.ui.app import KeepListEditor, MultigramEditor

    class Host(App):
        def on_mount(self):
            if editor == "keep":
                self.push_screen(KeepListEditor([f"word{i:03d}" for i in range(80)]))
            else:
                self.push_screen(MultigramEditor([f"working class{i:03d} thing" for i in range(80)]))

    async def run():
        app = Host()
        async with app.run_test(size=(120, height)) as pilot:
            await pilot.pause()
            await pilot.pause()
            screen = app.screen
            for name in ("ok", "cancel", "add"):
                region = screen.query_one(f"#{editor}-{name}").region
                assert region.height > 0 and region.y + region.height <= height, (name, region, height)
            rows = screen.query_one(f"#{editor}-rows").region
            assert rows.height >= 3 and rows.y + rows.height <= height
            assert screen.query_one(f"#{editor}-note").display == (height >= 40)   # the explanation gives way first

    asyncio.run(run())
