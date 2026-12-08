"""Long lists kept in files: always_include_file (filter) and
combined_multigrams_file (acquire)."""
import pytest

from ngramprep.utilities.lists import merge_list_files, read_list_file, with_list_file


def test_a_list_file_is_one_entry_per_line(tmp_path, monkeypatch):
    f = tmp_path / "keep.txt"
    # a byte order mark and Windows line ends, as a spreadsheet exports; a comment, a blank
    # line, a repeat, and a token holding the comment sign and a comma, which are not special
    f.write_bytes("﻿# pronouns\r\nhe\r\n\r\n  she  \r\nhe\r\nc#\r\n1,000\r\na . i . => A.I.\r\n".encode("utf-8"))
    assert read_list_file(f) == ["he", "she", "c#", "1,000", "a . i . => A.I."]
    monkeypatch.setenv("LISTS", str(tmp_path))
    assert read_list_file("$LISTS/keep.txt")[:2] == ["he", "she"]
    with pytest.raises(FileNotFoundError, match="always_include_file: no file at"):
        read_list_file(tmp_path / "absent.txt", "always_include_file")
    (tmp_path / "latin1.txt").write_bytes("caf\xe9\n".encode("latin-1"))
    with pytest.raises(ValueError, match="not UTF-8"):
        read_list_file(tmp_path / "latin1.txt")


def test_a_files_entries_are_added_to_the_list(tmp_path):
    f = tmp_path / "keep.txt"
    f.write_text("she\nthey\n")
    assert with_list_file(["he", "she"], str(f), "always_include_file") == ["he", "she", "they"]
    assert with_list_file(None, str(f), "always_include_file") == ["she", "they"]
    assert with_list_file(["he"], None, "always_include_file") == ["he"] and with_list_file(None, None, "x") is None
    # what the command line records of a run holds the entries, not only the path; twice is once
    call = {"always_include": ["he"], "always_include_file": str(f), "min_len": 3}
    merged = merge_list_files(call)
    assert merged == {"always_include": ["he", "she", "they"], "always_include_file": str(f), "min_len": 3}
    assert merge_list_files(merged) == merged and call["always_include"] == ["he"]
    assert merge_list_files({"min_len": 3}) == {"min_len": 3}


def test_filter_keeps_the_tokens_of_a_file(tmp_path, monkeypatch):
    pytest.importorskip("ngramprep.ngram_filter.filters.core_cy")
    import fake_rocks
    from ngramprep.common_db import api as dbapi
    from ngramprep.ngram_filter.pipeline.orchestrator import derive_paths
    import ngramprep.ngram_filter.lemmatizer as lm
    import ngramprep.ngram_filter.stopwords as sw
    from lexichron.stages import filter as stage
    from test_filter_stage import FakeLemmatizer, _raw_unigrams
    fake_rocks.reset()
    monkeypatch.setattr(dbapi, "rs", fake_rocks)
    monkeypatch.setattr(sw, "load_stopwords", lambda lang: ({"the", "of"}, lang))
    monkeypatch.setattr(lm, "CachedSpacyLemmatizer", lambda language=None, **kw: FakeLemmatizer())

    stub = tmp_path / "corpora"
    paths = derive_paths(str(stub), 1, "20200217", "eng")
    _raw_unigrams(str(paths["src_db"]))
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("cat\t100\n")
    keep = tmp_path / "keep.txt"
    keep.write_text("# kept for the project\nthe\n")
    common = dict(vocabulary=str(vocab), workers=2, output_vocabulary=False, spool_dir=str(tmp_path))
    out = stage.filter_ngrams(1, "20200217", "eng", str(stub), always_include=["women"],
                              always_include_file=str(keep), mode="restart", **common)
    # cats -> cat is in the vocabulary; women is on the list and the from the file (a stopword, kept all the same)
    assert set(fake_rocks.dump(out)) == {b"cat", b"woman", b"the"}
    with pytest.raises(FileNotFoundError, match="always_include_file"):
        stage.filter_ngrams(1, "20200217", "eng", str(stub), always_include_file=str(tmp_path / "absent.txt"),
                            mode="restart", **common)


def test_acquire_reads_its_sequences_from_a_file_before_anything_else(tmp_path):
    """The list is checked before anything is downloaded or created, and a
    file's entries are checked with it."""
    core = pytest.importorskip("ngramprep.ngram_acquire.core")
    seqs = tmp_path / "combine.txt"
    seqs.write_text("# compounds\nworking class\na . i . => A.I.\n")
    with pytest.raises(ValueError, match="cannot apply to 1-grams"):
        core.download_and_ingest_to_rocksdb(1, "20200217", "eng", str(tmp_path / "corpora"),
                                            combined_multigrams_file=str(seqs))
    seqs.write_text("working class\none two three\n")
    with pytest.raises(ValueError, match="'one two three' has 3 words"):
        core.download_and_ingest_to_rocksdb(2, "20200217", "eng", str(tmp_path / "corpora"),
                                            combined_multigrams_file=str(seqs))
    seqs.write_text("lonely\n")
    with pytest.raises(ValueError, match="two or more words"):
        core.download_and_ingest_to_rocksdb(2, "20200217", "eng", str(tmp_path / "corpora"),
                                            combined_multigrams_file=str(seqs))
    assert not (tmp_path / "corpora").exists()


def test_the_file_settings_are_advanced_on_the_form():
    """In the UI a file is imported into the list; the settings that read
    one at run time are for the command line, and sit under Advanced (shown,
    so that a file which has one is saved with it)."""
    pytest.importorskip("textual")
    from lexichron.cli import _resolve, stage_entry
    from lexichron.ui.schema import stage_sections
    sections = [stage_sections(_resolve(stage_entry(name)), name)[1] for name in ("acquire", "filter")]
    by_name = {(s.name, f.name): f for s in sections for f in s.fields}
    for key in (("acquire", "combined_multigrams_file"), ("filter", "always_include_file")):
        assert by_name[key].kind == "path" and by_name[key].advanced
    assert by_name[("filter", "always_include_file")].label == "Always keep file"
    assert not by_name[("filter", "always_include")].advanced


def test_a_long_keep_list_is_searched_and_a_file_is_imported_into_it(tmp_path, monkeypatch):
    pytest.importorskip("textual")
    import asyncio
    from textual.widgets import Button, Input, Static
    from lexichron.ui.app import EDITOR_ROWS, KeepListEditor, KeepRow, LexichronApp
    monkeypatch.setenv("LEXICHRON_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr("lexichron.ui.app.slurm_backend", lambda: None)
    tokens = [(f"word{i:03d}", False) for i in range(300)] + [("AI", True)]
    listed = tmp_path / "more.txt"
    listed.write_text("# pronouns\nhe\nshe\nWORD007\n")            # one is on the list already, in another case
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
            assert [r.entry()[0] for r in rows] == [f"word29{i}" for i in range(10)] and count() == "301 tokens · 10 match"
            rows[3].query_one(".keep-token", Input).value = "changed"
            rows[4].query_one(".keep-remove", Button).press()
            await pilot.pause()
            ed.query_one(".le-search", Input).value = "AI"
            await pilot.pause()
            assert [r.entry() for r in ed.query(KeepRow)] == [("AI", True)] and count() == "300 tokens · 1 match"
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
            # Export writes the list in the same form, and says what a file cannot hold
            ed.query_one(".le-path", Input).value = str(out)
            ed.query_one(".le-export", Button).press()
            await pilot.pause()
            assert note() == (f"Wrote 302 to {out}. A file has no place for Match case: the 1 marked so are "
                              f"written as plain entries.")
            ed.query_one(".le-export", Button).press()              # it exists now: asked once
            await pilot.pause()
            assert "Press Export again to replace it" in note()
            ed._ok()
            await pilot.pause()
            assert not isinstance(app.screen, KeepListEditor)

    asyncio.run(scenario())
    kept = result[0]
    assert len(kept) == 302 and ("changed", False) in kept and ("AI", True) in kept
    assert ("word293", False) not in kept and ("word294", False) not in kept          # edited, and removed
    assert kept[-2:] == [("he", False), ("she", False)]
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
    seqs.write_text("# compounds\nWorking Class\na . i . => A.I.\nhuman beings => human-being\n")
    result = []

    async def scenario():
        app = LexichronApp(None)
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            app.push_screen(MultigramEditor([("working class", False), ("US Army", True)]), result.append)
            await pilot.pause()
            ed = app.screen
            note = lambda: str(ed.query_one("#mg-error", Static).content)
            ed.query_one(".le-path", Input).value = str(seqs)
            ed.query_one(".le-import", Button).press()
            await pilot.pause()
            assert note() == "Imported 2 of 3 from combine.txt; 1 were listed already. OK keeps them."
            rows = list(ed.query(MultigramRow))
            assert [r.entry() for r in rows] == [(["working", "class"], "working-class", False),
                                                 (["US", "Army"], "US-Army", True),
                                                 (["a", ".", "i", "."], "A.I.", False),
                                                 (["human", "beings"], "human-being", False)]
            seqs.write_text("lonely\n")
            ed.query_one(".le-import", Button).press()
            await pilot.pause()
            assert "Nothing imported" in note() and "one word" in note()
            ed.query_one(".le-path", Input).value = str(tmp_path / "out.txt")
            ed.query_one(".le-export", Button).press()
            await pilot.pause()
            ed._ok()
            await pilot.pause()

    asyncio.run(scenario())
    assert result[0] == [("working class", False), ("US Army", True), ("a . i . => A.I.", False),
                         ("human beings => human-being", False)]
    assert (tmp_path / "out.txt").read_text().splitlines() == [
        "working class", "US Army", "a . i . => A.I.", "human beings => human-being"]
