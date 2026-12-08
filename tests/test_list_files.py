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


def test_the_form_has_a_file_field_beside_each_list():
    pytest.importorskip("textual")
    from lexichron.cli import _resolve, stage_entry
    from lexichron.ui.schema import stage_sections
    sections = [stage_sections(_resolve(stage_entry(name)), name)[1] for name in ("acquire", "filter")]
    fields = {s.name: [f.name for f in s.fields] for s in sections}
    by_name = {(s.name, f.name): f for s in sections for f in s.fields}
    a, f = fields["acquire"], fields["filter"]
    assert a.index("combined_multigrams_file") == a.index("combined_multigrams") + 1
    assert f.index("always_include_file") == f.index("always_include") + 1
    assert by_name[("acquire", "combined_multigrams_file")].kind == "path"
    assert by_name[("filter", "always_include_file")].kind == "path"
    assert by_name[("filter", "always_include_file")].label == "Always keep file"
