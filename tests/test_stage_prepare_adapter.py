"""lexichron.stages.prepare: plain settings -> PrepareConfig and RunConfig -> engine."""
import pytest

core = pytest.importorskip("ngramprep.ngram_prepare.kernel_cy")

import fake_rocks  # noqa: E402
from ngramprep.common_db import api as dbapi  # noqa: E402
from lexichron.stages import prepare as stage  # noqa: E402
from corpus_paths import derive_paths  # noqa: E402
from test_prepare_stage import FakeLemmatizer, _raw_unigrams, _unpack  # noqa: E402


@pytest.fixture
def rocks(monkeypatch):
    fake_rocks.reset()
    monkeypatch.setattr(dbapi, "rs", fake_rocks)
    return fake_rocks


@pytest.fixture
def no_spacy(monkeypatch):
    import ngramprep.ngram_prepare.stopwords as sw
    import ngramprep.ngram_prepare.lemmatizer as lm
    monkeypatch.setattr(sw, "load_stopwords", lambda lang: ({"the", "of"}, lang))
    monkeypatch.setattr(lm, "CachedSpacyLemmatizer", lambda language=None, **kw: FakeLemmatizer())


def test_text_language_derived_from_corpus():
    assert stage.text_language_for("eng-us") == "en" and stage.text_language_for("rus") == "ru"
    with pytest.raises(ValueError):
        stage.text_language_for("xyz")


def _data(path):
    return {k: v for k, v in fake_rocks.dump(path).items() if not k.startswith(b"__")}


def _stub(tmp_path, name="corpora"):
    stub = tmp_path / name
    paths = derive_paths(str(stub), 1, "20200217", "eng")
    _raw_unigrams(str(paths["src_db"]))
    return stub, paths


def test_prepare_ngrams_from_plain_settings(rocks, no_spacy, tmp_path):
    stub, paths = _stub(tmp_path)
    out = stage.prepare_ngrams(1, "20200217", "eng", str(stub), workers=2, mode="restart", vocabulary_size=2,
                               spool_dir=str(tmp_path), progress_path=str(tmp_path / "p.json"))
    data = _data(out)
    assert set(data) == {b"cat", b"woman"}                    # the database is the vocabulary: 'run' is below the cut
    assert _unpack(data[b"cat"]) == [(1990, 18, 6), (2000, 5, 1)]
    assert [l.split("\t")[0] for l in paths["vocabulary"].read_text().splitlines()] == ["cat", "woman"]


def test_settings_that_cannot_apply_to_single_tokens_are_refused(rocks, no_spacy, tmp_path):
    stub, _paths = _stub(tmp_path)
    run = lambda n=1, **kw: stage.prepare_ngrams(n, "20200217", "eng", str(stub), workers=2, spool_dir=str(tmp_path), **kw)
    with pytest.raises(ValueError, match="not held to a vocabulary: preparing them makes one"):
        run(no_vocabulary=True)
    with pytest.raises(ValueError, match="not held to a vocabulary"):
        run(vocabulary=str(tmp_path / "words.txt"))
    with pytest.raises(ValueError, match="are not pivoted: the database they are prepared into is the vocabulary"):
        run(pivot=True)
    with pytest.raises(ValueError, match="combine cannot apply to 1-grams"):
        run(combine=["working class"])
    with pytest.raises(ValueError, match="has 3 words, which cannot occur in a 2-gram"):
        run(2, combine=["new york city"], no_vocabulary=True)
    with pytest.raises(ValueError, match="is not a sequence"):
        run(2, combine=["york"], no_vocabulary=True)
    with pytest.raises(ValueError, match="choose one"):
        run(2, no_vocabulary=True, vocabulary=str(tmp_path / "words.txt"))
    with pytest.raises(ValueError, match="keep"):
        run(keep=["two words"])


def _raw_bigrams(path):
    import struct
    db = fake_rocks.open(path, mode="rw", create_if_missing=True)
    with db.write_batch() as wb:
        for key in (b"the cat", b"cats run", b"women run", b"the the", b"Working class"):
            wb.put(key, struct.pack("<3Q", 1990, 2, 1))
    db.close()


def test_multigrams_are_held_to_the_prepared_unigrams(rocks, no_spacy, tmp_path):
    import json
    stub, paths1 = _stub(tmp_path)
    paths2 = derive_paths(str(stub), 2, "20200217", "eng")
    _raw_bigrams(str(paths2["src_db"]))
    run2 = lambda **kw: stage.prepare_ngrams(2, "20200217", "eng", str(stub), workers=2, mode="restart",
                                             spool_dir=str(tmp_path), pivot=False, **kw)
    # no prepared 1-grams yet: refuse rather than prepare 2-grams without a vocabulary
    with pytest.raises(FileNotFoundError, match="Prepare this corpus's 1-grams first.*or set no_vocabulary"):
        run2()
    # the explicit override: the rules alone ('the the' is dropped, 'cats run' -> 'cat run')
    assert b"cat run" in _data(run2(no_vocabulary=True))
    # 1-grams prepared but the frequency rule not finished: not a vocabulary yet
    stage.prepare_ngrams(1, "20200217", "eng", str(stub), workers=2, mode="restart", spool_dir=str(tmp_path))
    out = run2(progress_path=str(tmp_path / "p.json"))
    # the run records which vocabulary it applied, for the Progress tab
    assert json.loads((tmp_path / "p.json").read_text())["inputs"]["vocabulary"] == str(paths1["dst_db"])
    # min_context_tokens defaults to 2 for bigrams: only n-grams with two vocabulary tokens survive
    assert set(_data(out)) == {b"cat run", b"woman run"}
    assert not paths2["vocabulary"].exists()                  # only a vocabulary has a list of itself


def test_the_list_of_tokens_kept_as_written_is_the_vocabulary_s(rocks, no_spacy, tmp_path, capsys):
    """Set on the 1-grams, used by the n-grams held to them: a token kept
    apart from its lemma in the vocabulary must be kept apart in the text."""
    stub, _paths1 = _stub(tmp_path)
    paths2 = derive_paths(str(stub), 2, "20200217", "eng")
    _raw_bigrams(str(paths2["src_db"]))
    stage.prepare_ngrams(1, "20200217", "eng", str(stub), workers=2, mode="restart", spool_dir=str(tmp_path),
                         keep=["women", "the"])
    run2 = lambda **kw: stage.prepare_ngrams(2, "20200217", "eng", str(stub), workers=2, mode="restart",
                                             spool_dir=str(tmp_path), pivot=False, **kw)
    out = run2()
    # 'women' is not lemmatized and the stopword stays, in the text as in the vocabulary
    assert set(_data(out)) == {b"the cat", b"cat run", b"women run", b"the the"}
    assert "Kept as written: the, women (the vocabulary's list)" in capsys.readouterr().out
    assert set(_data(run2(keep=["the", "women"]))) == set(_data(out))            # the same list, restated
    with pytest.raises(ValueError, match="keep is set here and differs from the list the vocabulary"):
        run2(keep=["women"])
    # combining is the n-grams' own: the token is not in the vocabulary and comes through as made
    # (a 2-gram that is one sequence is one token, which the default of two real tokens drops)
    assert set(_data(run2(combine=["working class"]))) == set(_data(out))
    out = run2(combine=["working class"], min_context_tokens=1)
    assert set(_data(out)) == {b"the cat", b"cat run", b"women run", b"the the", b"working-class"}


def test_a_vocabulary_file_of_the_user_s_own(rocks, no_spacy, tmp_path):
    stub, _paths1 = _stub(tmp_path)
    paths2 = derive_paths(str(stub), 2, "20200217", "eng")
    _raw_bigrams(str(paths2["src_db"]))
    words = tmp_path / "words.txt"
    words.write_text("# mine\ncat\t100\nrun\n")
    out = stage.prepare_ngrams(2, "20200217", "eng", str(stub), workers=2, mode="restart", spool_dir=str(tmp_path),
                               pivot=False, vocabulary=str(words), keep=["women"])
    # a file has no record of a list: this run's own applies
    assert set(_data(out)) == {b"cat run", b"women run"}
    with pytest.raises(FileNotFoundError, match="vocabulary: nothing at"):
        stage.prepare_ngrams(2, "20200217", "eng", str(stub), workers=2, spool_dir=str(tmp_path),
                             vocabulary=str(tmp_path / "absent.txt"))


def test_multigrams_are_prepared_and_pivoted_in_one_pass(rocks, no_spacy, tmp_path):
    import struct
    from ngramprep.ngram_pivot.encoding import decode_year_ngram_key, decode_year_stats
    stub, _paths1 = _stub(tmp_path)
    stage.prepare_ngrams(1, "20200217", "eng", str(stub), workers=2, mode="restart", spool_dir=str(tmp_path))
    paths2 = derive_paths(str(stub), 2, "20200217", "eng")
    db = fake_rocks.open(str(paths2["src_db"]), mode="rw", create_if_missing=True)
    with db.write_batch() as wb:
        # 'Cats run' and 'cats run' collapse onto 'cat run': their years must be summed
        wb.put(b"Cats run", struct.pack("<3Q", 1990, 2, 1) + struct.pack("<3Q", 2000, 1, 1))
        wb.put(b"cats run", struct.pack("<3Q", 1990, 5, 2))
        wb.put(b"the cat", struct.pack("<3Q", 1990, 9, 9))        # 'the' not in vocab -> 1 real token -> dropped
    db.close()
    out = stage.prepare_ngrams(2, "20200217", "eng", str(stub), workers=2, mode="restart",
                               spool_dir=str(tmp_path), progress_path=str(tmp_path / "p.json"))
    assert out.endswith("2grams_pivoted.db") and not paths2["dst_db"].exists()
    decoded = {decode_year_ngram_key(k): v for k, v in _data(out).items()}
    assert set(decoded) == {(1990, b"cat run"), (2000, b"cat run")}
    # 24-byte values: (year, count, volumes), summed across the two raw spellings
    assert struct.unpack("<3Q", decoded[(1990, b"cat run")]) == (1990, 7, 3)
    assert decode_year_stats(decoded[(1990, b"cat run")]) == (7, 3)      # what training reads
    assert decode_year_stats(decoded[(2000, b"cat run")]) == (1, 1)
    import json
    doc = json.loads((tmp_path / "p.json").read_text())
    assert doc["db_path"].endswith("2grams_pivoted.db")
    assert doc["counters"]["kept"] == 2 and doc["counters"]["produced"] == 3   # 2 n-grams kept -> 3 year records


def test_a_vocabulary_made_another_way_is_refused(rocks, no_spacy, tmp_path):
    """A vocabulary holds tokens as its own run wrote them. N-grams whose
    tokens are transformed another way would lose, without a word, every
    token the two treat differently: the stage says so instead."""
    stub, _paths1 = _stub(tmp_path)
    paths2 = derive_paths(str(stub), 2, "20200217", "eng")
    _raw_bigrams(str(paths2["src_db"]))
    stage.prepare_ngrams(1, "20200217", "eng", str(stub), workers=2, mode="restart", spool_dir=str(tmp_path))
    run2 = lambda **kw: stage.prepare_ngrams(2, "20200217", "eng", str(stub), workers=2, mode="restart",
                                             spool_dir=str(tmp_path), **kw)
    with pytest.raises(ValueError, match="made differently: its tokens were lowercased, and this run's would be "
                                         "not lowercased"):
        run2(lowercase=False)
    with pytest.raises(ValueError, match="its tokens were lemmatized, and this run's would be not lemmatized"):
        run2(lemmatize=False)
    with pytest.raises(ValueError, match="its lemmas were made by part-of-speech tag, else lookup table, and this "
                                         "run would make them lookup table.*Set this run's lowercase, lemmatize"):
        run2(lemmatize_by_tag=False)
    run2()                                                                       # the same way: fine
    # a vocabulary of the user's own, in a file, is taken as it is
    words = tmp_path / "mine.txt"; words.write_text("cat\n")
    run2(lowercase=False, vocabulary=str(words))


def test_a_run_records_how_it_made_its_lemmas(rocks, tmp_path, monkeypatch):
    """In the progress document's inputs, from where the provenance record takes it."""
    import json
    import ngramprep.ngram_prepare.stopwords as sw
    import ngramprep.ngram_prepare.lemmatizer as lm
    from ngramprep.ngram_prepare.pipeline import LEMMAS_BY_TAG, LEMMAS_LOOKUP
    made = []

    class Lemmatizer(FakeLemmatizer):
        def __init__(self, language=None, use_tags=True, **kw):
            self._use_tags = use_tags; made.append((language, use_tags))

    monkeypatch.setattr(sw, "load_stopwords", lambda lang: ({"the", "of"}, lang))
    monkeypatch.setattr(lm, "CachedSpacyLemmatizer", Lemmatizer)
    for corpus, setting, expected in (("eng", True, LEMMAS_BY_TAG), ("eng", False, LEMMAS_LOOKUP), ("ger", True, LEMMAS_LOOKUP),
                                      ("fre", True, LEMMAS_BY_TAG), ("spa", True, LEMMAS_BY_TAG)):
        stub = tmp_path / f"{corpus}-{setting}"
        paths = derive_paths(str(stub), 1, "20200217", corpus)
        db = fake_rocks.open(str(paths["src_db"]), mode="rw", create_if_missing=True)
        import struct
        with db.write_batch() as wb:
            wb.put(b"cats_NOUN", struct.pack("<3Q", 1990, 3, 1))
        db.close()
        progress = stub / "p.json"
        stage.prepare_ngrams(1, "20200217", corpus, str(stub), workers=2, mode="restart", spool_dir=str(tmp_path),
                            lemmatize_by_tag=setting, progress_path=str(progress))
        assert json.loads(progress.read_text())["inputs"]["lemmas"] == expected, (corpus, setting)
    assert made == [("en", True), ("en", False), ("de", False), ("fr", True), ("es", True)]      # tags are used in English, French and Spanish


def test_untagged_ngrams_are_recorded_as_lookup_lemmas(rocks, tmp_path, monkeypatch):
    """Untagged n-grams have no tags to lemmatize by: whatever lemmatize_by_tag
    says, every token gets the lookup's lemma. The run says so, so that a
    vocabulary built from tagged unigrams is refused for untagged n-grams
    (and the reverse) instead of losing the tokens whose lemma differs."""
    import json, struct
    import ngramprep.ngram_prepare.stopwords as sw
    import ngramprep.ngram_prepare.lemmatizer as lm
    from ngramprep.ngram_prepare.pipeline import LEMMAS_BY_TAG, LEMMAS_LOOKUP
    made = []

    class Lemmatizer(FakeLemmatizer):
        def __init__(self, language=None, use_tags=True, **kw):
            self._use_tags = use_tags; made.append(use_tags)

    monkeypatch.setattr(sw, "load_stopwords", lambda lang: ({"the", "of"}, lang))
    monkeypatch.setattr(lm, "CachedSpacyLemmatizer", Lemmatizer)

    def source(stub, n, ngram_type, key):
        paths = derive_paths(str(stub), n, "20200217", "eng")
        db = fake_rocks.open(str(paths["src_db"]), mode="rw", create_if_missing=True)
        with db.write_batch() as wb:
            wb.put(key, struct.pack("<3Q", 1990, 3, 1))
        db.close()
        record = {"format": 1, "stage": "acquire", "settings": {"ngram_type": ngram_type}}
        (paths["src_db"] / "lexichron.json").write_text(json.dumps(record))
        return paths

    for ngram_type, expected in (("untagged", LEMMAS_LOOKUP), ("tagged", LEMMAS_BY_TAG), ("all", LEMMAS_BY_TAG)):
        stub = tmp_path / ngram_type
        paths = source(stub, 1, ngram_type, b"cats")
        assert stage.source_is_untagged(paths["src_db"]) is (ngram_type == "untagged")
        progress = stub / "p.json"
        stage.prepare_ngrams(1, "20200217", "eng", str(stub), workers=2, mode="restart", spool_dir=str(tmp_path),
                            progress_path=str(progress))
        assert json.loads(progress.read_text())["inputs"]["lemmas"] == expected, ngram_type
    assert made == [False, True, True]
    assert stage.source_is_untagged(tmp_path / "nowhere") is False          # no record: nothing is assumed

    # an entry that names a part of speech has nothing to match where there are no tags
    with pytest.raises(ValueError, match="kind_ADJ name a part of speech.*acquired without"):
        stage.prepare_ngrams(1, "20200217", "eng", str(tmp_path / "untagged"), workers=2, mode="restart",
                            spool_dir=str(tmp_path), keep=["cats", "kind_ADJ"])
    stage.prepare_ngrams(1, "20200217", "eng", str(tmp_path / "tagged"), workers=2, mode="restart",
                        spool_dir=str(tmp_path), keep=["cats", "kind_ADJ"])

    # untagged 2-grams against a vocabulary made from tagged unigrams: refused, and the remedy is not the setting
    stub = tmp_path / "mixed"
    source(stub, 1, "tagged", b"cats_NOUN")
    stage.prepare_ngrams(1, "20200217", "eng", str(stub), workers=2, mode="restart", spool_dir=str(tmp_path))
    source(stub, 2, "untagged", b"cats sat")
    with pytest.raises(ValueError, match="its lemmas were made by part-of-speech tag.*prepared from untagged 1-grams"):
        stage.prepare_ngrams(2, "20200217", "eng", str(stub), workers=2, spool_dir=str(tmp_path))


def test_source_totals_come_from_a_verified_acquisition(tmp_path):
    """The stage checks that it read the whole source against the total the
    acquisition verified; a source without that record offers nothing to check against."""
    import json
    db = tmp_path / "5grams.db"; db.mkdir()
    assert stage.verified_source_totals(db) is None
    record = {"format": 1, "stage": "acquire", "figures": {"counts": {"status": "verified", "occurrences": 1234,
                                                                      "volume_counts": 56}}}
    (db / "lexichron.json").write_text(json.dumps(record))
    assert stage.verified_source_totals(db) == {"match_total": 1234, "volume_total": 56}
    for status in ("unverifiable", "skipped", "mismatch"):
        record["figures"]["counts"]["status"] = status
        (db / "lexichron.json").write_text(json.dumps(record))
        assert stage.verified_source_totals(db) is None


def _tagged(path, records):
    import struct
    db = fake_rocks.open(str(path), mode="rw", create_if_missing=True)
    with db.write_batch() as wb:
        for token in records:
            wb.put(token.encode("utf-8"), struct.pack("<3Q", 1990, 5, 2))
    db.close()


def test_lemmas_come_from_a_lemma_table(rocks, tmp_path, monkeypatch):
    """A token's lemma is the table's row for its lowercased word and its tag;
    a token with no row stays as written; spaCy is not asked."""
    import json
    import ngramprep.ngram_prepare.stopwords as sw
    import ngramprep.ngram_prepare.lemmatizer as lm
    monkeypatch.setattr(sw, "load_stopwords", lambda lang: (set(), lang))
    monkeypatch.setattr(lm, "CachedSpacyLemmatizer", lambda **kw: pytest.fail("spaCy was asked for lemmas"))
    table = tmp_path / "tables" / "de.tsv"
    table.parent.mkdir()
    table.write_text("frauen\tNOUN\tfrau\nfrau\tNOUN\tfrau\närzte\tNOUN\tarzt\nbesser\tADJ\tgut\nmachte\tVERB\tmachen\n",
                     encoding="utf-8")
    table.with_suffix(".json").write_text(json.dumps({"language": "de"}))
    stub = tmp_path / "corpus"
    paths = derive_paths(str(stub), 1, "20200217", "ger")
    _tagged(paths["src_db"], ["Frauen_NOUN", "Ärzte_NOUN", "besser_ADJ", "besser_ADV", "machte_VERB", "Übermut_NOUN",
                              "frauen"])
    run = lambda **kw: stage.prepare_ngrams(1, "20200217", "ger", str(stub), workers=2, mode="restart",
                                            spool_dir=str(tmp_path), vocabulary_size=None, lemma_table=str(table),
                                            progress_path=str(tmp_path / "p.json"), **kw)
    data = _data(run())
    # frauen without a tag has no row; besser the adverb has none either; Übermut is lowercased, capital Ü and all
    assert set(data) == {b"frau", b"frauen", "arzt".encode(), b"gut", b"besser", b"machen", "übermut".encode()}
    inputs = json.loads((tmp_path / "p.json").read_text())["inputs"]
    assert inputs["lemmas"].startswith("lemma table de.tsv (") and len(inputs["lemmas"]) == len("lemma table de.tsv ()") + 12

    # what it cannot be used with is refused, and says why
    with pytest.raises(ValueError, match="lemma_table needs lowercase"):
        run(lowercase=False)
    with pytest.raises(FileNotFoundError, match="lemma_table: no file at"):
        stage.prepare_ngrams(1, "20200217", "ger", str(stub), lemma_table=str(tmp_path / "none.tsv"))
    table.with_suffix(".json").write_text(json.dumps({"language": "fr"}))
    with pytest.raises(ValueError, match="made for the language 'fr'"):
        run()
    table.with_suffix(".json").unlink()
    assert b"frau" not in _data(run(lemmatize=False))          # lemmatize off: the table is not used


def test_longer_ngrams_use_the_table_their_vocabulary_was_made_with(rocks, no_spacy, tmp_path):
    table = tmp_path / "en.tsv"
    table.write_text("cats\tNOUN\tcat\nwomen\tNOUN\twoman\nran\tVERB\trun\n", encoding="utf-8")
    stub, _ = _stub(tmp_path)
    paths2 = derive_paths(str(stub), 2, "20200217", "eng")
    _raw_bigrams(str(paths2["src_db"]))
    one = lambda **kw: stage.prepare_ngrams(1, "20200217", "eng", str(stub), workers=2, mode="restart",
                                            spool_dir=str(tmp_path), **kw)
    two = lambda **kw: stage.prepare_ngrams(2, "20200217", "eng", str(stub), workers=2, mode="restart",
                                            spool_dir=str(tmp_path), pivot=False, **kw)
    one(lemma_table=str(table))
    with pytest.raises(ValueError, match="made differently: its lemmas were made lemma table en.tsv"):
        two()                                                  # spaCy against a table
    two(lemma_table=str(table))
    table.write_text("cats\tNOUN\tcat\n", encoding="utf-8")    # the same name, other rows
    with pytest.raises(ValueError, match="made differently"):
        two(lemma_table=str(table))


def test_the_table_lemmatizer_travels_as_its_path():
    import pickle
    from ngramprep.ngram_prepare.lemmatizer import TableLemmatizer
    import tempfile, os
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "t.tsv")
        open(path, "w", encoding="utf-8").write("women\tNOUN\twoman\nwoman\tNOUN\twoman\nleft\tVERB\tleave\n")
        lemmas = TableLemmatizer(path)
        assert lemmas.lemmatize("women", "NOUN") == "woman" and lemmas.lemmatize("left", "ADJ") == "left"
        assert lemmas.lemmatize("women") == "women"                         # no tag, no row
        assert lemmas.rows() == {"NOUN": {"women": "woman"}, "VERB": {"left": "leave"}}   # rows that change nothing are not held
        again = pickle.loads(pickle.dumps(lemmas))
        assert again._rows is None and again.lemmatize("left", "VERB") == "leave"
        open(path, "w").write("one two\n")
        with pytest.raises(ValueError, match="line 1"):
            TableLemmatizer(path).lemmatize("a", "NOUN")
