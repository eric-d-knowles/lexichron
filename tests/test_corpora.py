"""The corpora under a directory and their state (lexichron.corpora)."""
from pathlib import Path

from lexichron.corpora import corpus_info, scan_corpora, stage_prerequisites


def _corpus(root: Path, lang: str, n: int, *, db=False, pivoted=False, settings=False, searches=0, ensembles=0):
    d = root / "20200217" / lang / f"{n}gram_files"
    d.mkdir(parents=True, exist_ok=True)
    if db:
        (d / f"{n}grams.db").mkdir(); (d / f"{n}grams.db" / "CURRENT").write_text("x")
    if pivoted:
        (d / f"{n}grams_pivoted.db").mkdir(); (d / f"{n}grams_pivoted.db" / "CURRENT").write_text("x")
    if settings:
        (d / "lexichron.yaml").write_text("corpus: {}\n")
    for i in range(searches):
        (d / "tuning" / f"s{i}").mkdir(parents=True)
    for i in range(ensembles):
        (d / "models" / f"e{i}").mkdir(parents=True); (d / "models" / f"e{i}" / "train.json").write_text("{}")
    return d


def test_scan_finds_corpora_and_their_state(tmp_path):
    root = tmp_path / "corpora"
    a = _corpus(root, "eng-us", 5, db=True, pivoted=True, settings=True, searches=2, ensembles=1)
    b = _corpus(root, "eng", 1, db=True)
    _corpus(root, "fre", 2)                                   # an empty directory is not a corpus
    (root / "notes").mkdir(); (root / "20200217" / "eng" / "junk").mkdir()
    found = scan_corpora(root)
    assert [i.label for i in found] == ["eng · 20200217 · 1-grams", "eng-us · 20200217 · 5-grams"]
    us = found[1]
    assert us.dir == a and us.settings == a / "lexichron.yaml" and us.database and us.pivoted
    assert us.searches == 2 and us.ensembles == 1
    assert us.state == "acquired · prepared · 2 searches · 1 ensemble"
    one = found[0]
    assert one.dir == b and one.settings is None and one.database and not one.pivoted
    assert one.state == "acquired · not prepared: no vocabulary yet"
    # the 1-grams are filtered into a processed database and the vocabulary, never a pivoted one
    (b / "1grams_processed.db").mkdir(); (b / "1grams_processed.db" / "CURRENT").write_text("x")
    one = corpus_info(root, "20200217", "eng", 1)
    assert one.processed and not one.pivoted and one.state == "acquired · prepared: the vocabulary is built"
    assert stage_prerequisites(one)["tune"] is not None           # models are still not trained on 1-grams
    assert scan_corpora(tmp_path / "nowhere") == []


def test_prerequisites_follow_the_state(tmp_path):
    root = tmp_path / "corpora"
    fresh = corpus_info(root, "20200217", "ger", 3)
    assert not fresh.dir.exists() and fresh.state == "new: nothing acquired yet"
    pre = stage_prerequisites(fresh)
    assert pre["acquire"] is None and "Acquire first" in pre["prepare"] and "Prepare first" in pre["tune"] == pre["train"]
    assert "Train first" in pre["measure"]
    _corpus(root, "ger", 3, db=True)
    pre = stage_prerequisites(corpus_info(root, "20200217", "ger", 3))
    assert pre["prepare"] is None and pre["tune"] is not None
    _corpus(root, "ger", 3, pivoted=True)
    pre = stage_prerequisites(corpus_info(root, "20200217", "ger", 3))
    assert all(v is None for k, v in pre.items() if k != "measure") and "Train first" in pre["measure"]
    (root / "20200217" / "ger" / "3gram_files" / "models" / "e1").mkdir(parents=True)
    (root / "20200217" / "ger" / "3gram_files" / "models" / "e1" / "train.json").write_text("{}")
    assert all(v is None for v in stage_prerequisites(corpus_info(root, "20200217", "ger", 3)).values())
    assert all(v is None for v in stage_prerequisites(None).values())


def test_corpus_layout_is_where_every_stage_looks(tmp_path, monkeypatch):
    """One function says where a corpus keeps its databases, vocabulary,
    searches and ensembles; it agrees with the paths the acquire and filter
    engines build for themselves."""
    from lexichron.corpora import corpus_layout
    from ngramprep.ngram_acquire.db.build_path import build_db_path
    from corpus_paths import derive_paths
    five = corpus_layout(tmp_path, 5, "20200217", "eng-us")
    d = tmp_path / "20200217" / "eng-us" / "5gram_files"
    assert five.dir == d and five.raw_db == d / "5grams.db" == Path(build_db_path(str(tmp_path), 5, "20200217", "eng-us"))
    assert five.processed_db == d / "5grams_processed.db" and five.training_db == d / "5grams_pivoted.db"
    assert five.tuning == d / "tuning" and five.models == d / "models"
    assert five.raw_db == d / "5grams.db" and five.vocabulary == d / "5grams_processed.db" / "vocabulary.txt"
    # n-grams are held to the prepared unigrams, which are the vocabulary; its list is a file inside it
    one = corpus_layout(tmp_path, 1, "20200217", "eng-us")
    assert five.vocabulary_db == one.vocabulary_db == one.processed_db
    assert five.shared_vocabulary == one.vocabulary == one.shared_vocabulary
    assert one.vocabulary == tmp_path / "20200217" / "eng-us" / "1gram_files" / "1grams_processed.db" / "vocabulary.txt"
    # the stub may name an environment variable, expanded where the stage runs
    monkeypatch.setenv("LEXI_ROOT", str(tmp_path))
    assert corpus_layout("$LEXI_ROOT", 5, "20200217", "eng-us").dir == d


def test_the_state_says_when_the_vocabulary_a_filter_run_would_use_is_missing(tmp_path):
    """2-5-grams are filtered against the unigrams' vocabulary, and a Davies
    corpus's sentences against its tokens'. Filter is offered without it
    (the rules alone can do the work), and the state line says beforehand
    what the stage would otherwise ask for."""
    from lexichron.corpora import corpus_info, corpus_layout, stage_prerequisites

    def db(path):
        path.mkdir(parents=True, exist_ok=True); (path / "CURRENT").write_text("x")

    five = corpus_layout(tmp_path, 5, "20200217", "eng")
    db(five.raw_db)
    info = corpus_info(tmp_path, "20200217", "eng", 5)
    assert not info.vocabulary and stage_prerequisites(info)["prepare"] is None
    assert info.state == ("acquired · not prepared (no unigram vocabulary yet: prepare this corpus's 1-grams "
                          "first, or prepare these with No vocabulary)")
    five.shared_vocabulary.parent.mkdir(parents=True)
    five.shared_vocabulary.write_text("word\t1\n")
    assert corpus_info(tmp_path, "20200217", "eng", 5).state == "acquired · not prepared"
    # unigrams need no vocabulary, and a filtered corpus has nothing to be told
    one = corpus_layout(tmp_path, 1, "20200217", "ger")
    db(one.raw_db)
    assert corpus_info(tmp_path, "20200217", "ger", 1).state == "acquired · not prepared: no vocabulary yet"
    two = corpus_layout(tmp_path, 2, "20200217", "ger")
    db(two.raw_db); db(two.training_db)
    assert corpus_info(tmp_path, "20200217", "ger", 2).state == "acquired · prepared"
    # a Davies corpus's sentences, likewise
    text = corpus_layout(tmp_path, None, None, "coha", source="davies")
    db(text.raw_db)
    assert "no token vocabulary yet: prepare the tokens first" in \
        corpus_info(tmp_path, None, "coha", None, source="davies").state
