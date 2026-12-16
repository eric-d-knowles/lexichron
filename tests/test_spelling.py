"""French œ and æ are written with plain letters before anything else is done."""
import json
import struct

import pytest

core = pytest.importorskip("ngramprep.ngram_prepare.kernel_cy")

import fake_rocks  # noqa: E402
from corpus_paths import derive_paths  # noqa: E402
from lexichron.stages import prepare as stage  # noqa: E402
from ngramprep.common_db import api as dbapi  # noqa: E402
from ngramprep.ngram_prepare.config import PrepareConfig, RunConfig  # noqa: E402
from ngramprep.ngram_prepare.pipeline import run_inputs  # noqa: E402
from ngramprep.ngram_prepare.processor import build_processor  # noqa: E402
from ngramprep.ngram_prepare.spelling import respell, respell_entries, respellings  # noqa: E402

FR = respellings("fr")


class Lemmatizer:
    _use_tags = True

    def __init__(self, language=None, **kw):
        pass

    def lemmatize(self, word, pos=None):
        return {"soeurs": "soeur", "yeux": "oeil"}.get(word, word)


def _proc(**kw):
    return build_processor(PrepareConfig(respell=FR, lemma_gen=Lemmatizer(), ascii_alpha_only=False,
                                         min_context_tokens=1, lower_every_letter=True, **kw))


def test_only_french_is_respelled():
    assert respell("S\u0153urs et C\u00e6cum, \u0152uvre", FR) == "Soeurs et Caecum, Oeuvre"
    assert all(respellings(lang) == () for lang in ("en", "de", "es", "it", "ru", "he", "zh"))
    assert respell_entries(["s\u0153ur", "fr\u00e8re", "soeur"], FR) == ["soeur", "fr\u00e8re"]


def test_both_spellings_become_one_token_and_reach_the_lemma():
    proc = _proc()
    for token in ("s\u0153urs_NOUN", "soeurs_NOUN", "S\u0153ur_NOUN", "S\u0152UR_NOUN", "soeur_NOUN"):
        assert proc(token.encode()) == b"soeur", token
    assert proc("\u0153il_NOUN".encode()) == proc(b"yeux_NOUN") == b"oeil"


def test_lists_match_the_respelled_token():
    proc = _proc(keep=("soeur_NOUN",), combine=("belle - soeur => belle-soeur",))
    assert proc("s\u0153urs_NOUN".encode()) == b"soeur_NOUN"
    assert proc("belle_ADJ -_. s\u0153ur_NOUN".encode()) == b"belle-soeur"


def test_other_languages_record_nothing_of_it(tmp_path):
    """So that a database made before this rule can still be resumed."""
    run = RunConfig(src_db=tmp_path, dst_db=tmp_path)
    assert "respell" not in run_inputs(PrepareConfig(), run)["transform"]
    assert run_inputs(PrepareConfig(respell=FR), run)["transform"]["respell"][0] == ["\u0153", "oe"]
    assert build_processor(PrepareConfig(lemmatize=False, min_context_tokens=1, ascii_alpha_only=False))(
        "f\u0153tus_NOUN".encode()) == "f\u0153tus".encode()


@pytest.fixture
def rocks(monkeypatch):
    import ngramprep.ngram_prepare.lemmatizer as lm
    import ngramprep.ngram_prepare.stopwords as sw
    fake_rocks.reset()
    monkeypatch.setattr(dbapi, "rs", fake_rocks)
    monkeypatch.setattr(sw, "load_stopwords", lambda lang: ({"les"}, lang))
    monkeypatch.setattr(lm, "CachedSpacyLemmatizer", Lemmatizer)


def _source(stub, n, records):
    paths = derive_paths(str(stub), n, "20200217", "fre")
    db = fake_rocks.open(str(paths["src_db"]), mode="rw", create_if_missing=True)
    with db.write_batch() as wb:
        for key, count in sorted((k.encode(), c) for k, c in records.items()):
            wb.put(key, struct.pack("<3Q", 1990, count, 1))
    db.close()
    return paths


def test_the_stage_respells_tokens_lists_and_a_vocabulary_file(rocks, tmp_path):
    common = dict(workers=2, mode="restart", spool_dir=str(tmp_path))
    _source(tmp_path, 1, {"s\u0153urs_NOUN": 3, "soeur_NOUN": 2, "fr\u00e8re_NOUN": 4, "les_DET": 9, "\u00c9tat_NOUN": 2, "\u00e9tat_NOUN": 5})
    _source(tmp_path, 2, {"fr\u00e8re_NOUN s\u0153ur_NOUN": 5})
    out = stage.prepare_ngrams(1, "20200217", "fre", str(tmp_path), keep=["s\u0153ur"], **common)
    data = {k: v for k, v in fake_rocks.dump(out).items() if not k.startswith(b"__")}
    assert {k.decode(): struct.unpack("<3Q", v)[1] for k, v in data.items()} == {"soeur": 5, "fr\u00e8re": 4, "\u00e9tat": 7}
    words = tmp_path / "words.txt"
    words.write_text("s\u0153ur\nfr\u00e8re\n", encoding="utf-8")
    for vocabulary in (None, str(words)):
        out = stage.prepare_ngrams(2, "20200217", "fre", str(tmp_path), vocabulary=vocabulary, **common)
        assert any("fr\u00e8re soeur".encode() in k for k in fake_rocks.dump(out)), vocabulary


def test_a_vocabulary_spelled_the_other_way_is_refused():
    made = {"transform": {"lowercase": True, "lemmatize": True, "lemmas": "x"}}
    with pytest.raises(ValueError, match="Prepare the 1-grams again"):
        stage._vocabulary_made_alike("db", made, True, True, "x", False, FR)
    made["transform"]["respell"] = json.loads(json.dumps(FR))
    stage._vocabulary_made_alike("db", made, True, True, "x", False, FR)


def test_accented_capitals_are_lowercased_in_french():
    proc = _proc(keep=("\u00e9gal_ADJ", "\u00e9cole", "\u00c9tat_PROPN"), combine=("\u00e9tat - major => \u00e9tat-major",))
    assert proc("\u00c9glise_NOUN \u00c9GLISE_NOUN frEr\u00c8_NOUN".encode()) == "\u00e9glise \u00e9glise frer\u00e8".encode()
    assert proc("\u00c9cole_NOUN \u00c9gal_ADJ".encode()) == "\u00e9cole \u00e9gal_ADJ".encode()      # entries in small letters take any
    assert proc("\u00c9tat_NOUN -_. Major_NOUN".encode()) == "\u00e9tat-major".encode()
    assert proc("\u00c9tat_PROPN \u00c9tat_NOUN".encode()) == "\u00c9tat_PROPN \u00e9tat".encode()    # one with a capital is that spelling
    assert _proc(lowercase=False)("\u00c9glise_NOUN".encode()) == "\u00c9glise".encode()


def test_other_languages_fold_a_to_z_alone(tmp_path):
    plain = PrepareConfig(lemmatize=False, min_context_tokens=1, ascii_alpha_only=False)
    assert build_processor(plain)("\u00c9GLISE_NOUN Cat_NOUN".encode()) == "\u00c9glise cat".encode()
    run = RunConfig(src_db=tmp_path, dst_db=tmp_path)
    assert "lower_every_letter" not in run_inputs(plain, run)["transform"]
    assert run_inputs(PrepareConfig(lower_every_letter=True), run)["transform"]["lower_every_letter"] is True
    made = {"transform": {"lowercase": True, "lemmatize": True, "lemmas": "x", "respell": [list(p) for p in FR]}}
    with pytest.raises(ValueError, match="accented capitals"):
        stage._vocabulary_made_alike("db", made, True, True, "x", False, FR, True)
