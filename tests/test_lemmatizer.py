"""The lemmatizer: a token's part of speech is used where spaCy's tables can
vouch for the result, and the lookup table decides everywhere else.

The rule is tested on small hand-made tables (no model needed), then against
the English model's own tables where it is installed."""
import pytest

from ngramprep.ngram_prepare.lemmatizer import CachedSpacyLemmatizer, SpacyLemmatizer


def _made(lookup, tables, use_tags=True):
    """A lemmatizer over hand-made tables, without loading a model."""
    lem = object.__new__(SpacyLemmatizer)
    lem._lookup_table = lookup
    lem.use_tags = use_tags
    lem._tag_tables = tables if use_tags else {}
    return lem


LOOKUP = {"building": "build", "buildings": "building", "leaves": "leave", "left": "leave", "saw": "see",
          "better": "well", "years": "year", "glasses": "glass", "women": "woman", "pass": "pass",
          "truer": "TRUE"}
TABLES = {
    # (irregular forms, base forms, suffix rules)
    "noun": ({"leaves": "leaf", "women": "woman"},
             {"building", "leaf", "leave", "saw", "year", "years", "glass", "glasses", "woman", "business", "pass", "pas"},
             [("s", ""), ("ses", "s"), ("es", "")]),
    "verb": ({"saw": "see", "left": "leave"}, {"build", "leave", "see", "saw", "pass"}, [("s", ""), ("ing", "")]),
    "adj": ({"better": "good"}, {"left", "good", "well"}, [("er", "")]),
}


def test_an_irregular_form_listed_for_the_part_of_speech_wins():
    lem = _made(LOOKUP, TABLES)
    assert lem.lemmatize("leaves", "NOUN") == "leaf"          # the lookup says leave
    assert lem.lemmatize("saw", "VERB") == "see"              # although "to saw" is a verb too
    assert lem.lemmatize("left", "VERB") == "leave"
    assert lem.lemmatize("better", "ADJ") == "good"           # the lookup says well


def test_the_lookup_stands_when_it_is_a_lemma_this_part_of_speech_can_have():
    lem = _made(LOOKUP, TABLES)
    # "years" and "glasses" are listed as base forms in their own right (old age; spectacles),
    # but the plural reading is legitimate and is what the lookup gives: no change
    assert lem.lemmatize("years", "NOUN") == "year"
    assert lem.lemmatize("glasses", "NOUN") == "glass"
    assert lem.lemmatize("buildings", "NOUN") == "building"
    assert lem.lemmatize("leaves", "VERB") == "leave"
    # a rule that happens to yield another word ("pas") does not override a lookup that keeps the word
    assert lem.lemmatize("pass", "NOUN") == "pass"


def test_the_tag_decides_when_the_lookup_is_not_a_lemma_of_that_part_of_speech():
    lem = _made(LOOKUP, TABLES)
    assert lem.lemmatize("building", "NOUN") == "building"    # a noun in its own right; "build" is not a noun here
    assert lem.lemmatize("building", "VERB") == "build"
    assert lem.lemmatize("saw", "NOUN") == "saw"
    assert lem.lemmatize("left", "ADJ") == "left"


def test_nothing_is_stripped_from_a_word_the_tables_do_not_vouch_for():
    """What spaCy's rule lemmatizer does with only a coarse tag: business -> busines."""
    lem = _made(LOOKUP, TABLES)
    assert lem.lemmatize("business", "NOUN") == "business"    # a known base form: left alone
    assert lem.lemmatize("blorfs", "NOUN") == "blorfs"        # unknown: no rule result is a known word
    assert lem.tag_lemmas("blorfs", "NOUN") == (None, [])
    assert lem.lemmatize("zxqing", "VERB") == "zxqing"


def test_without_a_usable_tag_the_lookup_decides():
    lem = _made(LOOKUP, TABLES)
    for pos in (None, "", "PROPN", "DET", "PRON", "X", "ADV"):       # no tables for these here
        assert lem.lemmatize("building", pos) == "build", pos
        assert lem.lemmatize("leaves", pos) == "leave", pos
    # a cased token is not looked up in the (lowercase) tables
    assert lem.lemmatize("Leaves", "NOUN") == "Leaves" and lem.tag_lemmas("Leaves", "NOUN") == (None, [])
    assert lem.lemmatize("truer", "ADJ") == "TRUE"            # the lookup's answer as it is; the kernel lowercases
    # and with tags turned off it is the lookup alone
    off = _made(LOOKUP, TABLES, use_tags=False)
    assert off.lemmatize("building", "NOUN") == "build" and off.lemmatize("leaves", "NOUN") == "leave"


# ---- against the English model ------------------------------------------------

@pytest.fixture(scope="module")
def english():
    spacy = pytest.importorskip("spacy")
    try:
        return CachedSpacyLemmatizer(language="en") if spacy.util.is_package("en_core_web_sm") else pytest.skip("no English model")
    except OSError:
        pytest.skip("no English model")


def test_english_tags_separate_what_the_lookup_merges(english):
    cases = {  # (word, tag): (lookup, with the tag)
        ("building", "NOUN"): ("build", "building"), ("building", "VERB"): ("build", "build"),
        ("meeting", "NOUN"): ("meet", "meeting"), ("meeting", "VERB"): ("meet", "meet"),
        ("leaves", "NOUN"): ("leave", "leaf"), ("leaves", "VERB"): ("leave", "leave"),
        ("left", "ADJ"): ("leave", "left"), ("left", "VERB"): ("leave", "leave"),
        ("saw", "NOUN"): ("see", "saw"), ("saw", "VERB"): ("see", "see"),
        ("better", "ADJ"): ("well", "good"), ("better", "ADV"): ("well", "well"),
    }
    for (word, tag), (looked_up, tagged) in cases.items():
        assert english.lookup(word) == looked_up, word
        assert english.lemmatize(word, tag) == tagged, (word, tag)
        assert english.lemmatize(word) == looked_up, word


def test_english_leaves_ordinary_words_as_the_lookup_has_them(english):
    for word, tag in (("years", "NOUN"), ("days", "NOUN"), ("times", "NOUN"), ("arms", "NOUN"), ("glasses", "NOUN"),
                      ("women", "NOUN"), ("children", "NOUN"), ("was", "VERB"), ("has", "VERB"), ("running", "VERB"),
                      ("pass", "NOUN"), ("boss", "NOUN"), ("gas", "NOUN"), ("news", "NOUN"), ("data", "NOUN")):
        assert english.lemmatize(word, tag) == english.lookup(word), (word, tag)
    # the words spaCy's rule lemmatizer truncates when given only a coarse tag
    for word in ("business", "success", "glass", "analysis", "blorfs"):
        assert english.lemmatize(word, "NOUN") == word
    # tags without tables, and hyphenated tokens the tables do not list
    assert english.lemmatize("parks", "PROPN") == english.lookup("parks")
    assert english.lemmatize("human-beings", "NOUN") == "human-beings"


def test_cached_lemmatizer_survives_pickling_with_its_setting():
    import pickle
    lem = pickle.loads(pickle.dumps(CachedSpacyLemmatizer(language="en", use_tags=False)))
    assert lem._use_tags is False and lem._initialized is False
    assert pickle.loads(pickle.dumps(CachedSpacyLemmatizer(language="en")))._use_tags is True


# ---- against the French model -------------------------------------------------

def test_a_lookup_entry_may_be_a_list():
    """spaCy's French table maps a form to a list of one lemma."""
    lem = _made({"femmes": ["femme"], "vide": []}, {})
    assert lem.lookup("femmes") == "femme" and lem.lemmatize("femmes", "NOUN") == "femme"
    assert lem.lookup("vide") == "vide" and lem.lookup("femme") == "femme"


@pytest.fixture(scope="module")
def french():
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package("fr_core_news_sm"):
        pytest.skip("no French model")
    return CachedSpacyLemmatizer(language="fr")


def test_french_lemmas_are_words(french):
    for word, tag, lemma in (("femmes", "NOUN", "femme"), ("amicaux", "ADJ", "amical"), ("les", "DET", "le"),
                             ("soeurs", "NOUN", "soeur"), ("yeux", "NOUN", "oeil")):
        assert french.lemmatize(word, tag) == lemma, word


def test_french_tags_bring_feminine_adjectives_to_their_lemma(french):
    for word, lemma in (("agressive", "agressif"), ("active", "actif"), ("criminelle", "criminel"),
                        ("froides", "froid"), ("déterminée", "déterminé")):
        assert french.lemmatize(word, "ADJ") == lemma, word
    assert french.lemmatize("déterminée", "VERB") == "déterminer"


def test_madame_is_not_a_form_of_monsieur(french):
    assert french.lemmatize("madame", "NOUN") == "madame" and french.lemmatize("mesdames", "NOUN") == "madame"
    assert french.lemmatize("messieurs", "NOUN") == "monsieur"


def test_french_function_words_are_not_verbs(french):
    for word, tag in (("lui", "PRON"), ("cela", "PRON"), ("entre", "ADP"), ("sous", "ADP"), ("durant", "ADP"),
                      ("puis", "ADV")):
        assert french.lemmatize(word, tag) == word, word
    assert french.lemmatize("entre", "VERB") == "entrer" and french.lemmatize("puis", "VERB") == "pouvoir"
    assert french.lemmatize("les", "DET") == "le" and french.lemmatize("ils", "PRON") == "il"      # the others as before


def test_french_function_words_are_dropped_as_stopwords(french):
    from ngramprep.ngram_prepare.config import PrepareConfig
    from ngramprep.ngram_prepare.processor import build_processor
    from ngramprep.ngram_prepare.stopwords import load_stopwords
    proc = build_processor(PrepareConfig(lemma_gen=french, stop_set=frozenset(load_stopwords("fr")[0]),
                                         ascii_alpha_only=False, min_context_tokens=1))
    for token in ("lui_PRON", "Cela_PRON", "entre_ADP", "sous_ADP", "durant_ADP", "puis_CONJ", "puis_ADV"):
        assert proc(token.encode()) is None, token
    assert proc(b"entre_VERB peut_VERB") == b"entrer pouvoir"


def test_french_participles_used_as_adjectives_stay_adjectives(french):
    for base in ("motivé", "dominé", "rusé", "détesté", "résilient"):
        for ending in ("", "s", "e", "es"):
            assert french.lemmatize(base + ending, "ADJ") == base, base + ending
    assert french.lemmatize("craintes", "NOUN") == "crainte"
    assert french.lemmatize("motivée", "VERB") == "motiver" and french.lemmatize("détestés", "VERB") == "détester"
    assert french.lemmatize("privée", "ADJ") == "priver"       # the others as before


def test_french_participle_listed_with_its_tag_takes_every_form(french):
    from ngramprep.ngram_prepare.config import PrepareConfig
    from ngramprep.ngram_prepare.processor import build_processor
    proc = build_processor(PrepareConfig(keep=("motivé_ADJ",), lemma_gen=french, ascii_alpha_only=False,
                                         min_context_tokens=1, lower_every_letter=True))
    assert proc("Motivée_ADJ motivés_ADJ motivée_VERB".encode()).decode() == "motivé_ADJ motivé_ADJ motiver"


@pytest.fixture(scope="module")
def spanish():
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package("es_core_news_sm"):
        pytest.skip("no Spanish model")
    return CachedSpacyLemmatizer(language="es")


def test_spanish_nouns_are_not_given_a_verbs_lemma(spanish):
    for word, lemma in (("parte", "parte"), ("casas", "casa"), ("agua", "agua"), ("formas", "forma"), ("dudas", "duda"),
                        ("relaciones", "relación"), ("hermano", "hermano"), ("luces", "luz"), ("mujeres", "mujer")):
        assert spanish.lemmatize(word, "NOUN") == lemma, word
    assert spanish.lemmatize("casas", "VERB") == "casar"           # verbs keep the lookup


def test_spanish_feminine_nouns_are_not_forms_of_the_masculine(spanish):
    for word, lemma in (("hija", "hija"), ("hijas", "hija"), ("tía", "tía"), ("hermanas", "hermana"), ("hijos", "hijo")):
        assert spanish.lemmatize(word, "NOUN") == lemma, word


def test_spanish_adjectives_and_participles_have_the_masculine_singular(spanish):
    for base in ("abierto", "decidido", "honrado", "bueno", "malo", "homofóbico", "sereno", "tímido", "tercero"):
        for ending in ("o", "a", "os", "as"):
            assert spanish.lemmatize(base[:-1] + ending, "ADJ") == base, base[:-1] + ending
    for word, lemma in (("buen", "bueno"), ("tercer", "tercero"), ("capaces", "capaz"), ("española", "español"),
                        ("resilientes", "resiliente")):
        assert spanish.lemmatize(word, "ADJ") == lemma, word
    assert spanish.lemmatize("honrada", "VERB") == "honrar"


def test_spanish_function_words_are_dropped_as_stopwords(spanish):
    from ngramprep.ngram_prepare.config import PrepareConfig
    from ngramprep.ngram_prepare.processor import build_processor
    from ngramprep.ngram_prepare.stopwords import load_stopwords
    proc = build_processor(PrepareConfig(lemma_gen=spanish, stop_set=frozenset(load_stopwords("es")[0]),
                                         ascii_alpha_only=False, min_context_tokens=1, lower_every_letter=True))
    for token in ("para_ADP", "Como_CONJ", "sobre_ADP", "entre_ADP", "así_ADV", "uno_PRON", "nada_PRON", "cinco_DET",
                  "hemos_VERB", "Él_PRON", "Ella_PRON"):
        assert proc(token.encode()) is None, token
    assert proc("come_VERB".encode()) == b"comer"
