"""The Prepare kernel, one n-gram at a time: what combining, the list of
tokens kept as written, the transforms and the exclusion rules do to it."""
import pytest

core = pytest.importorskip("ngramprep.ngram_prepare.kernel_cy")

from ngramprep.ngram_prepare.config import PrepareConfig  # noqa: E402
from ngramprep.ngram_prepare.processor import build_processor  # noqa: E402
from ngramprep.ngram_prepare.sequences import keep_tables, parse_sequence, sequence_tables, sequence_tokens  # noqa: E402


class FakeLemmatizer:
    table = {"women": "woman", "running": "run", "children": "child", "fathers": "father", "boys": "boy",
             "is": "be", "was": "be", "beings": "being"}

    def lemmatize(self, word, pos="NOUN"):
        return self.table.get(word, word)


VOCABULARY = frozenset({b"woman", b"run", b"child", b"the", b"of", b"boy"})


def _proc(**kw):
    kw.setdefault("lemma_gen", FakeLemmatizer())
    kw.setdefault("lemmatize", kw["lemma_gen"] is not None)
    kw.setdefault("min_context_tokens", 1)
    return build_processor(PrepareConfig(**kw))


# ---- the vocabulary is looked up after the transforms -------------------------------------

def test_vocabulary_lookup_uses_lemmas():
    proc = _proc(vocabulary=VOCABULARY)
    assert proc(b"the women of the") == b"the woman of the"
    assert proc(b"The_DET children_NOUN running_VERB") == b"the child run"
    assert proc(b"the fathers of") == b"the <UNK> of"            # a lemma not in the vocabulary
    # without lemmatizing, the spelling is what is looked up
    assert _proc(vocabulary=VOCABULARY, lemma_gen=None)(b"the women of the") == b"the <UNK> of the"


class CaseChangingLemmatizer:
    """spaCy's English lookup table has four entries whose lemma is not
    lowercase: truer/truest -> TRUE, falser/falsest -> FALSE."""
    table = {"truer": "TRUE", "truest": "TRUE", "falser": "FALSE", "falsest": "FALSE"}

    def lemmatize(self, word, pos="NOUN"):
        return self.table.get(word, word)


def test_lemma_is_lowercased_too_when_lowercasing():
    lem = CaseChangingLemmatizer()
    proc = _proc(lemma_gen=lem, min_len=1)
    assert proc(b"truer_ADJ") == b"true" and proc(b"Truest_ADJ") == b"true" and proc(b"falsest") == b"false"
    assert _proc(lemma_gen=lem, vocabulary=frozenset({b"true", b"story"}))(b"truer story") == b"true story"
    # without lowercasing the lemma is taken as the table gives it
    assert _proc(lemma_gen=lem, lowercase=False, min_len=1)(b"truer") == b"TRUE"


# ---- tokens kept as written ---------------------------------------------------------------

def test_an_entry_is_the_token_as_it_should_appear():
    """boys keeps the plural apart from boy, whatever its capitals; Boys
    keeps that spelling alone; boy changes nothing about boys."""
    proc = _proc(keep=("boys",))
    assert proc(b"boys Boys BOYS boy") == b"boys boys boys boy"          # lowercased, never lemmatized
    proc = _proc(keep=("Boys",))
    assert proc(b"boys Boys BOYS boy") == b"boy Boys boy boy"            # the capitalized spelling, as it is
    proc = _proc(keep=("boy",))
    assert proc(b"boys Boys BOYS boy") == b"boy boy boy boy"
    # without lowercasing every entry is a spelling
    proc = _proc(keep=("boys",), lowercase=False)
    assert proc(b"boys Boys") == b"boys Boys"                            # Boys has no lemma in the table: left alone
    # tags are stripped before the match, as they are from what is written
    assert _proc(keep=("boys",))(b"Boys_NOUN run_VERB") == b"boys run"


def test_a_kept_token_passes_every_rule():
    rules = dict(stop_set=frozenset({"the", "is", "he", "be"}), min_len=3, alpha_only=True)
    proc = _proc(keep=("is", "he", "A.I.", "c3po"), **rules)
    # 'is' and 'he' are stopwords and short; 'was' is not listed and its lemma 'be' is a stopword;
    # 'him' is not 'he'; A.I. is that spelling alone; c3po is not alphabetic and any capitalization matches
    assert proc(b"He is Is was him") == b"he is is <UNK> him"
    assert proc(b"A.I. a.i. C3PO c3po") == b"A.I. <UNK> c3po c3po"
    # a token the transforms turn into an entry is kept too: 'be' escapes the stopword rule for is and was
    proc = _proc(keep=("be",), **rules)
    assert proc(b"is was be the") == b"be be be <UNK>"
    # in a vocabulary the list is what guarantees a token its place
    proc = _proc(keep=("women", "Boys"), vocabulary=VOCABULARY)
    assert proc(b"women Women woman Boys boys fathers") == b"women women woman Boys boy <UNK>"


def test_an_entry_must_be_one_token():
    with pytest.raises(ValueError, match="keep.*one token"):
        keep_tables(["working class"], True)
    assert keep_tables([], True) == (None, None) and keep_tables(None, False) == (None, None)
    exact, folded = keep_tables(["boys", "Boys", " he "], True)
    assert exact == {b"boys", b"Boys", b"he"} and folded == {b"boys", b"he"}
    exact, folded = keep_tables(["boys", "Boys"], False)
    assert exact == {b"boys", b"Boys"} and folded is None


# ---- combining ----------------------------------------------------------------------------

def test_sequences_become_one_token():
    proc = _proc(combine=("working class", "a . i . => A.I.", "human beings => human-being"), min_len=1,
                 alpha_only=False)
    assert proc(b"the working class in") == b"the working-class in"
    assert proc(b"The Working Class in") == b"the working-class in"      # a lowercase entry folds case
    assert proc(b"A . I . is") == b"A.I. be" and proc(b"a . i . is") == b"A.I. be"     # the token as named
    assert proc(b"Human Beings") == b"human-being"
    # the token is written as made: not lemmatized (beings), not excluded (the full stops, the hyphen)
    strict = _proc(combine=("working class", "a . i . => A.I."), stop_set=frozenset({"working-class"}), min_len=20)
    assert strict(b"working class a . i . women") == b"working-class A.I. <UNK>"
    # tags: the words are matched without them, and nothing written carries one
    assert proc(b"working_NOUN class_VERB in_ADP") == b"working-class in"
    assert proc(b"the_DET A_DET ._. I_PRON ._.") == b"the A.I."
    assert proc.stats_dict()["sequences_combined"] == 7


def test_a_sequence_with_a_capital_matches_that_spelling_alone():
    proc = _proc(combine=("New York", "AI Lab => AI-Lab"), min_len=1)
    assert proc(b"in New York today") == b"in New-York today"
    assert proc(b"in new york today") == b"in new york today"
    assert proc(b"the AI Lab and the ai lab") == b"the AI-Lab and the ai lab"
    # with lowercasing off nothing is folded: a lowercase entry is a spelling too
    proc = _proc(combine=("working class",), lowercase=False, min_len=1)
    assert proc(b"working class Working Class") == b"working-class Working Class"


def test_the_longest_sequence_at_a_position_wins():
    proc = _proc(combine=("new york", "new york city", "working class", "a b c d"), min_len=1)
    assert proc(b"in New York City today") == b"in new-york-city today"
    assert proc(b"in New York today") == b"in new-york today"
    assert proc(b"New York City working class") == b"new-york-city working-class"
    assert proc(b"a b c d") == b"a-b-c-d"
    assert proc(b"a b c") == b"a b c"                                    # no shorter entry: nothing
    assert proc(b"York City New York") == b"york city new-york"
    assert proc(b"in_ADP New_PROPN York_PROPN City_PROPN") == b"in new-york-city"


def test_combined_tokens_pass_a_vocabulary_and_shorten_the_ngram():
    proc = _proc(combine=("working class",), vocabulary=VOCABULARY, min_context_tokens=2)
    assert proc(b"the working class women") == b"the working-class woman"
    assert proc(b"working class") is None                                # one token is left: no context
    assert proc(b"fathers working class") is None                        # and one real token beside <UNK>


def test_sequence_entries():
    assert parse_sequence("a . i . => A.I.") == (["a", ".", "i", "."], "A.I.")
    assert parse_sequence("new york city => New York City") == (["new", "york", "city"], "New-York-City")
    assert parse_sequence("human being") == (["human", "being"], "human-being")
    assert parse_sequence("human being =>") == (["human", "being"], "human-being")     # blank: the default
    assert sequence_tokens(["working class", "a . i . => A.I.", "Working  Class"]) == ["working-class", "A.I.",
                                                                                         "Working-Class"]
    with pytest.raises(ValueError, match="not a sequence"):
        parse_sequence("working-class")
    assert sequence_tables(None, True) is None and sequence_tables([], False) is None
    exact, folded, firsts, longest = sequence_tables(["working class", "New York City"], True)
    assert longest == 3 and b"working" in firsts and set(folded) == {b"working class"}
    assert set(exact) == {b"New York City"}
    exact, folded, _firsts, _longest = sequence_tables(["working class"], False)
    assert folded is None and set(exact) == {b"working class"}


# ---- the token's tag reaches the lemmatizer -----------------------------------------------

class RecordingLemmatizer:
    def __init__(self): self.calls = []
    def lemmatize(self, word, pos=None):
        self.calls.append((word, pos))
        return {"buildings": "building", "women": "woman"}.get(word, word)


def test_kernel_hands_the_lemmatizer_each_tokens_own_tag():
    lem = RecordingLemmatizer()
    proc = _proc(lemma_gen=lem, min_len=1, alpha_only=False)
    assert proc(b"Buildings_NOUN building_VERB tall_ADJ quickly_ADV Paris_PROPN the_DET plain") == \
        b"building building tall quickly paris the plain"
    assert lem.calls == [("buildings", "NOUN"), ("building", "VERB"), ("tall", "ADJ"), ("quickly", "ADV"),
                         ("paris", "PROPN"), ("the", "DET"),
                         ("plain", None)]            # an untagged token is not taken for a noun


def test_kept_and_combined_tokens_never_reach_the_lemmatizer():
    lem = RecordingLemmatizer()
    proc = _proc(lemma_gen=lem, min_len=1, alpha_only=False, keep=("women",), combine=("human beings",))
    assert proc(b"Human_ADJ Beings_NOUN women_NOUN buildings_NOUN") == b"human-beings women building"
    assert lem.calls == [("buildings", "NOUN")]


# ---- an entry that names a part of speech ------------------------------------------------

class KindLemmatizer:
    table = {"kinder": "kind", "kinds": "kind", "meant": "mean"}

    def lemmatize(self, word, pos=None):
        return self.table.get(word, word)


def test_an_entry_with_a_tag_is_the_word_under_that_tag_alone():
    """kind_ADJ gives the adjective its own token, written with the tag;
    the word under any other tag, or with none, is still kind."""
    proc = _proc(keep=("kind_ADJ",), lowercase=True, lemma_gen=KindLemmatizer(), min_len=1)
    assert proc(b"a_DET kind_ADJ man_NOUN") == b"a kind_ADJ man"
    assert proc(b"a_DET Kind_ADJ man_NOUN") == b"a kind_ADJ man"            # a lowercase word folds case
    assert proc(b"a_DET kinder_ADJ man_NOUN") == b"a kind_ADJ man"          # reached by the transform
    assert proc(b"this_DET kind_NOUN of_ADP") == b"this kind of"
    assert proc(b"these_DET kinds_NOUN of_ADP") == b"these kind of"
    assert proc(b"a kind man") == b"a kind man"                             # no tag, so nothing to match
    # it is kept: no rule excludes it, a vocabulary included, while the plain word is held to the rules
    held = _proc(keep=("kind_ADJ",), lowercase=True, lemma_gen=KindLemmatizer(), min_len=1, vocabulary=frozenset({b"man"}))
    assert held(b"a_DET kinder_ADJ man_NOUN") == b"<UNK> kind_ADJ man"
    assert held(b"this_DET kind_NOUN man_NOUN") == b"<UNK> <UNK> man"


def test_a_tagged_entry_follows_the_capitalization_rule_on_its_word():
    # a capital in the word: that spelling alone, written as it is
    proc = _proc(keep=("Kind_ADJ",), lowercase=True, lemma_gen=KindLemmatizer(), min_len=1)
    assert proc(b"a_DET Kind_ADJ man_NOUN") == b"a Kind_ADJ man"
    assert proc(b"a_DET kind_ADJ man_NOUN") == b"a kind man"
    # without lowercasing nothing folds
    proc = _proc(keep=("kind_ADJ",), lowercase=False, lemma_gen=KindLemmatizer(), min_len=1)
    assert proc(b"a_DET Kind_ADJ man_NOUN") == b"a Kind man"
    assert proc(b"a_DET kinder_ADJ man_NOUN") == b"a kind_ADJ man"


def test_a_tagged_entry_is_tried_before_a_plain_one():
    proc = _proc(keep=("mean", "mean_ADJ", "kinds"), lowercase=True, lemma_gen=KindLemmatizer(), min_len=1)
    assert proc(b"a_DET mean_ADJ man_NOUN") == b"a mean_ADJ man"
    assert proc(b"they_PRON mean_VERB it_PRON") == b"they mean it"
    assert proc(b"they_PRON meant_VERB it_PRON") == b"they mean it"
    assert proc(b"all_DET kinds_NOUN of_ADP") == b"all kinds of"            # a plain entry still ignores the tag


def test_which_entries_are_tagged():
    from ngramprep.ngram_prepare.sequences import keep_tagged_tables, split_tag, tagged_entries
    assert split_tag("kind_ADJ") == ("kind", "ADJ") and split_tag("kind") == ("kind", None)
    assert split_tag("kind_adj") == ("kind_adj", None) and split_tag("snake_case") == ("snake_case", None)
    assert split_tag("_ADJ") == ("_ADJ", None)                              # a tag needs a word
    assert tagged_entries(["boy", "kind_ADJ", "Mean_VERB", "a_b"]) == ["kind_ADJ", "Mean_VERB"]
    assert keep_tagged_tables(["boy"], True) == (None, None)
    assert keep_tagged_tables(["kind_ADJ", "Mean_VERB"], True) == ({b"kind_ADJ", b"Mean_VERB"}, {b"kind_ADJ"})
    assert keep_tagged_tables(["kind_ADJ"], False) == ({b"kind_ADJ"}, None)
    # the token as it is in the prepared database, for the frequency rule
    assert keep_tables(["kind_ADJ"], True) == ({b"kind_ADJ"}, None)
