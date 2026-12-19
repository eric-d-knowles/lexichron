"""The lemma table made from Wiktionary entries: which links are followed,
what each choice changes, and what is written."""
import gzip
import json

import pytest

from lexichron import cli
from lexichron.lemma_table import (build_table, download_source, load_table, make_lemma_table, read_additions)


def head(word, pos, forms=(), gloss="a definition", tags=()):
    return {"word": word, "pos": pos, "senses": [{"glosses": [gloss], "tags": list(tags)}],
            "forms": [{"form": f, "tags": list(t)} for f, t in forms]}


def form(word, pos, of, tags, gloss=None):
    return {"word": word, "pos": pos,
            "senses": [{"glosses": [gloss or f"inflection of {of}"], "tags": ["form-of", *tags],
                        "form_of": [{"word": of}]}]}


SPANISH = [
    head("honrado", "adj", [("honrada", ["feminine"]), ("honrados", ["masculine", "plural"])]),
    form("honradas", "adj", "honrado", ["feminine", "plural"]),
    form("honrado", "verb", "honrar", ["participle", "past"]),
    form("honradas", "verb", "honrado", ["feminine", "plural", "participle"]),
    head("honrar", "verb"),
    form("apreciado", "verb", "apreciar", ["participle", "past"]),
    form("apreciadas", "verb", "apreciado", ["feminine", "plural", "participle"]),
    head("apreciar", "verb"),
    head("hija", "noun", [("hijas", ["plural"]), ("hijo", ["masculine"]), ("hijos", ["masculine", "plural"])]),
    head("hijo", "noun", [("hijos", ["plural"]), ("hija", ["feminine"])]),
    form("muchacha", "noun", "muchacho", ["feminine"], "female equivalent of muchacho: girl"),
    form("muchachas", "noun", "muchacha", ["feminine", "plural"], "plural of muchacha"),
    head("muchacho", "noun", [("muchachos", ["plural"])]),
    head("bueno", "adj"), head("mejor", "adj"),
    form("mejor", "adj", "bueno", ["comparative"], "comparative degree of bueno"),
    form("mosquito", "noun", "mosco", ["diminutive"], "diminutive of mosco"),
    head("mosco", "noun"),
    form("fue", "verb", "ir", ["third-person", "singular", "preterite"]),
    form("fue", "verb", "ser", ["third-person", "singular", "preterite"]),
    head("ir", "verb"), head("ser", "verb"),
    head("casa", "noun", [("casas", ["plural"])]),
    head("Casas", "name"),
    form("haiga", "verb", "haber", ["subjunctive", "nonstandard"]),
    head("haber", "verb"),
    {"word": "partes", "pos": "noun", "senses": [
        {"glosses": ["plural of parte"], "tags": ["form-of", "plural"], "form_of": [{"word": "parte"}]},
        {"glosses": ["genitalia"]}]},
    head("parte", "noun"),
]


def test_an_inflection_is_followed_to_its_headword_under_its_own_tag():
    table, counts = build_table(SPANISH, "es")
    assert table["honradas", "ADJ"] == "honrado"
    assert table["honradas", "VERB"] == "honrar"          # two steps: honradas, honrado, honrar
    assert table["casas", "NOUN"] == "casa"               # and not the surname
    assert table["hijos", "NOUN"] == "hijo" and table["hijas", "NOUN"] == "hija"
    assert counts["headwords"]["NOUN"] >= 5


def test_other_words_and_nonstandard_forms_are_not_followed():
    table, _ = build_table(SPANISH, "es")
    assert table["mosquito", "NOUN"] == "mosquito"        # a diminutive is its own word
    assert ("haiga", "VERB") not in table                 # nonstandard: no entry, so it stays as written
    assert ("casas", "VERB") not in table


def test_another_spelling_is_not_a_headword_and_an_unlabelled_inflection_is_a_link():
    german = [head("Name", "noun"), head("anderer", "adj"),
              {"word": "Namen", "pos": "noun", "senses": [
                  {"glosses": ["alternative form of Name"], "tags": ["alt-of"], "alt_of": [{"word": "Name"}]},
                  {"glosses": ["inflection of Name:"], "tags": ["form-of", "plural"], "form_of": [{"word": "Name"}]}]},
              {"word": "andere", "pos": "adj", "senses": [
                  {"glosses": ["inflection of anderer"], "tags": ["form-of"], "form_of": [{"word": "anderer"}]}]}]
    german += [head("Butter", "noun", tags=["dialectal", "feminine"]), head("zittern", "verb"),
               form("Zittern", "noun", "zittern", ["gerund", "neuter", "strong"], "gerund of zittern, trembling")]
    german[-1]["senses"][0]["form_of"].append({"word": "trembling"})
    table, counts = build_table(german, "de")
    assert table["butter", "NOUN"] == "butter"            # a label on a definition does not unmake a headword
    assert table["zittern", "NOUN"] == "zittern"          # the noun made from the verb is its own word
    assert table["namen", "NOUN"] == "name" and table["andere", "ADJ"] == "anderer"
    assert counts["words_with_several_headwords"] == 0


def test_gendered_nouns():
    apart, _ = build_table(SPANISH, "es")
    assert apart["muchacha", "NOUN"] == "muchacha" and apart["muchachas", "NOUN"] == "muchacha"
    merged, _ = build_table(SPANISH, "es", gendered_nouns="merge")
    assert merged["muchachas", "NOUN"] == "muchacho"


def test_comparatives():
    fold, _ = build_table(SPANISH, "es", frequencies={("bueno", "ADJ"): 9, ("mejor", "ADJ"): 5})
    assert fold["mejor", "ADJ"] == "bueno"
    keep, _ = build_table(SPANISH, "es", comparatives="keep")
    assert keep["mejor", "ADJ"] == "mejor"


def test_a_participle_under_the_adjective_tag():
    adjective, counts = build_table(SPANISH, "es")
    assert adjective["apreciado", "ADJ"] == "apreciado" and adjective["apreciadas", "ADJ"] == "apreciado"
    assert adjective["honradas", "ADJ"] == "honrado"
    assert counts["participle_rows_added"] == 2
    verb, _ = build_table(SPANISH, "es", participles="verb")
    assert verb["apreciadas", "ADJ"] == "apreciar" and verb["honradas", "ADJ"] == "honrar"
    assert verb["honrado", "ADJ"] == "honrar"


def test_german_participles_take_the_adjective_endings():
    german = [form("festgestellt", "verb", "feststellen", ["participle", "past"]), head("feststellen", "verb"),
              head("Frau", "noun", [("Frauen", ["plural", "nominative"]), ("Frauchen", ["diminutive", "neuter"])])]
    table, _ = build_table(german, "de")
    assert table["festgestellten", "ADJ"] == "festgestellt" and table["festgestelltes", "ADJ"] == "festgestellt"
    assert table["frauen", "NOUN"] == "frau" and ("frauchen", "NOUN") not in table
    assert ("apreciadoen", "ADJ") not in build_table(SPANISH, "es")[0]


def test_several_headwords_are_settled_by_frequency():
    table, counts = build_table(SPANISH, "es", frequencies={("ser", "VERB"): 9, ("ir", "VERB"): 5})
    assert table["fue", "VERB"] == "ser" and counts["settled_by_frequency"] >= 1
    table, counts = build_table(SPANISH, "es")
    assert table["fue", "VERB"] == "ir"                   # no counts: the shortest
    assert counts["settled_by_frequency"] == 0 and counts["words_with_several_headwords"] >= 2


def test_a_headword_that_is_a_form_of_another_gives_way_unless_far_more_used():
    assert build_table(SPANISH, "es")[0]["partes", "NOUN"] == "parte"
    common = {("parte", "NOUN"): 10, ("partes", "NOUN"): 15}       # a plural used more than its singular
    assert build_table(SPANISH, "es", frequencies=common)[0]["partes", "NOUN"] == "parte"
    own = {("parte", "NOUN"): 10, ("partes", "NOUN"): 30}          # people and person
    assert build_table(SPANISH, "es", frequencies=own)[0]["partes", "NOUN"] == "partes"
    assert build_table(SPANISH, "es", frequencies=own, own_entry_factor=5)[0]["partes", "NOUN"] == "parte"
    german = [head("Ei", "noun", [("Eis", ["genitive", "singular"])]),                        # a minor form
              form("Eis", "noun", "Ei", ["genitive", "singular"]), head("Eis", "noun")]
    assert build_table(german, "de", frequencies={("eis", "NOUN"): 12, ("ei", "NOUN"): 10})[0]["eis", "NOUN"] == "eis"
    assert build_table(german, "de", frequencies={("eis", "NOUN"): 8, ("ei", "NOUN"): 10})[0]["eis", "NOUN"] == "ei"


def test_french_is_respelled_as_prepare_respells_it():
    french = [head("sœur", "noun", [("sœurs", ["plural"])])]
    table, _ = build_table(french, "fr")
    assert table["soeurs", "NOUN"] == "soeur" and ("sœurs", "NOUN") not in table


def test_additions_come_last(tmp_path):
    extra = tmp_path / "extra.txt"
    extra.write_text("# ours\nBuen ADJ bueno\nfue\tVERB\tir\n", encoding="utf-8")
    table, counts = build_table(SPANISH, "es", frequencies={("ser", "VERB"): 9},
                                additions=read_additions(extra))
    assert table["buen", "ADJ"] == "bueno" and table["fue", "VERB"] == "ir" and counts["additions"] == 2
    extra.write_text("buen ADJECTIVE bueno\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        read_additions(extra)


def test_a_choice_must_be_one_of_its_values():
    with pytest.raises(ValueError, match="comparatives"):
        build_table(SPANISH, "es", comparatives="sometimes")


def _extract(path):
    with gzip.open(path, "wt", encoding="utf-8") as out:
        for entry in SPANISH:
            out.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return path


def test_the_extract_is_downloaded_once_and_recorded(tmp_path):
    (tmp_path / "published").mkdir()
    published = _extract(tmp_path / "published" / "x.jsonl.gz")
    got = download_source("es", tmp_path / "tables", url=published.as_uri())
    record = json.loads((got.parent / (got.name + ".json")).read_text())
    assert got.read_bytes() == published.read_bytes() and record["bytes"] == published.stat().st_size
    assert len(record["sha256"]) == 64 and not list(got.parent.glob("*.part"))
    published.unlink()                                    # there already: nothing is fetched
    assert download_source("es", tmp_path / "tables", url=published.as_uri()) == got
    with pytest.raises(ValueError, match="no Wiktionary extract"):
        download_source("xx", tmp_path / "tables")


def test_a_table_is_written_with_its_record(tmp_path):
    source = _extract(tmp_path / "es.jsonl.gz")
    record = make_lemma_table("es", str(tmp_path / "tables"), name="es-merged", gendered_nouns="merge",
                              source=str(source))
    path = tmp_path / "tables" / "es-merged.tsv"
    assert record["table"] == str(path) and record["choices"]["gendered_nouns"] == "merge"
    assert load_table(path)["muchachas", "NOUN"] == "muchacho"
    assert json.loads(path.with_suffix(".json").read_text())["source"]["sha256"] == record["source"]["sha256"]
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == sorted(lines) and all(len(line.split("\t")) == 3 for line in lines)


def test_the_command_line(tmp_path, capsys):
    source = _extract(tmp_path / "es.jsonl.gz")
    assert cli.main(["lemmas", "es", str(tmp_path / "t"), "--source", str(source), "--comparatives", "keep"]) == 0
    assert "Wrote" in capsys.readouterr().out
    assert load_table(tmp_path / "t" / "es.tsv")["mejor", "ADJ"] == "mejor"
    assert cli.main(["lemmas", "es", str(tmp_path / "t"), "--source", str(tmp_path / "none.gz")]) == 1


def test_the_tables_in_a_directory(tmp_path):
    from lexichron.lemma_table import tables_in
    source = _extract(tmp_path / "es.jsonl.gz")
    lines = []
    make_lemma_table("es", str(tmp_path / "t"), source=str(source),
                     progress=lambda line, done=None, total=None: lines.append(line) if done is None else None)
    make_lemma_table("es", str(tmp_path / "t"), name="es-verbs", participles="verb", source=str(source))
    held = tables_in(tmp_path / "t")
    assert list(held) == ["es", "es-verbs"] and held["es-verbs"]["choices"]["participles"] == "verb"
    assert lines == ["Reading the dictionary", "Finding each word's lemma", "Writing the table"]
    assert tables_in(tmp_path / "none") == {}


def test_making_a_table_can_be_cancelled(tmp_path):
    from lexichron.lemma_table import Cancelled
    source = _extract(tmp_path / "es.jsonl.gz")
    asked = []

    def stop():
        asked.append(1)
        return len(asked) > 1                             # lets the work start, then stops it

    with pytest.raises(Cancelled):
        make_lemma_table("es", str(tmp_path / "t"), source=str(source), stop=stop)
    assert not list((tmp_path / "t").glob("*")) if (tmp_path / "t").exists() else True
    with pytest.raises(Cancelled):
        build_table(SPANISH, "es", stop=lambda: True)
    (tmp_path / "published").mkdir()
    published = _extract(tmp_path / "published" / "x.jsonl.gz")
    with pytest.raises(Cancelled):                        # a download leaves no half file behind
        download_source("es", tmp_path / "d", url=published.as_uri(), stop=lambda: True)
    assert not list((tmp_path / "d" / "sources").iterdir())
    make_lemma_table("es", str(tmp_path / "t"), source=str(source), stop=lambda: False)
    assert (tmp_path / "t" / "es.tsv").is_file()


def test_progress_says_how_far_each_step_is(tmp_path, monkeypatch):
    import lexichron.lemma_table as lt
    monkeypatch.setattr(lt, "REPORT_EVERY", 0)            # every report, not a few a second
    monkeypatch.setattr(lt, "CHECK_EVERY", 5)
    (tmp_path / "published").mkdir()
    published = _extract(tmp_path / "published" / "kaikki.org-dictionary-Spanish.jsonl.gz")
    monkeypatch.setattr(lt, "SOURCE_URL", published.as_uri().replace("Spanish", "{name}"))
    seen = []
    make_lemma_table("es", str(tmp_path / "t"), progress=lambda line, done, total: seen.append((line, done, total)))
    steps = [line for line, done, _ in seen if done is None]
    assert steps[0].startswith("Downloading") and steps[1:] == [
        "Reading the dictionary", "Finding each word's lemma", "Writing the table"]
    size = published.stat().st_size
    assert (steps[0], size, size) in seen                 # the download, in bytes of its length
    read = [(done, total) for line, done, total in seen if line == "Reading the dictionary" and done is not None]
    assert read and all(total == size and 0 <= done <= size for done, total in read)
    words = [(done, total) for line, done, total in seen if line.startswith("Finding") and done is not None]
    assert words and all(0 <= done <= total for done, total in words)


ENGLISH = [
    head("foot", "noun", [("feet", ["plural"])]),
    form("feet", "noun", "foot", ["plural"]), head("feet", "noun", tags=["obsolete"]),   # also an old word for a feat
    head("study", "noun"), form("studies", "noun", "study", ["plural"]), head("studies", "noun"),
    head("lay", "verb", [("laid", ["past"])]), head("lie", "verb"),
    form("laid", "verb", "lay", ["past"]), form("laid", "verb", "lie", ["past", "colloquial"]),
    head("have", "verb"), form("hath", "verb", "have", ["archaic", "third-person", "present"]),
    head("fit", "verb", [("fits", ["third-person"])]), head("fight", "verb", [("fit", ["past", "dated"])]),
    head("use", "verb", [("used", ["past"])]), head("used", "verb"),                     # used to: no forms of its own
    head("find", "verb"), form("found", "verb", "find", ["past"]), head("found", "verb", [("founded", ["past"])]),
    head("octal", "noun", [("oct", ["abbreviation"])]),
    head("good", "adj"), head("well", "adj"),
    {"word": "better", "pos": "adj", "senses": [{"glosses": ["comparative degree of good and well"],
     "tags": ["form-of", "comparative"], "form_of": [{"word": "good and well"}]}, {"glosses": ["greater"]}]},
    head("Herz", "noun", [("Herzen", ["plural"])], tags=["rare"]), head("Herzen", "noun"),   # "rare" is its gender
]


def test_labels_decide_between_a_word_and_what_it_is_a_form_of():
    counts = {("feet", "NOUN"): 50, ("foot", "NOUN"): 10, 
              ("study", "NOUN"): 10, ("studies", "NOUN"): 12, ("lie", "VERB"): 90, ("lay", "VERB"): 10,
              ("used", "VERB"): 90, ("use", "VERB"): 10, ("found", "VERB"): 15, ("find", "VERB"): 10,
              ("automatic", "ADJ"): 90, ("dubious", "ADJ"): 10, ("good", "ADJ"): 90, ("better", "ADJ"): 20,
              ("herz", "NOUN"): 9, ("herzen", "NOUN"): 2}
    for frequencies in (counts, None):
        table, _ = build_table(ENGLISH, "en", frequencies=frequencies)
        assert table["feet", "NOUN"] == "foot"            # its own definition is obsolete, however much it is used
        assert table["studies", "NOUN"] == "study"
        assert table["laid", "VERB"] == "lay"             # not the colloquial lie
        assert table["hath", "VERB"] == "have"            # an archaic link, with no other to follow
        assert table["fit", "VERB"] == "fit"              # not the dated past of fight
        assert table["used", "VERB"] == "use"             # a verb with no forms of its own
        assert table["found", "VERB"] == "find" and table["founded", "VERB"] == "found"
        assert ("oct", "NOUN") not in table               # an abbreviation is not a form
        assert table["better", "ADJ"] == ("good" if frequencies else "well")   # "good and well" names two words
        assert table["herzen", "NOUN"] == "herz"


def test_german_adjectives_get_their_declined_forms():
    german = [head("filmisch", "adj"),                                     # no forms listed at all
              head("schön", "adj", [("schöner", ["comparative"]), ("am schönsten", ["superlative"]),
                                    ("schöne", ["nominative", "feminine"])]),
              head("böse", "adj"), head("schöner", "noun"),
              head("fest", "adj"), head("feste", "adj")]                   # a headword is not overwritten
    table, counts = build_table(german, "de")
    assert table["filmische", "ADJ"] == table["filmischem", "ADJ"] == "filmisch"
    assert table["schönere", "ADJ"] == table["schönsten", "ADJ"] == table["schönstes", "ADJ"] == "schön"
    assert table["bösen", "ADJ"] == "böse" and table["feste", "ADJ"] == "feste"
    assert counts["adjective_rows_added"] > 20 and ("schönere", "NOUN") not in table
    kept, _ = build_table(german, "de", comparatives="keep")
    assert ("schönere", "ADJ") not in kept and kept["schönes", "ADJ"] == "schön"
    english, counts = build_table([head("kind", "adj")], "en")             # English adjectives are not declined
    assert ("kinde", "ADJ") not in english and counts["adjective_rows_added"] == 0


def test_a_form_entry_passes_its_listed_forms_on():
    french = [head("adopter", "verb"),
              {"word": "adopté", "pos": "verb", "forms": [{"form": "adoptée", "tags": ["feminine"]},
                                                           {"form": "adoptés", "tags": ["masculine", "plural"]}],
               "senses": [{"glosses": ["past participle of adopter"], "tags": ["form-of", "participle", "past"],
                           "form_of": [{"word": "adopter"}]}]},
              head("soumettre", "verb"),
              form("soumis", "verb", "soumettre", ["participle", "past"], "past participle of soumettre"),
              form("soumis", "verb", "soumis", ["masculine", "participle", "plural"], "masculine plural of soumis"),
              form("soumise", "verb", "soumis", ["feminine", "participle", "singular"], "feminine singular of soumis")]
    table, _ = build_table(french, "fr")
    assert table["adoptée", "VERB"] == table["adoptés", "VERB"] == table["adopté", "VERB"] == "adopter"
    assert table["adoptée", "ADJ"] == table["adopté", "ADJ"] == "adopté"       # under the adjective tag, the participle
    assert table["soumise", "VERB"] == table["soumis", "VERB"] == "soumettre"  # a link to itself makes no headword
    assert build_table(french, "fr", participles="verb")[0]["adoptée", "ADJ"] == "adopter"


def test_a_noun_made_from_a_verb_spelled_alike_is_still_a_headword():
    german = [head("vertrauen", "verb"),
              form("Vertrauen", "noun", "vertrauen", ["gerund", "neuter"], "gerund of vertrauen")]
    assert build_table(german, "de")[0]["vertrauen", "NOUN"] == "vertrauen"
