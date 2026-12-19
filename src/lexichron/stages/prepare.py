"""``lexichron prepare``: the Prepare stage from plain settings.

The stage turns an acquired database into the one the later stages read. It
transforms every token (combines listed word sequences, lowercases,
lemmatizes) and excludes what the rules name. Run on 1-grams it ends with
the frequency rule, and the database it leaves is the vocabulary; run on
longer n-grams it holds every token to that vocabulary and writes the
n-grams by year.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from lexichron.resources import available_cpus

__all__ = ["prepare_ngrams", "text_language_for", "source_is_untagged", "verified_source_totals"]

# Languages in which a token's tag is used for its lemma (see
# ngramprep.ngram_prepare.lemmatizer.SpacyLemmatizer.TAG_LANGUAGES).
TAG_LEMMA_LANGUAGES = ("en", "fr", "es")

# Google Books corpus id -> spaCy language code (stopwords and lemmatizer).
_CORPUS_LANGUAGE = {
    "eng": "en", "eng-us": "en", "eng-gb": "en", "eng-fiction": "en",
    "fre": "fr", "ger": "de", "ita": "it", "spa": "es", "rus": "ru", "heb": "he", "chi-sim": "zh",
}

# spaCy language code -> the dictionary the spell check uses
_SPELL_CHECK_LANGUAGE = {"en": "en_US", "fr": "fr_FR", "de": "de_DE", "it": "it_IT", "es": "es_ES", "ru": "ru_RU",
                         "he": "he_IL"}


def text_language_for(repo_corpus_id: str) -> str:
    try:
        return _CORPUS_LANGUAGE[repo_corpus_id]
    except KeyError:
        raise ValueError(f"no text language known for corpus {repo_corpus_id!r}; set text_language")


def _vocabulary_made_alike(vocabulary_db, made: dict, lowercase: bool, lemmatize: bool, lemmas: Optional[str],
                           untagged_source: bool, respell=(), every_letter: bool = False) -> None:
    """Refuse a vocabulary whose tokens were transformed another way.

    A vocabulary holds tokens as its own run wrote them, and a token of a
    longer n-gram is kept only if what it becomes is among them. Lowercased
    against not, lemmatized against not, or lemmas made with tags against
    the lookup's ("building" the noun against "build"): n-grams prepared
    one way and held to a vocabulary made the other would lose every token
    the two treat differently, without a word."""
    theirs = made.get("transform") or {}
    if [list(pair) for pair in theirs.get("respell") or []] != [list(pair) for pair in respell]:
        raise ValueError(f"The vocabulary {vocabulary_db} was made differently: its tokens do not spell letters such "
                         f"as œ the way this run would (French writes oe). Prepare the 1-grams again, with the same "
                         f"text_language as this run.")
    ours = {"lowercase": bool(lowercase), "lemmatize": bool(lemmatize), "lemmas": lemmas}
    differ = [k for k in ours if theirs.get(k) != ours[k]]
    if not differ:
        # after the lemmas: a lemma table lowercases every letter, and the table is what to name then
        if bool(theirs.get("lower_every_letter")) != bool(every_letter and lowercase) and theirs.get("lowercase") == bool(lowercase):
            raise ValueError(f"The vocabulary {vocabulary_db} was made differently: it does not lowercase accented "
                             f"capitals the way this run would (French makes État état). Prepare the 1-grams again, with "
                             f"the same text_language as this run.")
        return
    said = {"lowercase": ("lowercased", "not lowercased"), "lemmatize": ("lemmatized", "not lemmatized")}
    parts = []
    for key in differ:
        if key == "lemmas":
            if "lemmatize" not in differ:
                parts.append(f"its lemmas were made {theirs.get('lemmas')}, and this run would make them {lemmas}")
        else:
            parts.append(f"its tokens were {said[key][0 if theirs.get(key) else 1]}, and this run's would be "
                         f"{said[key][0 if ours[key] else 1]}")
    remedy = ("This run's source holds untagged n-grams, which have no tags to lemmatize by: use a vocabulary "
              "prepared from untagged 1-grams." if untagged_source and "lemmas" in differ else
              "Set this run's lowercase, lemmatize, lemmatize_by_tag and lemma_table as the vocabulary's were, or "
              "prepare the 1-grams again with the settings wanted.")
    raise ValueError(f"The vocabulary {vocabulary_db} was made differently: " + "; ".join(parts) + ". Tokens the "
                     f"two treat differently would not be found in it and would be dropped. {remedy}")


def _file_digest(path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as data:
        for block in iter(lambda: data.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _lemma_table(lemma_table: str, lang: str, lowercase: bool, raw_db) -> Path:
    """The table's path, or a refusal that says why it cannot be used here."""
    import json
    table = Path(lemma_table).expanduser()
    if not table.is_file():
        raise FileNotFoundError(f"lemma_table: no file at {table}. Give the path of a table that `lexichron "
                                f"lemmas` (or the UI's Lemma tables) made, or clear the setting to use spaCy.")
    record = table.with_suffix(".json")
    if record.is_file():
        try:
            made_for = json.loads(record.read_text(encoding="utf-8")).get("language")
        except (OSError, ValueError):
            made_for = None
        if made_for and made_for != lang:
            raise ValueError(f"lemma_table: {table} was made for the language {made_for!r}, and this corpus's "
                             f"text language is {lang!r}.")
    if not lowercase:
        raise ValueError("lemma_table needs lowercase: a table's words and lemmas are lowercase, so tokens left "
                         "in their own case would not be found in it. Turn lowercase on, or clear lemma_table.")
    if source_is_untagged(raw_db):
        raise ValueError("lemma_table: this corpus was acquired without tags (ngram_type: untagged), and a "
                         "table's rows are for a word under a part of speech, so no token would be found in it. "
                         "Acquire the corpus with tags, or clear lemma_table.")
    return table


def prepare_ngrams(
    ngram_size: int,
    repo_release_id: str,
    repo_corpus_id: str,
    db_path_stub: str,
    text_language: Optional[str] = None,
    combine: Optional[List[str]] = None,
    combine_file: Optional[str] = None,
    lowercase: bool = True,
    lemmatize: bool = True,
    lemmatize_by_tag: bool = True,
    lemma_table: Optional[str] = None,
    bin_size: int = 1,
    keep: Optional[List[str]] = None,
    keep_file: Optional[str] = None,
    drop_stopwords: bool = True,
    alpha_only: bool = True,
    ascii_only: Optional[bool] = None,
    min_len: int = 3,
    vocabulary_size: Optional[int] = 30_000,
    vocabulary_year_range: Optional[Tuple[int, int]] = None,
    vocabulary_spell_check: bool = False,
    vocabulary: Optional[str] = None,
    no_vocabulary: bool = False,
    min_context_tokens: Optional[int] = None,
    pivot: Optional[bool] = None,
    mode: str = "resume",
    workers: Optional[int] = None,
    verify_counts: bool = True,
    chunk_entries: int = 200_000,
    spool_dir: Optional[str] = None,
    progress_path: Optional[str] = None,
    source: str = "ngrams",
    unit: str = "sentences",
    treatment: Optional[str] = None,
) -> str:
    """
    Prepare an acquired database for training. 1-grams become the
    vocabulary: a database of the tokens that pass every rule, the frequency
    rule last. Longer n-grams are held to that vocabulary and written by
    year, which is what training reads.

    Args:
        ngram_size: N-gram size (1-5)
        repo_release_id: Release date in YYYYMMDD format (e.g., "20200217")
        repo_corpus_id: Corpus identifier (e.g., "eng", "eng-us")
        db_path_stub: Base directory for databases
        text_language: Language of the text for stopwords and lemmatization
            (spaCy code: en, fr, de, it, es, ru, he, zh). Default: derived
            from the corpus (eng-us -> en).
        combine: Word sequences that become one token (longer n-grams). An
            entry is two or more words: "working class" becomes
            working-class. "a . i . => A.I." names the token itself. A
            lowercase entry matches the words however the data capitalizes
            them (when lowercase is on); an entry with a capital matches
            that spelling alone. The longest entry at a position wins, the
            token takes the first word's tag, and it is written as made:
            never lemmatized, never excluded. An n-gram shrinks by the
            words a sequence loses, and the counts of n-grams that become
            the same are added.
        combine_file: A file of sequences to combine, for a long list: one
            entry per line as in combine; blank lines and lines that start
            with # are skipped. Its entries are added to combine.
        lemma_table: A lemma table to take lemmas from in place of spaCy:
            the path of a file ``lexichron lemmas`` made (word, tag, lemma
            on each line). A token's lemma is the row for its lowercased
            word and its own tag, and a token with no row stays as
            written. Needs lowercase and tagged n-grams. Every capital is
            lowercased, accented ones too, whatever the language, since
            that is how a table spells its words. lemmatize_by_tag has no
            say. The run records the table by its name and digest, and
            longer n-grams must use the table their vocabulary was made
            with.
        lowercase: Lowercase every token
        lemmatize: Reduce tokens to their lemma (women -> woman) using spaCy's
            lookup tables for text_language.
        lemmatize_by_tag: Use a token's part-of-speech tag when lemmatizing
            (English, French and Spanish, tagged n-grams). The lookup table has one lemma per
            spelling, so the noun "building" and the verb both become
            "build". With this on, a tagged noun, verb, adjective or adverb
            gets the lemma spaCy's tables give for that part of speech
            where they can vouch for it (an irregular form listed for it, or
            a known base form), and the lookup's lemma otherwise: building
            the noun stays "building", leaves the noun is "leaf", better the
            adjective is "good". Nothing is ever stripped from a word the
            tables do not know. A database of untagged n-grams has no tags,
            so it gets the lookup alone whatever this says.
        bin_size: Aggregate years into bins (1 = annual, 5 = five-year bins)
        keep: Tokens kept as written. Each entry is a token as it should
            appear in the prepared database; whatever transform would
            change it is skipped, and no rule excludes it, the frequency
            rule included. "boys" keeps the plural apart from "boy"
            (lowercased, not lemmatized: boys, Boys and BOYS all become
            boys). "Boys" keeps that capitalized spelling alone, as it is.
            "boy" changes nothing about how tokens are transformed (boys
            still becomes boy) and guarantees boy its place. On a corpus
            with part-of-speech tags an entry may end in one, as the corpus
            writes it: "kind_ADJ" gives the adjective a token of its own,
            kind_ADJ (kinder and kindest join it when lemmatizing), and
            every other kind is still kind. The tags are NOUN, VERB, ADJ,
            ADV, PRON, DET, ADP, NUM, CONJ, PROPN and X; the split is only
            as good as the corpus's tagging. Set it where
            the vocabulary is made, on the 1-grams (a Davies corpus's
            tokens): longer n-grams held to that vocabulary use its list,
            so both are transformed alike. Longer n-grams prepared with a
            vocabulary file of your own, or with none, take the list from
            their own settings.
        keep_file: A file of tokens to keep, for a long list: one per line;
            blank lines and lines that start with # are skipped. Its
            entries are added to keep.
        drop_stopwords: Exclude stopwords of text_language
        alpha_only: Exclude tokens that are not purely alphabetic
        ascii_only: With alpha_only, also exclude letters outside A-Z.
            Default: on for English, off for other languages
        min_len: Exclude tokens shorter than this
        vocabulary_size: The frequency rule (1-grams, a Davies corpus's
            tokens): of the tokens that pass the other rules, the N most
            frequent stay in the database, with every token of keep; the
            rest are deleted. None: no limit. Changing it means preparing
            the 1-grams again.
        vocabulary_year_range: Count toward vocabulary_size only tokens
            present in every year of [start, end], e.g. [1968, 2019]. Only
            the years the corpus has text for are required.
        vocabulary_spell_check: Count toward vocabulary_size only correctly
            spelled tokens (enchant)
        vocabulary: What longer n-grams are held to, when not the default:
            the path of a prepared 1-gram database, or of a file with one
            token per line. Tokens not in it are excluded, and the
            stopword, alphabetic and length rules are not applied. Default:
            the 1-gram database of this corpus and treatment, which
            preparing the 1-grams makes; without it the stage refuses to
            run unless no_vocabulary is set.
        no_vocabulary: Prepare longer n-grams with the stopword, alphabetic
            and length rules and no vocabulary. Rarely wanted: the result
            is far larger.
        min_context_tokens: Drop n-grams with fewer than this many tokens
            left after exclusion. Default: 1 for 1-grams, 2 for longer
        pivot: Write <n>grams_pivoted.db (keyed year-first, one record per
            year and n-gram: what training reads) instead of
            <n>grams_processed.db (keyed by n-gram). Default: on for
            longer n-grams. 1-grams are never pivoted: their database is
            the vocabulary.
        mode: "resume" continues from the destination's markers; "restart"
            deletes the destination first
        workers: Worker processes (default: CPUs - 1)
        verify_counts: Check the finished database against the run's own
            records (default True). Every work unit records the total
            occurrences and volume counts of what it read from the source,
            of what it emitted and of what it dropped. After compaction the
            destination is read once and must hold exactly what the units
            emitted, with every value's years in order; what the units read
            must add up to what the source database holds, where the
            acquisition that made it verified its own counts; and what they
            read must equal what they kept plus what they dropped. After
            the frequency rule, the database must hold exactly what was
            emitted less what the rule removed. A difference fails the run.
        chunk_entries: Entries per spooled chunk (bounds each worker's memory)
        spool_dir: Where workers write their files (default: $TMPDIR)
        progress_path: Progress document for this run (set by the CLI)
        source: The kind of corpus: ``ngrams`` (Google Books) or ``davies``.
            A Davies corpus has no ngram_size or repo_release_id (pass None).
        unit: For a Davies corpus, which of its two databases to prepare:
            ``tokens`` is treated as the 1-grams are (it becomes the
            vocabulary), ``sentences`` as longer n-grams are.
        treatment: Name of a version of the prepared corpus, for keeping
            more than one (letters, digits, ``-``, ``_``). With it,
            everything this stage writes goes under
            ``<corpus directory>/treatments/<treatment>/``; the acquired
            database is the corpus's own and is only read. Longer n-grams
            are held by default to the vocabulary of the same treatment,
            so prepare the 1-grams under this name first. None: the corpus
            directory itself.

    Returns:
        Path to the prepared database directory
    """
    from lexichron.corpora import corpus_layout
    from ngramprep.ngram_prepare import PrepareConfig, RunConfig, VocabularyRule, run_prepare
    from ngramprep.ngram_prepare import vocabulary as vocab
    from ngramprep.ngram_prepare.pipeline import LEMMAS_BY_TAG, LEMMAS_LOOKUP, LEMMAS_TABLE
    from ngramprep.ngram_prepare.sequences import clean_entries, keep_tables, parse_sequence, tagged_entries
    from ngramprep.ngram_prepare.spelling import LOWER_EVERY_LETTER, respell_entries, respellings
    from ngramprep.rangemap.engine import INPUTS_KEY
    from ngramprep.utilities.lists import with_list_file

    davies = source == "davies"
    if davies:
        from lexichron.davies.formats import corpus_format
        lang = text_language or corpus_format(repo_corpus_id).text_language
        layout = corpus_layout(db_path_stub, None, None, repo_corpus_id, source=source, unit=unit,
                               treatment=treatment)
        single = unit == "tokens"                # one token per record, as in 1-grams
        what, first = f"the corpus's {unit}", "the corpus's tokens (corpus.unit: tokens)"
    else:
        lang = text_language or text_language_for(repo_corpus_id)
        ngram_size = int(ngram_size)
        layout = corpus_layout(db_path_stub, ngram_size, repo_release_id, repo_corpus_id, treatment=treatment)
        single = ngram_size == 1
        what, first = f"{ngram_size}-grams", "this corpus's 1-grams"
    if ascii_only is None:
        ascii_only = lang == "en"
    if min_context_tokens is None:
        min_context_tokens = 1 if single else 2
    if pivot is None:
        pivot = not single
    if single and pivot:
        raise ValueError(f"{what[0].upper() + what[1:]} are not pivoted: the database they are prepared into is "
                         f"the vocabulary, keyed by token. Leave pivot unset.")
    if no_vocabulary and vocabulary:
        raise ValueError("no_vocabulary is set but a vocabulary is given as well; choose one")
    if single and (vocabulary or no_vocabulary):
        raise ValueError(f"{what[0].upper() + what[1:]} are not held to a vocabulary: preparing them makes one. "
                         f"Clear vocabulary and no_vocabulary.")
    if layout.treatment:
        print(f"Treatment:    {layout.treatment} ({layout.dir})")
    if lemma_table and not lemmatize:
        print("Lemmas:       none (lemmatize is off, so the lemma table is not used)")

    # ---- the two lists, spelled as the language's tokens will be
    table = _lemma_table(lemma_table, lang, lowercase, layout.raw_db) if lemmatize and lemma_table else None
    # a table spells its words with every capital lowercased, in any language
    respell, every_letter = respellings(lang), lang in LOWER_EVERY_LETTER or table is not None
    combine = respell_entries(clean_entries(with_list_file(combine, combine_file, "combine_file")), respell)
    keep = respell_entries(clean_entries(with_list_file(keep, keep_file, "keep_file")), respell)
    if combine:
        if single:
            raise ValueError(f"combine cannot apply to {what}: each record holds one token, so no sequence ever "
                             f"occurs. Set it where the longer n-grams (a Davies corpus's sentences) are prepared.")
        for entry in combine:
            words, _token = parse_sequence(entry)
            if not davies and len(words) > ngram_size:
                raise ValueError(f"combine: {entry!r} has {len(words)} words, which cannot occur in a "
                                 f"{ngram_size}-gram; drop it or prepare longer n-grams")
    keep_tables(keep, lowercase)                 # an entry that is not one token is refused here, before any work

    # ---- how lemmas are made
    by_tag = bool(lemmatize and lemmatize_by_tag and lang in TAG_LEMMA_LANGUAGES and table is None)
    # A source of untagged n-grams has no tags to use: every token gets the
    # lookup's lemma whatever the setting, and the run must say so, since a
    # vocabulary is matched to the n-grams by how their tokens were made.
    untagged = by_tag and source_is_untagged(layout.raw_db)
    if untagged:
        by_tag = False
    lemmas = (LEMMAS_BY_TAG if by_tag else LEMMAS_LOOKUP) if lemmatize else None
    if table is not None:
        lemmas = f"{LEMMAS_TABLE} {table.name} ({_file_digest(table)[:12]})"

    # ---- the vocabulary longer n-grams are held to
    words = vocabulary_source = None
    if not single and not no_vocabulary:
        chosen = Path(vocabulary) if vocabulary else layout.vocabulary_db
        if vocabulary and chosen.is_file():
            words = vocab.word_list(chosen)
            if respell:
                words = frozenset(w.encode("utf-8") for w in
                                  respell_entries((w.decode("utf-8") for w in words), respell))
            print(f"Vocabulary:   {chosen} ({len(words):,} tokens, from your file)")
        else:
            if not chosen.exists():
                if vocabulary:
                    raise FileNotFoundError(f"vocabulary: nothing at {chosen}. Give the path of a prepared 1-gram "
                                            f"database, or of a file with one token per line.")
                hint = f"Prepare {first} first"
                if layout.treatment:
                    # The default is the same treatment's vocabulary, never another's: n-grams
                    # held to a vocabulary made under other rules is the user's to ask for.
                    hint += (f", under the same treatment ({layout.treatment}): a treatment's vocabulary is its "
                             f"own. To use one made elsewhere, give its database in vocabulary")
                raise FileNotFoundError(
                    f"{what[0].upper() + what[1:]} are held to a vocabulary, and none was given or found at "
                    f"{chosen}. {hint}, or set no_vocabulary to prepare them with the rules alone.")
            words = vocab.database_vocabulary(chosen)
            made = _database_inputs(chosen, INPUTS_KEY)
            _vocabulary_made_alike(chosen, made, lowercase, lemmatize, lemmas, untagged, respell, every_letter)
            theirs = list(made.get("keep") or [])
            if keep and sorted(keep) != sorted(theirs):
                raise ValueError(
                    f"keep is set here and differs from the list the vocabulary {chosen} was made with. The tokens "
                    f"kept as written are part of how a vocabulary's tokens are made, so longer n-grams held to "
                    f"it use its list. Clear keep here, and change the list where {first} are prepared.")
            keep = theirs
            print(f"Vocabulary:   {chosen} ({len(words):,} tokens)")
            if keep:
                print(f"Kept as written: {', '.join(keep)} (the vocabulary's list)")
        vocabulary_source = str(chosen)

    named = tagged_entries(keep)
    if named and source_is_untagged(layout.raw_db):
        raise ValueError(f"keep: {', '.join(named)} name a part of speech, and this corpus was acquired without "
                         f"tags (ngram_type: untagged), so no token can match. Drop the tags from the entries, or "
                         f"acquire the corpus with tags.")

    stop_set = None
    if drop_stopwords and words is None:
        from ngramprep.ngram_prepare.stopwords import load_stopwords
        stop_set = frozenset(respell_entries(load_stopwords(lang)[0], respell))
    lemma_gen = None
    if table is not None:
        from ngramprep.ngram_prepare.lemmatizer import TableLemmatizer
        lemma_gen = TableLemmatizer(table)
        print(f"Lemmas:       {lemmas}: a token's lemma is the table's row for its word and tag, and a token "
              f"with no row stays as written")
    elif lemmatize:
        from ngramprep.ngram_prepare.lemmatizer import CachedSpacyLemmatizer
        lemma_gen = CachedSpacyLemmatizer(language=lang, use_tags=by_tag)
        print(f"Lemmas:       {'by part-of-speech tag where the tables vouch for it, else the lookup table' if by_tag else 'lookup table'}"
              + (" (the source holds untagged n-grams, so there are no tags to use)" if untagged else ""))
    if respell:
        print(f"Spelling:     {', '.join(f'{a} as {b}' for a, b in respell)}")
    if combine:
        print(f"Combined:     {', '.join(combine)}")

    config = PrepareConfig(
        respell=respell, combine=tuple(combine), lowercase=bool(lowercase), lower_every_letter=every_letter,
        lemmatize=bool(lemmatize), lemma_gen=lemma_gen,
        bin_size=int(bin_size), keep=tuple(keep),
        alpha_only=bool(alpha_only), ascii_alpha_only=bool(ascii_only), min_len=int(min_len), stop_set=stop_set,
        vocabulary=words, min_context_tokens=int(min_context_tokens),
    )
    rule = None
    if single:
        if vocabulary_spell_check and lang not in _SPELL_CHECK_LANGUAGE:
            raise ValueError(f"vocabulary_spell_check: no dictionary is known for text language {lang!r}")
        rule = VocabularyRule(size=int(vocabulary_size) if vocabulary_size else None,
                              year_range=tuple(vocabulary_year_range) if vocabulary_year_range else None,
                              spell_check=bool(vocabulary_spell_check),
                              spell_check_language=_SPELL_CHECK_LANGUAGE.get(lang, "en_US"))
    run = RunConfig(
        src_db=layout.raw_db, dst_db=layout.training_db if pivot else layout.processed_db, pivot=bool(pivot),
        workers=workers or max(1, available_cpus() - 1), mode=mode, verify_counts=bool(verify_counts),
        source_totals=verified_source_totals(layout.raw_db),
        vocabulary_rule=rule, vocabulary_export=layout.vocabulary if single else None,
        vocabulary_source=vocabulary_source, vocabulary_digest=vocab.digest(words) if words is not None else None,
        lemmas=lemmas, chunk_entries=int(chunk_entries), spool_dir=Path(spool_dir) if spool_dir else None,
    )
    return run_prepare(config, run, progress_path=progress_path)


def _database_inputs(db_path, inputs_key: bytes) -> dict:
    """What the run that prepared ``db_path`` was given, as it recorded in
    the database: the lists and how tokens were transformed."""
    import json
    from ngramprep.common_db.api import open_db
    with open_db(str(db_path), mode="r", profile="scan") as db:
        raw = db.get(inputs_key)
    return json.loads(bytes(raw).decode("utf-8")) if raw is not None else {}


def verified_source_totals(src_db) -> Optional[dict]:
    """``{"match_total", "volume_total"}`` of the source database, when the
    run that made it verified them (its provenance record's count check), or
    None. The stage's work units must read exactly this much."""
    from lexichron.provenance import read_provenance
    counts = ((read_provenance(src_db) or {}).get("figures") or {}).get("counts") or {}
    if counts.get("status") != "verified" or counts.get("occurrences") is None or counts.get("volume_counts") is None:
        return None
    return {"match_total": int(counts["occurrences"]), "volume_total": int(counts["volume_counts"])}


def source_is_untagged(src_db) -> bool:
    """Whether the acquire run that made ``src_db`` kept untagged n-grams
    only (its ``ngram_type``), from the database's provenance record. A
    database with no record, or one made with ``tagged`` or ``all``, may
    hold tags and is not called untagged."""
    from lexichron.provenance import read_provenance
    record = read_provenance(src_db) or {}
    if record.get("stage") not in (None, "acquire"):
        return False
    return (record.get("settings") or {}).get("ngram_type") == "untagged"
