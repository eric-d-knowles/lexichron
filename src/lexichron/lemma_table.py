"""A lemma table for a language, made from Wiktionary.

A table says, for a word under a part of speech, what its dictionary form is:
``frauen  NOUN  frau``. It is made from the extract of the English
Wiktionary's entries for the language that kaikki.org publishes (one JSON
record per entry). Two kinds of record hold the information. A headword
(*honrado*, adjective) has definitions and often lists its forms; a form
(*honradas*, adjective) says only "feminine plural of *honrado*". Both are
read, because a word may have either.

What a table holds is decided by rules written here and by a few choices its
maker has (``comparatives``, ``gendered_nouns``, ``participles``, an
``additions`` file). The rules that are not choices:

- Only an inflection is followed to its headword. Wiktionary also records
  "diminutive of", "agent noun of", "euphemistic form of", and those are
  other words: a link counts only if it is labelled with a number, case,
  gender, degree or (for a verb) a tense, mood, person or participle.
- A link labelled as a misspelling, nonstandard, dialect, slang or a joke is
  dropped, and so is a proper name's entry. An entry that is only another
  spelling of a word (*Namen* for *Name*) is not a headword.
- A word with no entry is not in the table. Nothing is guessed from a
  word's ending, with one exception that can be listed in full: where a
  language declines a participle with endings the dictionary leaves out
  (``ADJECTIVE_ENDINGS``), those forms are written out.
- Where several headwords remain for a word (*fue*: *ir*, *ser*), the one
  most used in a corpus as that part of speech is taken (``frequencies``).
  A headword that is also a form of another (*Tage*, *years*) is taken for
  the form unless it is used more than that headword, twice as much if it
  is its plural or past (``OWN_ENTRY_FACTOR``). Without counts it is always
  taken for the form, and
  otherwise the shortest headword is taken; the record says how many words
  were settled without counts.

Keys and lemmas are lowercase, and respelled as the Prepare stage respells a
language's tokens (French œ as oe), so a table is looked up with the token
Prepare has at that point and its part-of-speech tag.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, Mapping, Optional, Set, Tuple

from ngramprep.ngram_prepare.spelling import respell, respellings

__all__ = ["Cancelled", "LANGUAGES", "TAGS", "CHOICES", "source_url", "download_source", "read_entries", "build_table",
           "read_additions", "read_frequencies", "write_table", "load_table", "make_lemma_table", "tables_in"]

# spaCy language code -> the language's name in the extract's address
LANGUAGES = {"en": "English", "fr": "French", "es": "Spanish", "de": "German", "it": "Italian"}
SOURCE_URL = "https://kaikki.org/dictionary/{name}/kaikki.org-dictionary-{name}.jsonl.gz"

# Wiktionary's part of speech -> the tag a token carries. A proper name
# ("name") is left out: Casas the surname is not a form of anything.
TAGS = {"noun": "NOUN", "adj": "ADJ", "verb": "VERB", "adv": "ADV"}

# setting -> its values, the first the default
CHOICES = {
    "comparatives": ("fold", "keep"),
    "gendered_nouns": ("apart", "merge"),
    "participles": ("adjective", "verb"),
}

NUMBER_CASE = {"plural", "singular", "nominative", "genitive", "dative", "accusative", "strong", "weak", "mixed",
               "definite", "indefinite"}
GENDER = {"masculine", "feminine", "neuter"}
DEGREE = {"comparative", "superlative"}
VERBAL = {"present", "past", "preterite", "imperfect", "future", "conditional", "historic", "perfect",
          "participle", "gerund", "infinitive", "infinitive-zu", "imperative", "indicative", "subjunctive",
          "subjunctive-i", "subjunctive-ii", "dependent", "first-person", "second-person", "third-person"}
# another word, whatever else the link is labelled with
DERIVED = {"diminutive", "augmentative", "agent", "noun-from-verb", "causative", "endearing", "demonym"}
# a spelling or usage that is not the standard language's
NOT_STANDARD = {"misspelling", "nonstandard", "proscribed", "hypercorrect", "humorous", "dialectal", "euphemistic",
                "slang", "childish", "Internet", "pronunciation-spelling", "eye-dialect"}
# A definition or a link outside the language's ordinary use. A word with
# no other definition of its own is not kept apart from the word it is a
# standard form of (feet, also an obsolete word for a feat, is foot's
# plural), and a link so labelled is followed only where the word has no
# other lemma (hath under have; but laid under lay, not its colloquial lie).
MARGINAL = NOT_STANDARD | {"obsolete", "archaic", "dated", "rare", "uncommon", "colloquial", "informal", "vulgar"}
# Not grounds for doubting a definition: the dictionary also writes "rare"
# for a rare gender or plural of an everyday word (German Herz).
UNCOMMON = {"rare", "uncommon"}
# a headword's listed form that is not one of its inflections
NOT_A_FORM = {"alternative", "table-tags", "inflection-template", "class", "auxiliary", "obsolete", "rare",
              "multiword-construction", "includes-article", "proscribed", "romanization", "canonical",
              "negative", "abbreviation", "initialism", "acronym", "clipping", "ellipsis",
              "positive", "adverb", "adjective", "noun", "verb"} | DERIVED   # better's entry lists good and well
# a noun that is another noun's feminine or masculine: "female equivalent of", "feminine plural of"
COUNTERPART = re.compile(r"^(female equivalent|male equivalent|feminine|masculine)\b", re.IGNORECASE)

INFLECTION = re.compile(r"^inflection of\b", re.IGNORECASE)

_SEVERAL = re.compile(r"\s+(?:and|or)\s+|\s*[,;/]\s*")
_QUALIFIED = re.compile(r"^(\S+) (?:in |\().*$")


def _named(text: str) -> list:
    """The words a link names: usually the one, but also each of "good and
    well" and the work of "work in its countable senses"."""
    if " " not in text:
        return [text]
    return [_QUALIFIED.sub(r"\1", piece) for piece in _SEVERAL.split(text)]

# spaCy code -> the endings an adjective takes when it is declined. The
# dictionary writes these forms out for most adjectives but not for all,
# and rarely for a participle, so they are written out here for every
# adjective headword, each comparative and superlative it lists, and every
# participle (German: filmisch, filmische; festgestellt, festgestellten).
ADJECTIVE_ENDINGS = {"de": ("e", "er", "en", "em", "es")}
_SUPERLATIVE = {"de": re.compile(r"^am (\S+st)en$")}    # how the dictionary writes one: am schönsten


def _degree_stem(text: str, language: str) -> Optional[str]:
    """What a listed comparative or superlative takes its endings on."""
    if " " not in text:
        return text
    found = _SUPERLATIVE[language].match(text) if language in _SUPERLATIVE else None
    return found.group(1) if found else None

# A headword that is also a form of another headword (Tage: an entry of its
# own, and the plural of Tag) is used partly as that form, so its count
# overstates it. Where it is one of the other's main forms (a plural, a
# past tense or participle) it is taken for the form unless it is used this
# many times as often as that headword (people and person). Where it is a
# minor one (Eis, the genitive of Ei; führen, a subjunctive of fahren) the
# two are simply compared.
OWN_ENTRY_FACTOR = 2.0
MAIN_FORM = {"plural", "past", "preterite", "participle"}
MINOR_MOOD = {"subjunctive", "subjunctive-i", "subjunctive-ii", "imperative", "conditional"}


def _main_form(labels: Set[str]) -> bool:
    return bool(labels & MAIN_FORM) and not labels & MINOR_MOOD

MAX_STEPS = 3   # honradas -> honrado -> honrar; a longer chain is a loop or an error in the data

Key = Tuple[str, str]
Stop = Optional[Callable[[], bool]]   # asked often while a table is made; True means give up
CHECK_EVERY = 2000                    # records or entries between two askings


# What a table's maker is told as it goes: a line when a step begins, then
# how far the step is (done, total; total None where it cannot be known).
Progress = Optional[Callable[..., None]]
REPORT_EVERY = 0.25                   # seconds between two reports of how far a step is


class _Reporter:
    """Passes a step's line and its progress on to ``progress(line, done,
    total)``, no more often than ``REPORT_EVERY`` within a step."""

    def __init__(self, progress: Progress) -> None:
        self.progress, self.line, self.last = progress, "", 0.0

    def step(self, line: str) -> None:
        self.line, self.last = line, time.monotonic()
        if self.progress:
            self.progress(line, None, None)

    def at(self, done: int, total: Optional[int] = None, final: bool = False) -> None:
        now = time.monotonic()
        if self.progress and (final or now - self.last >= REPORT_EVERY):
            self.last = now
            self.progress(self.line, done, total)


class Cancelled(Exception):
    """Making a table was given up on request. Nothing is left half written:
    a download's ``.part`` file is removed, and a table is written last."""


def _check(stop: Stop) -> None:
    if stop is not None and stop():
        raise Cancelled("cancelled")


def source_url(language: str) -> str:
    """Where the extract for a language is published."""
    if language not in LANGUAGES:
        raise ValueError(f"no Wiktionary extract is known for language {language!r}; "
                         f"known: {', '.join(sorted(LANGUAGES))}")
    return SOURCE_URL.format(name=LANGUAGES[language])


def download_source(language: str, directory: str | Path, *, refresh: bool = False,
                    url: Optional[str] = None, stop: Stop = None, report: Optional[_Reporter] = None) -> Path:
    """The extract for a language, in ``<directory>/sources/``, downloaded if
    it is not there (or again with ``refresh``). A record beside it
    (``<file>.json``) holds where it came from, when the publisher last
    changed it, its size and its SHA-256, because Wiktionary changes and a
    table is only reproducible from the same extract."""
    url = url or source_url(language)
    folder = Path(directory) / "sources"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / url.rsplit("/", 1)[-1]
    record = Path(str(path) + ".json")
    if path.is_file() and record.is_file() and not refresh:
        return path
    part = Path(str(path) + ".part")
    digest, size = hashlib.sha256(), 0
    request = urllib.request.Request(url, headers={"User-Agent": "lexichron"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, open(part, "wb") as out:
            modified = response.headers.get("Last-Modified")
            length = response.headers.get("Content-Length")
            total = int(length) if length and length.isdigit() else None
            while True:
                _check(stop)
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
                digest.update(block)
                size += len(block)
                if report:
                    report.at(size, total)
    except BaseException:
        part.unlink(missing_ok=True)             # cancelled or failed: no half file to mistake for the extract
        raise
    os.replace(part, path)
    _write_json(record, {"url": url, "last_modified": modified, "bytes": size, "sha256": digest.hexdigest(),
                         "downloaded": _now()})
    return path


def read_entries(path: str | Path, report: Optional[_Reporter] = None) -> Iterator[dict]:
    """The extract's records, one per dictionary entry (gzipped or not).
    Progress is how much of the file has been read."""
    total = os.path.getsize(path)
    with open(path, "rb") as raw:
        data = gzip.GzipFile(fileobj=raw) if str(path).endswith(".gz") else raw
        for number, line in enumerate(data):
            if report and number % CHECK_EVERY == 0:
                report.at(raw.tell(), total)
            if line.strip():
                yield json.loads(line)


def build_table(entries: Iterable[Mapping[str, Any]], language: str, *, comparatives: str = "fold",
                gendered_nouns: str = "apart", participles: str = "adjective",
                frequencies: Optional[Mapping[Key, int]] = None,
                additions: Optional[Mapping[Key, str]] = None,
                own_entry_factor: float = OWN_ENTRY_FACTOR,
                stop: Stop = None, report: Optional[_Reporter] = None) -> Tuple[Dict[Key, str], Dict[str, Any]]:
    """The table for a language from its dictionary entries: ``{(word, tag):
    lemma}`` and the counts of what was done.

    Args:
        entries: the extract's records (``read_entries``).
        language: spaCy code, for how the language's tokens are respelled
            and whether its participles take endings.
        comparatives: ``fold`` puts a comparative or superlative under its
            base adjective or adverb (*better* under *good*); ``keep``
            leaves each as its own lemma.
        gendered_nouns: ``apart`` keeps a feminine noun its own lemma
            (*muchacha*); ``merge`` puts it under the masculine where the
            dictionary files it there (*muchacho*).
        participles: what a participle is under the adjective tag when the
            dictionary has no adjective entry for it. ``adjective``: its
            own lemma, with its inflected forms under it (*motivées* under
            *motivé*). ``verb``: the verb, and so is every participle that
            does have an adjective entry.
        frequencies: ``{(word, tag): count}`` from a corpus, lowercase; it
            settles a word with several headwords.
        additions: ``{(word, tag): lemma}`` that is added last and replaces
            what the dictionary says.
        stop: asked every few thousand entries; if it answers True,
            ``Cancelled`` is raised.
    """
    for name, value in (("comparatives", comparatives), ("gendered_nouns", gendered_nouns),
                        ("participles", participles)):
        if value not in CHOICES[name]:
            raise ValueError(f"{name}: {value!r} is not one of {', '.join(CHOICES[name])}")
    pairs = respellings(language)

    def norm(text: str) -> str:
        return respell(text, pairs).lower()

    heads: Dict[str, Set[str]] = defaultdict(set)        # tag -> headwords
    solid: Dict[str, Set[str]] = defaultdict(set)        # tag -> headwords with a definition in ordinary use
    inflects: Dict[str, Set[str]] = defaultdict(set)     # tag -> headwords whose entry lists forms of their own
    links: Dict[Key, Set[str]] = defaultdict(set)        # (form, tag) -> what it is a form of
    weak: Dict[Key, Set[str]] = defaultdict(set)         # the same, by a link outside ordinary use
    degrees: Dict[str, Set[str]] = defaultdict(set)      # adjective -> its comparative and superlative stems
    participle_of: Dict[str, Set[str]] = defaultdict(set)  # participle -> its verbs
    main: Set[Tuple[str, str, str]] = set()              # (form, tag, headword) where it is a main form of it
    read = 0
    for number, entry in enumerate(entries):
        if number % CHECK_EVERY == 0:
            _check(stop)
        tag = TAGS.get(entry.get("pos"))
        word = entry.get("word") or ""
        if not tag or not word or " " in word:
            continue
        read += 1
        word = norm(word)
        allowed = NUMBER_CASE | GENDER | DEGREE | (VERBAL if tag == "VERB" else set())
        own = linked = False
        for sense in entry.get("senses") or ():
            labels = set(sense.get("tags") or ())
            if sense.get("alt_of") or "misspelling" in labels:
                continue                         # another spelling of a word: it is not that word's headword too
            targets = [norm(name) for t in sense.get("form_of") or () for name in _named(t.get("word") or "")]
            itself = bool(targets) and all((t.get("word") or "") == entry.get("word") for t in sense.get("form_of") or ())
            targets = [t for t in targets if t and " " not in t and t != word]
            gloss = (sense.get("glosses") or [""])[0]
            inflection = labels & allowed or INFLECTION.match(gloss)   # "inflection of x:" heads a list, unlabelled
            made = labels & DERIVED or (tag != "VERB" and labels & VERBAL)   # the noun Zittern, "gerund of zittern"
            if itself and inflection and not made:
                continue                         # "masculine plural of soumis" under soumis: it says nothing
            if not targets or made or not inflection:
                own = True                       # a definition, or a word made from another
                if not labels & (MARGINAL - UNCOMMON):
                    solid[tag].add(word)
                continue
            if labels & NOT_STANDARD:
                continue                         # a form the standard language does not have
            if labels & MARGINAL:
                weak[word, tag].update(targets)  # an old or colloquial use of the form
                continue
            if tag == "NOUN" and COUNTERPART.match(gloss) and gendered_nouns == "apart":
                if "plural" not in labels:       # candidates is candidate's plural, found in that entry's forms
                    own = True
                    solid[tag].add(word)
                continue
            if labels & DEGREE and comparatives == "keep":
                own = True
                solid[tag].add(word)
                continue
            links[word, tag].update(targets)
            linked = True
            if _main_form(labels):
                main.update((word, tag, target) for target in targets)
            if tag == "VERB" and "participle" in labels:
                participle_of[word].update(targets)
        if not own and not linked:
            continue
        if own:
            heads[tag].add(word)
        # The forms an entry lists are forms of its word. That holds for a form's entry too: the French
        # participle adopté lists adoptée, which so reaches adopter through it.
        for form in entry.get("forms") or ():
            labels = set(form.get("tags") or ())
            text = norm(form.get("form") or "")
            if own and tag == "ADJ" and labels & DEGREE and comparatives == "fold" and language in ADJECTIVE_ENDINGS \
                    and not labels & (NOT_A_FORM | MARGINAL):
                stem = _degree_stem(text, language)
                if stem and stem != word:
                    degrees[word].add(stem)
            if not text or " " in text or text in ("-", word) or labels & NOT_A_FORM:
                continue
            if labels & DEGREE and comparatives == "keep":
                continue
            if tag == "NOUN" and labels & GENDER and not labels & (NUMBER_CASE - {"plural", "singular"}) \
                    and gendered_nouns == "apart":
                continue                         # hijo in hija's entry: the other noun, not a form of this one
            if own:
                inflects[tag].add(word)
            if labels & MARGINAL:
                weak[text, tag].add(word)        # own, an archaic participle of owe
                continue
            links[text, tag].add(word)
            if own and _main_form(labels):
                main.add((text, tag, word))

    def headwords(word: str, tag: str, first: Optional[Mapping[Key, Set[str]]] = None) -> Set[str]:
        """The headwords a word leads to; with ``first``, by those links
        for its first step and without the word itself."""
        found, seen, edge = set(), {word}, {word}
        if word in heads[tag] and first is None:
            found.add(word)
        for step in range(MAX_STEPS):
            following = set()
            for form in edge:
                for target in (first if first is not None and step == 0 else links).get((form, tag), ()):
                    if target in heads[tag]:
                        found.add(target)
                    elif target not in seen:
                        following.add(target)
            seen |= following
            edge = following
            if not edge:
                break
        return found

    def settle(word: str, found: Set[str], tag: str) -> Tuple[str, bool]:
        """One of several headwords, and whether counts decided it. A
        headword that is a form of another of them gives way to it if it
        has no definition in ordinary use (feet), or is a verb with no
        forms of its own (used, is, based). Otherwise it gives way unless
        it is used more: ``own_entry_factor`` times as often if it is a
        main form of the other. If the word itself is left it is its own
        lemma; failing that the most used is taken, or with no counts the
        shortest."""
        counted = bool(frequencies) and any(frequencies.get((c, tag)) for c in found)
        used = (lambda c: frequencies.get((c, tag), 0)) if counted else (lambda c: 0)
        left = set(found)
        for a in found:
            if a not in solid[tag]:
                if found - {a}:
                    left.discard(a)
                continue
            if tag == "VERB" and a not in inflects[tag] and (headwords(a, tag) - {a}) & found:
                left.discard(a)
                continue
            bases = (headwords(a, tag) - {a}) & found
            if bases and not (counted and all(
                    used(a) >= (own_entry_factor if (a, tag, b) in main else 1) * used(b) for b in bases)):
                left.discard(a)
        left = left or found                     # each a form of another: a loop in the data
        if word in left:
            return word, counted
        return max(left, key=lambda c: (used(c), -len(c), c)), counted

    table: Dict[Key, str] = {}
    tied = by_frequency = 0
    words = set(links) | set(weak) | {(h, t) for t in heads for h in heads[t]}
    if report:
        report.step("Finding each word's lemma")
    for number, (word, tag) in enumerate(words):
        if number % CHECK_EVERY == 0:
            _check(stop)
            if report:
                report.at(number, len(words))
        found = headwords(word, tag) or headwords(word, tag, weak)   # an old or colloquial link, failing any other
        if not found:
            continue
        if len(found) > 1:
            tied += 1
            lemma, counted = settle(word, found, tag)
            by_frequency += counted
        else:
            lemma = next(iter(found))
        table[word, tag] = lemma

    # A participle under the adjective tag. Its forms are the verb's listed
    # forms of it, and where the language adds endings, those.
    forms_of: Dict[str, Set[str]] = defaultdict(set)
    for (form, tag), targets in links.items():
        if tag == "VERB":
            for target in targets:
                if target in participle_of and form != target:
                    forms_of[target].add(form)
    for participle in participle_of:
        for ending in ADJECTIVE_ENDINGS.get(language, ()):
            stem = participle[:-1] if participle.endswith("e") else participle
            forms_of[participle].add(stem + ending)
    added = 0
    for participle in participle_of:
        verb = table.get((participle, "VERB"))
        lemma = verb if participles == "verb" else participle
        if not lemma:
            continue
        for form in {participle} | forms_of[participle]:
            if (form, "ADJ") not in table or (participles == "verb" and table[form, "ADJ"] in participle_of):
                added += (form, "ADJ") not in table
                table[form, "ADJ"] = lemma

    # An adjective's declined forms, where the dictionary does not list them.
    declined = 0
    for head in heads["ADJ"] if language in ADJECTIVE_ENDINGS else ():
        if table.get((head, "ADJ")) != head:
            continue
        for stem in {head[:-1] if head.endswith("e") else head} | degrees.get(head, set()):
            for ending in ADJECTIVE_ENDINGS[language]:
                if (stem + ending, "ADJ") not in table:
                    table[stem + ending, "ADJ"] = head
                    declined += 1

    for key, lemma in (additions or {}).items():
        table[norm(key[0]), key[1]] = norm(lemma)

    counts = {
        "entries_read": read,
        "headwords": {tag: len(words) for tag, words in sorted(heads.items())},
        "rows": dict(sorted(Counter(tag for _, tag in table).items())),
        "words_with_several_headwords": tied,
        "settled_by_frequency": by_frequency,
        "participle_rows_added": added,
        "adjective_rows_added": declined,
        "additions": len(additions or {}),
    }
    return table, counts


def read_additions(path: str | Path) -> Dict[Key, str]:
    """An additions file: a word, its tag and its lemma on each line,
    separated by tabs or spaces (``apreciadas ADJ apreciado``). Blank lines
    and lines that start with ``#`` are skipped."""
    out: Dict[Key, str] = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 3 or parts[1] not in TAGS.values():
            raise ValueError(f"additions: {path} line {number} is not 'word TAG lemma' with a tag among "
                             f"{', '.join(TAGS.values())}: {line!r}")
        out[parts[0], parts[1]] = parts[2]
    return out


def read_frequencies(database: str | Path, language: str, stop: Stop = None,
                     report: Optional[_Reporter] = None) -> Counter:
    """How often each word occurs under each tag in a corpus: the counts of
    a raw (acquired) 1-gram database with tags, summed over its years, with
    the word lowercased and respelled as a table's keys are."""
    from ngramprep.common_db.api import open_db, scan_all
    from ngramprep.ngram_pivot.encoding import decode_packed24_records

    pairs = respellings(language)
    wanted = set(TAGS.values())
    counts: Counter = Counter()
    with open_db(str(database), mode="r", profile="scan:packed24") as db:
        try:                                     # how many lines Acquire's own record says it read
            from ngramprep.ngram_acquire.verify import ledger_totals
            total = int(ledger_totals(db).get("lines", 0)) or None
        except Exception:
            total = None                         # no record: progress is a count without an end
        for number, (key, value) in enumerate(scan_all(db)):
            if number % CHECK_EVERY == 0:
                _check(stop)
                if report:
                    report.at(number, max(total, number) if total else None)
            key = bytes(key)
            if key.startswith(b"__"):
                continue
            word, underscore, tag = key.decode("utf-8", "replace").rpartition("_")
            if not underscore or tag not in wanted or " " in word:
                continue
            counts[respell(word, pairs).lower(), tag] += sum(n for _, n, _ in decode_packed24_records(bytes(value)))
    if not counts:
        raise ValueError(f"frequencies: no word with a part-of-speech tag in {database}; it must be a raw "
                         f"1-gram database acquired with tags")
    return counts


def write_table(table: Mapping[Key, str], path: str | Path, record: Mapping[str, Any]) -> Path:
    """The table as text (word, tag, lemma, separated by tabs, sorted) and
    its record beside it (``<name>.json``), each written whole or not at all."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(path) + ".part")
    with open(part, "w", encoding="utf-8", newline="\n") as out:
        for (word, tag), lemma in sorted(table.items()):
            out.write(f"{word}\t{tag}\t{lemma}\n")
    os.replace(part, path)
    _write_json(path.with_suffix(".json"), record)
    return path


def load_table(path: str | Path) -> Dict[Key, str]:
    """A written table, as ``{(word, tag): lemma}``."""
    table: Dict[Key, str] = {}
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            word, tag, lemma = line.rstrip("\n").split("\t")
            table[word, tag] = lemma
    return table


def make_lemma_table(language: str, directory: str, name: Optional[str] = None, comparatives: str = "fold",
                     gendered_nouns: str = "apart", participles: str = "adjective",
                     frequencies: Optional[str] = None, additions: Optional[str] = None,
                     source: Optional[str] = None, refresh: bool = False,
                     progress: Progress = None, stop: Stop = None) -> Dict[str, Any]:
    """Make a language's lemma table from Wiktionary and write it to
    ``<directory>/<name>.tsv`` with its record (``<name>.json``). Returns
    the record.

    Args:
        language: spaCy code (``de``, ``en``, ``es``, ``fr``, ``it``).
        directory: where tables are kept; the downloaded extract goes in
            its ``sources`` folder and is used again by later runs.
        name: the table's name (default: the language code). Give one to
            keep tables made with different choices side by side.
        comparatives: ``fold`` (*better* under *good*) or ``keep``.
        gendered_nouns: ``apart`` (*muchacha* its own lemma) or ``merge``.
        participles: ``adjective`` (a participle tagged as an adjective is
            its own lemma) or ``verb`` (it goes to its verb).
        frequencies: a raw 1-gram database acquired with tags. A word with
            several possible headwords takes the one most used in it.
        additions: a file of ``word TAG lemma`` lines, added last.
        source: an extract already on disk, used instead of downloading.
        refresh: download the extract again even if it is there.
        progress: called as ``progress(line, done, total)``: with the
            step's line alone when it begins (``done`` and ``total`` None),
            then a few times a second with how far it is. The units are
            bytes for the download and the dictionary, records for the
            word counts, words for the lemmas; ``total`` is None where it
            is not known.
        stop: asked often while the table is made; if it answers True the
            work is given up with ``Cancelled`` and no table is written.
            A finished download is kept.
    """
    from lexichron import __version__

    report = _Reporter(progress)
    say = report.step
    directory = str(Path(directory).expanduser())
    url = source_url(language)                    # refuses an unknown language before any work
    if source:
        source_path = Path(source).expanduser()
        if not source_path.is_file():
            raise FileNotFoundError(f"source: no file at {source_path}")
        source_record = {"file": str(source_path), "bytes": source_path.stat().st_size,
                         "sha256": _sha256(source_path)}
    else:
        held = Path(directory) / "sources" / url.rsplit("/", 1)[-1]
        say(f"Using the extract in {held.parent}" if held.is_file() and not refresh
            else f"Downloading {url}")
        source_path = download_source(language, directory, refresh=refresh, url=url, stop=stop, report=report)
        source_record = {"file": str(source_path), **json.loads(Path(str(source_path) + ".json").read_text())}
    extra = read_additions(additions) if additions else None
    if frequencies:
        say(f"Counting words in {frequencies}")
    counts = read_frequencies(frequencies, language, stop, report) if frequencies else None
    say("Reading the dictionary")
    table, done = build_table(read_entries(source_path, report), language, comparatives=comparatives,
                              gendered_nouns=gendered_nouns, participles=participles, frequencies=counts,
                              additions=extra, stop=stop, report=report)
    _check(stop)
    say("Writing the table")
    path = Path(directory) / f"{name or language}.tsv"
    record = {
        "table": str(path),
        "language": language,
        "made": _now(),
        "lexichron": __version__,
        "source": source_record,
        "choices": {"comparatives": comparatives, "gendered_nouns": gendered_nouns, "participles": participles},
        "frequencies": str(frequencies) if frequencies else None,
        "additions": {"file": str(additions), "entries": {f"{w}\t{t}": l for (w, t), l in sorted(extra.items())}}
                     if extra else None,
        "counts": done,
    }
    write_table(table, path, record)
    return record


def tables_in(directory: str | Path) -> Dict[str, Dict[str, Any]]:
    """The tables a directory holds, by name, each with its record."""
    found: Dict[str, Dict[str, Any]] = {}
    folder = Path(directory).expanduser()
    for record in sorted(folder.glob("*.json"), key=lambda p: p.stem) if folder.is_dir() else ():
        if not record.with_suffix(".tsv").is_file():
            continue
        try:
            found[record.stem] = json.loads(record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
    return found


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as data:
        for block in iter(lambda: data.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    part = Path(str(path) + ".part")
    part.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(part, path)
