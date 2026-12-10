"""The vocabulary: the tokens a prepared 1-gram database holds.

Frequency is the last exclusion rule of a 1-gram run. It cannot be applied
token by token, since a token's rank needs every count first, so it is
applied to the finished database: the tokens are ranked, and every token
that is neither among the most frequent nor kept by request is deleted.
What is left is the vocabulary, and longer n-grams are held to it by
reading that database's keys. ``vocabulary.txt`` beside it is an export of
the same list for people and for the later stages; nothing reads it back
here.

The step is recorded in the database (``VOCABULARY_KEY``) before anything is
deleted and again when it is done, with the totals of what it removes, so
that an interrupted run finishes it and the count check of a later run
still adds up: what the work units wrote must equal what the database
holds plus what this rule removed.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import struct
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, Iterator, List, Optional, Set, Tuple

from ngramprep.common_db.api import open_db
from ngramprep.rangemap.units import is_bookkeeping

from .config import VocabularyRule
from .year_binning import get_bin_start

__all__ = ["VOCABULARY_KEY", "EXPORT_NAME", "Selection", "select", "apply_rule", "read_rule_record",
           "database_vocabulary", "word_list", "digest", "years_held", "range_years", "describe_years"]

FMT = "<QQQ"                                  # (year, occurrences, volumes), little-endian
TRIPLE = struct.calcsize(FMT)
VOCABULARY_KEY = b"__rangemap__/vocabulary"   # JSON: the frequency rule's record in a 1-gram database
EXPORT_NAME = "vocabulary.txt"
_DELETE_BATCH = 50_000


def _items(db) -> Iterator[Tuple[bytes, bytes]]:
    it = db.iterator()
    it.seek(b"")
    while it.valid():
        key = it.key()
        if not is_bookkeeping(key):
            yield bytes(key), bytes(it.value())
        it.next()


def _totals(value: bytes) -> Tuple[int, int, Set[int]]:
    """A record's occurrences, volume counts and the years it has."""
    usable = (len(value) // TRIPLE) * TRIPLE
    match = volume = 0
    years = set()
    for year, m, v in struct.iter_unpack(FMT, value[:usable]):
        match += m
        volume += v
        years.add(year)
    return match, volume, years


def range_years(year_range: Tuple[int, int], bin_size: int = 1) -> Set[int]:
    """The years (with bins, the bins' first years) a year range covers."""
    start, end = int(year_range[0]), int(year_range[1])
    if bin_size > 1:
        first, last = get_bin_start(start, bin_size), get_bin_start(end, bin_size)
        return set(range(first, last + bin_size, bin_size))
    return set(range(start, end + 1))


def years_held(db_path, year_range: Tuple[int, int], bin_size: int = 1) -> Set[int]:
    """The years of ``year_range`` for which the database holds any record.

    A token is asked to occur in every year of the range, and a year the
    corpus has no text for would rule out every token (COHA ends in 2009),
    so only the years that have data are asked of it. The scan stops once
    every year of the range has been seen."""
    wanted = range_years(year_range, bin_size)
    seen: Set[int] = set()
    with open_db(str(db_path), mode="r", profile="scan") as db:
        for _key, value in _items(db):
            seen |= _totals(value)[2] & wanted
            if len(seen) == len(wanted):
                break
    return seen


def describe_years(years: Iterable[int], step: int = 1) -> str:
    """1968-1971, 1975, 1980-2009: runs of consecutive years (of bins
    ``step`` apart) joined, for a message."""
    ys = sorted(int(y) for y in years)
    if not ys:
        return "none"
    runs, start, prev = [], ys[0], ys[0]
    for y in ys[1:]:
        if y != prev + step:
            runs.append((start, prev))
            start = y
        prev = y
    runs.append((start, prev))
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def _spell_checker(language: str):
    try:
        import enchant
    except ImportError as exc:
        raise RuntimeError("the spell check needs the enchant library, which is not installed; turn "
                           "vocabulary_spell_check off or install it (scripts/setup_nlp_resources.sh)") from exc
    try:
        return enchant.Dict(language)
    except Exception as exc:
        raise ValueError(f"no spell-check dictionary for {language!r}: {exc}") from exc


class Selection:
    """Which tokens of a 1-gram database the frequency rule keeps.

    ``words``: (token, occurrences) of the tokens that stay, the most
    frequent first and then the tokens kept by request that rank below
    them. ``requested``: how many of the latter. ``removed``: the tokens
    the rule removes, as ``{"tokens", "match_total", "volume_total"}``."""

    def __init__(self, words: List[Tuple[bytes, int]], requested: int, removed: Dict[str, int]) -> None:
        self.words, self.requested, self.removed = words, requested, removed

    def tokens(self) -> FrozenSet[bytes]:
        return frozenset(w for w, _ in self.words)


def select(db_path, rule: VocabularyRule, *, bin_size: int = 1, keep: Optional[Iterable[bytes]] = None,
           required_years: Optional[Set[int]] = None) -> Selection:
    """Rank the database's tokens and apply ``rule``.

    A token qualifies when it occurs in every year of ``required_years``
    (where the rule has a year range) and, with the spell check, is
    correctly spelled. The ``rule.size`` most frequent of those stay
    (ties go to the later spelling in byte order, so the result does not
    depend on the order of the scan). A token in ``keep`` stays whatever
    its rank, its years or its spelling: it was asked for. One that is
    among the most frequent anyway counts as one of them."""
    keep = frozenset(keep or ())
    checker = _spell_checker(rule.spell_check_language) if rule.spell_check else None
    size = rule.size
    heap: List[Tuple[int, bytes]] = []            # the `size` most frequent so far, least first
    requested: Dict[bytes, int] = {}
    removed = {"tokens": 0, "match_total": 0, "volume_total": 0}
    volumes: Dict[bytes, int] = {}                # of the tokens on the heap, to take off if they leave it

    def remove(key: bytes, match: int, volume: int) -> None:
        if key in requested:                      # asked for: it stays, whatever put it below the line
            return
        removed["tokens"] += 1
        removed["match_total"] += match
        removed["volume_total"] += volume

    with open_db(str(db_path), mode="r", profile="scan") as db:
        for key, value in _items(db):
            match, volume, years = _totals(value)
            if key in keep:
                requested[key] = match
            if required_years and not required_years <= years:
                remove(key, match, volume)
                continue
            if checker is not None:
                word = key.decode("utf-8", "replace")
                if not word.isalpha() or not checker.check(word):
                    remove(key, match, volume)
                    continue
            if size is None:
                heap.append((match, key))
                continue
            volumes[key] = volume
            if len(heap) < size:
                heapq.heappush(heap, (match, key))
            else:
                out_match, out_key = heapq.heappushpop(heap, (match, key))
                remove(out_key, out_match, volumes.pop(out_key))
    words = [(key, match) for match, key in sorted(heap, key=lambda mk: (-mk[0], mk[1]))]
    top = {key for key, _m in words}
    below = sorted(((k, m) for k, m in requested.items() if k not in top), key=lambda kv: (-kv[1], kv[0]))
    return Selection(words + below, len(below), removed)


def read_rule_record(db) -> Optional[dict]:
    raw = db.get(VOCABULARY_KEY)
    return json.loads(bytes(raw).decode("utf-8")) if raw is not None else None


def _write_rule_record(db, record: dict) -> None:
    with db.write_batch(disable_wal=False, sync=True) as wb:
        wb.put(VOCABULARY_KEY, json.dumps(record, sort_keys=True).encode("utf-8"))


def apply_rule(db_path, selection: Selection, *, write_profile: str = "write:packed24") -> dict:
    """Delete from the database every token the selection does not hold, and
    compact. Returns the rule's record, which is also written to the
    database: first as ``"state": "removing"`` with the totals of what goes,
    then as ``"done"``. A run that finds ``removing`` calls this again with
    a selection made from what is left, which is the same selection: the
    tokens that stay were never touched, and they outrank the rest."""
    stay = selection.tokens()
    with open_db(str(db_path), mode="rw", profile=write_profile) as db:
        before = read_rule_record(db)
        # A record already there holds the totals of what the rule removes, taken
        # before anything went: a selection made from what is left would count less.
        record = dict(before, state="removing") if before else {
            "state": "removing", "tokens": len(stay), "removed": dict(selection.removed)}
        _write_rule_record(db, record)
        pending: List[bytes] = []

        def flush() -> None:
            with db.write_batch(disable_wal=False, sync=False) as wb:
                for key in pending:
                    wb.delete(key)
            pending.clear()

        it = db.iterator()
        it.seek(b"")
        while it.valid():
            key = bytes(it.key())
            it.next()
            if is_bookkeeping(key) or key in stay:
                continue
            pending.append(key)
            if len(pending) >= _DELETE_BATCH:
                flush()
        if pending:
            flush()
        db.finalize_bulk()
        db.compact_all()
        record = dict(record, state="done")
        _write_rule_record(db, record)
    return record


def write_export(path, selection: Selection) -> None:
    """``token <tab> occurrences`` per line, in the selection's order."""
    path = Path(path)
    part = path.with_name(path.name + ".part")
    with open(part, "w", encoding="utf-8") as fh:
        for word, match in selection.words:
            fh.write(f"{word.decode('utf-8', 'replace')}\t{match}\n")
    part.replace(path)


def database_vocabulary(db_path) -> FrozenSet[bytes]:
    """The tokens of a prepared 1-gram database: the vocabulary. Refuses a
    database whose frequency rule was never applied or did not finish."""
    with open_db(str(db_path), mode="r", profile="scan") as db:
        record = read_rule_record(db)
        if not record or record.get("state") != "done":
            raise ValueError(f"{db_path} is not a finished vocabulary: the run that prepares the 1-grams "
                             f"(for a Davies corpus, the tokens) has not completed. Run it again; it resumes.")
        return frozenset(key for key, _value in _items(db))


def word_list(path) -> FrozenSet[bytes]:
    """A vocabulary you supply as a file: one token per line (anything after
    a tab is ignored), blank lines and lines that start with # skipped."""
    words = set()
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            token = line.split("\t", 1)[0].strip()
            if token and not token.startswith("#"):
                words.add(token.encode("utf-8"))
    if not words:
        raise ValueError(f"the vocabulary file {path} holds no tokens")
    return frozenset(words)


def digest(words: Iterable[bytes]) -> str:
    """A fingerprint of a vocabulary's words, whatever their order."""
    h = hashlib.sha256()
    for word in sorted(words):
        h.update(word + b"\n")
    return h.hexdigest()
