"""The two lists a treatment is made with, as the kernel wants them.

``keep`` names tokens as they should appear in the prepared database: each
entry is one token, and a token in the data that is that entry is written
that way, whatever transforming it would have done, and is never excluded.
``combine`` names runs of words that become one token (``working class``,
which becomes ``working-class``, or ``a . i . => A.I.``, which names the
token itself).

Both lists follow one rule about capitalization. An entry written in
lowercase stands for the word however the data capitalizes it, provided the
run lowercases tokens: ``boys`` then takes *boys*, *Boys* and *BOYS*, and
writes ``boys``. An entry with a capital letter stands for that spelling
alone and is written with it: ``Boys`` takes only *Boys*. Without
lowercasing nothing folds case, so every entry is exact.

A ``keep`` entry may end in a part-of-speech tag (``kind_ADJ``), which is
how a corpus with tags spells its tokens. It names the word under that tag
alone and is written with the tag, so the adjective has a token of its own
while every other *kind* is still ``kind``. The capitalization rule is
applied to the word; the tag is always written as the corpus writes it.

Case is folded as the kernel folds it (A-Z, or every letter with
``every_letter``), so a list and the tokens it is matched against always
agree.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set, Tuple

__all__ = ["ARROW", "parse_sequence", "sequence_token", "sequence_tokens", "sequence_tables", "keep_tables",
           "keep_tagged_tables", "tagged_entries", "split_tag", "clean_entries", "TAGS"]

ARROW = "=>"

# The part-of-speech tags a token can end in (Google Books' twelve, which a
# Davies corpus's tagged edition is mapped to). The kernel splits a token's
# tag off by this list, and a keep entry is tagged by the same test.
TAGS = ("NOUN", "PROPN", "VERB", "ADJ", "ADV", "PRON", "DET", "ADP", "NUM", "CONJ", "X", ".")


def split_tag(entry: str) -> Tuple[str, Optional[str]]:
    """``(word, tag)`` of a token or keep entry; the tag is None when it
    does not end in an underscore and one of ``TAGS``."""
    word, underscore, tag = entry.rpartition("_")
    return (word, tag) if underscore and word and tag in TAGS else (entry, None)


def tagged_entries(entries: Optional[Iterable]) -> List[str]:
    """The keep entries that name a part of speech."""
    return [e for e in clean_entries(entries) if split_tag(e)[1] is not None]


def clean_entries(entries: Optional[Iterable]) -> List[str]:
    """The entries as stripped strings, blanks and repeats left out, in order."""
    out: List[str] = []
    for entry in entries or ():
        text = " ".join(str(entry).split())
        if text and text not in out:
            out.append(text)
    return out


def parse_sequence(entry) -> Tuple[List[str], str]:
    """One ``combine`` entry -> (its words, the token they become).

    An entry is two or more words separated by spaces, optionally followed
    by ``=> token``. Without one the token is the words joined by hyphens,
    as the entry writes them. Spaces in a named token become hyphens: it
    must be one token."""
    left, arrow, right = str(entry).partition(ARROW)
    words = left.split()
    if len(words) < 2:
        raise ValueError(f"combine: {str(entry).strip()!r} is not a sequence; an entry is two or more words "
                         f"separated by spaces, optionally followed by '{ARROW} token'")
    target = "-".join(right.split()) if arrow else ""
    return words, target or "-".join(words)


def sequence_token(entry) -> str:
    """The token a ``combine`` entry makes."""
    return parse_sequence(entry)[1]


def sequence_tokens(entries: Optional[Iterable]) -> List[str]:
    """The tokens the ``combine`` entries make, in order, without repeats."""
    out: List[str] = []
    for entry in clean_entries(entries):
        token = sequence_token(entry)
        if token not in out:
            out.append(token)
    return out


def _lower(text: bytes, every_letter: bool) -> bytes:
    return text.decode("utf-8").lower().encode("utf-8") if every_letter else text.lower()


def _folds(text: bytes, lowercase: bool, every_letter: bool) -> bool:
    return lowercase and text == _lower(text, every_letter)


def sequence_tables(entries: Optional[Iterable], lowercase: bool, every_letter: bool = False):
    """``(exact, folded, firsts, max_words)`` for the kernel, or None when
    there are no entries: ``exact`` maps a run of words as written (joined
    by single spaces, UTF-8) to its token; ``folded`` the same for the
    lowercase entries of a run that lowercases, which match whatever the
    data's capitalization; ``firsts`` the lowercased first word of every
    entry; ``max_words`` the longest entry."""
    exact: Dict[bytes, bytes] = {}
    folded: Dict[bytes, bytes] = {}
    firsts: Set[bytes] = set()
    longest = 2
    for entry in clean_entries(entries):
        words, target = parse_sequence(entry)
        run = " ".join(words).encode("utf-8")
        (folded if _folds(run, lowercase, every_letter) else exact)[run] = target.encode("utf-8")
        firsts.add(_lower(words[0].encode("utf-8"), every_letter))
        longest = max(longest, len(words))
    if not exact and not folded:
        return None
    return exact, (folded or None), firsts, longest


def keep_tables(entries: Optional[Iterable], lowercase: bool, made: Iterable[str] = (), every_letter: bool = False):
    """``(exact, folded)`` sets of UTF-8 bytes for the kernel, or ``(None,
    None)`` for no entries. ``exact`` holds every entry, and the tokens
    ``made`` by combining (they are kept as made); ``folded`` the lowercase
    entries of a run that lowercases, which also take the word in any
    capitalization. An entry with a tag is in ``exact`` only, as the token
    it is in the prepared database (the frequency rule needs it there); the
    kernel matches it through ``keep_tagged_tables``."""
    exact: Set[bytes] = set()
    folded: Set[bytes] = set()
    for entry in clean_entries(entries):
        if " " in entry:
            raise ValueError(f"keep: {entry!r} holds a space; an entry is one token as it should appear. "
                             f"To make one token of several words, list them in combine")
        word = entry.encode("utf-8")
        exact.add(word)
        if _folds(word, lowercase, every_letter):
            folded.add(word)
    exact.update(str(t).encode("utf-8") for t in made)
    return (exact or None), (folded or None)


def keep_tagged_tables(entries: Optional[Iterable], lowercase: bool, every_letter: bool = False):
    """``(tagged, folded)`` sets of UTF-8 bytes for the kernel, or ``(None,
    None)`` when no entry names a part of speech. ``tagged`` holds every
    such entry (``kind_ADJ``); ``folded`` those whose word is lowercase, in
    a run that lowercases, which also take the word in any capitalization."""
    tagged: Set[bytes] = set()
    folded: Set[bytes] = set()
    for entry in tagged_entries(entries):
        token = entry.encode("utf-8")
        tagged.add(token)
        if _folds(split_tag(entry)[0].encode("utf-8"), lowercase, every_letter):
            folded.add(token)
    return (tagged or None), (folded or None)
