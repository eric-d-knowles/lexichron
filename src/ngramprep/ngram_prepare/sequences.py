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

Case is folded as the kernel folds it (``bytes.lower``), so a list and the
tokens it is matched against always agree.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set, Tuple

__all__ = ["ARROW", "parse_sequence", "sequence_token", "sequence_tokens", "sequence_tables", "keep_tables",
           "clean_entries"]

ARROW = "=>"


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


def _folds(text: bytes, lowercase: bool) -> bool:
    return lowercase and text == text.lower()


def sequence_tables(entries: Optional[Iterable], lowercase: bool):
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
        (folded if _folds(run, lowercase) else exact)[run] = target.encode("utf-8")
        firsts.add(words[0].encode("utf-8").lower())
        longest = max(longest, len(words))
    if not exact and not folded:
        return None
    return exact, (folded or None), firsts, longest


def keep_tables(entries: Optional[Iterable], lowercase: bool, made: Iterable[str] = ()):
    """``(exact, folded)`` sets of UTF-8 bytes for the kernel, or ``(None,
    None)`` for no entries. ``exact`` holds every entry, and the tokens
    ``made`` by combining (they are kept as made); ``folded`` the lowercase
    entries of a run that lowercases, which also take the word in any
    capitalization."""
    exact: Set[bytes] = set()
    folded: Set[bytes] = set()
    for entry in clean_entries(entries):
        if " " in entry:
            raise ValueError(f"keep: {entry!r} holds a space; an entry is one token as it should appear. "
                             f"To make one token of several words, list them in combine")
        word = entry.encode("utf-8")
        exact.add(word)
        if _folds(word, lowercase):
            folded.add(word)
    exact.update(str(t).encode("utf-8") for t in made)
    return (exact or None), (folded or None)
