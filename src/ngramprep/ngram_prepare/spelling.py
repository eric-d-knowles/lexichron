"""What is particular to how a language's text is spelled: letters printed in
two ways, and capitals outside A-Z.

French prints one word as *sœur* or *soeur*: the ligature is the correct
spelling, and plain letters are common in print and in scanned text. Left
alone they are two tokens, and spaCy's French tables hold only the plain
spelling, so no word with the ligature would get its lemma (*sœurs* would
stay apart from *sœur*). Every French token is therefore written with plain
letters before anything else is done to it, and so are the entries of the
lists it is matched against.

The other direction is not safe (*moelle*, *coefficient* have no ligature),
and the rule is a language's own: *æ* is a letter in Danish, and German *ß*
is not always *ss*. A language not listed is left as it is.

Lowercasing folds A-Z. French begins many ordinary words with an accented
capital (*État*, *École*, *Éducation*), which would stay apart from the
same word in small letters, so in French every capital is folded. So it is in
Spanish, where *Él* (he) would otherwise be lost at the start of a sentence
and *Ella* (she) would not.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Tuple

__all__ = ["LOWER_EVERY_LETTER", "RESPELLINGS", "respellings", "respell", "respell_entries", "bytes_respeller"]

Pairs = Tuple[Tuple[str, str], ...]

# spaCy language code -> (as printed, as written). A capital becomes a capital
# and a small letter, which is how an initial one is printed (Œuvre, Oeuvre).
RESPELLINGS: Dict[str, Pairs] = {
    "fr": (("œ", "oe"), ("Œ", "Oe"), ("æ", "ae"), ("Æ", "Ae")),
}


# spaCy codes of the languages in which lowercasing folds accented capitals too.
LOWER_EVERY_LETTER = ("fr", "es")


def respellings(language: str) -> Pairs:
    """The pairs for a language; empty when its text is left as it is."""
    return RESPELLINGS.get(language, ())


def respell(text: str, pairs: Pairs) -> str:
    for printed, written in pairs:
        text = text.replace(printed, written)
    return text


def respell_entries(entries: Iterable[str], pairs: Pairs) -> List[str]:
    """A list's entries respelled, in order; two that become one are kept once."""
    return list(dict.fromkeys(respell(str(entry), pairs) for entry in entries))


def bytes_respeller(pairs: Pairs) -> Callable[[bytes], bytes]:
    """``respell`` for UTF-8 bytes, as the kernel reads an n-gram."""
    encoded = [(a.encode("utf-8"), b.encode("utf-8")) for a, b in pairs]

    def apply(text: bytes) -> bytes:
        for printed, written in encoded:
            if printed in text:
                text = text.replace(printed, written)
        return text

    return apply
