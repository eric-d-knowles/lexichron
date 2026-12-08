"""Long lists kept in files: the tokens a filter always keeps, the word
sequences an acquire run combines. A settings file names the list's file
beside the list itself, and the entries of both are used.

The format is one entry per line, written as it would be in the settings
file. Blank lines and lines that start with ``#`` are skipped; nothing else
on a line is special, so a token may hold a ``#`` or a comma.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .paths import expand_path

__all__ = ["LIST_FILES", "read_list_file", "with_list_file", "merge_list_files"]

# setting that names a file -> the list its entries are added to
LIST_FILES = {"always_include_file": "always_include",
              "combined_multigrams_file": "combined_multigrams"}


def read_list_file(path: str | Path, setting: str = "list file") -> List[str]:
    """The entries of a list file, in order, once each. Environment
    variables and ``~`` in the path are expanded. A file saved with a byte
    order mark or Windows line ends (a spreadsheet's export) reads the same."""
    p = Path(expand_path(str(path)))
    if not p.is_file():
        raise FileNotFoundError(f"{setting}: no file at {p}")
    try:
        text = p.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{setting}: {p} is not UTF-8 text ({exc.reason} at byte {exc.start}); save it as "
                         f"UTF-8, one entry per line") from None
    entries = [line.strip() for line in text.splitlines()]
    return list(dict.fromkeys(e for e in entries if e and not e.startswith("#")))


def with_list_file(entries: Optional[Iterable[Any]], path: Optional[str], setting: str) -> Optional[List[Any]]:
    """``entries`` followed by those of the file at ``path`` that are not
    among them already; ``entries`` as given when there is no file."""
    if not path:
        return entries
    out = list(entries or [])
    seen = {e for e in out if isinstance(e, str)}
    out += [e for e in read_list_file(path, setting) if e not in seen]
    return out


def merge_list_files(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """A stage call with each list file's entries added to its list, so
    that what is recorded of the run (its provenance) holds the entries
    that were used and not only where they were read from. The stages do
    the same with their own arguments; doing it twice changes nothing."""
    out = dict(kwargs)
    for file_key, list_key in LIST_FILES.items():
        if out.get(file_key):
            out[list_key] = with_list_file(out.get(list_key), out[file_key], file_key)
    return out
