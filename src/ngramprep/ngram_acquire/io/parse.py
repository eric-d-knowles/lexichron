"""Parser for Google Ngrams data format."""
from __future__ import annotations

import logging
from typing import Callable, List, Optional, Tuple, TypedDict

logger = logging.getLogger(__name__)

__all__ = ["YearFreq", "NgramRecord", "parse_line", "parse_line_checked"]


class YearFreq(TypedDict):
    """Year-level frequency data for an n-gram."""
    year: int
    frequency: int
    document_count: int


class NgramRecord(TypedDict):
    """Complete n-gram record with all year frequencies."""
    frequencies: List[YearFreq]


def parse_line(
        line: str,
        *,
        filter_pred: Optional[Callable[[str], bool]] = None,
) -> Tuple[Optional[str], Optional[NgramRecord]]:
    """
    Parse Google Ngrams line format into structured data.

    Format: "ngram\\tYEAR,FREQ,DOC\\tYEAR,FREQ,DOC..."

    Args:
        line: Raw line from ngrams file
        filter_pred: Optional predicate to filter n-grams by text
                     (applied before parsing frequency data)

    Returns:
        (ngram_text, record) if valid and passes filter, else (None, None)

    Notes:
        - Returns (None, None) for empty/malformed lines or filtered n-grams
        - Skips malformed frequency tuples silently
        - Requires at least one valid frequency tuple to succeed

    Examples:
        >>> parse_line("hello\\t2000,100,50\\t2001,150,60")
        ('hello', {'frequencies': [
            {'year': 2000, 'frequency': 100, 'document_count': 50},
            {'year': 2001, 'frequency': 150, 'document_count': 60}
        ]})
    """
    key, record, _problem = parse_line_checked(line, filter_pred=filter_pred)
    return key, record


def parse_line_checked(
        line: str,
        *,
        filter_pred: Optional[Callable[[str], bool]] = None,
) -> Tuple[Optional[str], Optional[NgramRecord], bool]:
    """:func:`parse_line`, also saying whether the line held anything that
    could not be read.

    Returns ``(ngram_text, record, problem)``. ``problem`` is True when the
    line is not blank and either has no tab-separated counts at all, or passed
    the filter with a count entry that is not ``year,frequency,documents``
    in whole numbers. Such an entry is left out (the rest of the line is
    kept, as :func:`parse_line` always did), so the n-gram's counts are short
    by it: the caller counts these lines, since a database that silently
    undercounts is worse than one that says so. A line the filter rejects is
    never a problem, whatever its counts look like.
    """
    s = line.strip()
    if not s:
        return None, None, False

    # Split into n-gram text and frequency data
    parts = s.split("\t", 1)
    if len(parts) != 2:
        return None, None, True

    ngram_text, freq_blob = parts

    # Apply filter before parsing frequency data (optimization)
    if filter_pred is not None and not filter_pred(ngram_text):
        return None, None, False

    frequencies: List[YearFreq] = []
    problem = False

    # Parse frequency tuples: "year,frequency,document_count"
    for entry in freq_blob.split("\t"):
        parts = entry.split(",")
        if len(parts) != 3:
            problem = True
            continue

        try:
            frequencies.append({
                "year": int(parts[0]),
                "frequency": int(parts[1]),
                "document_count": int(parts[2]),
            })
        except ValueError:
            # A malformed number: the entry is left out, and reported
            problem = True
            continue

    # Only return if we got at least one valid frequency
    if not frequencies:
        return None, None, True

    return ngram_text, {"frequencies": frequencies}, problem
