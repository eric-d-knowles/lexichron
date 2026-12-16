"""What a Prepare run is given."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, FrozenSet, Optional, Tuple


@dataclass(frozen=True)
class PrepareConfig:
    """What is done to every n-gram: the kernel's settings. It is carried to
    the worker processes as data, and each builds its processor from it."""
    # Transform
    respell: Tuple[Tuple[str, str], ...] = ()    # letters written another way first (see spelling.py)
    combine: Tuple[str, ...] = ()            # word sequences that become one token (see sequences.py)
    lowercase: bool = True
    lower_every_letter: bool = False         # with lowercase: accented capitals too, not A-Z alone (see spelling.py)
    lemmatize: bool = True
    lemma_gen: Any = None                    # the lemmatizer, when lemmatize is on
    bin_size: int = 1                        # years per bin (1: each year on its own)
    # Tokens kept as written: transformed only as far as the entry says, and never excluded
    keep: Tuple[str, ...] = ()
    # Exclude
    alpha_only: bool = True
    ascii_alpha_only: bool = True
    min_len: int = 3
    stop_set: Optional[FrozenSet[str]] = None    # None: stopwords are not excluded
    vocabulary: Optional[FrozenSet[bytes]] = None    # tokens must be in it; replaces the three rules above
    min_context_tokens: int = 2              # an n-gram with fewer real tokens left is dropped


@dataclass(frozen=True)
class VocabularyRule:
    """The frequency rule of a 1-gram run: which tokens stay in the prepared
    database, and so make up the vocabulary longer n-grams are held to."""
    size: Optional[int] = 30_000             # the N most frequent; None: no limit
    year_range: Optional[Tuple[int, int]] = None     # only tokens present in every year of it
    spell_check: bool = False                # only correctly spelled tokens
    spell_check_language: str = "en_US"


@dataclass(frozen=True)
class RunConfig:
    """Where a run reads and writes, and how it is carried out."""
    src_db: Path
    dst_db: Path
    pivot: bool = False                      # write year-first keys, one record per n-gram and year
    workers: int = 8
    mode: str = "resume"                     # "resume" | "restart"
    verify_counts: bool = True
    # What the source is known to hold ({"match_total", "volume_total"}), when
    # the run that made it verified its counts; the work units must read as much.
    source_totals: Optional[dict] = None
    vocabulary_rule: Optional[VocabularyRule] = None     # a 1-gram run's frequency rule
    vocabulary_export: Optional[Path] = None             # where its word list is written
    # What the vocabulary the n-grams are held to is, for the record: its path and a digest of its words
    vocabulary_source: Optional[str] = None
    vocabulary_digest: Optional[str] = None
    lemmas: Optional[str] = None             # how lemmas are made (LEMMAS_BY_TAG / LEMMAS_LOOKUP), for the record
    num_units: Optional[int] = None          # work units (default: 4 x workers, at least 64)
    chunk_entries: int = 200_000
    spool_dir: Optional[Path] = None
    read_profile: str = "scan:packed24"
    write_profile: str = "write:packed24"
