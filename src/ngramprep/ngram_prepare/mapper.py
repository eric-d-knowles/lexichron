"""The Prepare stage as a range-map Mapper."""
from __future__ import annotations

from typing import Optional

from ngramprep.rangemap import Mapper

from .config import PrepareConfig
from .year_binning import bin_year_records

__all__ = ["PrepareMapper", "PivotMapper"]


class PrepareMapper(Mapper):
    """Apply :func:`build_processor` to every key and optionally bin the
    years in the value. The PrepareConfig is carried as data; the processor
    (and the lemmatizer inside it) is built in each worker."""

    def __init__(self, config: PrepareConfig) -> None:
        self.config = config

    def build(self):
        from .processor import build_processor
        processor = build_processor(self.config)
        bin_size = int(self.config.bin_size or 1)

        def fn(key: bytes, value: bytes) -> Optional[tuple]:
            out = processor(key)
            if not out:
                return None
            if bin_size > 1:
                value = bin_year_records(value, bin_size)
            return out, value

        fn.stats_dict = processor.stats_dict      # per-rule token counts (see processor.STAT_NAMES)
        return fn


class PivotMapper(Mapper):
    """Prepare and pivot in one pass: every raw (n-gram, packed years) record
    becomes one record per year, keyed ``4-byte big-endian year + n-gram``
    with the 24-byte (year, count, volumes) triple as value. Raw spellings
    that collapse onto one processed n-gram contribute separate operands for
    the same key, which the packed24 merge operator sums (every operand
    for a key carries the same year, so they merge into one triple); the
    training reader already accepts the 24-byte shape."""

    def __init__(self, config: PrepareConfig) -> None:
        self.config = config

    def build(self):
        import struct
        from .processor import build_processor
        processor = build_processor(self.config)
        bin_size = int(self.config.bin_size or 1)
        pack_year = struct.Struct(">I").pack
        prefixes = {}                           # year -> 4-byte prefix, built as met

        def fn(key: bytes, value: bytes) -> Optional[list]:
            out = processor(key)
            if not out:
                return None
            if bin_size > 1:
                value = bin_year_records(value, bin_size)
            records = []
            for i in range(0, len(value), 24):
                triple = value[i:i + 24]
                year = int.from_bytes(triple[:8], "little")
                prefix = prefixes.get(year)
                if prefix is None:
                    prefix = prefixes[year] = pack_year(year)
                records.append((prefix + out, triple))
            return records

        fn.stats_dict = processor.stats_dict
        return fn
