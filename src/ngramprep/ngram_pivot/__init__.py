# ngram_pivot/__init__.py
"""Year-first ("pivoted") n-gram databases: the key encoding.

The pivoted database itself is written by the Prepare stage (``lexichron
prepare`` / ``lexichron.stages.prepare.prepare_ngrams``) in the same pass
that prepares the n-grams; this package holds what readers of it need.
"""

from .encoding import (
    encode_year_ngram_key,
    decode_year_ngram_key,
    year_prefix,
    encode_year_stats,
    decode_year_stats,
)

__all__ = [
    "encode_year_ngram_key",
    "decode_year_ngram_key",
    "year_prefix",
    "encode_year_stats",
    "decode_year_stats",
]
