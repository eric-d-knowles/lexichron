"""The kernel bound to a run's settings: one n-gram in, one out."""
from __future__ import annotations

import array
from typing import Callable, Optional

from .config import PrepareConfig
from .kernel_cy import STAT_SLOTS, process_tokens
from .sequences import keep_tables, keep_tagged_tables, sequence_tables, sequence_tokens
from .spelling import bytes_respeller

__all__ = ["build_processor", "STAT_NAMES"]

# Names of the kernel's counters, in slot order; a processor's `.stats`
# array and `stats_dict()` use them.
STAT_NAMES = ("tokens", "tokens_kept", "tokens_not_alpha", "tokens_too_short", "tokens_stopword",
              "tokens_not_in_vocab", "ngrams", "ngrams_dropped_context", "sequences_combined")


def build_processor(cfg: PrepareConfig) -> Callable[[bytes], Optional[bytes]]:
    """``processor(ngram: bytes) -> bytes | None`` (None: the n-gram is
    dropped). ``processor.stats_dict()`` gives what became of every token
    and n-gram it has seen."""
    stop_set = frozenset(w.encode("utf-8") for w in cfg.stop_set) if cfg.stop_set is not None else None
    tables = sequence_tables(cfg.combine, cfg.lowercase, cfg.lower_every_letter)
    seq_exact, seq_folded, seq_firsts, seq_max_words = tables if tables else (None, None, None, 2)
    # the tokens combining makes are kept as made
    keep_exact, keep_folded = keep_tables(cfg.keep, cfg.lowercase, made=sequence_tokens(cfg.combine),
                                          every_letter=cfg.lower_every_letter)
    keep_tagged, keep_tagged_folded = keep_tagged_tables(cfg.keep, cfg.lowercase, cfg.lower_every_letter)
    # before anything else, so that combining, the lists and the lemmatizer all
    # see one spelling; the lists in cfg are already written that way
    respelled = bytes_respeller(cfg.respell) if cfg.respell else bytes
    outbuf = bytearray()
    stats = array.array("Q", [0] * STAT_SLOTS)

    def processor(ngram: bytes) -> Optional[bytes]:
        out = process_tokens(
            respelled(bytes(ngram)),
            opt_lower=cfg.lowercase, opt_alpha=cfg.alpha_only, opt_ascii_alpha_only=cfg.ascii_alpha_only,
            opt_shorts=cfg.min_len > 1, opt_stops=stop_set is not None,
            opt_lemmas=cfg.lemmatize, min_len=cfg.min_len, min_context_tokens=cfg.min_context_tokens,
            stop_set=stop_set, lemma_gen=cfg.lemma_gen, vocabulary=cfg.vocabulary,
            keep_exact=keep_exact, keep_folded=keep_folded, keep_tagged=keep_tagged,
            keep_tagged_folded=keep_tagged_folded, outbuf=outbuf, stats=stats,
            seq_exact=seq_exact, seq_folded=seq_folded, seq_firsts=seq_firsts, seq_max_words=seq_max_words,
            opt_lower_every_letter=cfg.lower_every_letter,
        )
        return out or None

    processor.stats = stats
    processor.stats_dict = lambda: dict(zip(STAT_NAMES, stats))
    return processor
