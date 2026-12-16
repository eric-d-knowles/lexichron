# ngramprep/ngram_prepare/kernel_cy.pyx
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
# cython: initializedcheck=False, nonecheck=False, embedsignature=False
cimport cython
from cpython.bytes cimport PyBytes_AsString, PyBytes_FromStringAndSize

# ---- constants (bytes) ----
METADATA_PREFIX = b"__"
# Packed records: <year:uint64><match:uint64><volume:uint64> (little-endian)
FMT = "<QQQ"
SENTINEL_B = b"<UNK>"

# Slots of the optional `stats` array passed to process_tokens: what became of
# every token and n-gram, so a run can report how much each rule removed.
STAT_TOKENS = 0            # tokens seen
STAT_KEPT = 1              # tokens written as themselves
STAT_NOT_ALPHA = 2         # replaced by <UNK>: not purely alphabetic
STAT_TOO_SHORT = 3         # replaced by <UNK>: shorter than min_len
STAT_STOPWORD = 4          # replaced by <UNK>: a stopword
STAT_NOT_IN_VOCAB = 5      # replaced by <UNK>: not in the vocabulary
STAT_NGRAMS = 6            # n-grams seen
STAT_NGRAMS_DROPPED = 7    # n-grams dropped: fewer than min_context_tokens real tokens
STAT_COMBINED = 8          # word sequences combined into one token
STAT_SLOTS = 9

# The tags a token can end in (for recognition/stripping); sequences.TAGS is
# the one list, so a keep entry is tagged by the same test as a token
from ngramprep.ngram_prepare.sequences import TAGS as _TAGS
cdef set TAGS_VALID_G = {t.encode("ascii") for t in _TAGS}
# Mapping Google Ngrams POS tags to spaCy POS tags for lemmatization
cdef dict MAP_G_TO_WN = {
    b"NOUN": "NOUN",
    b"PROPN": "PROPN",
    b"VERB": "VERB",
    b"ADJ":  "ADJ",
    b"ADV":  "ADV",
    b"PRON": "PRON",
    b"DET": "DET",
    b"ADP": "ADP",
    b"NUM": "NUM",
    b"CONJ": "CCONJ",
    b"X": "X",
    b".": "PUNCT",
}

# ======================== low-level: alphabetic check ========================

@cython.cfunc
@cython.inline
cdef bint _is_ascii_alpha_bytes(const unsigned char[:] buf):
    """
    Return 1 if buf is non-empty and consists only of ASCII letters A–Z/a–z.
    Return 0 otherwise.

    NOTE: This is used when tokens are ASCII-only. For UTF-8 tokens with
    non-ASCII characters, use _is_unicode_alpha() instead.
    """
    cdef Py_ssize_t i, n = buf.shape[0]
    cdef unsigned char c
    if n == 0:
        return 0
    for i in range(n):
        c = buf[i]
        if c > 127:
            return 0
        if not (65 <= c <= 90 or 97 <= c <= 122):
            return 0
    return 1


@cython.cfunc
@cython.inline
cdef bint _is_unicode_alpha(str s):
    """
    Return 1 if string is non-empty and consists only of Unicode alphabetic characters.
    Return 0 otherwise.

    Accepts letters from any language (English, French, German, Chinese, etc.)
    but rejects punctuation, numbers, and other non-alphabetic characters.
    """
    if not s:
        return 0
    return s.isalpha()


# ======================== helpers ========================

@cython.cfunc
@cython.inline
cdef str _decode_token(bytes tok):
    # Always decode as UTF-8; alpha filtering is handled separately
    return tok.decode("utf-8", "surrogatepass")

@cython.cfunc
@cython.inline
cdef bytes _encode_token(str s, bint ascii_only):
    if ascii_only:
        try:
            return s.encode("ascii", "strict")
        except Exception:
            return SENTINEL_B
    else:
        return s.encode("utf-8", "surrogatepass")


@cython.cfunc
@cython.inline
cdef bytes _lower(bytes b, bint every_letter):
    """Lowercase A-Z or, with ``every_letter``, accented and other capitals
    too (É -> é). Text with neither is spared the decoding."""
    if every_letter and not b.isascii():
        return b.decode("utf-8", "surrogatepass").lower().encode("utf-8", "surrogatepass")
    return b.lower()


# ======================== combining word sequences ========================

cdef bytes _combine(bytes ngram, dict exact, dict folded, set firsts, int max_words,
                    unsigned long long[::1] stats, bint every_letter=False):
    """Replace every listed run of words in ``ngram`` by its one token.

    Tokens are split on single spaces and a token's word is what precedes
    its part-of-speech tag. ``exact`` maps a run of words as written to the
    token it becomes; ``folded`` the same for runs matched whatever their
    capitalization (its keys are lowercased as the pipeline lowercases, and
    it is None when the run does not lowercase). ``firsts`` holds the
    lowercased first word of every run, so an n-gram with none of them is
    returned as it came after one lookup a token. At each token the longest
    listed run wins, an exact match before a folded one of the same length.
    The new token takes the first word's tag; the rest are dropped."""
    cdef list toks = ngram.split(b" ")
    cdef Py_ssize_t n = len(toks), i, u, length, hit
    cdef list words, lowered, out
    cdef bytes tok, word
    cdef object target
    cdef bint candidate = False
    if n < 2:
        return ngram
    words = []
    lowered = []
    for tok in toks:
        u = tok.rfind(b"_")
        word = tok[:u] if (u > 0 and tok[u + 1:] in TAGS_VALID_G) else tok
        words.append(word)
        word = _lower(word, every_letter)
        lowered.append(word)
        if word in firsts:
            candidate = True
    if not candidate:
        return ngram
    out = None
    i = 0
    while i < n:
        hit = 0
        target = None
        if i + 1 < n and lowered[i] in firsts:
            length = max_words if max_words < n - i else n - i
            while length >= 2:
                target = exact.get(b" ".join(words[i:i + length]))
                if target is None and folded is not None:
                    target = folded.get(b" ".join(lowered[i:i + length]))
                if target is not None:
                    hit = length
                    break
                length -= 1
        if hit:
            if out is None:
                out = toks[:i]
            tok = toks[i]
            out.append(<bytes> target + tok[len(<bytes> words[i]):])        # the first word's tag survives
            i += hit
            if stats is not None:
                stats[STAT_COMBINED] += 1
        else:
            if out is not None:
                out.append(toks[i])
            i += 1
    if out is None:
        return ngram
    return b" ".join(out)


# ======================== per-ngram processing (bytes-only) ========================

cpdef bytes process_tokens(
    bytes ngram,
    bint opt_lower = False,
    bint opt_alpha = False,
    bint opt_ascii_alpha_only = False,
    int min_context_tokens = 2,
    bint opt_shorts = False,
    bint opt_stops = False,
    bint opt_lemmas = False,
    int  min_len = 3,
    object stop_set = None,
    object lemma_gen = None,
    object vocabulary = None,
    object keep_exact = None,
    object keep_folded = None,
    object keep_tagged = None,
    object keep_tagged_folded = None,
    bytearray outbuf = None,
    unsigned long long[::1] stats = None,
    dict seq_exact = None,
    dict seq_folded = None,
    set seq_firsts = None,
    int seq_max_words = 2,
    bint opt_lower_every_letter = False
):
    """
    One n-gram through the Prepare stage, bytes in and bytes out:

      combine word sequences -> split off each token's tag -> transform
      (lowercase, lemmatize) -> exclude (the vocabulary, or the letters,
      length and stopword rules) -> drop the n-gram if too few real tokens
      are left

    Returns b"" for an n-gram that is dropped. An excluded token is written
    as <UNK>, so the n-gram keeps its shape. Tags are not written, except
    on a token that keep_tagged names.

    keep_exact, keep_folded: the tokens kept as written. Each entry is a
        token as it should appear in the output. A token in the data whose
        word is an entry exactly is written as it is: neither lowercased
        nor lemmatized. With opt_lower, a token whose lowercased word is an
        entry in keep_folded (the entries that are themselves lowercase) is
        written lowercased and not lemmatized. Any other token is
        transformed as usual, and if what it becomes is an entry it is
        kept as well. A kept token skips every exclusion rule. The tokens
        that combining makes are entries of keep_exact (the caller adds
        them), which is how they come through as made.
    keep_tagged, keep_tagged_folded: the keep entries that name a part of
        speech (kind_ADJ), matched like the others but against the word
        with the token's own tag, and tried first: a token under that tag
        whose word is the entry's, as written, lowercased (an entry in
        keep_tagged_folded) or after the transform, is written as the
        entry, tag included. The same word under another tag is not
        touched by it.
    vocabulary: when given, a token that is not kept as written is excluded
        unless what it becomes is in this set, and the letters, length and
        stopword rules are not applied.
    seq_exact, seq_folded, seq_firsts, seq_max_words: the word sequences to
        combine (see _combine); None for none.
    opt_lower_every_letter: wherever case is folded, fold every letter that
        has a lowercase form and not A-Z alone (see spelling.py).
    stats: optional array of STAT_SLOTS unsigned 64-bit counters (see STAT_*)
        that this call adds to: what became of each token and the n-gram.
    """
    cdef bint do_stats = stats is not None
    if do_stats:
        stats[STAT_NGRAMS] += 1
    if seq_firsts is not None:
        ngram = _combine(ngram, seq_exact, seq_folded, seq_firsts, seq_max_words, stats, opt_lower_every_letter)
    cdef Py_ssize_t N = ngram.__len__()
    if N == 0:
        if do_stats:
            stats[STAT_NGRAMS_DROPPED] += 1
        return b""

    # flags
    cdef bint do_lower  = opt_lower
    cdef bint do_lemmas = (opt_lemmas and lemma_gen is not None)
    cdef bint do_vocabulary = (vocabulary is not None)
    cdef bint do_keep = (keep_exact is not None)
    cdef bint do_keep_folded = (opt_lower and keep_folded is not None)
    cdef bint do_keep_tagged = (keep_tagged is not None)
    cdef bint do_keep_tagged_folded = (opt_lower and keep_tagged_folded is not None)
    cdef bint has_tag
    cdef bytes tagged_b
    cdef bint kept
    cdef bint do_alpha  = opt_alpha
    cdef bint do_shorts = opt_shorts
    cdef bint do_stops  = (opt_stops and stop_set is not None)

    # prep output buffer (one-pass writer)
    if outbuf is None:
        outbuf = bytearray()
    else:
        outbuf.clear()

    # raw pointer for slicing without extra attribute lookups
    cdef char* base = PyBytes_AsString(ngram)

    cdef Py_ssize_t i = 0
    cdef Py_ssize_t tok_start, tok_end
    cdef Py_ssize_t token_count = 0
    cdef Py_ssize_t unk_count = 0
    cdef Py_ssize_t non_unk_count

    cdef bytes tok_b, base_b, tag_b, out_token, normalized_token
    cdef Py_ssize_t last_uscore
    cdef bint is_unk
    cdef int reason            # STAT_* slot for a token replaced by <UNK>

    cdef object wn_pos         # None or the spaCy tag the token's own tag maps to
    cdef str tok_s

    # scan tokens separated by ASCII space
    while i < N:
        # skip spaces
        while i < N and (<unsigned char>base[i]) == 32:
            i += 1
        if i >= N:
            break
        tok_start = i
        while i < N and (<unsigned char>base[i]) != 32:
            i += 1
        tok_end = i

        # materialize token bytes (needed for set lookups / .lower() / rfind)
        tok_b = PyBytes_FromStringAndSize(<char*>base + tok_start, tok_end - tok_start)

        # split the tag off at the last underscore, when what follows is one
        last_uscore = tok_b.rfind(b'_')
        wn_pos = None
        has_tag = False
        if last_uscore > 0:
            tag_b = tok_b[last_uscore + 1:]
            if tag_b in TAGS_VALID_G:
                has_tag = True
                base_b = tok_b[:last_uscore]
                wn_pos = MAP_G_TO_WN.get(tag_b, None)
            else:
                base_b = tok_b
        else:
            base_b = tok_b

        # TRANSFORM, unless the token is one to keep as written: an entry
        # exactly (nothing is done to it), or, lowercased, a lowercase entry
        # (it is lowercased and not lemmatized)
        kept = False
        if do_keep_tagged and has_tag and tok_b in keep_tagged:
            kept = True
            normalized_token = tok_b
        elif do_keep_tagged_folded and has_tag and (_lower(base_b, opt_lower_every_letter) + b"_" + tag_b) in keep_tagged_folded:
            kept = True
            normalized_token = _lower(base_b, opt_lower_every_letter) + b"_" + tag_b
        elif do_keep and base_b in keep_exact:
            kept = True
            normalized_token = base_b
        elif do_keep_folded and _lower(base_b, opt_lower_every_letter) in keep_folded:
            kept = True
            normalized_token = _lower(base_b, opt_lower_every_letter)
        else:
            if do_lower:
                base_b = _lower(base_b, opt_lower_every_letter)
            if do_lemmas:
                tok_s = _decode_token(base_b)
                # The token's own tag, or None for a token without one: the
                # lemmatizer uses a tag only where its tables can vouch for the
                # result, and an untagged token must not be taken for a noun.
                normalized_token = _encode_token(<str> lemma_gen.lemmatize(tok_s, pos=wn_pos), False)
                # a lookup lemmatizer can change case (spaCy's English table maps
                # truer/truest -> "TRUE", falser/falsest -> "FALSE"): lowercase
                # the lemma too, so one word stays one type
                if do_lower:
                    normalized_token = _lower(normalized_token, opt_lower_every_letter)
            else:
                normalized_token = base_b
            # an entry reached by the ordinary transform (boys -> boy, with boy
            # listed); one that names this token's tag first (kinder_ADJ ->
            # kind_ADJ), and it is written with the tag
            if do_keep_tagged and has_tag:
                tagged_b = normalized_token + b"_" + tag_b
                if tagged_b in keep_tagged:
                    kept = True
                    normalized_token = tagged_b
            if not kept and do_keep and normalized_token in keep_exact:
                kept = True

        # EXCLUDE: nothing for a kept token; the vocabulary alone where
        # there is one; else the letters, length and stopword rules
        reason = -1
        if kept:
            out_token = normalized_token
        elif do_vocabulary:
            if normalized_token in vocabulary:
                out_token = normalized_token
            else:
                out_token = SENTINEL_B
                unk_count += 1
                reason = STAT_NOT_IN_VOCAB
        else:
            is_unk = 0
            if do_alpha:
                # ASCII letters first; a token with other bytes is judged as text
                if not _is_ascii_alpha_bytes(normalized_token):
                    if opt_ascii_alpha_only:
                        is_unk = 1
                    else:
                        try:
                            tok_s = _decode_token(normalized_token)
                            if not _is_unicode_alpha(tok_s):
                                is_unk = 1
                        except:
                            is_unk = 1
                if is_unk:
                    reason = STAT_NOT_ALPHA
            if not is_unk and do_shorts and normalized_token.__len__() < min_len:
                is_unk = 1
                reason = STAT_TOO_SHORT
            if not is_unk and do_stops and normalized_token in stop_set:
                is_unk = 1
                reason = STAT_STOPWORD

            if is_unk:
                out_token = SENTINEL_B
                unk_count += 1
            else:
                out_token = normalized_token

        if do_stats:
            stats[STAT_TOKENS] += 1
            if reason < 0:
                stats[STAT_KEPT] += 1
            else:
                stats[reason] += 1

        # write token (single exit path)
        if token_count > 0:
            outbuf.append(32)  # ' '
        outbuf.extend(out_token)
        token_count += 1

    # an n-gram needs at least min_context_tokens real tokens
    non_unk_count = token_count - unk_count
    if non_unk_count < min_context_tokens:
        if do_stats:
            stats[STAT_NGRAMS_DROPPED] += 1
        return b""

    return bytes(outbuf)
