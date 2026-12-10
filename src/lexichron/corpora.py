"""The corpora under a directory, and what state each is in.

A corpus is a Google Books n-gram set identified by release, name and
n-gram size, kept at ``<root>/<release>/<name>/<N>gram_files/`` with
its database, its pivoted database, its tuning searches, its model
ensembles and its settings file. The UI's corpus bar lists what a root
holds and says how far each has got; the stage buttons follow.

One acquired corpus can be prepared more than one way. A *treatment* is a
named version of what Prepare and the stages after it make, kept under
``<corpus directory>/treatments/<name>/`` with its own settings file; the
raw database is acquired once and shared. Without a name, everything is in
the corpus directory itself, as it was before treatments existed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

__all__ = ["CorpusInfo", "CorpusLayout", "corpus_info", "corpus_layout", "training_layout", "scan_corpora",
           "stage_prerequisites", "check_treatment", "list_treatments",
           "SETTINGS_FILENAME", "SOURCES", "UNITS", "TREATMENTS_DIRNAME"]

SETTINGS_FILENAME = "lexichron.yaml"
TREATMENTS_DIRNAME = "treatments"
VOCABULARY_LIST = "vocabulary.txt"       # the list of its tokens a prepared 1-gram database carries
_RELEASE = re.compile(r"^\d{8}$")
_FILES_DIR = re.compile(r"^(\d)gram_files$")
_TREATMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def check_treatment(treatment: Optional[str]) -> Optional[str]:
    """``treatment`` as a directory name, or None for none given (None or
    blank). A name is letters, digits, ``-`` and ``_``, starting with a
    letter or digit: it becomes a directory and part of job names, so
    anything else raises ``ValueError``."""
    if treatment is None or not str(treatment).strip():
        return None
    name = str(treatment).strip()
    if not _TREATMENT.match(name):
        raise ValueError(f"a treatment's name is letters, digits, - and _ (it names a directory), got {name!r}")
    return name


def list_treatments(raw_dir: str | Path) -> List[str]:
    """The named treatments of the corpus whose raw database is in
    ``raw_dir``: the directories under its ``treatments/``, sorted."""
    d = Path(raw_dir) / TREATMENTS_DIRNAME
    try:
        return sorted(p.name for p in d.iterdir() if p.is_dir() and _TREATMENT.match(p.name))
    except OSError:
        return []


@dataclass(frozen=True)
class CorpusLayout:
    """Where a corpus keeps what the stages read and write. Every stage,
    the safeguards and the UI get their paths here, so a corpus of another
    kind needs one more function that returns this, and nothing else has to
    know how its directory is named."""
    dir: Path                       # where prepare, tune, train and measure write, and the settings file is: the
                                    # corpus directory, or with a treatment its treatments/<name>/
    raw_db: Path                    # what acquire writes: one per corpus, shared by its treatments
    processed_db: Path              # Prepare's output keyed like the raw database (for 1-grams, the vocabulary)
    training_db: Path               # Prepare's year-keyed output, which tune and train read
    vocabulary: Path                # the list of the vocabulary's tokens that preparing this corpus writes
    vocabulary_db: Path             # the vocabulary its n-grams are held to by default: the prepared 1-grams
    shared_vocabulary: Path         # that vocabulary's list, which is written when it is complete
    treatment: Optional[str] = None  # the named treatment these paths belong to, if any

    @property
    def raw_dir(self) -> Path:
        """The corpus directory itself, which holds the raw database and ``treatments/``."""
        return self.raw_db.parent

    @property
    def tuning(self) -> Path:
        return self.dir / "tuning"

    @property
    def models(self) -> Path:
        return self.dir / "models"


SOURCES = ("ngrams", "davies")
UNITS = ("sentences", "tokens")


def _treated(layout: CorpusLayout, vocabulary_source: CorpusLayout, treatment: Optional[str]) -> CorpusLayout:
    """``layout`` for a named treatment: everything but the raw database
    moves under ``treatments/<name>/``. ``vocabulary_source`` is the layout
    of the corpus that is prepared into the vocabulary (the unigrams, a Davies
    corpus's tokens); the default vocabulary is its treatment of the same
    name, so a treatment's n-grams are never held to a vocabulary
    made under other rules without the user saying so (``vocabulary``)."""
    name = check_treatment(treatment)
    if name is None:
        return layout
    def under(base: CorpusLayout, path: Path) -> Path:
        return base.raw_dir / TREATMENTS_DIRNAME / name / path.relative_to(base.raw_dir)
    return CorpusLayout(dir=under(layout, layout.dir), raw_db=layout.raw_db,
                        processed_db=under(layout, layout.processed_db), training_db=under(layout, layout.training_db),
                        vocabulary=under(layout, layout.vocabulary),
                        vocabulary_db=under(vocabulary_source, vocabulary_source.processed_db),
                        shared_vocabulary=under(vocabulary_source, vocabulary_source.vocabulary),
                        treatment=name)


def corpus_layout(db_path_stub: str | Path, ngram_size: Optional[int], repo_release_id: Optional[str],
                  repo_corpus_id: str, source: str = "ngrams", unit: str = "sentences",
                  treatment: Optional[str] = None) -> CorpusLayout:
    """Where a corpus keeps its files. Environment variables and ``~`` in
    the stub are expanded; one that is not set raises ``ValueError``.

    ``treatment`` names a version of the prepared corpus: with it, what
    Prepare, Tune, Train and Measure write (and the settings file) is under
    ``<corpus directory>/treatments/<treatment>/``, the raw database stays
    where Acquire put it, and the default vocabulary is the same-named
    treatment of the unigrams (of a Davies corpus's tokens).

    A Google Books n-gram corpus (``source="ngrams"``) is
    ``<stub>/<release>/<name>/<N>gram_files/``. A Davies corpus
    (``source="davies"``) has no release or n-gram size; it is read twice,
    as Google's files come twice: ``unit="tokens"`` is its single tokens
    (``<stub>/<name>/token_files/``, the counterpart of the 1-grams, from
    which the vocabulary is built) and ``unit="sentences"`` its running
    text (``<stub>/<name>/sentence_files/``, the counterpart of the
    5-grams, which is held to that vocabulary and trained on)."""
    if source not in SOURCES:
        raise ValueError(f"corpus source must be one of {SOURCES}, got {source!r}")
    if source == "davies":
        from ngramprep.utilities.paths import expand_path
        if unit not in UNITS:
            raise ValueError(f"corpus unit must be one of {UNITS}, got {unit!r}")
        root = Path(expand_path(str(db_path_stub))) / str(repo_corpus_id).lower()

        def of(unit: str) -> CorpusLayout:
            d = root / f"{unit[:-1]}_files"
            tokens = root / "token_files" / "tokens_processed.db"
            return CorpusLayout(dir=d, raw_db=d / f"{unit}.db", processed_db=d / f"{unit}_processed.db",
                                training_db=d / f"{unit}_pivoted.db",
                                vocabulary=d / f"{unit}_processed.db" / VOCABULARY_LIST,
                                vocabulary_db=tokens, shared_vocabulary=tokens / VOCABULARY_LIST)
        return _treated(of(unit), of("tokens"), treatment)
    from ngramprep.ngram_acquire.db.build_path import build_db_path

    def of(n: int) -> CorpusLayout:
        raw = Path(build_db_path(str(db_path_stub), n, str(repo_release_id), str(repo_corpus_id)))
        unigrams = Path(build_db_path(str(db_path_stub), 1, str(repo_release_id), str(repo_corpus_id))).parent \
            / "1grams_processed.db"
        processed = raw.parent / f"{n}grams_processed.db"
        return CorpusLayout(dir=raw.parent, raw_db=raw, processed_db=processed,
                            training_db=raw.parent / f"{n}grams_pivoted.db", vocabulary=processed / VOCABULARY_LIST,
                            vocabulary_db=unigrams, shared_vocabulary=unigrams / VOCABULARY_LIST)
    n = int(ngram_size)
    return _treated(of(n), of(1), treatment)


def training_layout(db_path_stub: str | Path, ngram_size: Optional[int], repo_release_id: Optional[str],
                    repo_corpus_id: str, source: str = "ngrams", unit: str = "sentences",
                    treatment: Optional[str] = None) -> CorpusLayout:
    """The layout of the corpus a stage trains or measures models on (tune,
    train, measure). A Davies corpus is trained on its sentences; its tokens
    exist to give the vocabulary, and asking for them here is refused."""
    if source == "davies" and unit != "sentences":
        raise ValueError(f"models are trained on a Davies corpus's sentences, and corpus.unit is {unit!r}: "
                         f"use the settings file in the corpus's sentence_files directory (corpus.unit: sentences)")
    return corpus_layout(db_path_stub, ngram_size, repo_release_id, repo_corpus_id, source=source, unit=unit,
                         treatment=treatment)


@dataclass
class CorpusInfo:
    root: Path
    release: str
    name: str                       # the corpus's identifier: eng, eng-us, eng-fiction, ...
    ngram_size: int
    dir: Path                       # <root>/<release>/<name>/<N>gram_files, or its treatments/<treatment>
    settings: Optional[Path]        # its lexichron.yaml, when there is one
    database: bool                  # <N>grams.db exists: acquired
    pivoted: bool                   # <N>grams_pivoted.db exists: prepared and pivoted
    searches: int                   # tuning/<name> directories
    ensembles: int                  # models/<name> directories with a train.json
    source: str = "ngrams"          # the kind of corpus: ngrams (Google Books) or davies
    unit: str = "sentences"         # a Davies corpus's tokens or its sentences
    vocabulary: bool = True         # the vocabulary it is held to by default exists (2-5-grams: the
                                    # unigrams'; a Davies corpus's sentences: its tokens'); True where none is needed
    treatment: Optional[str] = None  # the named treatment this is, or None: the corpus directory's own files
    processed: bool = False         # <N>grams_processed.db exists: what preparing the 1-grams makes (they are
                                    # not pivoted: their database is the vocabulary)
    treatments: tuple = ()          # for the corpus's own entry: the names of its treatments

    @property
    def raw_only(self) -> bool:
        """The corpus's own entry when nothing in its directory is prepared
        and it has treatments: the raw database they share, where Acquire's
        settings live, and not a corpus waiting to be prepared."""
        return bool(self.treatments) and not self.treatment and not (self.pivoted or self.processed
                                                                     or self.searches or self.ensembles)

    @property
    def label(self) -> str:
        if self.source == "davies":
            from lexichron.davies.formats import FORMATS
            fmt = FORMATS.get(self.name)
            return f"{fmt.label if fmt else self.name} · Davies · {self.unit}{self._treated}"
        return f"{self.name} · {self.release} · {self.ngram_size}-grams{self._treated}"

    @property
    def _treated(self) -> str:
        if self.raw_only:
            return " · raw corpus"
        return f" · treatment {self.treatment}" if self.treatment else ""

    @property
    def state(self) -> str:
        """One line: how far the corpus has got."""
        if not self.database and not self.pivoted:
            return "new: nothing acquired yet"
        parts = ["acquired" if self.database else "no database"]
        if self.raw_only:
            k = len(self.treatments)
            parts.append(f"the raw database of {k} treatment{'s' if k != 1 else ''} ({', '.join(self.treatments)})")
            return " · ".join(parts)
        if self.source == "davies" and self.unit == "tokens":
            parts.append("prepared: the vocabulary is built" if self.pivoted else "not prepared: no vocabulary yet")
        elif self.source == "ngrams" and self.ngram_size == 1 and not self.pivoted:
            # Preparing the 1-grams writes the processed database, which is the vocabulary, not a
            # pivoted one; reading only the latter called every prepared unigram corpus unprepared.
            parts.append("prepared: the vocabulary is built" if self.processed else "not prepared: no vocabulary yet")
        elif not self.pivoted and not self.vocabulary:
            # Prepare is offered all the same: the stage refuses to hold n-grams to a
            # vocabulary that is not there, and this says beforehand what it will ask for.
            first = "the tokens" if self.source == "davies" else "this corpus's 1-grams"
            if self.treatment:
                first += f" under treatment {self.treatment}"
            kind = "token" if self.source == "davies" else "unigram"
            parts.append(f"not prepared (no {kind} vocabulary yet: prepare {first} first, or prepare these "
                         f"with No vocabulary)")
        else:
            parts.append("prepared" if self.pivoted else "not prepared")
        if self.searches:
            parts.append(f"{self.searches} search{'es' if self.searches != 1 else ''}")
        if self.ensembles:
            parts.append(f"{self.ensembles} ensemble{'s' if self.ensembles != 1 else ''}")
        return " · ".join(parts)


def _is_db(p: Path) -> bool:
    return p.is_dir() and (p / "CURRENT").exists()


def corpus_info(root: str | Path, release: Optional[str], name: str, ngram_size: Optional[int],
                source: str = "ngrams", unit: str = "sentences", treatment: Optional[str] = None) -> CorpusInfo:
    """What the directory of one corpus holds (it need not exist yet). A
    Davies corpus has no release or n-gram size (None), and is its tokens
    or its sentences. With ``treatment``, what that treatment's directory
    holds; the raw database is the corpus's, whichever treatment asks."""
    from ngramprep.utilities.paths import expand_path
    root = Path(expand_path(root))
    if source == "davies":
        layout = corpus_layout(root, None, None, name, source=source, unit=unit, treatment=treatment)
        d = layout.dir
        settings = d / SETTINGS_FILENAME
        tokens = unit == "tokens"
        searches = sum(1 for s in layout.tuning.iterdir() if s.is_dir()) if layout.tuning.is_dir() else 0
        ensembles = sum(1 for s in layout.models.iterdir() if s.is_dir() and (s / "train.json").is_file()) \
            if layout.models.is_dir() else 0
        return CorpusInfo(root=root, release="", name=str(name).lower(), ngram_size=0, dir=d,
                          settings=settings if settings.is_file() else None, database=_is_db(layout.raw_db),
                          # the tokens are prepared into a vocabulary, the sentences into the pivoted database
                          pivoted=_is_db(layout.processed_db if tokens else layout.training_db),
                          searches=searches, ensembles=ensembles, source="davies", unit=unit,
                          vocabulary=tokens or layout.shared_vocabulary.is_file(), treatment=layout.treatment,
                          treatments=() if layout.treatment else tuple(list_treatments(layout.raw_dir)))
    n = int(ngram_size)
    layout = corpus_layout(root, n, release, name, treatment=treatment)
    db, d = layout.raw_db, layout.dir
    settings = d / SETTINGS_FILENAME
    tuning, models = layout.tuning, layout.models
    searches = sum(1 for s in tuning.iterdir() if s.is_dir()) if tuning.is_dir() else 0
    ensembles = sum(1 for s in models.iterdir() if s.is_dir() and (s / "train.json").is_file()) \
        if models.is_dir() else 0
    return CorpusInfo(root=root, release=str(release), name=str(name), ngram_size=n, dir=d,
                      settings=settings if settings.is_file() else None,
                      database=_is_db(db), pivoted=_is_db(layout.training_db),
                      searches=searches, ensembles=ensembles,
                      vocabulary=n == 1 or layout.shared_vocabulary.is_file(), treatment=layout.treatment,
                      processed=_is_db(layout.processed_db),
                      treatments=() if layout.treatment else tuple(list_treatments(layout.raw_dir)))


def scan_corpora(root: str | Path) -> List[CorpusInfo]:
    """The corpora under ``root``: every ``<release>/<name>/<N>gram_files``
    directory that holds a database, a settings file, or anything else
    lexichron writes, and each named treatment under it
    (``treatments/<name>/``) as an entry of its own, after the corpus's.
    Sorted by name, release, size. A directory that names an environment
    variable which is not set holds none."""
    from ngramprep.utilities.paths import UnsetVariable, expand_path
    try:
        root = Path(expand_path(root))
    except UnsetVariable:
        return []
    out: List[CorpusInfo] = []
    if not root.is_dir():
        return out
    try:
        releases = [p for p in root.iterdir() if p.is_dir() and _RELEASE.match(p.name)]
    except OSError:
        return out
    for rel in releases:
        try:
            langs = [p for p in rel.iterdir() if p.is_dir()]
        except OSError:
            continue
        for lang in langs:
            try:
                dirs = [p for p in lang.iterdir() if p.is_dir() and _FILES_DIR.match(p.name)]
            except OSError:
                continue
            for d in dirs:
                n = int(_FILES_DIR.match(d.name).group(1))
                info = corpus_info(root, rel.name, lang.name, n)
                if info.settings or info.database or info.pivoted or info.searches or info.ensembles:
                    out.append(info)
                # a treatment's directory is made by saving its settings or running a stage in it
                out.extend(corpus_info(root, rel.name, lang.name, n, treatment=t) for t in list_treatments(d))
    # Davies corpora: <name>/token_files and <name>/sentence_files, for the names that are known
    from lexichron.davies.formats import FORMATS
    for name in FORMATS:
        for unit in UNITS:
            try:
                info = corpus_info(root, None, name, None, source="davies", unit=unit)
            except (OSError, ValueError):
                continue
            if info.dir.is_dir() and (info.settings or info.database or info.pivoted or info.searches
                                      or info.ensembles):
                out.append(info)
            out.extend(corpus_info(root, None, name, None, source="davies", unit=unit, treatment=t)
                       for t in list_treatments(info.dir))
    out.sort(key=lambda i: (i.source, i.name, i.release, i.ngram_size, i.unit != "tokens", i.treatment or ""))
    return out


def stage_prerequisites(info: Optional[CorpusInfo]) -> Dict[str, Optional[str]]:
    """For each stage, why it cannot run on this corpus yet (None: it can).
    Acquire creates the corpus, so it always can."""
    if info is None:
        return {"acquire": None, "prepare": None, "tune": None, "train": None, "measure": None}
    here = f" of treatment {info.treatment}" if info.treatment else ""
    if info.source == "davies":
        out = {"acquire": None}
        if info.unit == "tokens":
            out["prepare"] = None if info.database else "needs the database tokens.db: run Acquire first"
            models = "models are trained on the corpus's sentences: choose its sentences in the corpus bar"
            out.update(tune=models, train=models, measure=models)
            return out
        # As with n-grams, only the raw database is required here. Holding them to a
        # vocabulary needs one (the stage says so, and how to get it); with No vocabulary
        # set, or a vocabulary file of the user's own, the sentences can be prepared at once.
        out["prepare"] = None if info.database else "needs the database sentences.db: run Acquire first"
        pivot = None if info.pivoted else f"needs the pivoted database sentences_pivoted.db{here}: run Prepare first"
        out.update(tune=pivot, train=pivot)
        out["measure"] = None if info.ensembles else "needs a model ensemble under models/: run Train first"
        return out
    out: Dict[str, Optional[str]] = {"acquire": None}
    out["prepare"] = None if info.database else f"needs the database {info.ngram_size}grams.db: run Acquire first"
    pivot = None if info.pivoted else (f"needs the pivoted database {info.ngram_size}grams_pivoted.db{here}: "
                                       f"run Prepare first")
    out["tune"] = pivot
    out["train"] = pivot
    out["measure"] = None if info.ensembles else "needs a model ensemble under models/: run Train first"
    return out
