"""Project configuration files for the lexichron command line.

A project file is YAML with one ``corpus`` section shared by every stage and
one section per stage. Stage sections map directly onto the keyword arguments
of the stage's Python entry point, so the file documents the call that will be
made and nothing in it is interpreted twice.

Example::

    corpus:
      release: "20200217"
      name: eng-us
      ngram_size: 1
      db_path_stub: /scratch/$USER/NLP_corpora/Google_Books/   # $VARS and ~ are expanded

    acquire:
      ngram_type: tagged
      workers: 45
      overwrite_db: false

Settings can be overridden from the command line with ``--set`` using dotted
keys, e.g. ``--set acquire.ngram_size=2``.
"""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Callable, Dict, Mapping

import yaml

__all__ = ["ConfigError", "load_project", "apply_overrides", "build_call", "expand_directory", "corpus_source"]


class ConfigError(ValueError):
    """A problem with a project file or a command-line override."""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_project(path: str | Path) -> Dict[str, Any]:
    """Read a project YAML file into a nested dict."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"project file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping of sections")
    for name, section in data.items():
        if section is not None and not isinstance(section, dict):
            raise ConfigError(f"{path}: section '{name}' must be a mapping")
    return _migrate(data)


# Keys that moved between sections in earlier versions, as (old section, key)
# -> new section. Files written by those versions keep loading; the UI saves
# them in the new place.
_MOVED_KEYS = {("acquire", "ngram_size"): "corpus", ("filter", "ngram_size"): "corpus",
               ("tune", "ngram_size"): "corpus"}


# Keys that no longer exist: dropped on load (the behaviour they selected
# is now the only one), so files written by earlier versions still run.
_DROPPED_KEYS = {("filter", "smart_partitioning"), ("filter", "samples_per_worker"), ("filter", "work_units")}

# Keys renamed within their section, as (section, old key) -> new key: the
# setting is the same, the name grew with what it does.
_RENAMED_KEYS = {("acquire", "combined_bigrams"): "combined_multigrams",
                 ("acquire", "bigram_case_sensitive"): "multigram_case_sensitive",
                 # the corpus's identifier (eng-us, eng-fiction) was called its language, which it is
                 # not always, and which a corpus from another source (COHA) is not at all
                 ("corpus", "language"): "name"}


def _migrate(data: Dict[str, Any]) -> Dict[str, Any]:
    for (old_section, key), new_section in _MOVED_KEYS.items():
        section = data.get(old_section)
        if isinstance(section, dict) and key in section:
            value = section.pop(key)
            target = data.setdefault(new_section, None) or {}
            target.setdefault(key, value)
            data[new_section] = target
    for (section_name, old_key), new_key in _RENAMED_KEYS.items():
        section = data.get(section_name)
        if isinstance(section, dict) and old_key in section:
            section.setdefault(new_key, section.pop(old_key))
    # The global case switch for combined multigrams became a per-sequence
    # choice: a file that had it on wanted every sequence matched as written.
    acquire = data.get("acquire")
    if isinstance(acquire, dict) and "multigram_case_sensitive" in acquire:
        if acquire.pop("multigram_case_sensitive") and acquire.get("combined_multigrams"):
            moved = list(acquire.pop("combined_multigrams"))
            acquire["combined_multigrams_case"] = list(acquire.get("combined_multigrams_case") or []) + moved
    for section_name, key in _DROPPED_KEYS:
        section = data.get(section_name)
        if isinstance(section, dict):
            section.pop(key, None)
    return data


def apply_overrides(config: Dict[str, Any], overrides: list[str]) -> Dict[str, Any]:
    """Apply ``section.key=value`` overrides. Values are parsed as YAML, so
    ``workers=20`` is an int, ``overwrite_db=false`` a bool, and
    ``file_range=[0, 5]`` a list."""
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"override must look like section.key=value: {item}")
        dotted, _, raw = item.partition("=")
        parts = dotted.strip().split(".")
        if len(parts) != 2 or not all(parts):
            raise ConfigError(f"override key must be section.key: {dotted}")
        section, key = parts
        key = _RENAMED_KEYS.get((section, key), key)        # --set corpus.language=eng still means the corpus
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise ConfigError(f"cannot parse value for {dotted}: {raw} ({exc})") from exc
        config.setdefault(section, {})
        if config[section] is None:
            config[section] = {}
        config[section][key] = value
    return config


# ---------------------------------------------------------------------------
# Turning sections into function calls
# ---------------------------------------------------------------------------

# How ``corpus`` keys are named in the Python API.
CORPUS_KEY_MAP = {
    "release": "repo_release_id",
    "source": "source",
    "unit": "unit",
    "name": "repo_corpus_id",
    "treatment": "treatment",
    "ngram_size": "ngram_size",
    "db_path_stub": "db_path_stub",
    "archive_path_stub": "archive_path_stub",
}


# Corpus keys that are directories: environment variables and ~ in them are
# expanded where the stage runs, so one settings file can serve everyone on
# a cluster (db_path_stub: /scratch/$USER/NLP_corpora/Google_Books). The file
# keeps them as written.
_DIRECTORY_KEYS = ("db_path_stub", "archive_path_stub")


def expand_directory(value: Any, where: str = "a directory") -> str:
    """``value`` with environment variables and ``~`` expanded; a variable
    that is not set is a ConfigError, naming the setting."""
    from ngramprep.utilities.paths import UnsetVariable, expand_path
    try:
        return expand_path(value)
    except UnsetVariable as exc:
        raise ConfigError(f"{where}: {exc}") from None


def corpus_source(config: Mapping[str, Any]) -> str:
    """The kind of corpus a project file describes: ``ngrams`` (Google
    Books, the default) or ``davies``."""
    source = str((config.get("corpus") or {}).get("source") or "ngrams").lower()
    if source not in ("ngrams", "davies"):
        raise ConfigError(f"corpus.source must be ngrams or davies, got {source!r}")
    return source


def _coerce(name: str, value: Any, annotation: Any) -> Any:
    """Convert YAML-native values to what the API expects (lists to tuples or
    sets where the annotation asks for them)."""
    text = str(annotation)
    if isinstance(value, list):
        if "Tuple" in text or "tuple" in text:
            return tuple(value)
        if "Set" in text or "set" in text:
            return set(value)
    return value


def build_call(
    func: Callable[..., Any],
    config: Mapping[str, Any],
    stage: str,
) -> Dict[str, Any]:
    """Assemble keyword arguments for ``func`` from the ``corpus`` section and
    the ``stage`` section of ``config``.

    Every key is checked against the function's signature, so a misspelled
    setting fails here with a clear message rather than being ignored.
    """
    sig = inspect.signature(func)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}

    corpus = config.get("corpus") or {}
    source = corpus_source(config)
    if source == "davies":
        # A Davies corpus is named and has no release or n-gram size; a file
        # that gives them was probably copied from an n-gram corpus's.
        extra = [k for k in ("release", "ngram_size") if corpus.get(k) is not None]
        if extra:
            raise ConfigError(f"corpus.source is davies, which has no {' or '.join(extra)}: remove "
                              f"{' and '.join('corpus.' + k for k in extra)} from the settings")
        if corpus.get("unit") not in (None, "sentences", "tokens"):
            raise ConfigError(f"corpus.unit must be sentences or tokens, got {corpus['unit']!r}")
        # the stages name an n-gram corpus by these; a Davies corpus has neither
        for absent in ("ngram_size", "repo_release_id"):
            if absent in params:
                kwargs[absent] = None
    elif corpus.get("unit") is not None:
        raise ConfigError("corpus.unit belongs to a Davies corpus (corpus.source: davies); an n-gram corpus "
                          "has corpus.ngram_size")
    if stage == "acquire" and str(corpus.get("treatment") or "").strip():
        # Acquire makes the raw database, which every treatment of the corpus shares: its
        # settings belong to the corpus, and run from a treatment's file they would look
        # like that treatment's own (and its log and batch script would land there).
        raise ConfigError(f"corpus.treatment is set ({corpus['treatment']}), and Acquire is not part of a treatment: "
                          f"it builds the raw database every treatment shares. Run it from the corpus's own settings "
                          f"file, the lexichron.yaml beside the raw database (no corpus.treatment)")
    for key, value in corpus.items():
        if key not in CORPUS_KEY_MAP:
            raise ConfigError(
                f"unknown key in 'corpus' section: {key} "
                f"(expected one of {', '.join(CORPUS_KEY_MAP)})"
            )
        api_name = CORPUS_KEY_MAP[key]
        if key in _DIRECTORY_KEYS and value is not None:
            value = expand_directory(value, f"corpus.{key}")
        if key == "treatment":
            from lexichron.corpora import check_treatment
            try:
                value = check_treatment(value)
            except ValueError as exc:
                raise ConfigError(f"corpus.treatment: {exc}") from None
        if api_name in params:
            kwargs[api_name] = _coerce(api_name, value, params[api_name].annotation)

    section = config.get(stage) or {}
    for key, value in section.items():
        if key not in params:
            close = [p for p in params if key.lower() in p.lower() or p.lower() in key.lower()]
            hint = f" (did you mean {', '.join(close)}?)" if close else ""
            raise ConfigError(f"unknown key in '{stage}' section: {key}{hint}")
        kwargs[key] = _coerce(key, value, params[key].annotation)

    missing = [
        name for name, p in params.items()
        if p.default is inspect.Parameter.empty and name not in kwargs
    ]
    if missing:
        where = {v: k for k, v in CORPUS_KEY_MAP.items()}
        pretty = [f"corpus.{where[m]}" if m in where else f"{stage}.{m}" for m in missing]
        raise ConfigError(f"missing required setting(s): {', '.join(pretty)}")

    return kwargs
