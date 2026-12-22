"""``lexichron ui``: a terminal interface for configuring, running and
submitting pipeline stages from a settings file.

Terminology: the *settings file* (default ``lexichron.yaml`` in the corpus's
own directory, ``<stub>/<release>/<name>/<n>gram_files/``) holds the corpus, the stage settings and the Slurm resources; it is
what ``lexichron <stage> file.yaml`` runs from. It is not a "project
environment" (what ``new-project`` creates), which the UI does not need.

Layout: a tab per concern.
  Settings — form for the settings file (generated from the stage's signature;
             rarely-used settings under a collapsed "Advanced" heading, and the
             resolved call exactly as --dry-run prints it under another)
  Run      — run the stage here (login node test, or inside an allocation)
  Submit   — Slurm resources; writes the batch script and submits it (sbatch
             on this machine, or through the host bridge from inside the container)
  Progress — the latest runs (from each run's progress.json) with a progress
             bar, rate, time left and the tail of the run's log; plus squeue
             for your Slurm jobs
"""
from __future__ import annotations

import getpass
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml
from rich.text import Text
from textual import on, work
from textual.message import Message
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button, Collapsible, DataTable, Footer, Header, Input, Label, ProgressBar,
    RichLog, Select, Switch, TabbedContent, TabPane,
)
from textual.widgets import Static as MarkupStatic


class Static(MarkupStatic):
    """A Static that shows its text as it is. Nearly everything this app
    puts in one is data: settings, paths, n-grams, a run's inputs and
    messages. Read as markup, a square bracket in any of them is a tag, and
    an unclosed one (a list setting cut short, "[2011] nuclear") is an error
    that takes the screen down. Text that needs styling is built as a
    ``rich.text.Text`` with styled spans (see ``Meters``), never as markup
    with data pasted into it."""

    def __init__(self, content="", *, markup: bool = False, **kwargs) -> None:
        super().__init__(content, markup=markup, **kwargs)


from lexichron import __version__
from lexichron import update as releases
from lexichron.bridge import BridgeUnavailable, SlurmRunner, slurm_backend
from lexichron.cli import STAGES, _format_call, _resolve, stage_entry
from lexichron.config import ConfigError, build_call, expand_directory, load_project
from lexichron.corpora import CorpusInfo, corpus_info, corpus_layout, scan_corpora, stage_prerequisites
from lexichron.inspection import (ENSEMBLE_LEGEND, FAMILY_LABELS, LAYOUTS, MEASURE_LEGEND, MEASURE_VIEWS, PARAM_KEYS,
                                  SEARCH_COLUMNS, STABILITY_NOTE,
                                  best_in_columns, ensemble_overview, ensemble_profile, ensemble_table, ensembles,
                                  measure_overview, measure_profile, measure_table, measures, read_ensemble,
                                  read_measure,
                                  suggested_for, candidates, cell_pairs, cell_years,
                                  describe, format_summary, read_search, rows as inspect_rows, search_overview,
                                  search_table, searches, year_series)
from lexichron.provenance import format_provenance
from lexichron.resources import MemoryEstimate, memory_estimate
from lexichron.safeguards import OverwriteRisk, overwrite_risk, overwrite_target
from lexichron.training.grid import AXIS_BY_NAME, Grid as HyperGrid
from lexichron.ui.progress_view import bar_state, fmt_count, fmt_duration, meters, notice_text, summarize, tail_lines
from lexichron.ui.schema import (CHOICES, GROUPS_BY_STAGE, DAVIES_CORPORA, Field, NGRAM_CORPORA, SLURM_FIELDS, Section,
                                 stage_sections)
from lexichron.slurm_settings import (STAGE_KEYS, USER_KEYS, describe_sources, guidance as slurm_guidance,
                                      read_user_defaults,
                                      resolve as resolve_slurm, seed_user_defaults, stage_override,
                                      state_dir as _state_dir, write_user_defaults)
from lexichron.ui.slurm import ARRAY_STAGES, array_size, stage_command, write_sbatch
from ngramprep.ngram_prepare.sequences import ARROW as TARGET_ARROW, parse_sequence
from ngramprep.ngram_acquire.progress import read_progress

__all__ = ["LexichronApp", "main", "SETTINGS_FILENAME"]

SETTINGS_FILENAME = "lexichron.yaml"


def remember_settings_path(path: Path) -> None:
    try:
        d = _state_dir()
        d.mkdir(parents=True, exist_ok=True)
        (d / "last_settings").write_text(str(path) + "\n", encoding="utf-8")
    except OSError:
        pass


def remember_root(path: Path) -> None:
    try:
        d = _state_dir()
        d.mkdir(parents=True, exist_ok=True)
        (d / "last_root").write_text(str(path) + "\n", encoding="utf-8")
    except OSError:
        pass


def last_root() -> Optional[Path]:
    """The corpus directory the corpus bar showed last time, if it still exists."""
    try:
        text = (_state_dir() / "last_root").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    p = Path(text) if text else None
    return p if p and p.is_dir() else None


def suggested_root(kind: str = "Google_Books") -> Optional[str]:
    """Where corpora of this kind usually go on this machine: under the
    user's scratch directory, when there is one. The directory fields
    offer it, and Tab accepts it."""
    user = os.environ.get("USER") or ""
    for base in (os.environ.get("SCRATCH"), f"/scratch/{user}" if user else None):
        if base and Path(base).is_dir():
            return f"{base.rstrip('/')}/NLP_corpora/{kind}"
    return None


class SuggestInput(Input):
    """A text field that offers a value while it is empty: the suggestion
    is its placeholder, and Tab puts it in the field to keep or edit. With
    anything typed, or nothing to offer, Tab moves on as everywhere else."""

    BINDINGS = [Binding("tab", "accept_suggestion", "Accept the suggestion", show=False)]

    def __init__(self, *args: Any, suggestion: Optional[str] = None, fallback: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._fallback = fallback
        self.suggest(suggestion)

    def suggest(self, suggestion: Optional[str]) -> None:
        self.suggestion = suggestion or ""
        self.placeholder = f"{self.suggestion}  (Tab to accept)" if self.suggestion else self._fallback

    def check_action(self, action: str, parameters: tuple) -> Optional[bool]:
        if action == "accept_suggestion":
            return bool(self.suggestion) and not self.value      # else Tab is the screen's: the next field
        return True

    def action_accept_suggestion(self) -> None:
        self.value = self.suggestion
        self.cursor_position = len(self.value)


def last_settings_path() -> Optional[Path]:
    """The settings file the UI saved most recently, if it still exists."""
    try:
        text = (_state_dir() / "last_settings").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    p = Path(text) if text else None
    return p if p and p.exists() else None


# ---------------------------------------------------------------------------
# Value conversion between widgets and the project dict
# ---------------------------------------------------------------------------

def _to_widget_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(v) for v in value)
    return str(value)


def _word_entries(value: Any) -> List[str]:
    """A word list of the Measure stage as the settings file may hold it: a
    list, or words in one string separated by commas or spaces."""
    if isinstance(value, str):
        return value.replace(",", " ").split()
    return [str(v) for v in value] if isinstance(value, (list, tuple, set)) else []


def _from_widget(field: Field, raw: Any) -> Any:
    """Convert a widget value back to a project-file value (None = unset)."""
    if field.kind == "bool":
        return bool(raw)
    if raw is None or raw is Select.NULL:
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    if field.kind == "optbool":
        return {"yes": True, "no": False}.get(str(raw))
    if field.kind == "int" or (field.kind == "choice" and field.name == "ngram_size"):
        return int(str(raw).strip())
    if field.kind == "float":
        return float(str(raw).strip())
    if field.kind == "grid":
        return list(raw) if isinstance(raw, (list, tuple)) else [raw]
    if field.kind == "list":
        items = [p.strip() for p in str(raw).split(",") if p.strip()]
        conv = []
        for it in items:
            try:
                conv.append(int(it))
            except ValueError:
                conv.append(it)
        return conv
    return str(raw).strip()


def _range_from_widgets(first: str, last: str, what: str = "File range") -> Optional[List[int]]:
    """Two text boxes -> ``[first, last]`` or None when both are blank.
    ``what`` names the setting in a message: every range on every stage's
    form is read when settings are saved or submitted, so a message has to
    say which one (it used to say "file range" whichever it was)."""
    first, last = first.strip(), last.strip()
    if not first and not last:
        return None
    if not first or not last:
        raise ConfigError(f"{what}: fill in both the first and the last, or neither")
    lo, hi = int(first), int(last)
    if lo < 0 or hi < lo:
        raise ConfigError(f"{what}: the first must be 0 or more and not after the last")
    return [lo, hi]


class ToggleRow(Horizontal):
    """A setting that takes one or more values from a known set: a button per
    value, lit when selected, plus (for numbers) a box to add another value.
    The last lit button cannot be unlit."""

    class Changed(Message):
        def __init__(self, row: "ToggleRow") -> None:
            super().__init__()
            self.row = row

    def __init__(self, presets: List[str], selected: List[Any], *, numeric: bool, **kwargs) -> None:
        super().__init__(**kwargs)
        self._values: List[str] = [str(v) for v in presets]
        for v in selected:
            if str(v) not in self._values:
                self._values.append(str(v))
        self._selected: List[str] = [str(v) for v in selected] or self._values[:1]
        self.numeric = numeric

    def compose(self) -> ComposeResult:
        for v in self._values:
            yield Button(v, classes="toggle", variant="primary" if v in self._selected else "default",
                         name=v, compact=True)
        if self.numeric:
            yield Input("", placeholder="+ other", classes="toggle-add", compact=True, type="integer")

    @property
    def value(self) -> List[Any]:
        """Selected values in the row's order; numbers as ints."""
        out = [v for v in self._values if v in self._selected]
        return [int(v) for v in out] if self.numeric else out

    def set_value(self, values: List[Any]) -> None:
        self._selected = [str(v) for v in values] or self._values[:1]
        for v in values:
            if str(v) not in self._values:
                self._add_button(str(v))
        self._paint()

    def _add_button(self, v: str) -> None:
        self._values.append(v)
        btn = Button(v, classes="toggle", variant="default", name=v, compact=True)
        adders = self.query(".toggle-add")
        if adders:
            self.mount(btn, before=adders.first())
        else:
            self.mount(btn)

    def _paint(self) -> None:
        for b in self.query(".toggle"):
            b.variant = "primary" if b.name in self._selected else "default"

    @on(Button.Pressed, ".toggle")
    def _toggled(self, event: Button.Pressed) -> None:
        event.stop()
        v = str(event.button.name)
        if v in self._selected:
            if len(self._selected) == 1:
                return                                  # keep at least one
            self._selected.remove(v)
        else:
            self._selected.append(v)
        self._paint()
        self.post_message(self.Changed(self))

    @on(Input.Submitted, ".toggle-add")
    def _added(self, event: Input.Submitted) -> None:
        event.stop()
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        try:
            n = int(text)
        except ValueError:
            return
        if n <= 0:
            return
        v = str(n)
        if v not in self._values:
            self._add_button(v)
        if v not in self._selected:
            self._selected.append(v)
        self._paint()
        self.post_message(self.Changed(self))


class FixedValue(Static):
    """A setting with exactly one valid value: shown as text, still saved."""

    def __init__(self, value: str, **kwargs) -> None:
        super().__init__(value, **kwargs)
        self.value = value


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------

class Meters(Vertical):
    """The figures of a run as labelled tiles in a grid, grouped under
    headings (see progress_view.meters). The widgets are rebuilt only when
    the set of tile labels changes; otherwise headings and values are updated
    in place, so a refresh every few seconds does not flicker. Rebuilding
    mounts finished widgets in one go rather than empty ones to fill later,
    so even then no blank frame is painted."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._shape: tuple = ()
        self._titles: List[Static] = []
        self._tiles: List[List[Static]] = []

    @staticmethod
    def _text(label: str, value: str, note: str) -> Text:
        # Styled spans, not markup: the three are data, and stay text whatever they contain.
        parts = [(str(label), "dim"), "\n", (str(value), "bold")]
        if note:
            parts += ["  ", (str(note), "dim")]
        return Text.assemble(*parts)

    def show(self, groups) -> None:
        shape = tuple(tuple(label for label, _, _ in tiles) for _, tiles in groups)
        if shape != self._shape:
            # Widgets are kept by reference, not id: the old ones are removed
            # asynchronously and would clash with same-named new ones.
            self._shape = shape
            self._titles, self._tiles, nodes = [], [], []
            for title, tiles in groups:
                heading = Static(title, classes="meter-group")
                cells = [Static(self._text(*tile), classes="meter") for tile in tiles]
                self._titles.append(heading)
                self._tiles.append(cells)
                nodes += [heading, Grid(*cells, classes="meter-grid")]
            self.remove_children()
            self.mount(*nodes)
            return
        for heading, cells, (title, tiles) in zip(self._titles, self._tiles, groups):
            heading.update(title)
            for cell, tile in zip(cells, tiles):
                cell.update(self._text(*tile))


def _aligned(value: str, width: int) -> str:
    """A table cell padded to its column's width: numbers (negative ones and
    the "–" of a missing one included) flush right, labels flush left."""
    return value.rjust(width) if _looks_numeric(value) else value.ljust(width)


def _looks_numeric(value: str) -> bool:
    v = value.strip()
    if v in ("–", "-", ""):
        return v == "–"
    if v[:1] in "-−+":
        v = v[1:].lstrip()
    return v[:1].isdigit()


class Confirm(ModalScreen[bool]):
    """A question with a safe answer and a risky one; dismisses with True
    when the user takes the risky one."""

    DEFAULT_CSS = """
    Confirm { align: center middle; }
    Confirm > Vertical { width: 72; height: auto; border: thick $error; background: $surface; padding: 1 2; }
    Confirm.warning > Vertical { border: thick $warning; }
    Confirm #confirm-title { text-style: bold; color: $error; }
    Confirm.warning #confirm-title { color: $warning; }
    Confirm #confirm-body { margin: 1 0; }
    Confirm #confirm-buttons { height: auto; align-horizontal: right; }
    Confirm Button { margin-left: 1; }
    """
    BINDINGS = [("escape", "keep", "Back")]

    def __init__(self, title: str, body: str, go: str, keep: str, *, severity: str = "error") -> None:
        super().__init__(classes=severity)
        self.title_text, self.body_text, self.go_label, self.keep_label = title, body, go, keep
        self.severity = severity

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self.title_text, id="confirm-title")
            yield Static(self.body_text, id="confirm-body")
            with Horizontal(id="confirm-buttons"):
                yield Button(self.keep_label, id="confirm-keep", variant="primary")
                yield Button(self.go_label, id="confirm-go", variant=self.severity)

    @on(Button.Pressed, "#confirm-keep")
    def action_keep(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#confirm-go")
    def _go(self) -> None:
        self.dismiss(True)


class ConfirmOverwrite(Confirm):
    """Asks before a stage deletes earlier output."""

    def __init__(self, risk: OverwriteRisk, action: str) -> None:
        files = f"{risk.nfiles:,} file{'s' if risk.nfiles != 1 else ''}"
        super().__init__(f"This {action} deletes {risk.what}",
                         f"{risk.setting}\n\n{risk.path}\n{risk.size} in {files}\n\n"
                         f"Everything there is lost and the stage starts from nothing. "
                         f"To keep it, {risk.keep_hint} and the stage carries on from what is there.",
                         f"Delete {risk.size} and start over", "Keep it")
        self.risk = risk


class ConfirmMemory(Confirm):
    """Asks before submitting a job whose memory looks too small for its workers."""

    def __init__(self, estimate: MemoryEstimate) -> None:
        super().__init__("This job's memory looks too small",
                         f"{estimate.describe()}\n\nThe estimate is rough (working figures from 5-gram runs), "
                         f"but a job that outgrows its memory is killed after waiting in the queue.",
                         "Submit anyway", "Back to the settings", severity="warning")
        self.estimate = estimate


class ConfirmReplaceSettings(Confirm):
    """Asks before Save replaces a settings file that this session did not
    open: the form was not filled from it, so saving would overwrite it with
    the form's values and drop anything the form does not show."""

    def __init__(self, path: Path) -> None:
        super().__init__("This replaces a settings file you did not open",
                         f"{path}\n\nThe file exists, but this session did not open it, so the form was not "
                         f"filled from it. Saving replaces everything in it with what the form shows; settings "
                         f"it holds that the form does not show are lost. To build on it instead, go back and "
                         f"open it:  lexichron ui {path}",
                         "Replace the file", "Keep the file", severity="warning")
        self.path = path


class NewCorpus(ModalScreen[Optional[Dict[str, Any]]]):
    """Where a corpus that does not exist yet will live: Acquire creates it
    there. Dismisses with the corpus identity, or None."""

    DEFAULT_CSS = """
    NewCorpus { align: center middle; }
    NewCorpus > Vertical { width: 84; height: auto; border: thick $accent; background: $surface; padding: 1 2; }
    NewCorpus #new-title { text-style: bold; color: $accent; }
    NewCorpus #new-note, NewCorpus #new-error { color: $text-muted; margin: 1 0; height: auto; }
    NewCorpus #new-error { color: $warning; }
    NewCorpus .row { height: auto; margin-bottom: 1; }
    NewCorpus .row Label { width: 18; }
    NewCorpus .row Input, NewCorpus .row Select { width: 1fr; }
    NewCorpus #new-buttons { height: auto; align-horizontal: right; }
    NewCorpus Button { margin-left: 1; }
    """
    BINDINGS = [("escape", "cancel", "Back")]

    def __init__(self, root: str) -> None:
        super().__init__()
        self.root = root

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("New corpus", id="new-title")
            yield Static("", id="new-note")
            with Horizontal(classes="row"):
                yield Label("Kind of corpus")
                yield Select([("Google Books n-grams (downloaded)", "ngrams"),
                              ("Davies corpus (your licensed files)", "davies")], value="ngrams", allow_blank=False,
                             id="new-source", compact=True)
            with Horizontal(classes="row"):
                yield Label("Corpus directory")
                yield SuggestInput(value=self.root, id="new-root", compact=True, suggestion=suggested_root(),
                                   fallback="/scratch/<you>/NLP_corpora/Google_Books")
            with Horizontal(classes="row", id="new-row-release"):
                yield Label("Release")
                yield Static(CHOICES["release"][0], id="new-release")
            with Horizontal(classes="row"):
                yield Label("Corpus")
                yield Select([(c, c) for c in NGRAM_CORPORA], allow_blank=True, id="new-name", compact=True)
            with Horizontal(classes="row", id="new-row-size"):
                yield Label("N-gram size")
                yield Select([(c, c) for c in CHOICES["ngram_size"]], allow_blank=True, id="new-size", compact=True)
            with Horizontal(classes="row", id="new-row-unit"):
                yield Label("Records")
                yield Select([("tokens (first: they give the vocabulary)", "tokens"),
                              ("sentences (what the models are trained on)", "sentences")], value="tokens",
                             allow_blank=False, id="new-unit", compact=True)
            yield Static("", id="new-error")
            with Horizontal(id="new-buttons"):
                yield Button("Cancel", id="new-cancel")
                yield Button("Create", id="new-create", variant="primary")

    NOTES = {
        "ngrams": ("Acquire creates it: the Google Books n-gram files for this corpus and size are "
                   "downloaded into <corpus directory>/<release>/<corpus>/<N>gram_files, and the other "
                   "stages open up as it is built."),
        "davies": ("Acquire creates it from the corpus's own files, which you hold under licence (Acquire asks "
                   "where they are). A Davies corpus is read twice, into <corpus directory>/<corpus>/: its "
                   "tokens, which Prepare turns into the vocabulary, and then its sentences, which are prepared "
                   "against that vocabulary and trained on."),
    }

    def on_mount(self) -> None:
        self._show_source("ngrams")

    @on(Select.Changed, "#new-source")
    def _source_changed(self, event: Select.Changed) -> None:
        self._show_source(str(event.value))

    def _show_source(self, source: str) -> None:
        davies = source == "davies"
        self.query_one("#new-note", Static).update(self.NOTES["davies" if davies else "ngrams"])
        self.query_one("#new-row-release").display = not davies
        self.query_one("#new-row-size").display = not davies
        self.query_one("#new-row-unit").display = davies
        self.query_one("#new-root", SuggestInput).suggest(suggested_root("Davies" if davies else "Google_Books"))
        names = self.query_one("#new-name", Select)
        names.set_options([(c, c) for c in (DAVIES_CORPORA if davies else NGRAM_CORPORA)])
        if davies and len(DAVIES_CORPORA) == 1:
            names.value = DAVIES_CORPORA[0]

    @on(Button.Pressed, "#new-cancel")
    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#new-create")
    def _create(self) -> None:
        root = self.query_one("#new-root", Input).value.strip()
        lang = self.query_one("#new-name", Select).value
        size = self.query_one("#new-size", Select).value
        if str(self.query_one("#new-source", Select).value) == "davies":
            if not root or lang is Select.NULL:
                self.query_one("#new-error", Static).update("Fill in the corpus directory and the corpus.")
                return
            self.dismiss({"source": "davies", "db_path_stub": root, "name": str(lang),
                          "unit": str(self.query_one("#new-unit", Select).value)})
            return
        if not root or lang is Select.NULL or size is Select.NULL:
            self.query_one("#new-error", Static).update("Fill in the corpus directory, corpus and n-gram size.")
            return
        self.dismiss({"db_path_stub": root, "release": CHOICES["release"][0], "name": str(lang),
                      "ngram_size": int(str(size))})


class LemmaTables(ModalScreen[None]):
    """Make a language's lemma table from Wiktionary (``lexichron lemmas``):
    the same choices as the command, and what the directory already holds.
    The table is made here, in the UI's own process, on a thread, and can
    be cancelled: Cancel, Escape and quitting the UI all ask the thread to
    stop, which it does within a moment, writing no table."""

    DEFAULT_CSS = """
    LemmaTables { align: center middle; }
    LemmaTables > Vertical { width: 96; height: auto; max-height: 95%; border: thick $accent;
                             background: $surface; padding: 1 2; }
    LemmaTables #lt-title { text-style: bold; color: $accent; }
    LemmaTables #lt-note, LemmaTables #lt-held, LemmaTables #lt-status { color: $text-muted; margin: 1 0;
                                                                       height: auto; }
    LemmaTables #lt-status { color: $warning; }
    LemmaTables .row { height: auto; margin-bottom: 1; }
    LemmaTables .row Label { width: 25; }
    LemmaTables .row Input, LemmaTables .row Select { width: 1fr; }
    LemmaTables #lt-bar { margin-bottom: 1; }
    LemmaTables #lt-bar Bar { width: 1fr; }
    LemmaTables #lt-buttons { height: auto; align-horizontal: right; }
    LemmaTables Button { margin-left: 1; }
    """
    BINDINGS = [("escape", "close", "Back")]
    NOTE = ("A table gives a word's dictionary form under a part of speech ({row}). It is made from "
            "Wiktionary's entries for the language, which are downloaded once into the directory's sources "
            "folder (60 to 530 MB) and used again after that. Prepare uses a table when its Lemma table setting "
            "names the file: Use for this corpus fills that in.")
    LABELS = {"comparatives": "Comparatives", "gendered_nouns": "Feminine nouns",
              "participles": "Participle as adjective"}
    # language -> the words each choice is explained with: a table's row; a comparative and its base;
    # a feminine noun and its masculine; a participle as it is inflected, itself, and its verb.
    # English stands in until a language is chosen.
    EXAMPLES = {
        "en": ("women NOUN woman", ("better", "good"), ("actress", "actor"), ("motivated", "motivated", "motivate")),
        "de": ("frauen NOUN frau", ("besser", "gut"), ("Lehrerin", "Lehrer"), ("motivierte", "motiviert", "motivieren")),
        "es": ("mujeres NOUN mujer", ("mejor", "bueno"), ("muchacha", "muchacho"), ("motivadas", "motivado", "motivar")),
        "fr": ("femmes NOUN femme", ("meilleur", "bon"), ("candidate", "candidat"), ("motivées", "motivé", "motiver")),
        "it": ("donne NOUN donna", ("migliore", "buono"), ("ragazza", "ragazzo"), ("motivate", "motivato", "motivare")),
    }

    @classmethod
    def option_labels(cls, language: Optional[str]) -> Dict[str, Dict[str, str]]:
        """What each choice's values say, with the language's own words."""
        _, (more, base), (she, he), (inflected, participle, verb) = cls.EXAMPLES.get(language or "", cls.EXAMPLES["en"])
        return {
            "comparatives": {"fold": f"fold: {more} goes under {base}", "keep": f"keep: {more} is its own lemma"},
            "gendered_nouns": {"apart": f"apart: {she} is its own lemma", "merge": f"merge: {she} goes under {he}"},
            "participles": {"adjective": f"adjective: {inflected} becomes {participle}",
                            "verb": f"verb: {inflected} becomes {verb}"},
        }

    def __init__(self, directory: str, language: Optional[str] = None, frequencies: str = "",
                 use: Optional[Callable[[str], None]] = None) -> None:
        super().__init__()
        self.directory, self.language, self.frequencies = directory, language, frequencies
        self.use = use                           # sets the open settings' Prepare lemma table to a path
        self.building = False
        self._stop = threading.Event()

    def compose(self) -> ComposeResult:
        from lexichron.lemma_table import CHOICES as LEMMA_CHOICES, LANGUAGES
        with Vertical():
            yield Static("Lemma tables", id="lt-title")
            yield Static("", id="lt-note")
            with Horizontal(classes="row"):
                yield Label("Language")
                yield Select([(f"{name} ({code})", code) for code, name in sorted(LANGUAGES.items(), key=lambda i: i[1])],
                             value=self.language if self.language in LANGUAGES else Select.NULL, allow_blank=True,
                             id="lt-language", compact=True)
            with Horizontal(classes="row"):
                yield Label("Directory")
                yield Input(value=self.directory, id="lt-directory", compact=True,
                            placeholder="where tables are kept, e.g. /scratch/<you>/lemma_tables")
            with Horizontal(classes="row"):
                yield Label("Name")
                yield Input(id="lt-name", compact=True, placeholder="the language code, unless you give one")
            said = self.option_labels(self.language)
            for key, label in self.LABELS.items():
                with Horizontal(classes="row"):
                    yield Label(label)
                    yield Select([(said[key][v], v) for v in LEMMA_CHOICES[key]], value=LEMMA_CHOICES[key][0],
                                 allow_blank=False, id=f"lt-{key}", compact=True)
            with Horizontal(classes="row"):
                yield Label("Word counts from")
                yield Input(value=self.frequencies, id="lt-frequencies", compact=True,
                            placeholder="a raw 1-gram database with tags (settles a word with several headwords)")
            with Horizontal(classes="row"):
                yield Label("Additions file")
                yield Input(id="lt-additions", compact=True, placeholder="optional: lines of 'word TAG lemma'")
            with Horizontal(classes="row"):
                yield Label("Download again")
                yield Switch(value=False, id="lt-refresh")
            yield Static("", id="lt-held")
            yield Static("", id="lt-status")
            yield ProgressBar(total=None, show_eta=False, id="lt-bar")
            with Horizontal(id="lt-buttons"):
                yield Button("Close", id="lt-close")
                yield Button("Cancel", id="lt-cancel", variant="warning")
                yield Button("Use for this corpus", id="lt-use")
                yield Button("Make the table", id="lt-make", variant="primary")

    def on_mount(self) -> None:
        self._show_language(self.language)
        self._show_held()
        self._show_building(False)

    def on_unmount(self) -> None:
        self._stop.set()                         # the UI is closing: do not keep the process alive to finish a table

    def _show_building(self, building: bool) -> None:
        self.building = building
        self.query_one("#lt-make", Button).disabled = building
        self.query_one("#lt-use", Button).display = self.use is not None and not building
        self.query_one("#lt-close", Button).display = not building
        cancel = self.query_one("#lt-cancel", Button)
        cancel.display, cancel.disabled = building, False
        self.query_one("#lt-bar", ProgressBar).display = building

    @staticmethod
    def progress_text(line: str, done: Optional[int], total: Optional[int]) -> str:
        """A step's line with how far it is: megabytes of a file, or a count of records or words."""
        if done is None:
            return line
        in_bytes = line.startswith(("Downloading", "Reading the dictionary"))
        amount = (lambda n: f"{n / 1e6:,.0f} MB") if in_bytes else (lambda n: f"{n:,}")
        if not total:
            return f"{line}: {amount(done)}"
        return f"{line}: {amount(done)} of {'about ' if not in_bytes and line.startswith('Counting') else ''}" \
               f"{amount(total)} ({100 * min(done, total) // total}%)"

    def _progress(self, line: str, done: Optional[int] = None, total: Optional[int] = None) -> None:
        if self._stop.is_set():                  # once cancelling, "Cancelling" stays up
            return
        if done is None:
            self._steps_seen += 1
        self._status(f"Step {self._steps_seen}. " + self.progress_text(line, done, total))
        bar = self.query_one("#lt-bar", ProgressBar)
        if done is None or not total:
            bar.update(total=None)               # no total known: the bar pulses
        else:
            bar.update(total=total, progress=min(done, total))

    @on(Select.Changed, "#lt-language")
    def _language_changed(self, event: Select.Changed) -> None:
        self._show_language(None if event.value is Select.NULL else str(event.value))

    def _show_language(self, language: Optional[str]) -> None:
        """The note and each choice's values in the language's own words; what is chosen stays chosen."""
        from lexichron.lemma_table import CHOICES as LEMMA_CHOICES
        row = self.EXAMPLES.get(language or "", self.EXAMPLES["en"])[0]
        self.query_one("#lt-note", Static).update(self.NOTE.format(row=row))
        said = self.option_labels(language)
        for key in self.LABELS:
            select = self.query_one(f"#lt-{key}", Select)
            chosen = select.value
            with select.prevent(Select.Changed):
                select.set_options([(said[key][v], v) for v in LEMMA_CHOICES[key]])
                select.value = chosen

    @on(Input.Changed, "#lt-directory")
    def _directory_changed(self) -> None:
        self._show_held()

    def _show_held(self) -> None:
        from lexichron.lemma_table import tables_in
        directory = self.query_one("#lt-directory", Input).value.strip()
        held = tables_in(directory) if directory else {}
        lines = []
        for name, record in held.items():
            choices = ", ".join(str(v) for v in (record.get("choices") or {}).values())
            rows = sum((record.get("counts") or {}).get("rows", {}).values())
            lines.append(f"  {name}: {record.get('language', '?')}, {rows:,} rows, made {str(record.get('made', '?'))[:10]}"
                         f" ({choices})")
        self.query_one("#lt-held", Static).update(
            "In this directory:\n" + "\n".join(lines) if lines else "No tables in this directory yet.")

    def _status(self, text: str) -> None:
        self.query_one("#lt-status", Static).update(text)

    @on(Button.Pressed, "#lt-close")
    def action_close(self) -> None:
        """Close, or Escape: while a table is being made it cancels that first, and the dialog stays."""
        if self.building:
            self._cancel()
            return
        self.dismiss(None)

    @on(Button.Pressed, "#lt-cancel")
    def _cancel(self) -> None:
        if self.building and not self._stop.is_set():
            self._stop.set()
            self.query_one("#lt-cancel", Button).disabled = True
            self._status("Cancelling")

    def settings(self) -> Optional[Dict[str, Any]]:
        """The form as ``make_lemma_table``'s arguments, or None (with the reason shown) if it is incomplete."""
        language = self.query_one("#lt-language", Select).value
        directory = self.query_one("#lt-directory", Input).value.strip()
        if language is Select.NULL or not directory:
            self._status("Choose the language and the directory.")
            return None
        text = {key: self.query_one(f"#lt-{key}", Input).value.strip() for key in ("name", "frequencies", "additions")}
        if text["name"] and (os.sep in text["name"] or text["name"].startswith(".")):
            self._status("A name is a file name, not a path.")
            return None
        for key, what in (("frequencies", "database"), ("additions", "file")):
            if text[key] and not Path(text[key]).expanduser().exists():
                self._status(f"No {what} at {text[key]}")
                return None
        out = {"language": str(language), "directory": directory, "name": text["name"] or None,
               "frequencies": text["frequencies"] or None, "additions": text["additions"] or None,
               "refresh": bool(self.query_one("#lt-refresh", Switch).value)}
        out.update({key: str(self.query_one(f"#lt-{key}", Select).value) for key in self.LABELS})
        return out

    @on(Button.Pressed, "#lt-make")
    def _make(self) -> None:
        settings = self.settings()
        if settings is None or self.building:
            return
        self._stop.clear()
        self._steps_seen = 0
        self._show_building(True)
        self._status("Starting")
        self._build(settings)

    @work(thread=True, exclusive=True, group="lemmas")
    def _build(self, settings: Dict[str, Any]) -> None:
        from lexichron.lemma_table import Cancelled, make_lemma_table

        def say(line: str, done: Optional[int] = None, total: Optional[int] = None) -> None:
            if not self._stop.is_set():
                self.app.call_from_thread(self._progress, line, done, total)
        try:
            record = make_lemma_table(progress=say, stop=self._stop.is_set, **settings)
        except Cancelled:
            if self.is_attached:                 # not when the UI itself is closing
                self.app.call_from_thread(self._built, None, "Cancelled: no table was written.")
            return
        except Exception as exc:  # shown to the user, whatever went wrong
            self.app.call_from_thread(self._built, None, f"Not made: {exc}")
            return
        counts = record["counts"]
        tied, settled = counts["words_with_several_headwords"], counts["settled_by_frequency"]
        line = (f"Wrote {record['table']}: " + ", ".join(f"{tag} {n:,}" for tag, n in counts["rows"].items())
                + f" rows. {tied:,} words had several possible headwords; {settled:,} were settled by word counts.")
        self.app.call_from_thread(self._built, record, line)

    @on(Button.Pressed, "#lt-use")
    def _use(self) -> None:
        """Name the table in the open settings' Prepare stage: the one the Name field gives, or the
        language's own. Nothing is prepared; the settings are changed as if the path had been typed."""
        language = self.query_one("#lt-language", Select).value
        directory = self.query_one("#lt-directory", Input).value.strip()
        name = self.query_one("#lt-name", Input).value.strip() or ("" if language is Select.NULL else str(language))
        if not directory or not name or self.use is None:
            self._status("Choose the language and the directory, or give the table's name.")
            return
        table = Path(directory).expanduser() / f"{name}.tsv"
        if not table.is_file():
            self._status(f"No table at {table}: make it first, or give the name of one in this directory.")
            return
        self.use(str(table))
        self._status(f"Prepare's Lemma table is now {table}. Save the settings to keep it; a corpus already "
                     f"prepared is prepared again from its 1-grams.")

    def _built(self, record: Optional[Dict[str, Any]], line: str) -> None:
        self._show_building(False)
        self._status(line)
        self._show_held()


# The corpus bar's dropdowns, left to right, and what each says when nothing is chosen.
PICKER_PARTS = (("corpus", "(corpus)"), ("release", "(release)"), ("size", "(size)"), ("treatment", "(treatment)"))
# The treatment dropdown's entries that are not a treatment's name (a name cannot start with a dot).
PICK_RAW, PICK_UNNAMED, PICK_NEW = ".raw", ".unnamed", ".new"


def corpus_family(info: CorpusInfo) -> Tuple[str, str, str, str]:
    """What a corpus's treatments have in common, as the picker's first three
    parts: (source, name), release, and n-gram size or a Davies corpus's unit."""
    return (info.source, info.name, info.release, str(info.ngram_size) if info.source == "ngrams" else info.unit)


def has_own_output(info: Optional[CorpusInfo]) -> bool:
    """Whether a corpus's own directory holds prepared files, searches or
    ensembles: one prepared before treatments existed (or from the command
    line without one). The UI lists that as "(unnamed)" and does not make
    new ones: in the UI, preparing starts by naming a treatment."""
    return info is not None and not info.treatment and bool(info.pivoted or info.processed or info.searches
                                                            or info.ensembles)


def corpus_notice(info: Optional[CorpusInfo], needs_treatment: bool) -> str:
    """What the corpus bar has to say that its dropdowns do not show, or
    nothing: the dropdowns give the corpus and how far each treatment has
    got, so this speaks only when something is in the user's way. It is
    written into the box's bottom border, which costs no row and does not
    move the rest of the screen when it comes and goes; keep each short
    enough for a narrow terminal."""
    if info is None:
        return "No corpus chosen: pick one, or New corpus to acquire one"
    if not info.database and not info.pivoted:
        return "Nothing acquired yet: run Acquire"
    if needs_treatment:
        return "" if info.treatments else "Prepare asks for a treatment's name"
    lone = info.source == "davies" and info.unit == "tokens" or info.source == "ngrams" and info.ngram_size == 1
    if not lone and not info.pivoted and not info.vocabulary:
        # Prepare is offered all the same (the stage refuses a vocabulary that is not there,
        # and No vocabulary prepares by the rules alone): this says beforehand what it will ask for.
        first = "the tokens" if info.source == "davies" else "the 1-grams"
        if info.treatment:
            first += f" as treatment {info.treatment}"
        return f"No vocabulary yet: prepare {first} first, or set No vocabulary"
    return ""


def short_state(info: CorpusInfo) -> str:
    """A treatment's entry in the picker: how far it has got, in a few words."""
    if info.source == "ngrams" and info.ngram_size == 1:
        done = info.processed or info.pivoted
    else:
        done = info.pivoted
    parts = ["prepared" if done else "not prepared"]
    if info.searches:
        parts.append(f"{info.searches} search{'es' if info.searches != 1 else ''}")
    if info.ensembles:
        parts.append(f"{info.ensembles} ensemble{'s' if info.ensembles != 1 else ''}")
    return " · ".join(parts)


def default_treatment(names: List[str], own_output: bool, prefer: Optional[str]) -> Optional[str]:
    """Which entry of a corpus to open when the user changed another part of
    the picker: a treatment's name, or None for the corpus's own. The
    treatment that was in view if this corpus has it too (so a treatment's
    1-grams and 5-grams are one choice apart). Failing that the corpus's own
    entry: its unnamed files, or the raw corpus, where pressing Prepare
    offers the name that was in view. With no treatment in view, a corpus's
    only treatment is what the user came for."""
    if prefer and prefer in names:
        return prefer
    if not prefer and not own_output and len(names) == 1:
        return names[0]
    return None


class NewTreatment(ModalScreen[Optional[str]]):
    """A name for a new treatment of the corpus in view. Dismisses with the
    name, or None."""

    DEFAULT_CSS = """
    NewTreatment { align: center middle; }
    NewTreatment > Vertical { width: 84; height: auto; border: thick $accent; background: $surface; padding: 1 2; }
    NewTreatment #nt-title { text-style: bold; color: $accent; }
    NewTreatment #nt-note, NewTreatment #nt-error { color: $text-muted; margin: 1 0; height: auto; }
    NewTreatment #nt-error { color: $warning; }
    NewTreatment .row { height: auto; margin-bottom: 1; }
    NewTreatment .row Label { width: 18; }
    NewTreatment .row Input, NewTreatment .row Select { width: 1fr; }
    NewTreatment #nt-buttons { height: auto; align-horizontal: right; }
    NewTreatment Button { margin-left: 1; }
    """
    BINDINGS = [("escape", "cancel", "Back")]

    def __init__(self, corpus: str, existing: List[str], copies: Optional[str], vocabulary_first: str = "",
                 *, for_stage: Optional[str] = None, suggest: str = "") -> None:
        """``for_stage``: the dialog was opened by a stage that needs a
        treatment (not by New treatment), so it also offers the ones the
        corpus has. ``suggest``: a name to start with (the treatment that was
        in view on this corpus's other n-gram size)."""
        super().__init__()
        self.corpus, self.existing, self.copies, self.vocabulary_first = corpus, list(existing), copies, vocabulary_first
        self.for_stage, self.suggest = for_stage, suggest

    def compose(self) -> ComposeResult:
        start = (f"It starts as a copy of the settings in view (treatment {self.copies})." if self.copies
                 else "It starts from the stages' defaults, or from what the corpus's own settings file "
                      "says for them.")
        have = f" This corpus has: {', '.join(self.existing)}." if self.existing and not self.for_stage else ""
        choose = bool(self.for_stage and self.existing)
        with Vertical():
            if self.for_stage:
                yield Static(f"{self.for_stage.capitalize()} works on a treatment of {self.corpus}", id="nt-title")
                yield Static("The raw corpus is prepared into a treatment: a named version with its own Prepare "
                             "settings, pivoted database, searches and ensembles, under treatments/<name>/. "
                             + ("Choose one of this corpus's treatments, or name a new one. " if choose
                                else "Name one to go on. ") + f"A new one: {start[3:]}{self.vocabulary_first}",
                             id="nt-note")
            else:
                yield Static(f"New treatment of {self.corpus}", id="nt-title")
                yield Static("A treatment is a named version of the prepared corpus: its own Prepare settings, pivoted "
                             "database, searches and ensembles, under treatments/<name>/. The raw database is shared. "
                             f"{start}{have}{self.vocabulary_first}", id="nt-note")
            if choose:
                with Horizontal(classes="row"):
                    yield Label("Treatment")
                    yield Select([(t, t) for t in self.existing], allow_blank=True, id="nt-existing", compact=True,
                                 prompt="(this corpus's treatments)")
            with Horizontal(classes="row"):
                yield Label("New name" if choose else "Name")
                yield Input(value=self.suggest, id="nt-name", compact=True,
                            placeholder="letters, digits, - and _ (often the project's name)")
            yield Static("", id="nt-error")
            with Horizontal(id="nt-buttons"):
                yield Button("Cancel", id="nt-cancel")
                yield Button("Go on" if self.for_stage else "Create", id="nt-create", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#nt-name", Input).focus()

    @on(Button.Pressed, "#nt-cancel")
    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Input.Submitted, "#nt-name")
    @on(Button.Pressed, "#nt-create")
    def _create(self) -> None:
        from lexichron.corpora import check_treatment
        try:
            name = check_treatment(self.query_one("#nt-name", Input).value)
        except ValueError as exc:
            self.query_one("#nt-error", Static).update(str(exc).capitalize() + ".")
            return
        chosen = self.query("#nt-existing")
        if name is None and chosen and chosen.first(Select).value is not Select.NULL:
            name = str(chosen.first(Select).value)
        if name is None:
            self.query_one("#nt-error", Static).update(
                "Choose a treatment or give a new one a name." if chosen else "Give the treatment a name.")
            return
        self.dismiss(name)


MULTIGRAM_WORDS = 5          # fields per sequence: the longest n-gram Google publishes

# The Acquire form for a Davies corpus (see LexichronApp.__init__).
DAVIES_ACQUIRE = "acquire_davies"


def _yaml_section(form: str) -> str:
    """The settings file's section a form holds."""
    return "acquire" if form == DAVIES_ACQUIRE else form


def multigram_rows(entries: List[Any]) -> List[Tuple[List[str], str]]:
    """Settings entries -> (words, target token) rows for the editor; the
    target is the token the run becomes, hyphens and all (blank: the
    default, the words joined by hyphens)."""
    rows = []
    for entry in entries or []:
        words, target = parse_sequence(entry)
        rows.append((list(words), target or ""))
    return rows


def multigram_entry(words: List[str], target: str) -> str:
    """An editor row -> its settings entry: the words, and ``=> target``
    when the target is not the default (the words joined by hyphens)."""
    words = [w for w in words if w]
    text = " ".join(words)
    target = "-".join(target.split())
    # the default keeps the data's own capitalization, so a target that is the
    # words joined by hyphens in any case is the default
    if target and target.lower() != "-".join(words).lower():
        return f"{text} {TARGET_ARROW} {target}"
    return text


EDITOR_ROWS = 40             # rows a list editor shows at once: a long list is searched, not scrolled


class ListEditor(ModalScreen[Optional[List[str]]]):
    """What the two list editors share, so that a list of hundreds of
    entries stays usable. The entries are held in ``items``; rows are made
    only for those that match the search box, ``EDITOR_ROWS`` at most
    (every row is several widgets, and a thousand of them would crawl).
    Import adds the entries of a text file, one per line, to the list, and
    Export writes the list in that form: the settings file is the one place
    a list is kept, and a file is how one gets in or out of it.

    An item is whatever the editor's row gives as its ``entry()``. A row
    the user removed, or one that was cleared, leaves the list when the
    rows are next read back (``_sync``)."""

    CSS_PREFIX = ""              # the ids and classes of the editor: "keep" or "mg"
    NOUNS = ("entry", "entries")
    FILE_HINT = "a text file, one entry per line (# for comments)"

    def __init__(self, items: List[Any]) -> None:
        super().__init__()
        self.items: List[Any] = list(items) or [self._blank()]
        self._shown: List[Tuple[int, Any]] = []     # (index in items, its row)
        self._search = ""
        self._export_asked: Optional[Path] = None

    # -- what an editor says about its entries
    def _blank(self) -> Any: raise NotImplementedError
    def _is_blank(self, item: Any) -> bool: raise NotImplementedError
    def _row(self, item: Any) -> Any: raise NotImplementedError
    def _text(self, item: Any) -> str: raise NotImplementedError          # what the search box matches
    def _key(self, item: Any) -> Any: raise NotImplementedError           # equal for entries that are the same one
    def _from_line(self, line: str) -> Any: raise NotImplementedError     # ValueError when the line is no entry
    def _to_line(self, item: Any) -> str: raise NotImplementedError

    # -- the rows
    def _first_rows(self) -> List[Any]:
        """The rows the editor opens on (for ``compose``)."""
        self._shown = [(i, self._row(item)) for i, item in enumerate(self.items[:EDITOR_ROWS])]
        return [row for _, row in self._shown]

    # -- the editor fits the terminal
    def on_mount(self) -> None:
        self.call_after_refresh(self._fit)

    def on_resize(self) -> None:
        self.call_after_refresh(self._fit)

    def _fit(self) -> None:
        """Give the rows what the terminal has left once everything else in
        the box is counted, so that the buttons under them stay on screen
        (a fixed height for the rows pushed OK off a terminal of 40 lines).
        On a short terminal the explanation is hidden to make room, and on
        one too short even for that the box itself scrolls."""
        box = self.query_one(f"#{self.CSS_PREFIX}-box")
        rows = self.query_one(f"#{self.CSS_PREFIX}-rows")
        note = self.query_one(f"#{self.CSS_PREFIX}-note")
        have = int(self.app.size.height * 0.9) - box.gutter.height
        heights = {child: child.virtual_region_with_margin.height for child in box.children if child is not rows}
        if note.display:
            self._note_height = heights.get(note, 0)
        others = sum(h for child, h in heights.items() if child is not note)
        # The explanation is the one part a short terminal can do without: it gives way
        # when keeping it would leave the rows fewer than eight lines.
        show_note = have - others - getattr(self, "_note_height", 0) >= 8
        if note.display != show_note:
            note.display = show_note
        room = have - others - (self._note_height if show_note else 0)
        rows.styles.max_height = max(3, min(24, room))

    def _tools(self) -> ComposeResult:
        """The search box and the count, above the rows."""
        with Horizontal(classes="le-bar"):
            yield Input(classes="le-search", compact=True, placeholder=f"search the {self.NOUNS[1]}")
            yield Static(self._count_text(len(self.items[:EDITOR_ROWS])), classes="le-count")

    def _file_tools(self) -> ComposeResult:
        """Import and Export, under the rows."""
        with Horizontal(classes="le-bar"):
            yield Input(classes="le-path", compact=True, placeholder=self.FILE_HINT)
            yield Button("Import", classes="le-import", compact=True)
            yield Button("Export", classes="le-export", compact=True)

    def _sync(self) -> None:
        """Read the rows back into ``items``, and drop the entries removed
        or cleared. The rows on screen no longer stand for anything after
        this: callers show the list again, or close."""
        for index, row in self._shown:
            self.items[index] = None if getattr(row, "removed", False) else row.entry()
        self.items = [item for item in self.items if item is not None and not self._is_blank(item)]
        self._shown = []

    def _count_text(self, shown: int, matching: Optional[int] = None) -> str:
        total = sum(1 for item in self.items if not self._is_blank(item))
        text = f"{total} {self.NOUNS[0] if total == 1 else self.NOUNS[1]}"
        if matching is None:
            matching = total
        if self._search:
            text += f" · {matching} match"
        if matching > shown:
            text += f" · showing {shown}: search to find the others"
        return text

    async def _show(self) -> None:
        """Rows for the entries that match the search, the first
        ``EDITOR_ROWS`` of them."""
        self._sync()
        needle = self._search.lower()
        matching = [(i, item) for i, item in enumerate(self.items) if needle in self._text(item).lower()]
        if not self.items:
            self.items = [self._blank()]
            matching = [(0, self.items[0])] if not needle else []
        self._shown = [(i, self._row(item)) for i, item in matching[:EDITOR_ROWS]]
        rows = self.query_one(f"#{self.CSS_PREFIX}-rows")
        await rows.remove_children()
        if self._shown:
            await rows.mount(*[row for _, row in self._shown])
        self.query_one(".le-count", Static).update(self._count_text(len(self._shown), len(matching)))

    def _note(self, text: str) -> None:
        self.query_one(f"#{self.CSS_PREFIX}-error", Static).update(text)

    def _add(self) -> Any:
        row = self._row(self._blank())
        self.items.append(self._blank())
        self._shown.append((len(self.items) - 1, row))
        self.query_one(f"#{self.CSS_PREFIX}-rows").mount(row)
        return row

    @on(Input.Changed, ".le-search")
    async def _search_changed(self, event: Input.Changed) -> None:
        event.stop()
        self._search = event.value.strip()
        await self._show()

    def _file(self) -> Optional[Path]:
        text = self.query_one(".le-path", Input).value.strip()
        if not text:
            self._note(f"Give the file's path in the box beside Import: {self.FILE_HINT}.")
            return None
        return Path(os.path.expandvars(os.path.expanduser(text)))

    @on(Button.Pressed, ".le-import")
    async def _import(self, event: Button.Pressed) -> None:
        event.stop()
        path = self._file()
        if path is None:
            return
        from ngramprep.utilities.lists import read_list_file
        try:
            lines = read_list_file(path, "Import")
        except (OSError, ValueError) as exc:
            self._note(str(exc))
            return
        self._sync()
        have = {self._key(item) for item in self.items}
        new, bad = [], []
        for line in lines:
            try:
                item = self._from_line(line)
            except ValueError as exc:
                bad.append(str(exc))
                continue
            if self._key(item) not in have:
                have.add(self._key(item))
                new.append(item)
        if bad:                              # a file is taken whole or not at all
            more = f" (and {len(bad) - 1} more)" if len(bad) > 1 else ""
            self._note(f"Nothing imported from {path.name}: {bad[0]}{more}. Fix the file and import again.")
            await self._show()
            return
        self.items += new
        await self._show()
        already = len(lines) - len(new)
        self._note(f"Imported {len(new)} of {len(lines)} from {path.name}"
                   + (f"; {already} were listed already" if already else "") + ". OK keeps them.")

    @on(Button.Pressed, ".le-export")
    async def _export(self, event: Button.Pressed) -> None:
        event.stop()
        path = self._file()
        if path is None:
            return
        self._sync()
        lines = [self._to_line(item) for item in self.items]
        await self._show()
        if path.is_dir():
            self._note(f"{path} is a directory: give a file's path.")
            return
        if path.exists() and self._export_asked != path:
            self._export_asked = path
            self._note(f"{path} exists. Press Export again to replace it.")
            return
        self._export_asked = None
        try:
            tmp = path.with_name(path.name + ".part")
            tmp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:
            self._note(f"Could not write {path}: {exc}")
            return
        self._note(f"Wrote {len(lines)} to {path}.")


class MultigramRow(Horizontal):
    """One sequence: five word boxes, an arrow, and the token it becomes
    (which follows the words, joined by hyphens, until the user edits it)."""

    def __init__(self, words: List[str], target: str, **kwargs) -> None:
        super().__init__(classes="mg-row", **kwargs)
        self._words = (list(words) + [""] * MULTIGRAM_WORDS)[:MULTIGRAM_WORDS]
        self._target = target
        self.auto = not target or target == "-".join(w for w in words if w)
        self._filling = False
        self.removed = False

    def compose(self) -> ComposeResult:
        for i, w in enumerate(self._words):
            yield Input(value=w, classes="mg-word", compact=True, placeholder=f"word {i + 1}" if i < 2 else "")
        yield Static(TARGET_ARROW, classes="mg-arrow")
        yield Input(value=self._target if not self.auto else self.joined(), classes="mg-target", compact=True,
                    placeholder="(the words, hyphenated)")
        yield Button("✕", classes="mg-remove", compact=True)

    def joined(self) -> str:
        return "-".join(self.words())

    def words(self) -> List[str]:
        return [w.value.strip() for w in self.query(".mg-word") if w.value.strip()]

    def target(self) -> str:
        return self.query_one(".mg-target", Input).value.strip()

    def entry(self) -> Tuple[List[str], str]:
        """(words, the token they become). A row whose boxes do not exist
        yet is what it was made with."""
        if not self.query(".mg-target"):
            return [w for w in self._words if w], self._target
        return self.words(), self.target()

    @on(Input.Changed, ".mg-word")
    def _word_changed(self) -> None:
        if self.auto:
            self._filling = True
            self.query_one(".mg-target", Input).value = self.joined()
            self._filling = False

    @on(Input.Changed, ".mg-target")
    def _target_changed(self) -> None:
        if not self._filling:
            self.auto = self.target() == self.joined()         # typing the default back re-arms the autofill

    @on(Button.Pressed, ".mg-remove")
    def _remove(self, event: Button.Pressed) -> None:
        event.stop()
        self.removed = True
        self.remove()


class MultigramEditor(ListEditor):
    """The sequences Prepare combines into single tokens, a row each.
    Dismisses with the settings entries, or None on Cancel. An item is
    (words, the token they become)."""

    CSS_PREFIX = "mg"
    NOUNS = ("sequence", "sequences")
    FILE_HINT = "a text file, one sequence per line: working class, or a . i . => A.I. (# for comments)"

    DEFAULT_CSS = """
    MultigramEditor { align: center middle; }
    MultigramEditor > Vertical { width: 130; max-width: 100%; height: auto; max-height: 90%; border: thick $accent;
                                 background: $surface; padding: 1 2; overflow-y: auto; }
    MultigramEditor #mg-title { text-style: bold; color: $accent; }
    MultigramEditor #mg-note, MultigramEditor #mg-error { color: $text-muted; margin: 1 0; height: auto; }
    MultigramEditor #mg-error { color: $warning; }
    MultigramEditor #mg-rows { height: auto; max-height: 24; }
    MultigramEditor .mg-row { height: auto; margin-bottom: 1; }
    MultigramEditor .mg-word { width: 1fr; margin-right: 1; }
    MultigramEditor .mg-arrow { width: 4; content-align: center middle; }
    MultigramEditor .mg-target { width: 2fr; margin-right: 1; }
    MultigramEditor .mg-remove { min-width: 3; }
    MultigramEditor #mg-buttons { height: auto; align-horizontal: right; }
    MultigramEditor Button { margin-left: 1; }

    MultigramEditor .le-bar { height: 1; margin-bottom: 1; }
    MultigramEditor .le-search { width: 30; margin-right: 2; }
    MultigramEditor .le-count { width: 1fr; color: $text-muted; }
    MultigramEditor .le-path { width: 1fr; margin-right: 1; }
    """
    BINDINGS = [("escape", "cancel", "Back")]

    def __init__(self, entries: List[str]) -> None:
        self.entries = list(entries or [])
        super().__init__(multigram_rows(self.entries))

    def _blank(self) -> Any:
        return ([], "")

    def _is_blank(self, item: Any) -> bool:
        return not item[0]

    def _row(self, item: Any) -> "MultigramRow":
        return MultigramRow(item[0], item[1])

    def _text(self, item: Any) -> str:
        return " ".join(item[0]) + " " + item[1]

    def _key(self, item: Any) -> Any:
        return " ".join(item[0])

    def _from_line(self, line: str) -> Any:
        words, target = parse_sequence(line)               # refuses a line of one word
        if len(words) > MULTIGRAM_WORDS:
            raise ValueError(f"'{line}' has {len(words)} words, and no n-gram is longer than {MULTIGRAM_WORDS}")
        return (list(words), target or "")

    def _to_line(self, item: Any) -> str:
        return multigram_entry(item[0], item[1])

    def compose(self) -> ComposeResult:
        with Vertical(id="mg-box"):
            yield Static("Combine sequences", id="mg-title")
            yield Static("Each row is a run of up to five tokens, as the corpus's files tokenize them (A.I. is "
                         "A . I .), and the one token it becomes. The right-hand box shows that token: the words "
                         "joined by hyphens until you type something else, so human being gives human-being and "
                         "a . i . gives a-.-i-. unless you make it A.I. With Lowercase on, a sequence written in "
                         "lowercase matches the words however the data capitalizes them, and one with a capital "
                         "(New York) matches that spelling alone. The token is written as made: it is never "
                         "lemmatized and no rule excludes it.", id="mg-note")
            yield from self._tools()
            with VerticalScroll(id="mg-rows"):
                yield from self._first_rows()
            yield from self._file_tools()
            yield Static("", id="mg-error")
            with Horizontal(id="mg-buttons"):
                yield Button("Add a sequence", id="mg-add", compact=True)
                yield Button("Cancel", id="mg-cancel")
                yield Button("OK", id="mg-ok", variant="primary")

    @on(Button.Pressed, "#mg-add")
    def _add(self) -> None:
        row = super()._add()
        row.call_after_refresh(lambda: row.query(".mg-word").first().focus())   # its boxes exist after the mount

    @on(Button.Pressed, "#mg-cancel")
    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#mg-ok")
    def _ok(self) -> None:
        for _, row in self._shown:                              # checked before the rows are read back,
            words = row.entry()[0]                              # so that the one at fault is still on screen
            if len(words) == 1 and not row.removed:
                self._note(f"'{words[0]}' is one word: a sequence needs at least two tokens, or clear the row.")
                return
        self._sync()
        self.dismiss(list(dict.fromkeys(multigram_entry(words, target) for words, target in self.items)))


class MultigramField(Horizontal):
    """The Combine sequences setting on the form: a summary and an Edit
    button that opens :class:`MultigramEditor`. ``value`` is the list of
    settings entries."""

    class Changed(Message):
        def __init__(self, field: "MultigramField") -> None:
            super().__init__()
            self.field = field

    def __init__(self, entries: Optional[List[Any]], **kwargs) -> None:
        super().__init__(classes="mg-field", **kwargs)
        self._entries: List[str] = [str(e) for e in (entries or [])]

    def compose(self) -> ComposeResult:
        yield Button("Edit…", classes="mg-edit", compact=True)
        yield Static(self.summary(), classes="mg-summary")

    @property
    def value(self) -> List[str]:
        return list(self._entries)

    def set_value(self, entries: Optional[List[Any]]) -> None:
        self._entries = [str(e) for e in (entries or [])]
        self.query_one(".mg-summary", Static).update(self.summary())

    def summary(self) -> str:
        if not self._entries:
            return "(none)"
        shown = [f"{' '.join(words)} -> {target or '-'.join(words)}" for words, target in multigram_rows(self._entries)]
        text = "; ".join(shown)
        n = len(self._entries)
        head = f"{n} sequence{'s' if n != 1 else ''}: "
        return head + (text if len(head) + len(text) <= 90 else text[:90 - len(head) - 1] + "…")

    @on(Button.Pressed, ".mg-edit")
    def _edit(self, event: Button.Pressed) -> None:
        event.stop()

        def done(entries: Optional[List[str]]) -> None:
            if entries is not None:
                self._entries = list(entries)
                self.query_one(".mg-summary", Static).update(self.summary())
                self.post_message(self.Changed(self))

        self.app.push_screen(MultigramEditor(self._entries), done)


class KeepRow(Horizontal):
    """One token kept as written."""

    def __init__(self, token: str, placeholder: str = "token as it should appear in the database",
                 **kwargs) -> None:
        super().__init__(classes="keep-row", **kwargs)
        self._token = token
        self._placeholder = placeholder
        self.removed = False

    def compose(self) -> ComposeResult:
        yield Input(value=self._token, classes="keep-token", compact=True, placeholder=self._placeholder)
        yield Button("✕", classes="keep-remove", compact=True)

    def entry(self) -> str:
        if not self.query(".keep-token"):                       # its box does not exist yet: as it was made
            return self._token
        return self.query_one(".keep-token", Input).value.strip()

    @on(Button.Pressed, ".keep-remove")
    def _remove(self, event: Button.Pressed) -> None:
        event.stop()
        self.removed = True
        self.remove()


class KeepListEditor(ListEditor):
    """The tokens Prepare keeps as written, a row each. Dismisses with the
    tokens, or None on Cancel."""

    CSS_PREFIX = "keep"
    NOUNS = ("token", "tokens")
    FILE_HINT = "a text file, one token per line (# for comments)"
    HEADING = "Keep as written"
    NOTE = ("Write each token as it should appear in the database. No transform changes it and no "
            "rule excludes it, the vocabulary size included. boys keeps the plural apart from boy: "
            "boys, Boys and BOYS all become boys (with Lowercase on). Boys keeps that capitalized "
            "spelling alone. boy leaves boys to become boy as usual, and guarantees boy its place. "
            "A token is kept when its spelling in the data is the entry, when it is the entry "
            "but for capitals (a lowercase entry, Lowercase on), or when the transforms turn it "
            "into the entry. With tagged tokens, kind_ADJ gives the adjective its own token, "
            "written kind_ADJ; every other kind is still kind.")
    PLACEHOLDER = "token as it should appear in the database"
    ONE_WORD = "a token is one word (to make one of several, use Combine sequences)"

    DEFAULT_CSS = """
    KeepListEditor { align: center middle; }
    KeepListEditor > Vertical { width: 90; max-width: 100%; height: auto; max-height: 90%; border: thick $accent;
                                background: $surface; padding: 1 2; overflow-y: auto; }
    KeepListEditor #keep-title { text-style: bold; color: $accent; }
    KeepListEditor #keep-note, KeepListEditor #keep-error { color: $text-muted; margin: 1 0; height: auto; }
    KeepListEditor #keep-error { color: $warning; }
    KeepListEditor #keep-rows { height: auto; max-height: 24; }
    KeepListEditor .keep-row { height: auto; margin-bottom: 1; }
    KeepListEditor .keep-token { width: 1fr; margin-right: 2; }
    KeepListEditor .keep-remove { min-width: 3; }
    KeepListEditor #keep-buttons { height: auto; align-horizontal: right; }
    KeepListEditor Button { margin-left: 1; }

    KeepListEditor .le-bar { height: 1; margin-bottom: 1; }
    KeepListEditor .le-search { width: 30; margin-right: 2; }
    KeepListEditor .le-count { width: 1fr; color: $text-muted; }
    KeepListEditor .le-path { width: 1fr; margin-right: 1; }
    """
    BINDINGS = [("escape", "cancel", "Back")]

    def __init__(self, entries: List[str]) -> None:
        self.entries = [str(e) for e in (entries or [])]
        super().__init__(self.entries)

    def _blank(self) -> Any:
        return ""

    def _is_blank(self, item: Any) -> bool:
        return not item

    def _row(self, item: Any) -> "KeepRow":
        return KeepRow(item, self.PLACEHOLDER)

    def _text(self, item: Any) -> str:
        return item

    def _key(self, item: Any) -> Any:
        return item

    def _from_line(self, line: str) -> Any:
        if len(line.split()) != 1:
            raise ValueError(f"'{line}' has a space, and {self.ONE_WORD.split(' (')[0]}")
        return line

    def _to_line(self, item: Any) -> str:
        return item

    def compose(self) -> ComposeResult:
        with Vertical(id="keep-box"):
            yield Static(self.HEADING, id="keep-title")
            yield Static(self.NOTE, id="keep-note")
            yield from self._tools()
            with VerticalScroll(id="keep-rows"):
                yield from self._first_rows()
            yield from self._file_tools()
            yield Static("", id="keep-error")
            with Horizontal(id="keep-buttons"):
                yield Button(f"Add a {self.NOUNS[0]}", id="keep-add", compact=True)
                yield Button("Cancel", id="keep-cancel")
                yield Button("OK", id="keep-ok", variant="primary")

    @on(Button.Pressed, "#keep-add")
    def _add(self) -> None:
        row = super()._add()
        row.call_after_refresh(lambda: row.query_one(".keep-token", Input).focus())

    @on(Button.Pressed, "#keep-cancel")
    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#keep-ok")
    def _ok(self) -> None:
        for _, row in self._shown:                              # checked before the rows are read back,
            token = row.entry()                                 # so that the one at fault is still on screen
            if " " in token and not row.removed:
                self._note(f"'{token}' has a space: {self.ONE_WORD}.")
                return
        self._sync()
        self.dismiss(list(dict.fromkeys(self.items)))


class KeepListField(Horizontal):
    """The Keep as written setting on the form: a summary and an Edit
    button that opens :class:`KeepListEditor`. ``value`` is the list of
    tokens."""

    class Changed(Message):
        def __init__(self, field: "KeepListField") -> None:
            super().__init__()
            self.field = field

    EDITOR: Any = None           # the editor Edit opens (KeepListEditor, set below the class)
    NOUNS = ("token", "tokens")

    def __init__(self, entries: Optional[List[Any]], **kwargs) -> None:
        super().__init__(classes="keep-field", **kwargs)
        self._entries: List[str] = [str(t) for t in (entries or [])]

    def _editor(self) -> "KeepListEditor":
        return (self.EDITOR or KeepListEditor)(self._entries)

    def compose(self) -> ComposeResult:
        yield Button("Edit…", classes="keep-edit", compact=True)
        yield Static(self.summary(), classes="keep-summary")

    @property
    def value(self) -> List[str]:
        return list(self._entries)

    def set_value(self, entries: Optional[List[Any]]) -> None:
        self._entries = [str(t) for t in (entries or [])]
        self.query_one(".keep-summary", Static).update(self.summary())

    def summary(self) -> str:
        if not self._entries:
            return "(none)"
        n = len(self._entries)
        text = f"{n} {self.NOUNS[0] if n == 1 else self.NOUNS[1]}: " + ", ".join(self._entries)
        return text if len(text) <= 90 else text[:89] + "…"

    @on(Button.Pressed, ".keep-edit")
    def _edit(self, event: Button.Pressed) -> None:
        event.stop()

        def done(entries: Optional[List[str]]) -> None:
            if entries is not None:
                self._entries = list(entries)
                self.query_one(".keep-summary", Static).update(self.summary())
                self.post_message(self.Changed(self))

        self.app.push_screen(self._editor(), done)


class WordListEditor(KeepListEditor):
    """A list of words of the Measure stage (the words measured, a pole, the
    target), a row each: the keep list's editor with its own explanation.
    A word is written as it is in the models."""

    NOUNS = ("word", "words")
    FILE_HINT = "a text file, one word per line (# for comments)"
    PLACEHOLDER = "word as it is in the models"
    ONE_WORD = "an entry is one word"
    WHICH = {
        "words": ("Words to measure",
                  "Each word gets a series. Write a word as it is in the models: kind, or kind_ADJ for a token "
                  "that Prepare kept under its tag. A group written surgeon|physician|doctor is one series, "
                  "the mean of its members inside each model. Words a year's models lack are reported with how "
                  "many replicates had them."),
        "positive": ("Positive pole",
                     "The words of the positive end of the axis (at least 3), each as it is in the models. The "
                     "axis runs from the centroid of the negative pole to the centroid of this one."),
        "negative": ("Negative pole",
                     "The words of the negative end of the axis (at least 3), each as it is in the models. The "
                     "axis runs from the centroid of this pole to the centroid of the positive one."),
        "target": ("Target words",
                   "The word, or words, whose centroid each measured word is compared with, each as it is in "
                   "the models."),
    }

    def __init__(self, entries: List[str], which: str = "words") -> None:
        self.HEADING, self.NOTE = self.WHICH[which]
        self.groups = which == "words"                      # only the words measured may be groups
        super().__init__(entries)

    def _from_line(self, line: str) -> Any:
        if len(line.split()) != 1 or "," in line:
            raise ValueError(f"'{line}' is more than one word, and a line holds one"
                             + (" (or one group, a|b|c)" if self.groups else ""))
        if "|" in line and not self.groups:
            raise ValueError(f"'{line}' is a group, and only the words measured may be groups")
        return line


class WordListField(KeepListField):
    """One of Measure's word lists on the form; ``value`` is the list."""

    NOUNS = ("word", "words")

    def __init__(self, entries: Optional[List[Any]], which: str = "words", **kwargs) -> None:
        super().__init__(entries, **kwargs)
        self.which = which

    def _editor(self) -> "KeepListEditor":
        return WordListEditor(self._entries, self.which)


class LexichronApp(App):
    TITLE = f"lexichron {__version__}"
    CSS = """
    #form { height: 1fr; padding: 0 1; scrollbar-size-vertical: 1; }
    .section { text-style: bold; color: $accent; margin-top: 1; }
    .group-note { color: $text-muted; margin-bottom: 1; }
    .not-applicable, .show-help .field-help.not-applicable { display: none; }
    .field-help { color: $text-muted; padding-left: 22; margin-bottom: 1; display: none; }
    .show-help .field-help { display: block; }
    .row { height: auto; }
    .row Label { width: 22; }
    /* The corpus sits in its own titled box; a blank line separates it from
       the stage bar, which keeps the panel colour of the tabs below. */
    #corpus-block { height: auto; margin: 0 1; padding: 0 1; border: round $primary; background: $boost;
                    border-subtitle-align: left; border-subtitle-color: $warning; }
    #corpus-dir-bar, #corpus-bar { height: 1; }
    #corpus-dir-bar Label, #corpus-bar Label { width: auto; margin-right: 1; color: $text-muted; }
    #corpus-dir-bar #corpus-root { width: 1fr; }
    #corpus-dir-bar #corpus-new, #corpus-dir-bar #lemma-tables { margin-left: 1; }
    #corpus-dir-bar #update-button { margin-left: 1; display: none; }
    #corpus-dir-bar #update-button.available { display: block; }
    #corpus-bar Select { margin-right: 2; }
    #corpus-bar #pick-corpus { width: 24; }
    #corpus-bar #pick-release { width: 16; }
    #corpus-bar #pick-size { width: 18; }
    #corpus-bar #pick-treatment { width: 1fr; margin-right: 0; }
    #corpus-bar .pick-text { width: auto; margin-right: 2; text-style: bold; }
    #corpus-fields { display: none; }
    #stage-bar { height: 3; padding: 0 1; margin-top: 1; background: $panel; }
    #stage-bar Label { width: auto; height: 3; content-align: left middle; padding-right: 2; }
    #stage-bar .stage-button { min-width: 14; margin-right: 1; }
    #stage-bar .stage-desc { width: 1fr; height: 3; content-align: left middle; color: $text-muted; padding-left: 1; }
    .stage-box { height: auto; }
    .row Input, .row Select { width: 1fr; }
    .row .range-sep { width: auto; padding: 0 1; color: $text-muted; }
    .row Switch { height: 1; border: none; padding: 0; }
    .row .spacer { width: 1fr; }
    .hint { height: 3; content-align: left middle; color: $text-muted; }
    .row FixedValue { width: 1fr; color: $text-muted; }
    .row .toggle-row { width: 1fr; height: 1; }
    .row .mg-field, .row .keep-field { width: 1fr; height: 1; }
    .keep-field .keep-edit { min-width: 8; margin-right: 1; }
    .keep-field .keep-summary { width: 1fr; color: $text-muted; }
    .mg-field .mg-edit { min-width: 8; margin-right: 1; }
    .mg-field .mg-summary { width: 1fr; color: $text-muted; }
    .toggle-row .toggle { min-width: 6; margin-right: 1; }
    .toggle-row .toggle-add { width: 12; }
    .grid-summary { height: auto; padding: 0 1 0 22; color: $text-muted; }
    .row .help-mark { width: 3; color: $text-muted; text-align: center; }
    Collapsible { margin-top: 1; }
    CollapsibleTitle { padding: 0; }
    #dest { padding: 0 1; height: auto; }
    #call { padding: 0 1; }
    #status { color: $warning; padding: 0 1; height: auto; }
    #submit-memory { height: auto; margin: 0 0 1 0; }
    .search-opt { margin-left: 2; }
    #submit-memory.over { color: $warning; }
    .actions { height: auto; padding: 1 1 0 1; }
    .actions Button { margin-right: 2; }
    #runlog { height: 1fr; }
    #jobs { height: auto; max-height: 8; }
    #runs { height: auto; max-height: 8; }
    #inspect-table { height: auto; max-height: 60%; }
    #search-meters { height: auto; }
    #search-meters .meter-group { display: none; }
    #search-grid, #search-pairs, #search-empty { height: auto; padding: 0 1; color: $text-muted; }
    #search-grid { margin: 0 0 1 0; }
    #search-table { height: auto; max-height: 45%; }
    #search-cell { height: auto; padding: 1 1 0 1; text-style: bold; }
    #search-years { height: auto; max-height: 12; }
    #search-legend { margin: 1 0 0 0; }
    #search-legend Static { height: auto; padding: 0 1; color: $text-muted; }
    #search-name { width: 40; }
    #ensemble-name { width: 40; }
    #ensemble-meters { height: auto; }
    #ensemble-meters .meter-group { display: none; }
    #ensemble-empty, #ensemble-note { height: auto; padding: 0 1; color: $text-muted; }
    #ensemble-table { height: auto; max-height: 60%; }
    #ensemble-legend { margin: 1 0 0 0; }
    #ensemble-legend Static { height: auto; padding: 0 1; color: $text-muted; }
    #train-summary { height: auto; padding: 0 1; color: $text-muted; }
    #tuned-cell { margin: 0 0 0 2; }
    #measure-name { width: 50; }
    #measure-meters { height: auto; }
    #measure-meters .meter-group { display: none; }
    #measure-empty, #measure-note { height: auto; padding: 0 1; color: $text-muted; }
    #measure-table { height: auto; max-height: 60%; }
    #measure-legend { margin: 1 0 0 0; }
    #measure-legend Static { height: auto; padding: 0 1; color: $text-muted; }
    #measure-summary { height: auto; padding: 0 1; color: $text-muted; }
    #inspect-summary, #inspect-note { height: auto; padding: 0 1; color: $text-muted; }
    #inspect-provenance { height: auto; padding: 0 1; }
    #inspect-detail { height: auto; max-height: 12; padding: 0 1; overflow-y: auto; }
    #inspect-rows { width: 8; }
    .row .inline-label { width: auto; padding: 0 1 0 2; }
    #inspect-layout { width: 16; }
    #run-panel { height: auto; padding: 0 1; border-top: solid $secondary; }
    #run-title { text-style: bold; }
    #run-bar { width: 1fr; margin: 0 0 1 0; }
    #run-bar Bar { width: 1fr; }
    #run-headline, #run-inputs { height: auto; }
    #meters { height: auto; }
    .meter-group { height: auto; color: $text-muted; margin: 1 0 0 0; }
    .meter-grid { layout: grid; grid-size: 4; grid-gutter: 0 1; grid-rows: auto; height: auto; }
    .meter { height: auto; border: round $secondary; padding: 0 1; }
    #run-message { color: $warning; height: auto; }
    #run-log { height: 12; border: round $secondary; scrollbar-size-vertical: 1; }
    .muted { color: $text-muted; }
    """
    BINDINGS = [("ctrl+s", "save", "Save"), ("f1", "toggle_help", "Help"), ("ctrl+q", "quit", "Quit")]

    def __init__(self, project_path: Optional[str | os.PathLike] = None, stage: str = "acquire") -> None:
        super().__init__()
        # The settings file is optional. Without one, the UI reopens the file
        # it saved last time (so closing and reopening keeps the settings and
        # the runs in view); failing that, it lives at <db_path_stub>/lexichron.yaml
        # once that field is filled in, so a user who only wants to download a
        # corpus never has to think about it.
        self.explicit_project: Optional[Path] = Path(project_path).resolve() if project_path else None
        self.reopened = False
        if self.explicit_project is None:
            last = last_settings_path()
            if last:
                self.explicit_project = last.resolve()
                self.reopened = True
        # Every stage's form is built up front; the stage selector shows one.
        self.stage = stage
        # A form is named for its stage, except Acquire, which has one per kind
        # of corpus (where the text comes from differs): "acquire" for Google
        # Books and "acquire_davies"; both hold the settings file's `acquire`
        # section, and the one for the corpus at hand is shown and saved.
        self.stage_funcs = {name: _resolve(dotted) for name, (dotted, _) in STAGES.items()}
        self.stage_funcs[DAVIES_ACQUIRE] = _resolve(stage_entry("acquire", "davies"))
        self.stage_sections: Dict[str, Section] = {}
        corpus = Section("corpus")
        seen = set()
        for name, func in self.stage_funcs.items():
            corp, sec = stage_sections(func, name)
            self.stage_sections[name] = sec
            for f in corp.fields:               # union of the stages' corpus settings
                if f.name not in seen:
                    seen.add(f.name)
                    corpus.fields.append(f)
                elif f.required:
                    next(c for c in corpus.fields if c.name == f.name).required = True
        self.corpus_section = corpus
        self.sections: List[Section] = [corpus] + list(self.stage_sections.values()) + [SLURM_FIELDS]
        self.config: Dict[str, Any] = {}
        # Settings files this session opened or wrote: Save replaces any other
        # file on disk only after asking (see ConfirmReplaceSettings).
        self._known_settings: set = set()
        # What to tell the user once the screen is up about the file opened at the start.
        self._startup_notice: Optional[Tuple[str, str]] = None
        if self.explicit_project and self.explicit_project.exists():
            try:
                self.config, note = self._read_settings(self.explicit_project)
            except ConfigError as exc:
                # A file that cannot be read must not keep the UI from opening: the
                # form starts empty, and Save asks before it replaces the file.
                self._startup_notice = (f"Could not open the settings file, so the form is empty.\n{exc}", "error")
                self.explicit_project = None
            else:
                self._known_settings.add(self.explicit_project.resolve())
                if note:
                    self._startup_notice = (note, "warning")
        self.loaded_dir: Optional[Path] = self._corpus_dir(self.config)
        stub = (self.config.get("corpus") or {}).get("db_path_stub")
        self._root_initial = str(stub) if stub else str(last_root() or "")
        # The picker's corpora: what a corpus's treatments share (corpus_family) -> its entries,
        # PICK_RAW for the corpus's own and each treatment under its name.
        self._families: Dict[Tuple[str, str, str, str], Dict[str, CorpusInfo]] = {}
        # The treatment in view before the picker moved to a corpus that does not have it:
        # the name the treatment dialog starts with there (a treatment's 1-grams, then its 5-grams).
        self._carry_treatment: Optional[str] = None
        # Acquire belongs to the raw corpus: pressing it on a treatment opens the corpus's own
        # entry, and this is the treatment to come back to when another stage is chosen.
        self._return_treatment: Optional[str] = None
        self._listed_dir: Optional[Path] = None
        self._populating = False
        self._bar_ready = False
        # The slurm section as saved (self.config follows the form as it is
        # typed): the Submit tab's sources line is read against this.
        self._saved_slurm: Dict[str, Any] = dict(self.config.get("slurm") or {})
        self.bridge: Optional[SlurmRunner] = slurm_backend()
        self._status: Dict[str, Any] = {"jobs": None, "jobs_error": "", "docs": [], "selected": None, "log_lines": []}
        self._gathering = False
        self._clearing_runs = False                       # Clear finished runs is at work (a thread)
        self._squeue_at = float("-inf")
        self.proc: Optional[subprocess.Popen] = None

    @property
    def project_path(self) -> Optional[Path]:
        """Where the settings file is (or will be) saved: by default beside
        the database it describes, <stub>/<release>/<name>/<n>gram_files/
        lexichron.yaml. A file that was opened explicitly (command-line
        argument, or reopened from last time) stays the target until the
        corpus it describes is changed, at which point the file follows."""
        corpus_dir = self._corpus_dir(self.config)
        if self.explicit_project and (corpus_dir is None or corpus_dir == self.loaded_dir
                                      or self.explicit_project.parent == corpus_dir):
            return self.explicit_project
        return corpus_dir / SETTINGS_FILENAME if corpus_dir else None

    @property
    def func(self):
        return self.stage_funcs[self._form_of(self.stage)]

    def _source(self, config: Optional[Dict[str, Any]] = None) -> str:
        """The kind of corpus the settings describe: ngrams or davies."""
        corpus = (self.config if config is None else config).get("corpus") or {}
        return "davies" if str(corpus.get("source") or "").lower() == "davies" else "ngrams"

    def _slurm_kind(self) -> Dict[str, Any]:
        """The kind of corpus lexichron's Slurm defaults depend on: its source
        and, for a Davies corpus, its unit."""
        corpus = self.config.get("corpus") or {}
        return {"source": self._source(), "unit": str(corpus.get("unit") or "sentences")}

    def _archive_count(self) -> Optional[int]:
        """How many archives a Davies acquire run would read (one per
        worker), from the settings' source directory; None when unknown."""
        try:
            from lexichron.davies.formats import corpus_format
            from lexichron.davies.reader import archives
            corpus = self.config.get("corpus") or {}
            sec = self.config.get("acquire") or {}
            src = sec.get("source_dir")
            if not src:
                return None
            return len(archives(expand_directory(str(src), "source directory"), corpus_format(str(corpus["name"])),
                                str(sec.get("ngram_type") or "tagged")))
        except Exception:
            return None

    def _refresh_guidance(self) -> None:
        """The Submit tab's sizing note for this stage and kind of corpus."""
        kind = self._slurm_kind()
        count = self._archive_count() if self.stage == "acquire" and kind["source"] == "davies" else None
        try:
            self.query_one("#submit-guide", Static).update(slurm_guidance(self.stage, archives=count, **kind))
        except Exception:
            pass

    def _identity_hint(self) -> str:
        """What is still needed before these settings name a corpus."""
        if self._source() == "davies":
            return "fill in the corpus directory and corpus"
        return "fill in the corpus directory, corpus and n-gram size"

    def _form_of(self, stage: str, source: Optional[str] = None) -> str:
        """The form that holds ``stage``'s settings for this kind of corpus."""
        return DAVIES_ACQUIRE if stage == "acquire" and (source or self._source()) == "davies" else stage

    def _corpus_dir(self, config: Dict[str, Any]) -> Optional[Path]:
        """The directory these settings work in (the corpus's, or with a
        treatment that treatment's), or None until the corpus directory,
        release, corpus name and n-gram size are set, or while the
        treatment's name is not one a directory can have."""
        corpus = config.get("corpus") or {}
        stage = config.get(self.stage) or {}
        stub, release, lang = corpus.get("db_path_stub"), corpus.get("release"), corpus.get("name")
        n = corpus.get("ngram_size") or stage.get("ngram_size")
        davies = self._source(config) == "davies"
        if not (stub and lang) or (not davies and not (release and n)):
            return None
        try:
            root = Path(expand_directory(stub, "corpus directory")).resolve()   # $USER, ~: as the job will see it
            if davies:
                return corpus_layout(root, None, None, str(lang), source="davies",
                                     unit=str(corpus.get("unit") or "sentences"),
                                     treatment=corpus.get("treatment")).dir
            return corpus_layout(root, int(n), str(release), str(lang), treatment=corpus.get("treatment")).dir
        except (ConfigError, ValueError):
            return None

    def _require_project_path(self) -> Path:
        p = self.project_path
        if p is None:
            raise ConfigError(f"{self._identity_hint()} first")
        return p

    # -- layout -----------------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Header()
        # The corpus is chosen first, above everything: its settings file,
        # runs, searches and ensembles are what the tabs show, and the stage
        # buttons light up as the corpus is built. Acquire creates a corpus
        # (New corpus); the identity fields themselves stay on the form,
        # hidden, so that saving and validation read them as before.
        with Vertical(id="corpus-block"):
            with Horizontal(id="corpus-dir-bar"):
                yield Label("Directory")
                yield SuggestInput(value=self._root_initial, id="corpus-root", compact=True,
                                   suggestion=suggested_root(),
                                   fallback="corpus directory, e.g. /scratch/<you>/NLP_corpora/Google_Books")
                yield Button("New corpus", id="corpus-new", compact=True)
                yield Button("Lemma tables", id="lemma-tables", compact=True)
                # Shown when a newer release exists and the launcher that started the UI can install it.
                yield Button("Update", id="update-button", compact=True, variant="warning")
            # One dropdown per part of a corpus's identity, each listing what exists given
            # the ones to its left; a part with one value is shown as text. The last is the
            # treatment: the raw corpus (Acquire's), each treatment, and New treatment.
            with Horizontal(id="corpus-bar"):
                for part, prompt in PICKER_PARTS:
                    yield Select([], allow_blank=True, id=f"pick-{part}", compact=True, prompt=prompt)
                    yield Static("", id=f"pick-{part}-text", classes="pick-text")
        # The stage is chosen once, above the tabs: Settings, Run and Submit
        # act on it, and it stays in view whichever tab is open.
        with Horizontal(id="stage-bar"):
            yield Label("Stage")
            for name, (_, desc) in STAGES.items():
                b = Button(name.capitalize(), id=f"stage-btn-{name}", classes="stage-button")
                b.tooltip = desc
                yield b
            yield Static("", id="stage-desc", classes="stage-desc")
        with TabbedContent(initial="tab-project"):
            with TabPane("Settings", id="tab-project"):
                yield Static("", id="dest")
                yield Static("", id="status")
                with VerticalScroll(id="form"):
                    yield Static("Corpus", id="corpus-line", classes="section")
                    with Vertical(id="corpus-fields"):
                        for f in self.corpus_section.fields:
                            if not f.advanced:
                                yield from self._field_widgets("corpus", f)
                    for name, sec in self.stage_sections.items():
                        with Vertical(id=f"stage-{name}", classes="stage-box"):
                            if name in GROUPS_BY_STAGE:
                                yield from self._grouped_fields(name, sec)
                            else:
                                yield Static(_yaml_section(name).capitalize(), classes="section")
                                for f in sec.fields:
                                    if not f.advanced:
                                        yield from self._field_widgets(name, f)
                            if name == "tune":
                                yield Static("", id="grid-summary", classes="grid-summary")
                            if name == "train":
                                with Horizontal(classes="row"):
                                    yield Label("From search")
                                    yield Select([], allow_blank=True, id="tuned-search", compact=True,
                                                 prompt="(searches of this corpus)")
                                    yield Button("Use its suggested cell", id="tuned-cell", compact=True)
                                yield Static("", id="train-summary")
                            if name == "measure":
                                yield Static("", id="measure-summary")
                    with Collapsible(title="Advanced", collapsed=True, id="advanced"):
                        for f in self.corpus_section.fields:
                            if f.advanced:
                                yield from self._field_widgets("corpus", f)
                        for name, sec in self.stage_sections.items():
                            with Vertical(id=f"adv-{name}", classes="stage-box"):
                                for f in sec.fields:
                                    if f.advanced:
                                        yield from self._field_widgets(name, f)
                    with Collapsible(title="Resolved call (what --dry-run prints)", collapsed=True,
                                     id="call-box"):
                        yield Static("", id="call")
                with Horizontal(classes="actions"):
                    yield Button("Save settings", id="save", variant="primary")
                    yield Static("  F1 shows help for every setting; hover a ? for one.", classes="hint")
            with TabPane("Run", id="tab-run"):
                with Horizontal(classes="actions"):
                    yield Button("Run here", id="run", variant="success")
                    yield Button("Stop", id="stop", variant="error")
                yield RichLog(id="runlog", wrap=True, highlight=False, markup=False)
            with TabPane("Submit", id="tab-submit"):
                with VerticalScroll():
                    yield Static("Slurm resources", classes="section")
                    for f in SLURM_FIELDS.fields:
                        yield from self._field_widgets("slurm", f)
                    yield Static("", id="submit-sources", classes="muted")
                    yield Static("", id="submit-guide", classes="muted")
                    with Horizontal(classes="actions"):
                        yield Button("Write batch script", id="write-sbatch")
                        yield Button("Submit to Slurm", id="submit", variant="primary")
                        yield Button("Use account as my default", id="slurm-defaults")
                    yield Static("", id="submit-command", classes="muted")
                    yield Static("", id="submit-memory", classes="muted")
                    yield Static("", id="submit-status")
            with TabPane("Progress", id="tab-jobs"):
                with VerticalScroll():
                    yield Static("Runs (select one to see its progress)", classes="section")
                    yield DataTable(id="runs")
                    with Vertical(id="run-panel"):
                        yield Static("", id="run-title")
                        yield ProgressBar(total=None, show_eta=False, id="run-bar")
                        yield Static("", id="run-headline")
                        yield Static("", id="run-inputs", classes="muted")
                        yield Static("", id="run-message")
                        yield Meters(id="meters")
                        with Collapsible(title="Log", collapsed=True, id="run-log-box"):
                            yield RichLog(id="run-log", wrap=False, highlight=False, markup=False)
                    yield Static("Slurm jobs", classes="section")
                    yield DataTable(id="jobs")
                    with Horizontal(classes="actions"):
                        yield Button("Refresh", id="refresh-jobs")
                        yield Button("Cancel selected job", id="cancel-job", variant="error")
                        yield Button("Clear finished runs", id="clear-runs")
            with TabPane("Inspect", id="tab-inspect"):
                # the tune stage: a search's scores, one row per cell
                with Vertical(id="inspect-search"):
                    with Horizontal(classes="row"):
                        yield Label("Search")
                        yield Select([], allow_blank=True, id="search-name", compact=True,
                                     prompt="(searches of this corpus)")
                        yield Button("Reload", id="search-reload", compact=True)
                        yield Label("Columns", classes="search-opt")
                        yield Select([("All", "all"), ("Benchmarks", "benchmarks"),
                                      ("Neighbourhoods", "neighbourhoods"), ("Valence axis", "axis")],
                                     value="all", allow_blank=False, id="search-view", compact=True)
                        yield Label("± spreads", classes="search-opt")
                        yield Switch(value=True, id="search-spreads")
                    yield Static("", id="search-empty")
                    yield Meters(id="search-meters")
                    yield Static("", id="search-grid")
                    yield DataTable(id="search-table", zebra_stripes=True)
                    yield Static("", id="search-cell")
                    yield DataTable(id="search-years", zebra_stripes=True)
                    yield Static("", id="search-pairs")
                    with Collapsible(title="What the columns mean", collapsed=True, id="search-legend"):
                        yield Static("", id="search-legend-text")
                # the train stage: an ensemble's years
                with Vertical(id="inspect-ensemble"):
                    with Horizontal(classes="row"):
                        yield Label("Ensemble")
                        yield Select([], allow_blank=True, id="ensemble-name", compact=True,
                                     prompt="(ensembles of this corpus)")
                        yield Button("Reload", id="ensemble-reload", compact=True)
                        yield Label("Columns", classes="search-opt")
                        yield Select([("All", "all"), ("Benchmarks", "benchmarks"),
                                      ("Neighbourhoods", "neighbourhoods"), ("Valence axis", "axis")],
                                     value="all", allow_blank=False, id="ensemble-view", compact=True)
                    yield Static("", id="ensemble-empty")
                    yield Meters(id="ensemble-meters")
                    yield DataTable(id="ensemble-table", zebra_stripes=True)
                    yield Static("", id="ensemble-note")
                    with Collapsible(title="What the columns mean", collapsed=True, id="ensemble-legend"):
                        yield Static(ENSEMBLE_LEGEND, id="ensemble-legend-text")
                # the measure stage: a measure's years x words
                with Vertical(id="inspect-measure"):
                    with Horizontal(classes="row"):
                        yield Label("Measure")
                        yield Select([], allow_blank=True, id="measure-name", compact=True,
                                     prompt="(measures of this corpus's ensembles)")
                        yield Button("Reload", id="measure-reload", compact=True)
                        yield Label("Show", classes="search-opt")
                        yield Select([(label, key) for key, label in MEASURE_VIEWS], value="mean",
                                     allow_blank=False, id="measure-view", compact=True)
                    yield Static("", id="measure-empty")
                    yield Meters(id="measure-meters")
                    yield DataTable(id="measure-table", zebra_stripes=True)
                    yield Static("", id="measure-note")
                    with Collapsible(title="What the numbers mean", collapsed=True, id="measure-legend"):
                        yield Static(MEASURE_LEGEND, id="measure-legend-text")
                # the other stages: records of a database or vocabulary file.
                # The corpus is chosen in the bar above; this picks which of
                # its databases or files to open.
                with Vertical(id="inspect-generic"):
                    with Horizontal(classes="row"):
                        yield Label("Database")
                        yield Select([], allow_blank=True, id="inspect-db", compact=True,
                                     prompt="(which database or file)")
                    with Horizontal(classes="row"):
                        yield Label("Path")
                        yield Input("", id="inspect-path", compact=True,
                                    placeholder="any RocksDB directory or vocabulary file")
                    yield Static("", id="inspect-summary")
                    with Collapsible(title="How it was made", collapsed=True, id="inspect-provenance-box"):
                        yield Static("", id="inspect-provenance")
                    with Horizontal(classes="row"):
                        yield Label("Key")
                        yield Input("", id="inspect-key", compact=True,
                                    placeholder="[2011] nuclear for a pivoted database; the record's text otherwise")
                        yield Label("Rows", classes="inline-label")
                        yield Input("20", id="inspect-rows", compact=True, type="integer")
                        yield Label("Keys", classes="inline-label")
                        yield Select([(l, l) for l in LAYOUTS], value="auto", allow_blank=False,
                                     id="inspect-layout", compact=True)
                    with Horizontal(classes="actions"):
                        yield Button("First rows", id="inspect-head", variant="primary")
                        yield Button("From key", id="inspect-from-key")
                        yield Button("With prefix", id="inspect-prefix")
                    yield Static("", id="inspect-note")
                    yield DataTable(id="inspect-table")
                    yield Static("", id="inspect-detail")
        yield Footer()

    def _grouped_fields(self, name: str, sec: Section):
        """A stage's form in the parts schema.GROUPS_BY_STAGE gives it, each
        a titled box with a line saying what the part does. A setting no
        part names is shown in the last, so that a new one cannot go
        missing from the form."""
        fields = {f.name: f for f in sec.fields if not f.advanced}
        groups = GROUPS_BY_STAGE[name]
        named = {n for _, _, _, names in groups for n in names}
        for k, (key, title, note, names) in enumerate(groups):
            if k == len(groups) - 1:
                names = list(names) + [n for n in fields if n not in named]
            with Vertical(id=f"group-{name}-{key}", classes="stage-box"):
                yield Static(title, classes="section")
                if note:
                    yield Static(note, classes="group-note")
                for n in names:
                    if n in fields:
                        yield from self._field_widgets(name, fields[n])

    def _field_widgets(self, section: str, f: Field):
        wid = f"f-{section}-{f.name}"
        current = (self.config.get(_yaml_section(section)) or {}).get(f.name, f.default)
        label = f.title + (" *" if f.required else "")
        # the row and its help line carry ids so a field can be shown or hidden by stage
        with Horizontal(classes="row", id=f"row-{section}-{f.name}"):
            yield Label(label)
            if f.kind == "bool":
                w = Switch(value=bool(current), id=wid)
                w.tooltip = f.help or None
                yield w
                w = Static("", classes="spacer")
            elif f.kind == "optbool":
                val = Select.NULL if current is None else ("yes" if current else "no")
                w = Select([("yes", "yes"), ("no", "no")], value=val, allow_blank=True, id=wid, compact=True,
                           prompt="(default)")
            elif f.kind == "grid":
                selected = current if isinstance(current, (list, tuple)) else ([current] if current is not None else [])
                w = ToggleRow(list(f.choices or []), list(selected), numeric=AXIS_BY_NAME[f.name].kind == "int",
                              id=wid, classes="toggle-row")
            elif f.kind == "choice" and f.choices and len(f.choices) == 1:
                w = FixedValue(f.choices[0], id=wid)   # only one valid value
            elif f.kind == "choice" and f.choices:
                opts = [(c, c) for c in f.choices]
                val = str(current) if current is not None else Select.NULL
                if val is not Select.NULL and val not in f.choices:
                    opts.append((val, val))
                w = Select(opts, value=val, allow_blank=True, id=wid, compact=True)
            elif f.kind == "ensemble":
                opts, val = self._ensemble_options(current)
                w = Select(opts, value=val, allow_blank=True, id=wid, compact=True,
                           prompt="(ensembles of this corpus)")
            elif f.kind == "multigrams":
                w = MultigramField(list(current) if isinstance(current, (list, tuple, set)) else [], id=wid)
            elif f.kind == "keeplist":
                w = KeepListField(list(current) if isinstance(current, (list, tuple, set)) else [], id=wid)
            elif f.kind == "wordlist":
                w = WordListField(_word_entries(current), which=f.name, id=wid)
            elif f.kind == "range":
                lo, hi = ("", "")
                if isinstance(current, (list, tuple)) and len(current) == 2:
                    lo, hi = str(current[0]), str(current[1])
                w = Input(value=lo, id=wid, compact=True, placeholder="first (blank = all)", type="integer")
                w.tooltip = f.help or None
                yield w
                yield Static("to", classes="range-sep")
                w = Input(value=hi, id=f"{wid}-end", compact=True, placeholder="last", type="integer")
            else:
                hint = {"path": "path", "list": "comma-separated", "int": "number"}.get(f.kind, f.kind)
                w = Input(value=_to_widget_text(current), id=wid, compact=True,
                          placeholder=f"({hint}{', optional' if not f.required else ''})")
            w.tooltip = f.help or None
            yield w
            mark = Static("?" if f.help else "", classes="help-mark")
            mark.tooltip = f.help or None
            yield mark
        if f.help:
            yield Static(f.help, classes="field-help", id=f"help-{section}-{f.name}")

    def action_toggle_help(self) -> None:
        """F1: show or hide the help line under every setting."""
        self.screen.toggle_class("show-help")

    def _show_stage(self, stage: str) -> None:
        """Make ``stage`` the one the form, Run and Submit act on: its button
        lit, its settings shown, its Slurm resources on the Submit tab."""
        if getattr(self, "_submit_ready", False) and stage != self.stage:
            self._stash_slurm()
        self.stage = stage
        form = self._form_of(stage)
        for name in self.stage_sections:
            self.query_one(f"#stage-{name}").display = name == form
            self.query_one(f"#adv-{name}").display = name == form
        for name in STAGES:
            self.query_one(f"#stage-btn-{name}", Button).variant = "primary" if name == stage else "default"
        self.query_one("#stage-desc", Static).update(self._stage_description(stage))
        # Jobs (a job array) only means something for the stages that split their years
        for wid in ("#row-slurm-jobs", "#help-slurm-jobs"):
            self.query_one(wid).display = stage in ARRAY_STAGES
        self._submit_ready = True
        self._populate_slurm()
        self.query_one("#inspect-search").display = stage == "tune"
        self.query_one("#inspect-ensemble").display = stage == "train"
        self.query_one("#inspect-measure").display = stage == "measure"
        self.query_one("#inspect-generic").display = stage not in ("tune", "train", "measure")
        if stage == "tune":
            self._refresh_searches()
        if stage == "train":
            self._refresh_ensembles()
            self._refresh_tuned_searches()
        if stage == "measure":
            self._refresh_measures()
            self._refresh_measure_ensembles()

    def _stage_description(self, stage: str) -> str:
        if stage == "acquire" and self._source() == "davies":
            return ("Read a Davies corpus's own files, which you hold under licence, into a database: its tokens "
                    "(for the vocabulary) or its sentences (for the models)")
        return STAGES[stage][1]

    @on(Button.Pressed, ".stage-button")
    def _stage_button_pressed(self, event: Button.Pressed) -> None:
        stage = str(event.button.id)[len("stage-btn-"):]
        if stage != self.stage:
            self.select_stage(stage)

    def select_stage(self, stage: str) -> None:
        treatment = (self.config.get("corpus") or {}).get("treatment")
        if stage == "acquire" and treatment:
            # Acquire makes the raw database every treatment shares: its settings, log and
            # batch script are the corpus's, beside that database, not this treatment's.
            base = self._current_info(treatment=None)
            if base is not None:
                self._open_corpus(base, stage="acquire")
                self._return_treatment = str(treatment)
                self._refresh_preview()
                self.notify(f"Acquire belongs to the raw corpus, which every treatment shares: showing its "
                            f"settings. Choosing another stage goes back to treatment {treatment}.")
                return
        elif stage != "acquire" and self._return_treatment and not treatment:
            back = self._current_info(treatment=self._return_treatment)
            if back is not None and back.dir.is_dir():
                self._open_corpus(back, stage=stage)
                self._refresh_preview()
                return
        if self._ask_treatment(stage):
            return
        self._show_stage(stage)
        self._refresh_preview()

    def on_mount(self) -> None:
        self.query_one("#corpus-block").border_title = "Corpus"
        if releases.can_update():
            self._check_release()
        if self._startup_notice:
            self.notify(self._startup_notice[0], severity=self._startup_notice[1], timeout=30)
        self._show_stage(self.stage)
        self.query_one(f"#stage-btn-{self.stage}", Button).focus()   # initial focus on the lit button
        jobs = self.query_one("#jobs", DataTable)
        jobs.add_columns("Job", "Name", "State", "Elapsed", "Limit", "Nodes", "Reason")
        jobs.cursor_type = "row"
        runs = self.query_one("#runs", DataTable)
        self._run_columns = runs.add_columns("Run", "State", "Done", "Records", "Rate", "Elapsed", "Job")
        runs.cursor_type = "row"
        self.query_one("#inspect-table", DataTable).add_columns("Key", "Value")
        self.query_one("#inspect-table", DataTable).cursor_type = "row"
        self.query_one("#search-table", DataTable).cursor_type = "row"
        self.query_one("#search-years", DataTable).cursor_type = "none"
        self._inspect_dir: Optional[Path] = None
        self._search: Optional[Dict[str, Any]] = None
        self._ensemble: Optional[Dict[str, Any]] = None
        self._ensemble_at = 0.0
        self._measure: Optional[Dict[str, Any]] = None
        self._measure_at = 0.0
        self._search_sort: Tuple[Optional[str], bool] = (None, False)
        self.selected_run: Optional[Path] = None
        self._log_shown: Optional[tuple] = None
        self.queued_jobs: Optional[set] = None
        self._bar_ready = True
        if self._needs_treatment(self.stage):    # opened on a later stage of a raw corpus: that is Acquire's
            self._show_stage("acquire")
        elif self.stage == "acquire" and (self.config.get("corpus") or {}).get("treatment"):
            self._show_stage("prepare")           # a treatment's file opened on Acquire, which is the corpus's
        self._refresh_corpus_list()
        self._refresh_preview()
        self.refresh_jobs()
        self.set_interval(5, self.refresh_jobs)
        if not self.bridge or not self.bridge.available():
            self.query_one("#submit-status", Static).update(self._no_slurm_note())

    def _no_slurm_note(self) -> str:
        """Why 'Submit' is unavailable, so the fix is clear from the note alone."""
        if os.environ.get("APPTAINER_CONTAINER") or os.environ.get("SINGULARITY_CONTAINER"):
            why = ("this UI is running inside the image without the host helper. Start it with the "
                   "lexichron-ui command; if you meant a development install, 'which lexichron' is "
                   "naming the image launcher instead of your environment's command")
        elif self.bridge is None:
            why = "sbatch is not on this machine's PATH and LEXICHRON_BRIDGE_DIR is not set"
        else:
            why = f"the host helper in {getattr(self.bridge, 'dir', '?')} is not running"
        return (f"No Slurm here: {why}. 'Submit' and the job table need it; "
                "'Write batch script' still works.")

    # -- form -> config -----------------------------------------------------------
    def _slurm_form(self) -> Dict[str, Any]:
        """The Submit tab's values as typed (invalid ones raise ConfigError)."""
        vals: Dict[str, Any] = {}
        for f in SLURM_FIELDS.fields:
            try:
                v = _from_widget(f, self.query_one(f"#f-slurm-{f.name}").value)
            except ValueError:
                raise ConfigError(f"{f.title}: not a valid {f.kind}")
            if v is not None:
                vals[f.name] = v
        return vals

    def _slurm_resolved(self) -> Dict[str, Any]:
        """The Slurm settings a job of the current stage would get, from the
        saved settings and the user's defaults (not the form)."""
        return resolve_slurm(self.stage, self.config.get("slurm"), **self._slurm_kind())[0]

    def _collect(self) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {}
        for sec in self.sections:
            vals: Dict[str, Any] = {}
            if sec.name == "slurm":
                # the Submit tab's values become the stage's own block; the
                # account and partition stay out while they match the user's defaults
                layered = stage_override(self.config.get("slurm"), self.stage, self._slurm_form())
                if layered:
                    cfg["slurm"] = layered
                continue
            if sec.name in ("acquire", DAVIES_ACQUIRE) and \
                    sec.name != self._form_of("acquire", self._source(cfg)):
                continue                                       # the Acquire form of the other kind of corpus
            # What a save writes. The stage being edited: every setting its
            # form shows, defaults included, so the file says what will run
            # and a later change of a default cannot alter it unseen. (Only
            # non-default values used to be written, and a file checked by
            # eye looked as if vector size and epochs had not been saved.)
            # Advanced settings, and the other stages, keep the old rule: a
            # value is written when it differs from the default or the file
            # already had it, so a stage written in full stays in full.
            editing = sec.name == self.stage or (self.stage == "acquire" and sec.name in ("acquire", DAVIES_ACQUIRE))
            had = self.config.get(_yaml_section(sec.name)) or {}
            for f in sec.fields:
                w = self.query_one(f"#f-{sec.name}-{f.name}")
                if f.kind in ("keeplist", "multigrams", "wordlist"):   # a list, written when it has entries
                    if w.value:
                        vals[f.name] = w.value
                    continue
                try:
                    if f.kind == "range":
                        v = _range_from_widgets(w.value, self.query_one(f"#f-{sec.name}-{f.name}-end").value,
                                                f"{_yaml_section(sec.name).capitalize()}, {f.title}")
                    else:
                        v = _from_widget(f, w.value)
                except ConfigError:
                    raise
                except ValueError:
                    raise ConfigError(f"{f.title}: not a valid {f.kind}")
                if v is None:
                    continue
                if v == f.default and not f.required and not (editing and not f.advanced) and f.name not in had:
                    continue
                vals[f.name] = v
            if sec.name == "corpus":
                # A Davies corpus is named and is its tokens or its sentences; it has no
                # release or n-gram size (the form's fields for those are fixed or left
                # over from another corpus). An n-gram corpus has no unit.
                if str(vals.get("source") or "").lower() == "davies":
                    for key in ("release", "ngram_size", "archive_path_stub"):
                        vals.pop(key, None)
                else:
                    vals.pop("unit", None)
            if vals:
                cfg[_yaml_section(sec.name)] = vals
        if (cfg.get("corpus") or {}).get("treatment"):
            cfg.pop("acquire", None)        # Acquire's settings are the corpus's, beside the raw database
        return cfg

    def _refresh_preview(self) -> None:
        call = self.query_one("#call", Static)
        status = self.query_one("#status", Static)
        try:
            cfg = self._collect()
            self.config = cfg
        except ConfigError as exc:
            status.update(str(exc))
            return
        self._refresh_inspect_candidates()
        if self._bar_ready:
            if self._corpus_dir(cfg) != self._listed_dir:
                self._refresh_corpus_list()
            self._refresh_corpus_state()
        dest = self.project_path
        self.query_one("#dest", Static).update(
            f"Settings file: {dest if dest else '(' + self._identity_hint() + ')'}"
            + ("  (reopened from last time)" if self.reopened else ""))
        self._refresh_command_line(dest)
        try:
            kwargs = build_call(self.func, {k: v for k, v in cfg.items() if k in ("corpus", self.stage)},
                                self.stage)
        except ConfigError as exc:
            call.update("(fill in the required settings)")
            status.update(self._friendly(str(exc)))
            return
        call.update(_format_call(self.func, kwargs))
        status.update("")
        self._refresh_memory_line()
        if self.stage == "tune":
            self._refresh_grid_summary(kwargs)
        if self.stage == "train":
            self._refresh_train_summary(kwargs)
        if self.stage == "measure":
            self._refresh_measure_summary(kwargs)
        if self.stage == "prepare":
            self._refresh_prepare_defaults()

    def _refresh_prepare_defaults(self) -> None:
        """Show the Prepare form for the corpus at hand. Single tokens
        (1-grams, a Davies corpus's tokens) are prepared into the
        vocabulary: the frequency rule applies, and there are no sequences
        to combine and no vocabulary to hold them to. Text (longer n-grams,
        sentences) is the other way round, and takes its list of tokens
        kept as written from the vocabulary it is held to. The settings
        that do nothing for the corpus in view are not shown; a list the
        settings file holds all the same stays in view."""
        corpus = self.config.get("corpus") or {}
        if self._source() == "davies":
            tokens: Optional[bool] = str(corpus.get("unit") or "sentences") == "tokens"
        else:
            try:
                tokens = int(corpus["ngram_size"]) == 1
            except (KeyError, TypeError, ValueError):
                tokens = None                               # no corpus chosen yet
        try:
            self.query_one("#f-prepare-pivot", Select).prompt = "(default)" if tokens is None else \
                f"(default: {'no' if tokens else 'yes'})"
            self.query_one("#f-prepare-min_context_tokens", Input).placeholder = \
                "(number, optional)" if tokens is None else f"(default: {1 if tokens else 2})"
        except Exception:
            pass
        prep = self.config.get("prepare") or {}
        own_vocabulary = bool(prep.get("vocabulary")) or bool(prep.get("no_vocabulary"))
        hidden = {"combine": tokens is True and not prep.get("combine"),
                  "vocabulary": tokens is True,                  # refused for single tokens: they make one
                  "no_vocabulary": tokens is True,
                  "vocabulary_size": tokens is False,
                  "vocabulary_year_range": tokens is False}
        try:
            for key, off in hidden.items():
                self.query_one(f"#row-prepare-{key}").set_class(off, "not-applicable")
                for helpline in self.query(f"#help-prepare-{key}"):
                    helpline.set_class(off, "not-applicable")
            # the list is the vocabulary's: text held to this treatment's 1-grams has none of its own
            self.query_one("#group-prepare-keep").set_class(
                tokens is False and not own_vocabulary and not prep.get("keep"), "not-applicable")
        except Exception:
            pass

    def _refresh_measure_summary(self, kwargs: Dict[str, Any]) -> None:
        """Under the measure form: what would be measured, in one line."""
        widget = self.query_one("#measure-summary", Static)
        kind = str(kwargs.get("kind") or "projection")
        words = list(kwargs.get("words") or [])
        n_words = len(words) + (1 if kwargs.get("words_file") else 0)
        parts = [f"Measure: {kind} of {len(words)} word{'s' if len(words) != 1 else ''}"
                 + (" plus a file" if kwargs.get("words_file") else "")]
        if kind == "projection":
            pos, neg = list(kwargs.get("positive") or []), list(kwargs.get("negative") or [])
            parts.append(f"axis from {len(neg)} negative to {len(pos)} positive pole words"
                         + (" plus a file" if kwargs.get("poles_file") else ""))
        elif kind == "similarity":
            parts.append(f"against {len(list(kwargs.get('target') or []))} target words")
        ens = kwargs.get("ensemble")
        parts.append(f"on ensemble '{ens}'" if ens else "on an ensemble still to choose")
        if not n_words:
            parts.append("no words yet")
        widget.update("; ".join(parts))

    def _ensemble_options(self, saved: Any) -> Tuple[List[Tuple[str, str]], Any]:
        """The Ensemble list: this corpus's ensembles, newest first, by name.
        The saved value is kept even when it is not among them (a directory
        elsewhere, or an ensemble not trained yet), shown as written and
        marked, so opening and saving a settings file never changes it."""
        try:
            corpus_dir = self._corpus_dir(self.config)
        except Exception:                       # pragma: no cover - during compose
            corpus_dir = None
        names = [name for name, _ in ensembles(str(corpus_dir) if corpus_dir else None)]
        opts = [(name, name) for name in names]
        val = str(saved).strip() if saved not in (None, "") else None
        if val is not None and val not in names:
            opts.append((f"{val} (not found in this corpus)", val))
        return opts, (val if val is not None else Select.NULL)

    def _refresh_measure_ensembles(self) -> None:
        """Bring the Ensemble list up to date with what is on disk, keeping
        the chosen value."""
        try:
            w = self.query_one("#f-measure-ensemble", Select)
        except Exception:
            return
        current = w.value if w.value is not Select.NULL else (self.config.get("measure") or {}).get("ensemble")
        opts, val = self._ensemble_options(current)
        was = self._populating
        self._populating = True
        try:
            w.set_options(opts)
            w.value = val
        finally:
            self._populating = was

    @staticmethod
    def _recorded_bin_size(kwargs: Dict[str, Any]) -> int:
        """The year bins of the database tune and train would read, from its
        provenance record (a file read, no database scan); 1 when unknown."""
        try:
            from lexichron.corpora import training_layout
            from lexichron.training.corpus import recorded_bin_size
            n = kwargs.get("ngram_size")
            layout = training_layout(kwargs["db_path_stub"], int(n) if n else None, kwargs.get("repo_release_id"),
                                     kwargs["repo_corpus_id"], kwargs.get("source") or "ngrams",
                                     str(kwargs.get("unit") or "sentences"), kwargs.get("treatment"))
            return recorded_bin_size(str(layout.training_db)) or 1
        except Exception:
            return 1

    def _refresh_grid_summary(self, kwargs: Dict[str, Any]) -> None:
        """Under the tune form: what the grid amounts to, and whether the
        parallelism fits the job's CPUs."""
        from lexichron.stages.tune import sample_years_in
        widget = self.query_one("#grid-summary", Static)
        try:
            grid = HyperGrid.from_settings(kwargs)
            years = kwargs.get("sample_years") or sample_years_in(tuple(kwargs.get("years", (1968, 2019))),
                                                                 int(kwargs.get("year_pairs", 4)),
                                                                 self._recorded_bin_size(kwargs))
            per = int(kwargs.get("seeds", 2)) + (2 if kwargs.get("split_half", True) else 0)
            models = len(grid) * len(years) * per
            cpus = int(self._slurm_resolved().get("cpus") or kwargs.get("workers") or os.cpu_count() or 1)
            threads = max(1, int(kwargs.get("workers_per_model", 4)))
            at_once = max(1, cpus // threads)
            text = (f"Grid: {grid.describe()}\n"
                    f"x {len(years)} years ({', '.join(str(y) for y in years)}) x {per} models each "
                    f"({kwargs.get('seeds', 2)} seed{'s' if int(kwargs.get('seeds', 2)) != 1 else ''}"
                    f"{' + 2 halves' if kwargs.get('split_half', True) else ''}) = {models} models; "
                    f"{at_once} at a time x {threads} threads on {cpus} CPUs")
            if cpus % threads:
                text += f"  (CPUs are not a multiple of the threads per model; {cpus - at_once * threads} idle)"
            text += self._tune_array_note(models, cpus, threads)
        except (ValueError, TypeError) as exc:
            text = f"Grid: {exc}"
        widget.update(text)

    def _refresh_train_summary(self, kwargs: Dict[str, Any]) -> None:
        """Under the train form: the ensemble's size (every year of the study
        is assumed to have data), the parallelism, and the split over jobs."""
        widget = self.query_one("#train-summary", Static)
        try:
            first, last = (int(v) for v in kwargs.get("years", (1968, 2019)))
            years = list(range(first, last + 1))
            corpora = int(kwargs.get("corpus_replicates", 20)) if kwargs.get("resampling", "poisson") != "none" else 1
            seeds = int(kwargs.get("seeds_per_corpus", 2))
            per_year = corpora * seeds
            cpus = int(self._slurm_resolved().get("cpus") or kwargs.get("workers") or os.cpu_count() or 1)
            threads = max(1, int(kwargs.get("workers_per_model", 4)))
            at_once = max(1, cpus // threads)
            text = (f"Ensemble: {len(years)} years ({first}-{last}) x {corpora} corpus x {seeds} seed replicates "
                    f"= {per_year} models per year, {len(years) * per_year} in all; "
                    f"{at_once} at a time x {threads} threads on {cpus} CPUs")
            text += self._train_array_note(len(years) * corpora, seeds, cpus, threads)
        except (ValueError, TypeError) as exc:
            text = f"Ensemble: {exc}"
        widget.update(text)

    def _refresh_tuned_searches(self) -> None:
        """The searches a train run can take its cell from."""
        corpus_dir = self._corpus_dir(self.config)
        found = searches(str(corpus_dir) if corpus_dir else None)
        sel = self.query_one("#tuned-search", Select)
        current = sel.value if sel.value is not Select.NULL else None
        sel.set_options(found)
        if found and not any(path == current for _, path in found):
            sel.value = found[0][1]

    @on(Button.Pressed, "#tuned-cell")
    def _tuned_cell_pressed(self) -> None:
        """Copy a search's suggested cell into the train form's six fields."""
        sel = self.query_one("#tuned-search", Select)
        if sel.value is Select.NULL:
            self.notify("No tuning search to take a cell from", severity="warning")
            return
        search = read_search(str(sel.value))
        stem = search.get("best_cell")
        if not stem:
            self.notify(f"{search.get('name')}: no suggested cell yet", severity="warning")
            return
        from lexichron.training.grid import Cell
        cell = Cell.from_stem(stem)
        for key, value in cell.as_dict().items():
            w = self.query_one(f"#f-train-{key}")
            if isinstance(w, Select):
                w.value = str(value)
            else:
                w.value = str(value)
        self.notify(f"Cell {stem} from {search.get('name')} ({search.get('best_rule', '')[:60]}…)")
        self._refresh_preview()

    # -- Inspect tab, train stage: an ensemble's years -----------------------
    def _refresh_ensembles(self) -> None:
        corpus_dir = self._corpus_dir(self.config)
        found = ensembles(str(corpus_dir) if corpus_dir else None)
        sel = self.query_one("#ensemble-name", Select)
        current = sel.value if sel.value is not Select.NULL else None
        sel.set_options(found)
        wanted = (self.config.get("train") or {}).get("name")
        choice = next((path for name, path in found if name == wanted), None) or \
            (current if any(path == current for _, path in found) else None) or (found[0][1] if found else None)
        if choice is None:
            self._show_ensemble(None)
            return
        if sel.value != choice:
            sel.value = choice
        else:
            self._load_ensemble(choice)

    @on(Select.Changed, "#ensemble-name")
    def _ensemble_chosen(self, event: Select.Changed) -> None:
        if event.value is not Select.NULL:
            self._load_ensemble(str(event.value))

    @on(Button.Pressed, "#ensemble-reload")
    def _ensemble_reload_pressed(self) -> None:
        self._refresh_ensembles()

    @on(Select.Changed, "#ensemble-view")
    def _ensemble_view_changed(self) -> None:
        if self._ensemble is not None:
            self._show_ensemble(self._ensemble)

    @work(thread=True, group="ensemble", exclusive=True)
    def _load_ensemble(self, path: str) -> None:
        self._ensemble_at = time.monotonic()
        ens = read_ensemble(path)
        self.call_from_thread(self._show_ensemble, ens)

    ENSEMBLE_EVERY_S = 30.0      # while a train run is going, its year records are reread this often

    def _follow_running_ensemble(self, docs: List[tuple]) -> None:
        """A train run rewrites year records as years complete: reread the
        shown ensemble now and then while one is running."""
        if self.stage != "train" or not self._ensemble or self._ensemble.get("error"):
            return
        running = any(doc and doc.get("stage") == "train" and doc.get("state") == "running" for _, doc in docs)
        if running and time.monotonic() - self._ensemble_at >= self.ENSEMBLE_EVERY_S:
            self._load_ensemble(self._ensemble["path"])

    def _show_ensemble(self, ens: Optional[Dict[str, Any]]) -> None:
        self._ensemble = ens
        table = self.query_one("#ensemble-table", DataTable)
        table.clear(columns=True)
        empty = self.query_one("#ensemble-empty", Static)
        has = ens is not None and not ens.get("error")
        for wid in ("#ensemble-meters", "#ensemble-table", "#ensemble-note", "#ensemble-legend"):
            self.query_one(wid).display = has
        if not has:
            empty.update(ens["error"] if ens else
                         "No model ensemble in this corpus directory yet: run the train stage, and its years "
                         "appear here as they finish.")
            empty.display = True
            return
        empty.display = False
        view = self.query_one("#ensemble-view", Select).value
        view = str(view) if view is not Select.NULL else "all"
        self.query_one("#ensemble-meters", Meters).show([("", ensemble_overview(ens)), ensemble_profile(ens, view)])
        headings, rows = ensemble_table(ens, view)
        for h in headings:
            table.add_column(h, key=h)
        widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headings)]
        for row in rows:
            table.add_row(*[Text(_aligned(v, widths[i])) for i, v in enumerate(row)], key=row[0])
        note = "" if rows else "(no year finished yet)"
        if ens.get("provenance"):
            note = (note + "\n" if note else "") + "\n".join(format_provenance(ens["provenance"])[:1])
        self.query_one("#ensemble-note", Static).update(note)

    # -- Inspect tab, measure stage: a measure's years x words ---------------
    def _refresh_measures(self) -> None:
        corpus_dir = self._corpus_dir(self.config)
        found = measures(str(corpus_dir) if corpus_dir else None)
        sel = self.query_one("#measure-name", Select)
        current = sel.value if sel.value is not Select.NULL else None
        sel.set_options(found)
        cfg = self.config.get("measure") or {}
        wanted = f"{cfg.get('ensemble')} / {cfg.get('name')}" if cfg.get("ensemble") and cfg.get("name") else None
        choice = next((path for label, path in found if label == wanted), None) or \
            (current if any(path == current for _, path in found) else None) or (found[0][1] if found else None)
        if choice is None:
            self._show_measure(None)
            return
        if sel.value != choice:
            sel.value = choice
        else:
            self._load_measure(choice)

    @on(Select.Changed, "#measure-name")
    def _measure_chosen(self, event: Select.Changed) -> None:
        if event.value is not Select.NULL:
            self._load_measure(str(event.value))

    @on(Button.Pressed, "#measure-reload")
    def _measure_reload_pressed(self) -> None:
        self._refresh_measures()

    @on(Select.Changed, "#measure-view")
    def _measure_view_changed(self) -> None:
        if self._measure is not None:
            self._show_measure(self._measure)

    @work(thread=True, group="measure", exclusive=True)
    def _load_measure(self, path: str) -> None:
        self._measure_at = time.monotonic()
        m = read_measure(path)
        self.call_from_thread(self._show_measure, m)

    def _follow_running_measure(self, docs: List[tuple]) -> None:
        """A measure run writes a year record per year: reread the shown
        measure now and then while one is running."""
        if self.stage != "measure" or not self._measure or self._measure.get("error"):
            return
        running = any(doc and doc.get("stage") == "measure" and doc.get("state") == "running" for _, doc in docs)
        if running and time.monotonic() - self._measure_at >= self.ENSEMBLE_EVERY_S:
            self._load_measure(self._measure["path"])

    def _show_measure(self, m: Optional[Dict[str, Any]]) -> None:
        self._measure = m
        table = self.query_one("#measure-table", DataTable)
        table.clear(columns=True)
        empty = self.query_one("#measure-empty", Static)
        has = m is not None and not m.get("error")
        for wid in ("#measure-meters", "#measure-table", "#measure-note", "#measure-legend"):
            self.query_one(wid).display = has
        if not has:
            empty.update(m["error"] if m else
                         "No measure of this corpus's ensembles yet: run the measure stage, and its years appear "
                         "here as they are written.")
            empty.display = True
            return
        empty.display = False
        view = self.query_one("#measure-view", Select).value
        view = str(view) if view is not Select.NULL else "mean"
        self.query_one("#measure-meters", Meters).show([("", measure_overview(m)), measure_profile(m)])
        headings, rows = measure_table(m, view)
        for h in headings:
            table.add_column(h, key=h)
        widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headings)]
        for row in rows:
            table.add_row(*[Text(_aligned(v, widths[i])) for i, v in enumerate(row)], key=row[0])
        note = "" if rows else "(no year measured yet)"
        if m.get("years_pending") and rows:
            pend = m["years_pending"]
            # Only that the years have no record is known here: a run may be on its way to them,
            # or their models may still be training. (It used to say the models were not trained.)
            note = f"Not measured yet: {', '.join(str(y) for y in pend[:12])}" + \
                (f" and {len(pend) - 12} more" if len(pend) > 12 else "") + \
                ". A run in progress fills them in as it reaches them; otherwise run Measure again in resume mode."
        if m.get("provenance"):
            note = (note + "\n" if note else "") + "\n".join(format_provenance(m["provenance"])[:1])
        self.query_one("#measure-note", Static).update(note)

    def _tune_array_note(self, models: int, cpus: int, threads: int) -> str:
        """How the Submit tab's Jobs setting would split a search: by model."""
        jobs = array_size(self.stage, self._slurm_resolved())
        if jobs <= 1:
            return ""
        each = -(-models // jobs)
        note = f"\nSplit over {jobs} jobs (Submit: Jobs): " + (
            "one model to a job" if jobs >= models else f"the models are shared out by cost, about {each} to a job")
        if jobs > models:
            note += f"; only {models} of the {jobs} would have a model to train"
        if each * threads < cpus:
            note += (f". A job's models share all its {cpus} CPUs; {each * threads} "
                     f"({each} x {threads} threads) would do")
        return note

    def _train_array_note(self, resamples: int, seeds: int, cpus: int, threads: int) -> str:
        """How the Submit tab's Jobs setting would split an ensemble: by corpus resample."""
        jobs = array_size(self.stage, self._slurm_resolved())
        if jobs <= 1:
            return ""
        each = -(-resamples // jobs)
        note = (f"\nSplit over {jobs} jobs (Submit: Jobs): each takes "
                + (f"one corpus resample and its {seeds} model{'s' if seeds != 1 else ''}" if jobs >= resamples
                   else f"up to {each} of the {resamples} corpus resamples, {each * seeds} models"))
        if jobs > resamples:
            note += f"; only {resamples} of the {jobs} would have one to do"
        if each * seeds * threads < cpus:
            note += (f". A job's models share all its {cpus} CPUs; {each * seeds * threads} "
                     f"({each * seeds} x {threads} threads) would do")
        return note

    def _array_note(self, years: List[int], models_per_year: int) -> str:
        """How the Submit tab's Jobs setting would split the years."""
        from lexichron.arrays import ArrayTask, task_share
        jobs = array_size(self.stage, self._slurm_resolved())
        if jobs <= 1:
            return ""
        shares = [task_share(years, ArrayTask(i, jobs)) for i in range(jobs)]
        busy = [s for s in shares if s]
        most = max(len(s) for s in shares)
        note = (f"\nSplit over {jobs} jobs (Submit: Jobs): each takes every {jobs}th year, "
                f"up to {most} year{'s' if most != 1 else ''} and {most * models_per_year} models")
        if len(busy) < jobs:
            note += f"; only {len(busy)} of the {jobs} would have a year to do (there are {len(years)})"
        return note

    def _friendly(self, message: str) -> str:
        """Replace ``section.key`` names in a config error with the form's labels."""
        for sec in self.sections:
            for f in sec.fields:
                message = message.replace(f"{sec.name}.{f.name}", f.title)
        return message

    @on(Input.Changed)
    @on(Select.Changed)
    @on(Switch.Changed)
    @on(ToggleRow.Changed)
    @on(MultigramField.Changed)
    @on(KeepListField.Changed)
    def _on_any_change(self, _event) -> None:
        if not self._populating:
            self._refresh_preview()

    # -- the corpus bar -------------------------------------------------------------
    def _current_info(self, **override) -> Optional[CorpusInfo]:
        """The corpus the settings describe; ``treatment=`` asks for another
        treatment of it (None: the corpus's own entry)."""
        c = dict(self.config.get("corpus") or {}, **override)
        n = c.get("ngram_size") or (self.config.get(self.stage) or {}).get("ngram_size")
        try:
            if self._source() == "davies":
                if not (c.get("db_path_stub") and c.get("name")):
                    return None
                return corpus_info(str(c["db_path_stub"]), None, str(c["name"]), None, source="davies",
                                   unit=str(c.get("unit") or "sentences"), treatment=c.get("treatment"))
            if not (c.get("db_path_stub") and c.get("release") and c.get("name") and n):
                return None
            return corpus_info(str(c["db_path_stub"]), str(c["release"]), str(c["name"]), int(n),
                               treatment=c.get("treatment"))
        except (OSError, ValueError):
            return None

    def _refresh_corpus_list(self) -> None:
        """The corpora under the directory on the bar as the picker's four
        dropdowns, the current one chosen in each. A dropdown lists what
        exists given the ones to its left; a part with a single value is
        shown as text, and a Davies corpus has no release."""
        root_text = self.query_one("#corpus-root", Input).value.strip()
        families: Dict[Tuple[str, str, str, str], Dict[str, CorpusInfo]] = {}

        def add(info: CorpusInfo) -> None:
            families.setdefault(corpus_family(info), {})[info.treatment or PICK_RAW] = info

        for info in (scan_corpora(root_text) if root_text else []):
            # a directory named like another release is not a corpus the form can hold
            if info.source != "ngrams" or info.release in CHOICES["release"]:
                add(info)
        current = self._current_info()
        if current is not None and (current.treatment or PICK_RAW) not in families.get(corpus_family(current), {}):
            add(current)                         # a new corpus, or one under another directory
        for key, entries in families.items():    # a treatment's corpus is listed with it
            if PICK_RAW not in entries:
                one = next(iter(entries.values()))
                try:
                    entries[PICK_RAW] = corpus_info(one.root, one.release or None, one.name,
                                                    one.ngram_size if one.source == "ngrams" else None,
                                                    source=one.source, unit=one.unit)
                except (OSError, ValueError):
                    pass
        self._families = families

        fam = corpus_family(current) if current is not None else None
        corpora = sorted({(k[0], k[1]) for k in families})
        releases = sorted({k[2] for k in families if fam and k[:2] == fam[:2] and k[2]})
        sizes = sorted({k[3] for k in families if fam and k[:3] == fam[:3]},
                       key=lambda v: (0, int(v)) if v.isdigit() else (1, len(v)))    # tokens before sentences
        entries = families.get(fam, {}) if fam else {}
        base = entries.get(PICK_RAW)
        treatments: List[Tuple[str, str]] = []
        if base is not None:
            if has_own_output(base):             # prepared before treatments, or without one from the command line
                treatments.append((f"(unnamed) · {short_state(base)}", PICK_RAW))
            else:
                treatments.append(("raw corpus" if base.database else "raw corpus · nothing acquired yet", PICK_RAW))
            treatments += [(f"{t} · {short_state(i)}", t) for t, i in sorted(entries.items()) if t != PICK_RAW]
            if base.database:
                treatments.append(("New treatment…", PICK_NEW))
        self._fill_pick("corpus", [(self._corpus_label(src, name), f"{src}:{name}") for src, name in corpora],
                        f"{fam[0]}:{fam[1]}" if fam else None)
        self._fill_pick("release", [(r, r) for r in releases], fam[2] if fam else None)
        self._fill_pick("size", [(f"{v}-grams" if v.isdigit() else v, v) for v in sizes], fam[3] if fam else None)
        self._fill_pick("treatment", treatments, (current.treatment or PICK_RAW) if current is not None else None,
                        always_dropdown=True)
        self._listed_dir = self._corpus_dir(self.config)
        try:
            root_dir = Path(expand_directory(root_text)) if root_text else None
        except ConfigError:
            root_dir = None
        if root_dir is not None and root_dir.is_dir():
            remember_root(root_dir)

    @staticmethod
    def _corpus_label(source: str, name: str) -> str:
        if source != "davies":
            return name
        from lexichron.davies.formats import FORMATS
        fmt = FORMATS.get(name)
        return f"{fmt.label if fmt else name} · Davies"

    def _fill_pick(self, part: str, options: List[Tuple[str, str]], value: Optional[str],
                   always_dropdown: bool = False) -> None:
        """One of the picker's dropdowns: its options and its value. With a
        single value there is nothing to choose, and it is shown as text."""
        sel = self.query_one(f"#pick-{part}", Select)
        text = self.query_one(f"#pick-{part}-text", Static)
        as_text = len(options) == 1 and not always_dropdown
        sel.set_options(options)
        if value is not None and any(v == value for _, v in options):
            sel.value = value
        sel.display = not as_text and (bool(options) or part == "corpus")
        text.display = as_text
        text.update(options[0][0] if as_text else "")

    def _needs_treatment(self, stage: str, info: Optional[CorpusInfo] = None) -> bool:
        """Whether ``stage`` cannot work on the corpus in view because it is
        the raw corpus: in the UI every stage after Acquire works on a named
        treatment. A corpus prepared without one (before treatments, or from
        the command line) is left as it is, and so is one with nothing
        acquired: there is no raw corpus to treat yet, and its settings for
        the later stages can still be looked at."""
        info = info or self._current_info()
        return (stage != "acquire" and info is not None and info.database and not info.treatment
                and not has_own_output(info))

    def _ask_treatment(self, stage: str) -> bool:
        """Ask which treatment ``stage`` is to work on when the raw corpus
        is in view; True when it asked (the stage waits for the answer)."""
        base = self._current_info()
        if not self._needs_treatment(stage, base):
            return False
        names = list(base.treatments)
        suggest = self._carry_treatment if self._carry_treatment and self._carry_treatment not in names else ""
        self.push_screen(NewTreatment(base.label.replace(" · raw corpus", ""), names, None,
                                      self._vocabulary_first(base), for_stage=stage, suggest=suggest or ""),
                         lambda name: self._enter_treatment(name, stage) if name else None)
        return True

    def _enter_treatment(self, name: str, stage: str) -> None:
        """Open treatment ``name`` of the corpus in view on ``stage`` (or on
        Prepare when it has not got that far), creating it if it is new."""
        info = self._current_info(treatment=name)
        if info is None:
            return
        if not info.dir.is_dir():
            self._start_new_treatment(name)
            return
        self._open_corpus(info, stage=stage)
        self._refresh_preview()

    @staticmethod
    def _vocabulary_first(base: CorpusInfo) -> str:
        if base.source == "davies" and base.unit != "tokens" or base.source == "ngrams" and base.ngram_size > 1:
            what = "tokens" if base.source == "davies" else "1-grams"
            return (f" Its n-grams are held to the vocabulary of the same treatment of the {what}: "
                    f"make that one first, under the same name.")
        return ""

    def _refresh_corpus_state(self) -> None:
        """The corpus bar's notice, the corpus line on the form, and which
        stage buttons are live: a stage needs what the one before it made."""
        info = self._current_info()
        line = f"Corpus: {info.label}  ({info.dir})" if info else "Corpus: none chosen (use the corpus bar above)"
        self.query_one("#corpus-block").border_subtitle = corpus_notice(info, self._needs_treatment("prepare", info))
        self.query_one("#corpus-line", Static).update(line)
        pre = stage_prerequisites(info)
        if self._needs_treatment("prepare", info):
            # the raw corpus: the later stages are a treatment's, and pressing one asks which
            ask = ("works on a treatment of this corpus: asks which" if info.treatments else
                   "works on a treatment of this corpus: asks for a name")
            pre = {name: (None if name == "acquire" or name == "prepare" or info.treatments else why)
                   for name, why in pre.items()}
            tips = {name: ask for name in pre if name != "acquire" and not pre[name]}
        else:
            tips = {}
        for name, (_, desc) in STAGES.items():
            btn = self.query_one(f"#stage-btn-{name}", Button)
            btn.disabled = bool(pre.get(name))
            btn.tooltip = pre.get(name) or (f"{desc}. On the raw corpus it {tips[name]}" if name in tips else desc)

    @on(Input.Changed, "#corpus-root")
    def _corpus_root_changed(self) -> None:
        if self._bar_ready:
            self._refresh_corpus_list()

    @on(Select.Changed, "#pick-corpus")
    def _pick_corpus_changed(self, event: Select.Changed) -> None:
        self._pick_changed("corpus", event.value)

    @on(Select.Changed, "#pick-release")
    def _pick_release_changed(self, event: Select.Changed) -> None:
        self._pick_changed("release", event.value)

    @on(Select.Changed, "#pick-size")
    def _pick_size_changed(self, event: Select.Changed) -> None:
        self._pick_changed("size", event.value)

    def _pick_changed(self, part: str, value: Any) -> None:
        """The user chose another corpus, release or size: open the nearest
        corpus that has it, keeping the other parts where that corpus has
        them, and the treatment in view where it has that too. Filling the
        dropdowns raises the same event with the value already in view,
        which is nothing to do."""
        if value is Select.NULL or not self._bar_ready:
            return
        current = self._current_info()
        now = corpus_family(current) if current is not None else None
        want = {"corpus": f"{now[0]}:{now[1]}" if now else None, "release": now[2] if now else None,
                "size": now[3] if now else None}
        if want[part] == str(value):
            return
        want[part] = str(value)
        source, _, name = str(want["corpus"] or "").partition(":")
        keys = [k for k in self._families if k[:2] == (source, name)]
        if not keys:
            return
        releases = sorted({k[2] for k in keys})
        release = want["release"] if want["release"] in releases else releases[-1]      # else the newest
        sizes = [k[3] for k in keys if k[2] == release]
        size = want["size"] if want["size"] in sizes else sorted(sizes)[0]
        entries = self._families[(source, name, release, size)]
        prefer = current.treatment if current is not None else None
        prefer = prefer or self._return_treatment or self._carry_treatment
        base = entries.get(PICK_RAW)
        names = sorted(t for t in entries if t != PICK_RAW)
        if self.stage == "acquire" and current is not None and not self._return_treatment:
            treatment = None                     # on Acquire the raw corpus is what was in view
        else:
            treatment = default_treatment(names, has_own_output(base), prefer)
        info = entries.get(treatment or PICK_RAW)
        if info is None:
            return
        self._open_corpus(info)
        # the treatment left behind is the name to start with here (its 5-grams after its 1-grams)
        self._carry_treatment = prefer if prefer and not info.treatment else None

    @on(Select.Changed, "#pick-treatment")
    def _pick_treatment_changed(self, event: Select.Changed) -> None:
        if event.value is Select.NULL or not self._bar_ready:
            return
        current = self._current_info()
        if current is None:
            return
        value, now = str(event.value), current.treatment or PICK_RAW
        if value == now:
            return
        if value == PICK_NEW:
            self.query_one("#pick-treatment", Select).value = now      # the dropdown shows what is in view
            self._treatment_new_pressed()
            return
        info = self._families.get(corpus_family(current), {}).get(value)
        if info is not None:
            self._open_corpus(info)

    @work(thread=True, group="release", exclusive=True)
    def _check_release(self) -> None:
        """Ask (at most once a day) whether a newer release exists."""
        release = releases.latest_release()
        if release and releases.is_newer(release.version, __version__):
            self.call_from_thread(self._offer_release, release)

    def _offer_release(self, release: "releases.Release") -> None:
        self._release = release
        button = self.query_one("#update-button", Button)
        button.label = f"Update to {release.version}"
        button.add_class("available")

    @on(Button.Pressed, "#update-button")
    def _update_pressed(self) -> None:
        release = getattr(self, "_release", None)
        if release is None:
            return
        rerun = releases.needs_rerun(release.version, __version__)

        def answered(go: Optional[bool]) -> None:
            if go:
                # The launcher installs the release and opens the UI again: an image cannot replace itself.
                self.exit(return_code=releases.UPDATE_EXIT)

        self.push_screen(Confirm(f"Update to lexichron {release.version}",
                                 releases.describe(release, __version__)
                                 + "\n\nThe UI closes, the new image is downloaded in this terminal (about 4 GB), "
                                   "and the UI opens again. Running and queued jobs keep the image they were "
                                   "written for. Unsaved changes to the form are lost.",
                                 f"Install {release.version} and restart", "Not now",
                                 severity="error" if rerun else "warning"), answered)

    @on(Button.Pressed, "#corpus-new")
    def _corpus_new_pressed(self) -> None:
        root = self.query_one("#corpus-root", Input).value.strip()
        self.push_screen(NewCorpus(root), lambda d: self._start_new_corpus(d) if d else None)

    @on(Button.Pressed, "#lemma-tables")
    def _lemma_tables_pressed(self) -> None:
        """The lemma-table dialog, starting from the corpus that is open: its
        language, a ``lemma_tables`` folder beside the corpora, and its raw
        1-grams for the word counts if they have been acquired."""
        from lexichron.stages.prepare import _CORPUS_LANGUAGE
        root = self.query_one("#corpus-root", Input).value.strip()
        corpus = self.config.get("corpus") or {}
        language, counts = _CORPUS_LANGUAGE.get(str(corpus.get("name"))), ""
        if root and corpus.get("release") and corpus.get("name") and self._source() == "ngrams":
            try:
                raw = corpus_layout(root, 1, str(corpus["release"]), str(corpus["name"])).raw_db
                counts = str(raw) if raw.is_dir() else ""
            except ValueError:
                pass
        form = self.screen                       # the settings form, under the dialog

        def use(table: str) -> None:
            form.query_one("#f-prepare-lemma_table", Input).value = table

        self.push_screen(LemmaTables(str(Path(root) / "lemma_tables") if root else "", language, counts, use))

    def _treatment_new_pressed(self) -> None:
        """New treatment… on the treatment dropdown."""
        base = self._current_info(treatment=None)
        if base is None:
            return
        current = (self.config.get("corpus") or {}).get("treatment")
        self.push_screen(NewTreatment(base.label.replace(" · raw corpus", ""), list(base.treatments),
                                      str(current) if current else None, self._vocabulary_first(base),
                                      suggest=self._carry_treatment or ""),
                         lambda name: self._start_new_treatment(name) if name else None)

    def _start_new_treatment(self, name: str) -> None:
        """Create treatment ``name`` of the corpus in view and open it on
        Prepare, where a treatment begins. Its settings file is written at
        once (that is what makes the treatment exist): a copy of the
        settings in view when those are a treatment's, without Acquire's,
        which are the corpus's."""
        info = self._current_info(treatment=name)
        if info is None:
            return
        if info.dir.is_dir():
            self._open_corpus(info, stage="prepare")
            self._refresh_preview()
            self.notify(f"Treatment {name} exists already; opened it")
            return
        try:
            cfg = self._collect()
        except ConfigError as exc:
            self.notify(f"Fix this first: {exc}", severity="error")
            return
        cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items() if k != "acquire"}
        cfg.setdefault("corpus", {})["treatment"] = name
        self._write_settings(cfg, info.dir / SETTINGS_FILENAME)
        self._open_corpus(self._current_info(treatment=name) or info, stage="prepare")
        self._refresh_preview()
        self.notify(f"New treatment {name}: set its Prepare settings, then Run or Submit")

    def _start_new_corpus(self, ident: Dict[str, Any]) -> None:
        info = corpus_info(ident["db_path_stub"], ident.get("release"), ident["name"], ident.get("ngram_size"),
                           source=ident.get("source", "ngrams"), unit=ident.get("unit", "sentences"))
        root_input = self.query_one("#corpus-root", Input)
        if root_input.value.strip() != ident["db_path_stub"]:
            root_input.value = ident["db_path_stub"]
        existing = info.settings or info.database or info.pivoted
        self._open_corpus(info, stage=None if existing else "acquire")
        if existing:
            self.notify(f"{info.label} exists there already; opened it")
        else:
            self.notify(f"New corpus {info.label}: fill in the Acquire settings, then Run or Submit")

    @staticmethod
    def _read_settings(path: Path) -> Tuple[Dict[str, Any], str]:
        """A settings file's contents, and what to say about it if it holds
        sections this version does not read (a file an older version wrote).
        The file still opens: its corpus and the sections still read are
        shown, and nothing is carried over from the others."""
        unread: List[str] = []
        cfg = load_project(path, unread=unread)
        if not unread:
            return cfg, ""
        names = ", ".join(f"'{n}'" for n in unread)
        return cfg, (f"{path.name} was written by an older lexichron: its section{'s' if len(unread) > 1 else ''} "
                     f"{names} {'are' if len(unread) > 1 else 'is'} not read by {__version__}, and what "
                     f"{'they' if len(unread) > 1 else 'it'} set is not carried over. The rest of the file is shown. "
                     f"Set those settings again on the form (Filter is now Prepare); saving writes the file anew. "
                     f"What changed: {releases.UPGRADING_URL}")

    def _open_corpus(self, info: CorpusInfo, stage: Optional[str] = None) -> None:
        """Make ``info`` the corpus everything acts on: its settings file
        opened if it has one, else a fresh form with its identity filled in."""
        if info.settings:
            try:
                cfg, note = self._read_settings(info.settings)
            except ConfigError as exc:
                self.notify(f"{info.settings}: {exc}", severity="error")
                return
            if note:
                self.notify(note, severity="warning", timeout=20)
            self.explicit_project = info.settings.resolve()
            self._known_settings.add(self.explicit_project)
            remember_settings_path(info.settings)
        else:
            if info.source == "davies":
                cfg = {"corpus": {"source": "davies", "name": info.name, "db_path_stub": str(info.root)}}
                if info.unit != "sentences":
                    cfg["corpus"]["unit"] = info.unit
            else:
                cfg = {"corpus": {"db_path_stub": str(info.root), "release": info.release,
                                  "name": info.name, "ngram_size": info.ngram_size}}
            if info.treatment:
                cfg["corpus"]["treatment"] = info.treatment
            self.explicit_project = None
        self.reopened = False
        self._return_treatment = None
        self._carry_treatment = None
        self.config = cfg
        self.loaded_dir = info.dir
        self._saved_slurm = dict(cfg.get("slurm") or {})
        self._populate_form(cfg)
        pre = stage_prerequisites(info)
        wanted = stage or self.stage
        if self._needs_treatment(wanted, info):
            wanted = "acquire"              # the raw corpus is Acquire's: the rest work on a treatment
        if pre.get(wanted):
            wanted = next(name for name in STAGES if not pre.get(name))
        if info.treatment and wanted == "acquire":
            wanted = "prepare"               # and Acquire is the raw corpus's: a treatment begins at Prepare
        self._show_stage(wanted)
        self._refresh_preview()

    def _populate_form(self, cfg: Dict[str, Any]) -> None:
        """Every field widget from ``cfg`` (the Submit tab from the stage's
        resolved Slurm settings)."""
        self._populating = True
        try:
            for sec in self.sections:
                if sec.name == "slurm":
                    continue
                vals = cfg.get(_yaml_section(sec.name)) or {}
                if sec.name in ("acquire", DAVIES_ACQUIRE) and \
                        sec.name != self._form_of("acquire", self._source(cfg)):
                    vals = {}                                  # the other kind's form: back to its defaults
                for f in sec.fields:
                    self._set_field_widget(sec.name, f, vals.get(f.name, f.default))
        finally:
            self._populating = False
        if getattr(self, "_submit_ready", False):
            self._populate_slurm()

    def _set_field_widget(self, section: str, f: Field, value: Any) -> None:
        wid = f"#f-{section}-{f.name}"
        w = self.query_one(wid)
        if isinstance(w, FixedValue):
            return
        if f.kind == "bool":
            w.value = bool(value)
        elif f.kind == "optbool":
            w.value = Select.NULL if value is None else ("yes" if value else "no")
        elif f.kind == "grid":
            chosen = list(value) if isinstance(value, (list, tuple)) else ([value] if value is not None else [])
            w.set_value(chosen or list(f.default or []))
        elif f.kind == "choice" and f.choices:
            val = str(value) if value is not None else Select.NULL
            opts = [(c, c) for c in f.choices]
            if val is not Select.NULL and val not in f.choices:
                opts.append((val, val))
            w.set_options(opts)
            w.value = val
        elif f.kind == "ensemble":
            opts, val = self._ensemble_options(value)
            w.set_options(opts)
            w.value = val
        elif f.kind == "range":
            lo, hi = ("", "")
            if isinstance(value, (list, tuple)) and len(value) == 2:
                lo, hi = str(value[0]), str(value[1])
            w.value = lo
            self.query_one(f"{wid}-end").value = hi
        elif f.kind in ("multigrams", "keeplist"):
            w.set_value(list(value) if isinstance(value, (list, tuple, set)) else [])
        elif f.kind == "wordlist":
            w.set_value(_word_entries(value))
        else:
            w.value = _to_widget_text(value)

    # -- actions ------------------------------------------------------------------
    def action_save(self) -> None:
        """Save (ctrl+s, the Save button). Asks first when the target is a file
        on disk that this session did not open or write."""
        self._save(lambda path: None)

    def _save(self, then: Callable[[Path], None]) -> None:
        """Write the settings, then run ``then(path)``: at once, or after the
        user agrees to replace a file this session did not open. Invalid
        settings are reported and nothing runs."""
        try:
            if seed_user_defaults(self._slurm_form()):
                self.notify(f"Your Slurm account is now the default for every corpus ({_state_dir() / 'slurm.yaml'})")
            cfg = self._collect()
            self.config = cfg
            path = self._require_project_path()
        except ConfigError as exc:
            self.notify(str(exc), severity="error")
            return
        if path.exists() and path.resolve() not in self._known_settings:
            def answered(go: bool) -> None:
                if go:
                    self._write_settings(cfg, path)
                    then(path)
                else:
                    self.notify("Not saved", severity="warning")
            self.push_screen(ConfirmReplaceSettings(path), answered)
            return
        self._write_settings(cfg, path)
        then(path)

    def _write_settings(self, cfg: Dict[str, Any], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"# lexichron settings file (written by lexichron ui {__version__})\n")
            yaml.safe_dump(cfg, fh, sort_keys=False, default_flow_style=False)
        self._known_settings.add(path.resolve())
        self.explicit_project = path
        self.loaded_dir = self._corpus_dir(cfg)
        self._saved_slurm = dict(cfg.get("slurm") or {})
        remember_settings_path(path)
        self.notify(f"Saved {path}")
        if getattr(self, "_submit_ready", False):
            self._refresh_sources_line()

    @on(Button.Pressed, "#save")
    def _save_pressed(self) -> None:
        self.action_save()

    @on(Button.Pressed, "#run")
    def _run_pressed(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.notify("A run is already in progress", severity="warning")
            return
        if self._ask_treatment(self.stage):
            return
        self._save(lambda path: self._guard_overwrite("run", lambda confirmed: self._start_run(path, confirmed)))

    def _start_run(self, project: Path, assume_yes: bool) -> None:
        self.query_one(TabbedContent).active = "tab-run"
        self._run_stage(self.query_one("#runlog", RichLog), project, assume_yes)

    def _overwrite_risk(self) -> Optional[OverwriteRisk]:
        """What the stage, with the settings as saved, would delete first (see
        lexichron.safeguards); None when nothing on disk is at stake. Settings
        the stage cannot be called with are the CLI's to report."""
        try:
            kwargs = build_call(self.func, {k: v for k, v in self.config.items() if k in ("corpus", self.stage)},
                                self.stage)
            return overwrite_risk(self.stage, kwargs)
        except Exception:
            return None

    def _guard_overwrite(self, action: str, then: Callable[[bool], None]) -> None:
        """Run ``then(confirmed)`` once it is safe to: at once, with False, when
        the settings delete nothing; after the user has confirmed in a dialog,
        with True, when they do (the stage is then run with ``--yes``). Keeping
        the data cancels the action. A job (``action == "job"``) is also held
        for a second question when its memory looks too small for its workers."""
        if action == "job":
            inner = then

            def then(confirmed: bool) -> None:
                self._ask_memory(lambda: inner(confirmed))
        self._size_up_overwrite(action, then)

    def _refresh_command_line(self, dest: Optional[Path]) -> None:
        """What a batch script written now would run the stage with: the
        project's own launcher, the image this UI runs in, or the `lexichron`
        on the job's PATH (a development environment, not the image)."""
        cmd = stage_command(dest or Path(SETTINGS_FILENAME), self.stage)
        if cmd[0] == "apptainer":
            text = f"Jobs run in the image {cmd[2]} with {cmd[0]}, or whichever runtime the job's node has"
        elif cmd[0] == "lexichron":
            text = ("Jobs run the 'lexichron' on the job's PATH (this environment, not the image); "
                    "for the image, start the UI with lexichron-ui.")
        else:
            text = f"Jobs run with {cmd[0]}"
        self.query_one("#submit-command", Static).update(text)

    def _memory_estimate(self) -> Optional[MemoryEstimate]:
        try:
            kwargs = build_call(self.func, {k: v for k, v in self.config.items() if k in ("corpus", self.stage)},
                                self.stage)
            return memory_estimate(self.stage, kwargs, self._slurm_resolved())
        except Exception:
            return None

    def _ask_memory(self, then: Callable[[], None]) -> None:
        est = self._memory_estimate()
        if est is None or est.fits:
            then()
            return
        self.push_screen(ConfirmMemory(est), lambda go: then() if go else None)

    def _refresh_memory_line(self) -> None:
        line = self.query_one("#submit-memory", Static)
        est = self._memory_estimate()
        line.update(est.describe() if est else "")
        line.set_class(bool(est and not est.fits), "over")

    @work(thread=True, exclusive=True, group="guard")
    def _size_up_overwrite(self, action: str, then: Callable[[bool], None]) -> None:
        risk = self._overwrite_risk()               # walks the database directory: off the UI thread
        self.call_from_thread(self._ask_overwrite, risk, action, then)

    def _ask_overwrite(self, risk: Optional[OverwriteRisk], action: str, then: Callable[[bool], None]) -> None:
        if risk is None:
            then(False)
            return

        def answered(confirmed: Optional[bool]) -> None:
            if confirmed:
                then(True)
            else:
                self.notify(f"Kept {risk.path.name}; nothing run", severity="warning")

        self.push_screen(ConfirmOverwrite(risk, action), answered)

    @work(thread=True, exclusive=True, group="run")
    def _run_stage(self, log: RichLog, project: Path, assume_yes: bool = False) -> None:
        cmd = [sys.executable, "-m", "lexichron.cli", self.stage, str(project)] + (["--yes"] if assume_yes else [])
        self.call_from_thread(log.write, "$ " + " ".join(cmd))
        env = dict(os.environ, PYTHONUNBUFFERED="1", TQDM_MININTERVAL="2")
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, env=env)
        assert self.proc.stdout is not None
        buf = ""
        while True:
            ch = self.proc.stdout.read(1)
            if not ch:
                break
            if ch in "\r\n":
                if buf.strip():
                    self.call_from_thread(log.write, buf.rstrip())
                buf = ""
            else:
                buf += ch
        rc = self.proc.wait()
        if buf.strip():
            self.call_from_thread(log.write, buf.rstrip())
        self.call_from_thread(log.write, f"[exit {rc}]")
        self.call_from_thread(self.notify, f"Run finished with exit code {rc}",
                              severity="information" if rc == 0 else "error")
        self.call_from_thread(self.refresh_jobs)

    @on(Button.Pressed, "#stop")
    def _stop_pressed(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.notify("Sent SIGTERM to the running stage", severity="warning")

    def _slurm_cfg(self) -> Dict[str, Any]:
        """What a job of this stage gets, with the Submit tab's values as typed."""
        return resolve_slurm(self.stage, self._collect().get("slurm"), **self._slurm_kind())[0]

    def _populate_slurm(self) -> None:
        """Show the stage's resolved Slurm settings on the Submit tab."""
        values = self._slurm_resolved()
        for f in SLURM_FIELDS.fields:
            w = self.query_one(f"#f-slurm-{f.name}", Input)
            text = _to_widget_text(values.get(f.name))
            if w.value != text:
                w.value = text
        self._refresh_sources_line()
        self._refresh_guidance()

    def _stash_slurm(self) -> None:
        """Keep the Submit tab's values for the stage being left, so coming
        back shows them again (they are saved with the next Save)."""
        try:
            layered = stage_override(self.config.get("slurm"), self.stage, self._slurm_form())
        except ConfigError:
            return
        if layered:
            self.config["slurm"] = layered
        else:
            self.config.pop("slurm", None)

    def _refresh_sources_line(self) -> None:
        """Where each Slurm value comes from, as saved; a value typed since
        is marked as such (it becomes the stage's own on Save)."""
        try:
            form = self._slurm_form()
        except ConfigError as exc:
            self.query_one("#submit-sources", Static).update(str(exc))
            return
        values, sources = resolve_slurm(self.stage, self._saved_slurm, **self._slurm_kind())
        for key, typed in form.items():
            if key == "jobs" and self.stage not in ARRAY_STAGES:
                continue
            if str(typed) != str(values.get(key, "")):
                values[key] = typed
                sources[key] = f"typed here; saved for {self.stage} on Save"
        for key in [k for k in values if k not in form and k in STAGE_KEYS + USER_KEYS]:
            if key == "jobs" and self.stage not in ARRAY_STAGES:
                continue
            values.pop(key)                        # cleared on the form
            sources.pop(key, None)
        self.query_one("#submit-sources", Static).update(describe_sources(values, sources))

    @on(Input.Changed, "#f-slurm-account, #f-slurm-partition, #f-slurm-cpus, #f-slurm-mem, #f-slurm-time, "
                       "#f-slurm-jobs, #f-slurm-job_name")
    def _slurm_field_changed(self) -> None:
        if getattr(self, "_submit_ready", False):
            self._refresh_sources_line()

    @on(Button.Pressed, "#slurm-defaults")
    def _slurm_defaults_pressed(self) -> None:
        """Make the account and partition on the form the user's defaults for
        every corpus; this corpus's file then no longer needs its own copy."""
        try:
            form = self._slurm_form()
        except ConfigError as exc:
            self.notify(str(exc), severity="error")
            return
        if not form.get("account"):
            self.notify("Fill in the account first", severity="warning")
            return
        path = write_user_defaults(form)
        for key in USER_KEYS:
            self._saved_slurm.pop(key, None)
        section = dict(self.config.get("slurm") or {})
        for key in USER_KEYS:
            section.pop(key, None)
        if section:
            self.config["slurm"] = section
        else:
            self.config.pop("slurm", None)
        self._refresh_sources_line()
        self.notify(f"Saved your Slurm defaults to {path}")

    @on(Button.Pressed, "#write-sbatch")
    def _write_sbatch_pressed(self) -> None:
        if self._ask_treatment(self.stage):
            return
        self._save(lambda path: self._guard_overwrite("job", self._write_sbatch))

    def _clear_for_array(self, assume_yes: bool) -> Optional[str]:
        """A restart submitted as a job array cannot delete in the job (every
        task would delete what its siblings are writing), so once the user
        has confirmed the deletion it is done here, now, and the tasks
        resume into the empty directory. Returns a line saying so, or None
        when nothing was deleted."""
        if not assume_yes or array_size(self.stage, self._slurm_cfg()) <= 1:
            return None
        try:
            kwargs = build_call(self.func, {k: v for k, v in self.config.items() if k in ("corpus", self.stage)},
                                self.stage)
        except Exception:
            return None
        target = overwrite_target(self.stage, kwargs)
        if target is None or not target.exists():
            return None
        shutil.rmtree(target)
        return f"Deleted {target} now; the array's {array_size(self.stage, self._slurm_cfg())} tasks resume into it."

    def _write_sbatch(self, assume_yes: bool) -> None:
        try:
            cleared = self._clear_for_array(assume_yes)
            path = write_sbatch(self.project_path, self.stage, self._slurm_cfg(), assume_yes=assume_yes)
        except (ConfigError, OSError) as exc:
            self.query_one("#submit-status", Static).update(f"Could not write script: {exc}")
            return
        self.query_one("#submit-status", Static).update(
            (f"{cleared}\n" if cleared else "") + f"Wrote {path}\nSubmit by hand with:  sbatch {path}")

    @on(Button.Pressed, "#submit")
    def _submit_pressed(self) -> None:
        if self._ask_treatment(self.stage):
            return
        self._save(lambda path: self._guard_overwrite("job", self._submit))

    def _submit(self, assume_yes: bool) -> None:
        status = self.query_one("#submit-status", Static)
        try:
            if not self.bridge:
                raise BridgeUnavailable("no way to run sbatch here (LEXICHRON_BRIDGE_DIR not set and sbatch not on PATH)")
            cleared = self._clear_for_array(assume_yes)
            path = write_sbatch(self.project_path, self.stage, self._slurm_cfg(), assume_yes=assume_yes)
            job_id = self.bridge.sbatch(path)
        except (ConfigError, OSError, BridgeUnavailable, RuntimeError, TimeoutError) as exc:
            status.update(f"Submit failed: {exc}")
            self.notify("Submit failed", severity="error")
            return
        tasks = array_size(self.stage, self._slurm_cfg())
        what = f"job array {job_id} ({tasks} tasks)" if tasks > 1 else f"job {job_id}"
        status.update((f"{cleared}\n" if cleared else "") + f"Submitted {what}  ({path})")
        self.notify(f"Submitted {what}")
        self.query_one(TabbedContent).active = "tab-jobs"
        self.refresh_jobs()

    @on(Button.Pressed, "#refresh-jobs")
    def _refresh_pressed(self) -> None:
        self.refresh_jobs()

    @on(Button.Pressed, "#cancel-job")
    def _cancel_pressed(self) -> None:
        table = self.query_one("#jobs", DataTable)
        if table.cursor_row is None or table.row_count == 0 or not self.bridge:
            return
        job_id = str(table.get_row_at(table.cursor_row)[0])
        try:
            self.bridge.scancel(job_id)
            self.notify(f"Cancelled {job_id}")
        except (BridgeUnavailable, TimeoutError) as exc:
            self.notify(str(exc), severity="error")
        self.refresh_jobs()

    @on(Button.Pressed, "#clear-runs")
    def _clear_runs_pressed(self) -> None:
        """Remove the run directories of runs that are no longer running (done,
        failed, or stopped); a running run's progress file is in use. Every
        such run goes, not only those the table lists: a job array leaves a
        directory per task, thousands of them, and clearing twenty at a
        press was no way to be rid of them. That many take a while on a
        networked file system, so the work is done off the UI thread."""
        if self._clearing_runs:
            return
        self._clearing_runs = True
        self.selected_run = None
        self._clear_runs()

    @work(thread=True, group="clear-runs")
    def _clear_runs(self) -> None:
        import shutil
        removed, failed = 0, []
        try:
            for d in self._run_dirs(limit=None):
                p = read_progress(d / "progress.json")
                if p and self._still_running(p):
                    continue
                try:
                    shutil.rmtree(d)
                    removed += 1
                except OSError as exc:
                    failed.append(f"{d.name}: {exc}")
        finally:
            self._clearing_runs = False
        self.call_from_thread(self._runs_cleared, removed, failed)

    def _runs_cleared(self, removed: int, failed: List[str]) -> None:
        if failed:
            more = f" (and {len(failed) - 1} more)" if len(failed) > 1 else ""
            self.notify(f"Could not remove {failed[0]}{more}", severity="error")
        self.refresh_jobs()
        self.notify(f"Removed {removed} run{'s' if removed != 1 else ''}")

    def _still_running(self, doc: Dict[str, Any]) -> bool:
        """Whether a run may still be going: its record says running (whatever
        the phase label says: a long phase such as training shows its own
        name) and nothing says otherwise. Slurm saying the job has left the
        queue settles it. A run with no job is a local one: ours if its process
        is alive; otherwise it is trusted while its progress file is fresh
        and taken as dead once that goes stale."""
        if doc.get("state", "running") != "running":
            return False
        info = self._summarize(doc)
        if info["state_label"] == "stopped":
            return False
        if doc.get("slurm_job_id"):
            return True
        if self.proc is not None and self.proc.poll() is None:
            return True
        return not info["stale"]

    # -- jobs & runs ----------------------------------------------------------------
    SQUEUE_EVERY_S = 15.0        # Slurm is asked this often; the run files every refresh

    def refresh_jobs(self) -> None:
        """Periodic refresh. All the waiting (Slurm through the bridge, the
        run directories and progress files on a networked filesystem, the
        log tail) happens in a worker thread; the UI thread only paints the
        snapshot, so typing never stalls behind a slow squeue. A refresh
        that is still waiting is left alone rather than joined by another:
        a slow squeue must not be asked again before it has answered."""
        if self._gathering:
            return
        self._gathering = True
        self._gather_status()

    @work(thread=True, group="status")
    def _gather_status(self) -> None:
        try:
            snap = self._collect_status()
        except Exception as exc:                      # pragma: no cover - defensive
            logging.getLogger(__name__).warning("refresh failed: %s", exc)
            snap = {"error": str(exc)}
        finally:
            self._gathering = False
        self.call_from_thread(self._apply_status, snap)

    def _collect_status(self) -> Dict[str, Any]:
        """Everything the Progress tab shows, gathered off the UI thread."""
        import time as _time
        jobs: Optional[List[dict]] = self._status.get("jobs")
        jobs_error = self._status.get("jobs_error", "")
        if self.bridge and self.bridge.available() and \
                _time.monotonic() - self._squeue_at >= self.SQUEUE_EVERY_S:
            try:
                jobs = self.bridge.squeue(user=getpass.getuser())
                jobs_error = ""
            except (BridgeUnavailable, TimeoutError) as exc:
                jobs_error = str(exc)
            self._squeue_at = _time.monotonic()
        dirs = self._run_dirs()
        docs = [(d, read_progress(d / "progress.json")) for d in dirs]
        selected = self.selected_run if self.selected_run in dirs else (dirs[0] if dirs else None)
        sel_doc = next((doc for d, doc in docs if d == selected), None)
        log_lines = tail_lines(sel_doc.get("log_path"), 15) if sel_doc else []
        # what the corpus directory holds now, for the Inspect tab's list: runs add to it
        corpus_dir = self._corpus_dir(self.config)
        try:
            found = candidates(str(corpus_dir) if corpus_dir else None)
        except OSError:
            found = None
        return {"jobs": jobs, "jobs_error": jobs_error, "docs": docs, "selected": selected,
                "log_lines": log_lines, "inspect": (corpus_dir, found)}

    def _apply_status(self, snap: Dict[str, Any]) -> None:
        if "error" in snap:
            try:
                self.query_one("#run-title", Static).update(f"(refresh failed: {snap['error']}; retrying)")
            except Exception:
                pass
            return
        self._status = snap
        corpus_dir, found = snap.get("inspect") or (None, None)
        if found is not None and corpus_dir == self._corpus_dir(self.config):
            self._set_inspect_candidates(corpus_dir, found)
            if self._bar_ready:
                self._refresh_corpus_list()              # the treatments' states in the dropdown,
                self._refresh_corpus_state()             # and the stage buttons: a finished run opens the next stage
        self._follow_running_ensemble(snap["docs"])
        self._follow_running_measure(snap["docs"])
        table = self.query_one("#jobs", DataTable)
        table.clear()
        # Job ids of queued/running jobs, or None when Slurm cannot be asked.
        self.queued_jobs = None
        if snap["jobs"] is not None:
            ours = {str(doc["slurm_job_id"]) for _, doc in snap["docs"] if doc and doc.get("slurm_job_id")}
            rows = sorted(snap["jobs"], key=lambda r: 0 if r["job_id"] in ours else 1)   # lexichron jobs first
            self.queued_jobs = {r["job_id"] for r in rows}
            for row in rows:
                table.add_row(row["job_id"], row["name"], row["state"], row["elapsed"],
                              row["limit"], row["nodes"], row["reason"])
        elif snap["jobs_error"]:
            table.add_row("-", snap["jobs_error"][:40], "", "", "", "", "")
        # The snapshot was gathered for the run selected when the gathering
        # began. A run the user selected since wins: keep it, paint what the
        # snapshot knows about it, and fetch its log tail with the next refresh.
        dirs = [d for d, _ in snap["docs"]]
        if self.selected_run not in dirs:
            self.selected_run = snap["selected"]
        stale = snap["selected"] != self.selected_run
        if stale:
            snap = dict(snap, selected=self.selected_run, log_lines=None)
            self._status = snap
        self._refresh_runs(snap["docs"])
        self._refresh_run_panel(snap)
        if stale:
            self.refresh_jobs()

    def _summarize(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        """summarize() plus what Slurm knows: a 'running' run whose job has
        left the queue is reported as stopped."""
        job = doc.get("slurm_job_id")
        gone = (self.queued_jobs is not None and job is not None
                and str(job) not in self.queued_jobs)
        return summarize(doc, job_gone=gone)

    RUNS_LISTED = 20             # the runs table shows the newest of them: each is read at every refresh

    def _run_dirs(self, limit: Optional[int] = RUNS_LISTED) -> List[Path]:
        """Run directories with a progress file, newest first: the newest
        ``limit``, or all of them with None. Networked file
        systems can answer a stat with ESTALE while a run is replacing its
        progress.json, so every probe treats OSError as 'not there right now'."""
        proj = self.project_path
        run_root = proj.parent / ".lexichron" / "runs" if proj else None
        try:
            if not run_root or not run_root.is_dir():
                return []
            dirs = []
            for d in run_root.iterdir():
                try:
                    if (d / "progress.json").exists():
                        dirs.append(d)
                except OSError:
                    dirs.append(d)       # being rewritten; read_progress will cope
            return sorted(dirs, reverse=True)[:limit]
        except OSError:
            return []

    def _refresh_runs(self, docs: List[tuple]) -> None:
        """Paint the Runs table. While the set of runs is unchanged the cells
        are updated in place: rebuilding the rows would move the cursor, and
        a cursor move is indistinguishable from the user selecting a run."""
        runs = self.query_one("#runs", DataTable)
        rows = []
        for d, p in docs:
            if not p:
                continue
            info = self._summarize(p)
            files = f"{info['done']}/{info['total']}" if info["total"] else str(info["done"])
            if info["failed"]:
                files += f" ({info['failed']} failed)"
            # Records: what the compacted database holds once the run is done
            # (marked *), the records kept so far while it runs
            db = p.get("database") or {}
            if p.get("stage") in ("tune", "train"):
                # models, not records: the rate is models per hour and there is no database count
                records = "–"
                rate = f"{info['done'] / info['elapsed_s'] * 3600:.1f}/h" if info["elapsed_s"] else "–"
            else:
                if info["state"] == "done" and db.get("records") is not None:
                    records = f"{int(db['records']):,}" + ("*" if db.get("compacted") else " (est.)")
                else:
                    records = f"{int(p.get('entries_written', 0)):,}"
                rate = f"{fmt_count(info['rate'])}/s"
            rows.append((str(d), (d.name, info["state_label"], files, records, rate,
                                  fmt_duration(info["elapsed_s"]), p.get("slurm_job_id") or "-")))
        keys = [k for k, _ in rows]
        if [k.value for k in runs.rows] == keys:
            for key, values in rows:
                for col, value in zip(self._run_columns, values):
                    runs.update_cell(key, col, value, update_width=True)
            return
        runs.clear()
        for key, values in rows:
            runs.add_row(*values, key=key)
        if self.selected_run and str(self.selected_run) in keys:
            runs.move_cursor(row=keys.index(str(self.selected_run)), animate=False)

    @on(DataTable.RowHighlighted, "#runs")
    def _run_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is not None and event.row_key.value:
            chosen = Path(event.row_key.value)
            if chosen == self.selected_run:
                return
            self.selected_run = chosen
            # paint what is already known; the log tail arrives with the next refresh
            snap = dict(self._status, selected=chosen, log_lines=None)
            self._refresh_run_panel(snap)
            self.refresh_jobs()

    def _refresh_run_panel(self, snap: Dict[str, Any]) -> None:
        title = self.query_one("#run-title", Static)
        bar = self.query_one("#run-bar", ProgressBar)
        log = self.query_one("#run-log", RichLog)
        if not self.selected_run:
            if self.project_path is None:
                title.update(self._identity_hint().capitalize() + " on the Settings tab; "
                             "that corpus's runs will appear here.")
            else:
                title.update("No runs yet. Use 'Run here' or 'Submit to Slurm'; runs appear here as they start.")
            for wid in ("#run-headline", "#run-inputs", "#run-message"):
                self.query_one(wid, Static).update("")
            bar.update(total=None, progress=0)
            return
        doc = next((d for p, d in snap.get("docs", []) if p == self.selected_run), None)
        if not doc:
            title.update(f"{self.selected_run.name}: progress file unreadable")
            return
        info = self._summarize(doc)
        title.update(f"Run {self.selected_run.name}" + (f"  ->  {info['db_path']}" if info["db_path"] else ""))
        total, progress = bar_state(doc, info)
        bar.update(total=total, progress=progress)
        self.query_one("#run-headline", Static).update(info["headline"])
        self.query_one("#run-inputs", Static).update(info["inputs_text"] or " ")
        self.query_one("#run-message", Static).update(notice_text(info))
        self.query_one("#meters", Meters).show(meters(doc, info))
        # Log tail: only rewrite when it changes, so the pane does not flicker.
        lines = snap.get("log_lines")
        if lines is None:                       # not fetched yet for this run
            return
        key = (self.selected_run, tuple(lines))
        if key != self._log_shown:
            log.clear()
            if lines:
                for line in lines:
                    log.write(line)
            else:
                log.write("(no log yet)" if info["log_path"] is None else f"(cannot read {info['log_path']})")
            self._log_shown = key


    # -- Inspect tab --------------------------------------------------------
    def _refresh_inspect_candidates(self) -> None:
        """List the corpus directory's databases and vocabulary files in the
        Database selector; the path field accepts anything else."""
        corpus_dir = self._corpus_dir(self.config)
        if corpus_dir == self._inspect_dir:
            return                       # what the directory holds is kept up by the periodic refresh
        self._set_inspect_candidates(corpus_dir, candidates(str(corpus_dir) if corpus_dir else None))

    def _set_inspect_candidates(self, corpus_dir: Optional[Path], found: List[Tuple[str, str]]) -> None:
        """Show ``found`` in the Database selector, keeping the choice if it
        is still there. The list was built once per corpus, so a database or
        a vocabulary that a run wrote afterwards (the usual case: Prepare
        finishes while the corpus is open) never appeared in it; it is now
        rebuilt whenever what the directory holds changes."""
        if corpus_dir == self._inspect_dir and found == getattr(self, "_inspect_listed", None):
            return
        self._inspect_dir, self._inspect_listed = corpus_dir, list(found)
        sel = self.query_one("#inspect-db", Select)
        chosen = sel.value
        sel.set_options(found)
        if chosen is not Select.NULL and any(path == chosen for _, path in found):
            sel.value = chosen

    # -- Inspect tab, tune stage: a search's scores --------------------------
    def _refresh_searches(self) -> None:
        """List the corpus's searches, newest first; pick the one the settings
        name, else the newest, and show it."""
        corpus_dir = self._corpus_dir(self.config)
        found = searches(str(corpus_dir) if corpus_dir else None)
        sel = self.query_one("#search-name", Select)
        current = sel.value if sel.value is not Select.NULL else None
        sel.set_options(found)
        wanted = (self.config.get("tune") or {}).get("name")
        choice = next((path for name, path in found if name == wanted), None) or \
            (current if any(path == current for _, path in found) else None) or (found[0][1] if found else None)
        if choice is None:
            self._show_search(None)
            return
        if sel.value != choice:
            sel.value = choice                           # Select.Changed loads it
        else:
            self._load_search(choice)

    @on(Select.Changed, "#search-name")
    def _search_chosen(self, event: Select.Changed) -> None:
        if event.value is not Select.NULL:
            self._load_search(str(event.value))

    @on(Button.Pressed, "#search-reload")
    def _search_reload_pressed(self) -> None:
        self._refresh_searches()

    @on(Select.Changed, "#search-view")
    @on(Switch.Changed, "#search-spreads")
    def _search_columns_changed(self) -> None:
        if self._search is not None:
            self._show_search(self._search)

    @work(thread=True, group="search", exclusive=True)
    def _load_search(self, path: str) -> None:
        search = read_search(path)
        self.call_from_thread(self._show_search, search)

    def _show_search(self, search: Optional[Dict[str, Any]]) -> None:
        self._search = search
        table = self.query_one("#search-table", DataTable)
        table.clear(columns=True)
        self._show_search_cell(None)
        empty = self.query_one("#search-empty", Static)
        has = search is not None and not search.get("error")
        for wid in ("#search-meters", "#search-grid", "#search-table", "#search-legend"):
            self.query_one(wid).display = has
        if not has:
            empty.update(search["error"] if search else
                         "No tuning search in this corpus directory yet: run the tune stage, and its scores "
                         "appear here as they are produced.")
            empty.display = True
            return
        empty.display = False
        overview = search_overview(search)
        view = self.query_one("#search-view", Select).value
        view = str(view) if view is not Select.NULL else "all"
        starred, rule = suggested_for(search, view)
        # the tile follows the family selector: that family's pick alone, under
        # its rule's name; on "all", the overall pick and the rule it came from
        tiles = list(overview["tiles"])
        picks = search.get("suggestions") or {}
        overall_family = "axis" if "axis" in picks else "neighbourhoods" if "neighbourhoods" in picks else None
        family = view if view != "all" else overall_family
        tiles[3] = ("Suggested cell", starred or "–",
                    f"by the {FAMILY_LABELS[family]} rule" if family and starred else "")
        self.query_one("#search-meters", Meters).show([("", tiles)])
        self.query_one("#search-grid", Static).update(overview["grid"])
        self.query_one("#search-legend-text", Static).update(
            STABILITY_NOTE + " Click a heading to sort by it (again to reverse); select a cell for its years."
            + (f"\n★ {starred}: {rule}." if starred and rule else ""))
        headings, grid, stems = search_table(search, view=view,
                                             spreads=self.query_one("#search-spreads", Switch).value)
        best = best_in_columns(search, headings)
        if not (set(headings) - {"", "Years"} - {h for k, h, _ in SEARCH_COLUMNS if k in PARAM_KEYS}):
            self.query_one("#search-grid", Static).update(
                overview["grid"] + "\n(no scores of this kind yet: a run on this version adds them to every "
                "cell whose models are on disk)")
        for h in headings:
            table.add_column(h, key=h or "best")
        # numbers are right-aligned by padding, not Text(justify=...): the
        # DataTable re-renders a hovered row by another path, which drops the
        # justification and clips the cell (a column's width is its widest value)
        widths = [max([len(h)] + [len(r[i]) for r in grid]) for i, h in enumerate(headings)]
        for row, stem in zip(grid, stems):
            cells = [Text(row[0], style="bold yellow")]
            for i, (h, v) in enumerate(zip(headings[1:], row[1:]), start=1):
                style = "bold" if best.get(h) == v.split(" ")[0] and v != "–" else ""      # "0.600 ±.012"
                cells.append(Text(_aligned(v, widths[i]), style=style))
            table.add_row(*cells, key=stem)
        col, reverse = self._search_sort
        if col is not None and col in headings:
            self._sort_search_table(col, reverse)
        if stems:                                        # the view's suggested cell's years to begin with
            chosen = starred if starred in stems else stems[0]
            self._show_search_cell(chosen)
            try:
                table.move_cursor(row=table.get_row_index(chosen))
            except Exception:
                pass

    def _show_search_cell(self, stem: Optional[str]) -> None:
        """The selected cell's per-year rows and year pairs under the table."""
        years = self.query_one("#search-years", DataTable)
        years.clear(columns=True)
        title, pairs = self.query_one("#search-cell", Static), self.query_one("#search-pairs", Static)
        if not stem or not self._search:
            title.display = years.display = pairs.display = False
            return
        headings, rows = cell_years(self._search, stem)
        title.update(f"{stem} by year")
        title.display = True
        years.display = bool(rows)
        if rows:
            for h in headings:
                years.add_column(h)
            widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headings)]
            for row in rows:
                years.add_row(*(Text(_aligned(v, w)) for v, w in zip(row, widths)))
        text = cell_pairs(self._search, stem)
        pairs.update(text or ("No rows for this cell yet" if not rows else ""))
        pairs.display = bool(text) or not rows

    @on(DataTable.HeaderSelected, "#search-table")
    def _search_header_selected(self, event: DataTable.HeaderSelected) -> None:
        """Sort by the clicked column; clicking it again reverses the order."""
        col = str(event.column_key.value)
        current, reverse = self._search_sort
        reverse = not reverse if current == col else col not in ("Dims", "Window", "Min count", "Epochs",
                                                                  "Approach", "Weighting", "best")
        self._search_sort = (col, reverse)
        self._sort_search_table(col, reverse)

    def _sort_search_table(self, col: str, reverse: bool) -> None:
        def key(value):
            text = str(value).replace(",", "").strip().split(" ")[0]        # "0.590 ±.012" sorts by 0.590
            try:
                return (1, float(text))
            except ValueError:
                return (0, text)                          # "–" and labels sort before numbers
        self.query_one("#search-table", DataTable).sort(col, key=key, reverse=reverse)

    @on(DataTable.RowSelected, "#search-table")
    def _search_row_selected(self, event: DataTable.RowSelected) -> None:
        if self._search and event.row_key is not None and event.row_key.value:
            self._show_search_cell(str(event.row_key.value))

    @on(Select.Changed, "#inspect-db")
    def _inspect_db_chosen(self, event: Select.Changed) -> None:
        if event.value is not Select.NULL:
            self.query_one("#inspect-path", Input).value = str(event.value)
            self._inspect("describe")

    @on(Input.Submitted, "#inspect-path")
    def _inspect_path_submitted(self) -> None:
        self._inspect("describe")

    @on(Input.Submitted, "#inspect-key")
    def _inspect_key_submitted(self) -> None:
        self._inspect("key")

    @on(Button.Pressed, "#inspect-head")
    def _inspect_head_pressed(self) -> None:
        self._inspect("head")

    @on(Button.Pressed, "#inspect-from-key")
    def _inspect_key_pressed(self) -> None:
        self._inspect("key")

    @on(Button.Pressed, "#inspect-prefix")
    def _inspect_prefix_pressed(self) -> None:
        self._inspect("prefix")

    def _inspect(self, mode: str) -> None:
        path = self.query_one("#inspect-path", Input).value.strip()
        if not path:
            self.query_one("#inspect-summary", Static).update("Choose a database or type a path.")
            return
        key = self.query_one("#inspect-key", Input).value
        try:
            n = max(1, int(self.query_one("#inspect-rows", Input).value or 20))
        except ValueError:
            n = 20
        layout = str(self.query_one("#inspect-layout", Select).value or "auto")
        self.query_one("#inspect-note", Static).update("Reading...")
        self._inspect_worker(path, mode, key, n, layout)

    @work(thread=True, group="inspect", exclusive=True)
    def _inspect_worker(self, path: str, mode: str, key: str, n: int, layout: str) -> None:
        """Open and read off the UI thread: a networked filesystem can take
        seconds to open a database for the first time."""
        info = describe(path)
        found: List[tuple] = []
        note = ""
        used = info.get("layout", layout)
        if not info.get("error") and mode != "describe":
            try:
                used, found = inspect_rows(path, mode, key, n, layout, raw=True)
                note = (f"{len(found)} record(s)" + (f" from {key!r}" if mode == "key" else
                        f" with prefix {key!r}" if mode == "prefix" else "") + f", keys read as {used}")
                if not found:
                    note = "No records" + (f" from {key!r}" if mode == "key" else
                                           f" with prefix {key!r}" if mode == "prefix" else "")
            except Exception as exc:
                note = str(exc)
        self.call_from_thread(self._show_inspect, info, used, found, note)

    def _show_inspect(self, info: Dict[str, Any], layout: str, found: List[tuple], note: str) -> None:
        self.query_one("#inspect-summary", Static).update(format_summary(info))
        prov = info.get("provenance")
        box = self.query_one("#inspect-provenance-box", Collapsible)
        box.display = bool(prov)
        if prov:
            self.query_one("#inspect-provenance", Static).update("\n".join(format_provenance(prov)))
        self.query_one("#inspect-note", Static).update(note)
        self._inspect_found = [(layout, rk, rv) for _, _, rk, rv in found]
        table = self.query_one("#inspect-table", DataTable)
        table.clear(columns=True)
        if layout == "table" and found:
            cols = found[0][0].split("\t")                   # the header travels as the first row
            table.add_columns(*cols)
            for k, v, _rk, _rv in found[1:]:
                cells = [k] + v.split("\t")
                table.add_row(*(cells + [""] * (len(cols) - len(cells)))[:len(cols)])
        else:
            table.add_columns("Key", "Value")
            for k, v, _rk, _rv in found:
                table.add_row(k, v)
        self.query_one("#inspect-detail", Static).update("")

    @on(DataTable.RowSelected, "#inspect-table")
    def _inspect_row_selected(self, event: DataTable.RowSelected) -> None:
        """Enter or click on an n-gram-keyed row: its full year series."""
        rows = getattr(self, "_inspect_found", [])
        if event.cursor_row is None or event.cursor_row >= len(rows):
            return
        layout, _rk, rv = rows[event.cursor_row]
        if layout != "ngram":
            return
        series = year_series(rv)
        text = "  ".join(f"{y}: {c:,}/{v:,}" for y, c, v in series)
        self.query_one("#inspect-detail", Static).update(f"Year series (count/volumes), {len(series)} years:\n{text}")


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="lexichron ui", description="Terminal UI for lexichron.")
    parser.add_argument("project", nargs="?", default=None,
                        help=f"settings YAML file to open (default: the {SETTINGS_FILENAME} beside the database)")
    parser.add_argument("--stage", default="acquire", choices=sorted(STAGES))
    args = parser.parse_args(argv)
    app = LexichronApp(args.project, args.stage)
    app.run()
    return app.return_code or 0
