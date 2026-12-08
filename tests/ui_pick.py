"""The UI's corpus picker, for tests: its four dropdowns read and set as a
user would."""
from pathlib import Path

from textual.widgets import Select, Static

PARTS = ("corpus", "release", "size", "treatment")


def options(app, part):
    """The labels a dropdown offers."""
    return [str(label) for label, value in app.query_one(f"#pick-{part}", Select)._options if value is not Select.NULL]


def shown(app):
    """What the bar shows for each part: a dropdown's value, or the text of
    a part with one value (None for a part that is not shown)."""
    out = {}
    for part in PARTS:
        sel, text = app.query_one(f"#pick-{part}", Select), app.query_one(f"#pick-{part}-text", Static)
        if text.display:
            out[part] = str(text.content)
        elif sel.display and sel.value is not Select.NULL:
            out[part] = sel.value
        else:
            out[part] = None
    return out


def notice(app):
    """What the corpus box says in its bottom border (nothing, usually)."""
    return str(app.query_one("#corpus-block").border_subtitle or "")


def choose(app, part, value):
    """Choose a value in one dropdown."""
    app.query_one(f"#pick-{part}", Select).value = value


def pick(app, where):
    """Open the listed corpus (or treatment) whose directory is ``where``,
    as choosing it in the dropdowns does."""
    where = Path(where)
    for entries in app._families.values():
        for info in entries.values():
            if info.dir == where:
                app._open_corpus(info)
                return info
    raise AssertionError(f"{where} is not among the picker's corpora: "
                         f"{sorted(str(i.dir) for e in app._families.values() for i in e.values())}")
