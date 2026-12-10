"""Whether a newer release of lexichron exists, and what moving to it means.

The UI asks once a day and shows a notice when there is one. It cannot
install it: the UI runs inside the image, and an image cannot replace
itself. The launcher that started the UI can, so the UI ends with
``UPDATE_EXIT`` and the launcher runs ``host_update.sh`` and starts the UI
again on the new image. ``LEXICHRON_CAN_UPDATE`` says such a launcher is
there; without it (a development install) the notice only says what exists.

The request names nothing about the user or the project: one GET for the
repository's latest release.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

REPO = "eric-d-knowles/lexichron"
LATEST_URL = f"https://api.github.com/repos/{REPO}/releases/latest"
UPGRADING_URL = f"https://github.com/{REPO}/blob/main/docs/upgrading.md"
# The exit status a launcher takes as "install the newer release and start me again"
# (EX_TEMPFAIL: nothing else in the UI ends with it).
UPDATE_EXIT = 75
CHECK_EVERY = 24 * 3600


@dataclass(frozen=True)
class Release:
    version: str
    notes: str = ""
    url: str = ""


def parse(version: str) -> Optional[Tuple[int, int, int]]:
    """``0.17.1`` (or ``v0.17.1``, or ``0.17.1+dev.abc``) as numbers; None if it is not a release number."""
    m = re.match(r"v?(\d+)\.(\d+)\.(\d+)", str(version).strip())
    return tuple(int(x) for x in m.groups()) if m else None


def is_newer(candidate: str, current: str) -> bool:
    a, b = parse(candidate), parse(current)
    return bool(a and b and a > b)


def needs_rerun(candidate: str, current: str) -> bool:
    """The convention releases follow: a new first or second number means
    work made by the older version is not read (settings files, prepared
    databases) and the pipeline is run again; a new third number does not."""
    a, b = parse(candidate), parse(current)
    return bool(a and b and a[:2] != b[:2])


def can_update() -> bool:
    return os.environ.get("LEXICHRON_CAN_UPDATE") == "1"


def _cache_path() -> Path:
    return Path(os.environ.get("LEXICHRON_STATE_DIR") or Path.home() / ".lexichron") / "latest_release.json"


def latest_release(*, timeout: float = 5.0, now: Optional[float] = None, fetch=None) -> Optional[Release]:
    """The latest release, from a day-old answer on disk when there is one.

    Returns None when it cannot be learned (a compute node without internet,
    a rate limit): the caller shows nothing, and an unanswered question is
    not asked again for an hour.
    """
    now = time.time() if now is None else now
    cache = _cache_path()
    try:
        doc = json.loads(cache.read_text())
        age = now - float(doc["checked"])
        if 0 <= age < (CHECK_EVERY if doc.get("version") else 3600):
            return Release(doc["version"], doc.get("notes", ""), doc.get("url", "")) if doc.get("version") else None
    except (OSError, ValueError, KeyError, TypeError):
        pass
    release = None
    try:
        raw = (fetch or _fetch)(timeout)
        tag = str(raw.get("tag_name") or "")
        if parse(tag):
            release = Release(tag.lstrip("v"), str(raw.get("body") or "").strip(), str(raw.get("html_url") or ""))
    except Exception:                                    # no network, a proxy's HTML, a rate limit
        release = None
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        part = cache.with_suffix(".part")
        part.write_text(json.dumps({"checked": now, "version": release.version if release else "",
                                    "notes": release.notes if release else "",
                                    "url": release.url if release else ""}))
        part.replace(cache)
    except OSError:
        pass
    return release


def _fetch(timeout: float) -> dict:
    request = urllib.request.Request(LATEST_URL, headers={"Accept": "application/vnd.github+json",
                                                          "User-Agent": "lexichron"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def describe(release: Release, current: str, *, limit: int = 1200) -> str:
    """What the update dialog says about a release."""
    lines = [f"lexichron {release.version} is available; this is {current}."]
    if needs_rerun(release.version, current):
        lines += ["",
                  f"This release does not read work made by {current}: settings files are written anew and "
                  f"the pipeline is run again from Prepare. Finish or set aside what depends on {current} "
                  f"first. What changed: {UPGRADING_URL}"]
    else:
        lines += ["", "Settings files, corpora, searches and ensembles made by this version stay usable."]
    notes = release.notes
    if notes:
        if len(notes) > limit:
            notes = notes[:limit].rsplit("\n", 1)[0] + "\n..."
        lines += ["", notes]
    return "\n".join(lines)
