"""The update: what the UI learns about releases (lexichron.update), the
button that hands over to the launcher, and host_update.sh run with a fake
container runtime and files standing in for GitHub."""
import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from lexichron import update

ROOT = Path(__file__).resolve().parents[1]
HOST_UPDATE = ROOT / "container" / "host_update.sh"
if not HOST_UPDATE.exists():                     # running inside the image
    HOST_UPDATE = Path("/opt/lexichron/host_update.sh")


# ---------------------------------------------------------------------------
# lexichron.update
# ---------------------------------------------------------------------------
def test_release_numbers_compare_and_say_when_a_rerun_is_needed():
    assert update.parse("v0.17.1") == (0, 17, 1) and update.parse("0.2.0+dev.abc") == (0, 2, 0)
    assert update.parse("dev") is None
    assert update.is_newer("0.17.1", "0.17.0") and update.is_newer("0.17.0", "0.16.4")
    assert not update.is_newer("0.17.0", "0.17.0") and not update.is_newer("0.16.4", "0.17.0")
    assert not update.is_newer("0.17.0", "dev")              # an unnumbered build is never told to update
    assert update.needs_rerun("0.17.0", "0.16.4") and update.needs_rerun("1.0.0", "0.17.3")
    assert not update.needs_rerun("0.17.1", "0.17.0")


def test_the_latest_release_is_asked_for_once_a_day(tmp_path, monkeypatch):
    monkeypatch.setenv("LEXICHRON_STATE_DIR", str(tmp_path))
    calls = []

    def fetch(timeout):
        calls.append(timeout)
        return {"tag_name": "v0.17.1", "body": "Fixes.", "html_url": "https://example.invalid/r"}

    first = update.latest_release(now=1000.0, fetch=fetch)
    assert first == update.Release("0.17.1", "Fixes.", "https://example.invalid/r")
    assert update.latest_release(now=1000.0 + 3600, fetch=fetch) == first and len(calls) == 1   # from the file
    update.latest_release(now=1000.0 + 25 * 3600, fetch=fetch)
    assert len(calls) == 2


def test_no_answer_is_no_release_and_is_not_asked_again_at_once(tmp_path, monkeypatch):
    monkeypatch.setenv("LEXICHRON_STATE_DIR", str(tmp_path))
    calls = []

    def fetch(timeout):
        calls.append(1)
        raise OSError("no route to host")

    assert update.latest_release(now=1000.0, fetch=fetch) is None
    assert update.latest_release(now=1000.0 + 600, fetch=fetch) is None and len(calls) == 1
    assert update.latest_release(now=1000.0 + 2 * 3600, fetch=lambda t: {"tag_name": "nonsense"}) is None


def test_the_dialog_says_when_older_work_is_not_read():
    release = update.Release("0.17.0", "Prepare replaces Filter.\n" + "x" * 3000)
    text = update.describe(release, "0.16.4")
    assert "does not read work made by 0.16.4" in text and "upgrading.md" in text
    assert "Prepare replaces Filter." in text and text.endswith("...") and len(text) < 2000
    assert "stay usable" in update.describe(update.Release("0.16.5"), "0.16.4")


# ---------------------------------------------------------------------------
# The UI's button
# ---------------------------------------------------------------------------
def test_the_button_appears_for_a_newer_release_and_ends_the_ui_with_the_update_status(tmp_path, monkeypatch):
    pytest.importorskip("textual")
    from textual.widgets import Button
    from lexichron.ui import app as ui
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LEXICHRON_CAN_UPDATE", "1")
    monkeypatch.setattr(ui, "__version__", "0.17.0")
    monkeypatch.setattr(ui.releases, "latest_release", lambda **_: update.Release("0.18.0", "New things."))
    project = tmp_path / "lexichron.yaml"
    project.write_text(f"corpus:\n  release: '20200217'\n  name: eng-us\n  ngram_size: 5\n  db_path_stub: {tmp_path}\n")

    async def run():
        app = ui.LexichronApp(str(project), "acquire")
        async with app.run_test(size=(140, 50)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            button = app.query_one("#update-button", Button)
            assert button.has_class("available") and str(button.label) == "Update to 0.18.0"
            button.press()
            await pilot.pause()
            dialog = app.screen
            assert isinstance(dialog, ui.Confirm) and "does not read work made by 0.17.0" in dialog.body_text
            dialog.query_one("#confirm-keep", Button).press()          # Not now: the UI stays
            await pilot.pause()
            assert app.return_code is None
            button.press()
            await pilot.pause()
            app.screen.query_one("#confirm-go", Button).press()
            await pilot.pause()
        return app.return_code

    assert asyncio.run(run()) == update.UPDATE_EXIT == 75


def test_without_a_launcher_that_can_update_nothing_is_asked(tmp_path, monkeypatch):
    pytest.importorskip("textual")
    from textual.widgets import Button
    from lexichron.ui import app as ui
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LEXICHRON_CAN_UPDATE", raising=False)
    asked = []
    monkeypatch.setattr(ui.releases, "latest_release", lambda **_: asked.append(1))

    async def run():
        app = ui.LexichronApp(None, "acquire")
        async with app.run_test(size=(140, 50)) as pilot:
            await pilot.pause()
            assert not app.query_one("#update-button", Button).has_class("available")

    asyncio.run(run())
    assert asked == []


# ---------------------------------------------------------------------------
# host_update.sh
# ---------------------------------------------------------------------------
pytest_bash = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("curl") is None,
                                 reason="needs bash and curl")


@pytest.fixture
def host(tmp_path):
    """An account with lexichron 0.17.0 installed, one project on it, and a
    runtime that records what it is asked to run."""
    home = tmp_path / "home"
    images = tmp_path / "scratch" / "lexichron" / "images"
    images.mkdir(parents=True)
    current = images / "lexichron-0.17.0.sif"
    current.touch()
    bin_dir = home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "lexichron").write_text(f"#!/usr/bin/env bash\n# Generated by lexichron install.\nimg={current}\n")
    project = tmp_path / "proj"
    (project / ".venv").mkdir(parents=True)
    (project / ".venv" / "LEXICHRON_IMAGE").write_text(f"image={current}\npython=3.11.9\n")
    kernels = home / ".local" / "share" / "jupyter" / "kernels"
    (kernels / "proj-lexichron").mkdir(parents=True)
    (kernels / "proj-lexichron" / "kernel.json").write_text(
        json.dumps({"argv": [str(project / ".venv" / "host-kernel"), "-m", "ipykernel_launcher"]}, indent=2))
    log = tmp_path / "calls.log"
    fake = tmp_path / "fakebin"
    fake.mkdir()
    # `run --app install IMG --bin DIR ...` rewrites the command; `run --app new-project IMG DIR` re-points the project
    (fake / "apptainer").write_text(f"""#!/usr/bin/env bash
echo "$@" >> "{log}"
[ "$1" = run ] || exit 0
shift
while [ "$1" != "--app" ]; do shift; done
app="$2"; img="$3"
case "$app" in
  install)     printf '#!/usr/bin/env bash\\n# Generated by lexichron install.\\nimg=%s\\n' "$img" > "{bin_dir}/lexichron" ;;
  new-project) printf 'image=%s\\n' "$img" > "$4/.venv/LEXICHRON_IMAGE" ;;
esac
""")
    (fake / "apptainer").chmod(0o755)
    # GitHub: the latest release, and the installer of each tag
    api = tmp_path / "latest.json"
    api.write_text(json.dumps({"tag_name": "v0.17.2", "name": "0.17.2"}, indent=2))
    raw = tmp_path / "raw"
    for tag in ("v0.17.2", "v0.18.0"):
        (raw / tag).mkdir(parents=True)
        (raw / tag / "install.sh").write_text(
            'echo "installer $LEXICHRON_VERSION into $LEXICHRON_HOME for $LEXICHRON_BIN"\n'
            'touch "$LEXICHRON_HOME/images/lexichron-$LEXICHRON_VERSION.sif"\n'
            'printf \'#!/usr/bin/env bash\\n# Generated by lexichron install.\\nimg=%s\\n\' '
            '"$LEXICHRON_HOME/images/lexichron-$LEXICHRON_VERSION.sif" > "$LEXICHRON_BIN/lexichron"\n')
    keep = [d for d in os.environ["PATH"].split(os.pathsep)
            if d and not any((Path(d) / r).exists() for r in ("apptainer", "singularity"))]
    env = {k: v for k, v in os.environ.items()
           if k not in ("BASH_ENV", "ENV", "MODULESHOME", "JUPYTER_DATA_DIR", "LEXICHRON_BIN")
           and not k.startswith("BASH_FUNC_") and not k.startswith(("APPTAINER_", "SINGULARITY_"))}
    env.update(HOME=str(home), PATH=os.pathsep.join([str(fake)] + keep), TMPDIR=str(tmp_path),
               LEXICHRON_RELEASES_URL=api.as_uri(), LEXICHRON_RAW_URL=raw.as_uri())

    def run(*args, stdin=""):
        return subprocess.run(["bash", str(HOST_UPDATE), *args], env=env, input=stdin,
                              capture_output=True, text=True, timeout=120)

    return {"run": run, "images": images, "current": current, "bin": bin_dir, "project": project,
            "log": log, "kernels": kernels}


@pytest_bash
def test_check_says_what_is_installed_and_what_exists(host):
    out = host["run"]("--check")
    assert out.returncode == 0, out.stderr
    assert "Installed: lexichron 0.17.0" in out.stdout and "Release:   lexichron 0.17.2" in out.stdout
    assert "lexichron update" in out.stdout and not host["log"].exists()          # nothing was run


@pytest_bash
def test_an_update_installs_the_release_and_moves_the_commands(host):
    out = host["run"]("--yes")
    assert out.returncode == 0, out.stdout + out.stderr
    new = host["images"] / "lexichron-0.17.2.sif"
    assert new.exists() and f"img={new}" in (host["bin"] / "lexichron").read_text()
    assert "does not read work" not in out.stdout                                 # a third-number release
    # the project was not named: it stays, and is listed with the command that moves it
    assert f"lexichron update --project {host['project']}" in out.stdout
    assert str(host["current"]) in (host["project"] / ".venv" / "LEXICHRON_IMAGE").read_text()
    assert "no project, kernel or command uses" not in out.stdout                 # the old image is the project's


@pytest_bash
def test_an_update_of_a_project_moves_it_and_offers_the_images_nothing_uses(host):
    out = host["run"]("--project", str(host["project"]), "--yes")
    assert out.returncode == 0, out.stdout + out.stderr
    new = host["images"] / "lexichron-0.17.2.sif"
    assert f"--app new-project {new} {host['project']}" in host["log"].read_text()
    assert f"image={new}" in (host["project"] / ".venv" / "LEXICHRON_IMAGE").read_text()
    assert "Still on an older image" not in out.stdout
    # not asked on a terminal: the unused image is named with the command, and kept
    assert "no project, kernel or command uses" in out.stdout and f"rm {host['current']}" in out.stdout
    assert host["current"].exists()


@pytest_bash
def test_a_release_that_needs_a_rerun_says_so_and_asks(host):
    out = host["run"]("--version", "0.18.0")                                      # no --yes, no terminal
    assert out.returncode == 1 and "does not read work made by 0.17.0" in out.stdout
    assert "--yes" in out.stderr and not (host["images"] / "lexichron-0.18.0.sif").exists()
    out = host["run"]("--version", "v0.18.0", "--yes")
    assert out.returncode == 0 and (host["images"] / "lexichron-0.18.0.sif").exists()


@pytest_bash
def test_an_image_already_fetched_is_not_downloaded_again(host):
    new = host["images"] / "lexichron-0.17.2.sif"
    new.touch()                                                                   # another project's update left it
    out = host["run"]("--project", str(host["project"]), "--yes")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "installer 0.17.2" not in out.stdout
    log = host["log"].read_text()
    assert f"run --app install {new} --bin {host['bin']}" in log and "--app new-project" in log
    assert f"img={new}" in (host["bin"] / "lexichron").read_text()


@pytest_bash
def test_nothing_to_do_on_the_latest_release(host):
    host["run"]("--yes")
    out = host["run"]("--yes")
    assert out.returncode == 0 and "nothing to do" in out.stdout


@pytest_bash
def test_a_project_behind_the_commands_is_warned_by_its_own_version(host):
    """The commands are on the new release already; the project is what crosses over."""
    host["run"]("--version", "0.18.0", "--yes")                                   # the commands only
    out = host["run"]("--version", "0.18.0", "--project", str(host["project"]))   # no --yes, no terminal
    assert out.returncode == 1 and "Project:   lexichron 0.17.0" in out.stdout
    assert "does not read work made by 0.17.0" in out.stdout
    out = host["run"]("--version", "0.18.0", "--project", str(host["project"]), "--yes")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "lexichron-0.18.0.sif" in (host["project"] / ".venv" / "LEXICHRON_IMAGE").read_text()
    out = host["run"]("--version", "0.18.0", "--project", str(host["project"]), "--yes")
    assert "nothing to do" in out.stdout
