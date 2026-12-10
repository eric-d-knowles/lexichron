#!/usr/bin/env bash
# host_update.sh — move this account's lexichron to a newer release.
#
# Runs on the HOST (an image cannot replace itself). The `lexichron` command
# runs it for `lexichron update`, and the UI's launchers run it when the UI
# ends asking for an update. Copied out of the image by `install` (to
# ~/.lexichron/) and by `new-project` (to <project>/.lexichron/).
#
#   host_update.sh [options]
#
# Options:
#   --image FILE     the image in use now (lexichron-X.Y.Z.sif); the new one
#                    goes beside it
#   --project DIR    also move this project to the new image: its environment
#                    is kept, its launchers and kernel are written again
#   --version X.Y.Z  the release to install (default: the latest)
#   --bin DIR        where the lexichron commands are (default ~/.local/bin);
#                    they are rewritten only if `lexichron install` wrote them
#   --runtime NAME   apptainer or singularity (default: whichever is found)
#   --check          say what is installed and what exists, and stop
#   --yes            do not ask before installing
#
# What it does:
#   1. finds the release (GitHub's latest, or --version)
#   2. downloads its image with the installer, unless the file is there
#   3. points the lexichron commands at it
#   4. with --project, runs the new image's new-project on the directory,
#      which keeps the environment and removes the project's earlier kernels
#   5. lists other projects still on an older image, and offers to delete
#      image files that no project and no command uses any more
#
# A release whose first or second number is new does not read work made by
# the older one (see docs/upgrading.md); that is said before anything is
# installed.
set -euo pipefail

REPO="${LEXICHRON_REPO:-eric-d-knowles/lexichron}"
API="${LEXICHRON_RELEASES_URL:-https://api.github.com/repos/$REPO/releases/latest}"
RAW="${LEXICHRON_RAW_URL:-https://raw.githubusercontent.com/$REPO}"

say() { printf '%s\n' "$*"; }
die() { printf 'lexichron update: %s\n' "$*" >&2; exit 1; }

IMAGE=""; PROJECT=""; PROJECT_IMAGE=""; VERSION=""; BIN_DIR="${LEXICHRON_BIN:-$HOME/.local/bin}"; RUNTIME=""; CHECK=0; YES=0
while [ $# -gt 0 ]; do
    case "$1" in
        --image)   IMAGE="$2"; shift 2 ;;
        --project) PROJECT="$2"; shift 2 ;;
        --version) VERSION="${2#v}"; shift 2 ;;
        --bin)     BIN_DIR="$2"; shift 2 ;;
        --runtime) RUNTIME="$2"; shift 2 ;;
        --check)   CHECK=1; shift ;;
        --yes|-y)  YES=1; shift ;;
        -h|--help) sed -n '2,35p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown option: $1" ;;
    esac
done

# ---------------------------------------------------------------------------
# What is installed now
# ---------------------------------------------------------------------------
if [ -n "$PROJECT" ]; then
    [ -d "$PROJECT/.venv" ] || die "$PROJECT has no .venv: it is not a lexichron project"
    PROJECT="$(cd "$PROJECT" && pwd -P)"
    if [ -f "$PROJECT/.venv/LEXICHRON_IMAGE" ]; then
        PROJECT_IMAGE="$(sed -n 's/^image=//p' "$PROJECT/.venv/LEXICHRON_IMAGE" | head -n 1)"
    fi
fi
if [ -z "$IMAGE" ] && [ -f "$BIN_DIR/lexichron" ]; then
    IMAGE="$(sed -n 's/^img=//p' "$BIN_DIR/lexichron" | head -n 1)"
fi
[ -n "$IMAGE" ] || IMAGE="$PROJECT_IMAGE"       # a project on an account without the commands
[ -n "$IMAGE" ] || die "cannot tell which image is in use; give it with --image"
IMAGE_DIR="$(dirname "$IMAGE")"
version_of() { local b; b="$(basename "$1" .sif)"; printf '%s' "${b#lexichron-}"; }
CURRENT="$(version_of "$IMAGE")"
# What is being left behind: the project's version when a project is moved (the
# commands may already be on the new release), else the commands'.
FROM="$CURRENT"
[ -z "$PROJECT_IMAGE" ] || FROM="$(version_of "$PROJECT_IMAGE")"

# first.second of a release number, empty if it is not one (a development build)
series() { printf '%s' "$1" | sed -n 's/^\([0-9][0-9]*\.[0-9][0-9]*\)\.[0-9][0-9]*.*$/\1/p'; }

# ---------------------------------------------------------------------------
# What exists
# ---------------------------------------------------------------------------
if [ -z "$VERSION" ]; then
    command -v curl >/dev/null 2>&1 || die "curl is needed to ask which release is the latest; or name one with --version"
    VERSION="$(curl -fsSL -H 'Accept: application/vnd.github+json' -A lexichron "$API" 2>/dev/null \
               | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"v\{0,1\}\([^"]*\)".*/\1/p' | head -n 1)" || true
    [ -n "$VERSION" ] || die "could not learn the latest release from GitHub (no internet on this node?); name one with --version"
fi
NEW_SIF="$IMAGE_DIR/lexichron-$VERSION.sif"

say "Installed: lexichron $CURRENT"
[ "$FROM" = "$CURRENT" ] || say "Project:   lexichron $FROM ($PROJECT)"
say "Release:   lexichron $VERSION"
if [ "$CHECK" = 1 ]; then
    [ "$VERSION" = "$CURRENT" ] && say "This is the latest release." || say "Run:  lexichron update"
    exit 0
fi
if [ "$VERSION" = "$CURRENT" ] && [ "$VERSION" = "$FROM" ] && [ -f "$NEW_SIF" ]; then
    say "This is the latest release; nothing to do."
    exit 0
fi

old_series="$(series "$FROM")"; new_series="$(series "$VERSION")"
if [ -n "$old_series" ] && [ -n "$new_series" ] && [ "$old_series" != "$new_series" ]; then
    say ""
    say "lexichron $VERSION does not read work made by $FROM: settings files are written"
    say "anew and the pipeline is run again from Prepare. What changed:"
    say "  https://github.com/$REPO/blob/main/docs/upgrading.md"
fi
if [ "$YES" = 0 ] && { [ "$VERSION" != "$CURRENT" ] || [ "$VERSION" != "$FROM" ]; }; then
    [ -t 0 ] || die "not asked on a terminal: run again with --yes to install lexichron $VERSION"
    printf 'Install lexichron %s? [y/N] ' "$VERSION"
    read -r answer
    case "$answer" in y|Y|yes|Yes) ;; *) say "Nothing changed."; exit 1 ;; esac
fi

# ---------------------------------------------------------------------------
# The container runtime
# ---------------------------------------------------------------------------
find_runtime() {
    for c in "$RUNTIME" apptainer singularity; do
        [ -n "$c" ] && command -v "$c" >/dev/null 2>&1 && { RUNTIME="$c"; return 0; }
    done
    return 1
}
if ! find_runtime; then
    set +u
    if ! command -v module >/dev/null 2>&1 && [ -r "${MODULESHOME:-/nonexistent}/init/bash" ]; then
        . "$MODULESHOME/init/bash" >/dev/null 2>&1
    fi
    if command -v module >/dev/null 2>&1; then
        for m in apptainer singularity; do module load "$m" >/dev/null 2>&1 && find_runtime && break; done
    fi
    set -u
fi
find_runtime || die "neither 'apptainer' nor 'singularity' is on the PATH or loadable as a module"
HOME_DIR="$(dirname "$IMAGE_DIR")"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-$HOME_DIR/apptainer-tmp}" SINGULARITY_TMPDIR="${SINGULARITY_TMPDIR:-$HOME_DIR/apptainer-tmp}"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$HOME_DIR/apptainer-cache}" SINGULARITY_CACHEDIR="${SINGULARITY_CACHEDIR:-$HOME_DIR/apptainer-cache}"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

# ---------------------------------------------------------------------------
# The image and the commands
# ---------------------------------------------------------------------------
ours() { [ -f "$1" ] && grep -q "Generated by lexichron install" "$1" 2>/dev/null; }
if [ ! -f "$NEW_SIF" ]; then
    # The installer of the release being installed, else the one this image carries.
    INSTALLER="$(mktemp "${TMPDIR:-/tmp}/lexichron-install.XXXXXX")"
    trap 'rm -f "$INSTALLER"' EXIT
    if ! curl -fsSL "$RAW/v$VERSION/install.sh" -o "$INSTALLER" 2>/dev/null || [ ! -s "$INSTALLER" ]; then
        [ -f "$IMAGE" ] || die "could not fetch the installer, and $IMAGE is missing"
        env -u BASH_ENV -u ENV "$RUNTIME" exec "$IMAGE" cat /opt/lexichron/install.sh > "$INSTALLER" \
            || die "could not fetch the installer or read the one in $IMAGE"
    fi
    say ""
    LEXICHRON_VERSION="$VERSION" LEXICHRON_HOME="$HOME_DIR" LEXICHRON_BIN="$BIN_DIR" bash "$INSTALLER" \
        || die "installing lexichron $VERSION did not finish; nothing was re-pointed"
    [ -f "$NEW_SIF" ] || die "the installer did not leave $NEW_SIF"
elif ours "$BIN_DIR/lexichron" || [ ! -e "$BIN_DIR/lexichron" ]; then
    # The image is here already (another project's update fetched it): only the commands move.
    LEXICHRON_RUNTIME="$RUNTIME" env -u BASH_ENV -u ENV "$RUNTIME" run --app install "$NEW_SIF" --bin "$BIN_DIR" \
        --ref "ghcr.io/$REPO:$VERSION" --tmpdir "$APPTAINER_TMPDIR" --cachedir "$APPTAINER_CACHEDIR" >/dev/null \
        || die "writing the lexichron commands failed"
    say "The lexichron commands in $BIN_DIR now run $NEW_SIF"
fi

# ---------------------------------------------------------------------------
# The project
# ---------------------------------------------------------------------------
if [ -n "$PROJECT" ]; then
    say ""
    say "Moving $PROJECT to lexichron $VERSION..."
    env -u BASH_ENV -u ENV "$RUNTIME" run --bind "$PROJECT" --app new-project "$NEW_SIF" "$PROJECT" \
        || die "new-project failed on $PROJECT; its launchers still run the older image"
fi

# ---------------------------------------------------------------------------
# Other projects, and images nothing uses
# ---------------------------------------------------------------------------
# A project is found through its kernel: kernel.json runs a command in its .venv,
# and .venv/LEXICHRON_IMAGE names the image it was last set up with.
KERNELS="${JUPYTER_DATA_DIR:-$HOME/.local/share/jupyter}/kernels"
USED="$NEW_SIF"$'\n'
ours "$BIN_DIR/lexichron" && USED="$USED$(sed -n 's/^img=//p' "$BIN_DIR/lexichron" | head -n 1)"$'\n'
BEHIND=""
if [ -d "$KERNELS" ]; then
    for spec in "$KERNELS"/*/kernel.json; do
        [ -f "$spec" ] || continue
        # the first argument of argv: a path in <project>/.venv/ for a project's kernel,
        # the launcher inside the kernelspec's own directory for one registered alone
        argv0="$(tr -d '\n' < "$spec" | sed -n 's/.*"argv"[[:space:]]*:[[:space:]]*\[[[:space:]]*"\([^"]*\)".*/\1/p')"
        [ -n "$argv0" ] || continue
        venv="$(dirname "$argv0")"
        if [ -f "$venv/LEXICHRON_IMAGE" ]; then
            img="$(sed -n 's/^image=//p' "$venv/LEXICHRON_IMAGE" | head -n 1)"
            proj="$(dirname "$venv")"
        elif [ -f "$argv0" ]; then
            img="$(sed -n 's/^img=//p' "$argv0" | head -n 1)"
            proj=""
        else
            continue
        fi
        [ -n "$img" ] || continue
        USED="$USED$img"$'\n'
        if [ "$img" != "$NEW_SIF" ] && [ "$(dirname "$img")" = "$IMAGE_DIR" ]; then
            if [ -n "$proj" ]; then
                case "$BEHIND" in *"  lexichron update --project $proj"$'\n'*) ;; *)
                    BEHIND="$BEHIND  lexichron update --project $proj"$'\n' ;; esac
            else
                BEHIND="$BEHIND  $RUNTIME run --app register-kernel $NEW_SIF    (the kernel $(basename "$(dirname "$spec")") runs $(basename "$img"))"$'\n'
            fi
        fi
    done
fi
if [ -n "$BEHIND" ]; then
    say ""
    say "Still on an older image (each is moved on its own, when its work allows):"
    printf '%s' "$BEHIND"
fi

UNUSED=()
for f in "$IMAGE_DIR"/lexichron-*.sif; do
    [ -f "$f" ] || continue
    case "$USED" in *"$f"$'\n'*) ;; *) UNUSED+=("$f") ;; esac
done
if [ ${#UNUSED[@]} -gt 0 ]; then
    say ""
    say "Image files that no project, kernel or command uses now:"
    for f in "${UNUSED[@]}"; do say "  $f ($(du -h "$f" 2>/dev/null | awk '{print $1}'))"; done
    if [ -t 0 ]; then
        say "A batch script written earlier names its image: a job still queued or running on one of these needs it."
        printf 'Delete them? [y/N] '
        read -r answer
        case "$answer" in
            y|Y|yes|Yes) for f in "${UNUSED[@]}"; do rm -f -- "$f" && say "Deleted $f"; done ;;
            *) say "Kept." ;;
        esac
    else
        say "Delete them when no queued job names one:  rm ${UNUSED[*]}"
    fi
fi

say ""
say "lexichron $VERSION is in use."
