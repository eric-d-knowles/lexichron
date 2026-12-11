#!/usr/bin/env bash
# install_ui.sh — write host-side `lexichron` and `lexichron-ui` commands for
# this image. (App names: `install` and, for compatibility, `install-ui`.)
#
# Runs INSIDE the image (apptainer run --app install lexichron.sif) and writes
# into the user's home directory, which is bind-mounted:
#   ~/.lexichron/host_bridge.sh   the Slurm helper, copied out of the image
#   ~/.lexichron/host_update.sh   what `lexichron update` runs (and the UI's
#                                 launcher, when the UI asks for a newer release)
#   ~/.local/bin/lexichron        runs any lexichron command inside the image
#   ~/.local/bin/lexichron-ui     starts the Slurm helper and the terminal UI
#
# Both commands re-pull the image if its file has disappeared (scratch
# filesystems get purged), using the registry reference recorded at install.
#
# Options:
#   --bin DIR        where to put the commands (default ~/.local/bin)
#   --bind DIR       extra host directory to bind at run time (repeatable)
#   --ref REF        registry reference for re-pulls, e.g.
#                    ghcr.io/eric-d-knowles/lexichron:0.2.0 (default: derived
#                    from the image file name)
#   --tmpdir DIR     APPTAINER_TMPDIR to use for pulls (default: beside the image)
#   --cachedir DIR   APPTAINER_CACHEDIR to use for pulls (default: beside the image)
#   --runtime NAME   the command the generated launchers run the image with:
#                    apptainer (default) or singularity (also read from
#                    $LEXICHRON_RUNTIME); a launcher falls back to whichever
#                    of the two is on the PATH
set -euo pipefail

BIN_DIR="$HOME/.local/bin"
EXTRA_BINDS=()
REF=""
TMPDIR_OPT=""
CACHEDIR_OPT=""
RUNTIME="${LEXICHRON_RUNTIME:-apptainer}"
while [ $# -gt 0 ]; do
    case "$1" in
        --bin)      BIN_DIR="$2"; shift 2 ;;
        --bind)     EXTRA_BINDS+=("$2"); shift 2 ;;
        --ref)      REF="$2"; shift 2 ;;
        --tmpdir)   TMPDIR_OPT="$2"; shift 2 ;;
        --cachedir) CACHEDIR_OPT="$2"; shift 2 ;;
        --runtime)  RUNTIME="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

IMAGE="${APPTAINER_CONTAINER:-${SINGULARITY_CONTAINER:-}}"
[ -n "$IMAGE" ] || { echo "Error: run this inside the image: apptainer (or singularity) run --app install lexichron.sif"; exit 1; }
IMAGE_DIR="$(dirname "$IMAGE")"

if [ -z "$REF" ]; then
    # lexichron-0.2.0.sif -> ghcr.io/eric-d-knowles/lexichron:0.2.0
    base="$(basename "$IMAGE" .sif)"
    ver="${base#lexichron-}"
    [ "$ver" = "$base" ] && ver="latest"
    REF="ghcr.io/eric-d-knowles/lexichron:${ver}"
fi
[ -n "$TMPDIR_OPT" ]   || TMPDIR_OPT="$IMAGE_DIR/apptainer-tmp"
[ -n "$CACHEDIR_OPT" ] || CACHEDIR_OPT="$IMAGE_DIR/apptainer-cache"

STATE_DIR="$HOME/.lexichron"
mkdir -p "$STATE_DIR" "$BIN_DIR"
cp /opt/lexichron/host_bridge.sh "$STATE_DIR/host_bridge.sh"
chmod 755 "$STATE_DIR/host_bridge.sh"
cp /opt/lexichron/host_update.sh "$STATE_DIR/host_update.sh.part"
chmod 755 "$STATE_DIR/host_update.sh.part"
mv -f "$STATE_DIR/host_update.sh.part" "$STATE_DIR/host_update.sh"

# Same bind logic as register_kernel.sh: skip what the site already binds.
MOUNTS="$(awk '{print $2}' /proc/mounts)"
SYSTEM_BOUND=""
CANDIDATES=""
for d in /scratch /vast /gpfs /work /project /projects /data "${EXTRA_BINDS[@]}"; do
    case " $CANDIDATES " in *" $d "*) continue ;; esac
    CANDIDATES="$CANDIDATES $d"
    p="$d"
    while [ "$p" != "/" ]; do
        if printf '%s\n' "$MOUNTS" | grep -qx "$p"; then SYSTEM_BOUND="$SYSTEM_BOUND $d"; break; fi
        p="$(dirname "$p")"
    done
done

# Shared prelude for both commands: locate (or re-pull) the image, set binds.
PRELUDE="$(cat <<PRE
img=$(printf '%q' "$IMAGE")
ref=$(printf '%q' "$REF")
unset BASH_ENV ENV     # environment-modules points these at its bash init, which the image cannot source
runtime=$(printf '%q' "$RUNTIME")
export APPTAINER_TMPDIR=$(printf '%q' "$TMPDIR_OPT") SINGULARITY_TMPDIR=$(printf '%q' "$TMPDIR_OPT")
export APPTAINER_CACHEDIR=$(printf '%q' "$CACHEDIR_OPT") SINGULARITY_CACHEDIR=$(printf '%q' "$CACHEDIR_OPT")
if ! command -v "\$runtime" >/dev/null 2>&1; then
  for c in apptainer singularity; do
    if command -v "\$c" >/dev/null 2>&1; then runtime="\$c"; break; fi
  done
fi
if ! command -v "\$runtime" >/dev/null 2>&1; then
  # Not on the PATH: a cluster that provides it as a module. Load it, as the
  # installer and the batch scripts do, so a fresh login needs no module load
  # first. The module command is a shell function; a script has it only when
  # the login shell exported it, so its init file is read when it did not.
  set +u
  if ! command -v module >/dev/null 2>&1 && [ -r "\${MODULESHOME:-/nonexistent}/init/bash" ]; then
    . "\$MODULESHOME/init/bash" >/dev/null 2>&1
  fi
  if command -v module >/dev/null 2>&1; then
    for m in apptainer singularity; do
      if module load "\$m" >/dev/null 2>&1 && command -v "\$m" >/dev/null 2>&1; then runtime="\$m"; break; fi
    done
  fi
  set -u
fi
if ! command -v "\$runtime" >/dev/null 2>&1; then
  echo "lexichron: neither 'apptainer' nor 'singularity' is on the PATH or loadable as a module; load your cluster's module for it, then run this again" >&2
  exit 127
fi
if [ ! -f "\$img" ]; then
  echo "lexichron: image \$img is missing (purged?); pulling oras://\$ref ..." >&2
  mkdir -p "\$(dirname "\$img")" "\$APPTAINER_TMPDIR" "\$APPTAINER_CACHEDIR"
  "\$runtime" pull "\$img" "oras://\$ref" || exit 1
fi
binds=""
for d in${CANDIDATES}; do
  case " ${SYSTEM_BOUND} " in *" \$d "*) continue ;; esac
  [ -d "\$d" ] && binds="\$binds --bind \$d"
done
PRE
)"

cat > "$BIN_DIR/lexichron" <<LAUNCHER
#!/usr/bin/env bash
# Generated by lexichron install. Runs a lexichron command inside the image:
#   lexichron acquire lexichron.yaml      lexichron --help
# "lexichron update" is the one command that runs here on the host: it moves
# these commands (and, with --project DIR, a project) to a newer release.
set -u
if [ "\${1:-}" = update ]; then
  shift
  exec bash "\$HOME/.lexichron/host_update.sh" --image $(printf '%q' "$IMAGE") --bin $(printf '%q' "$BIN_DIR") "\$@"
fi
$PRELUDE
exec "\$runtime" exec \$binds "\$img" lexichron "\$@"
LAUNCHER
chmod 755 "$BIN_DIR/lexichron"

cat > "$BIN_DIR/lexichron-ui" <<LAUNCHER
#!/usr/bin/env bash
# Generated by lexichron install. Starts the Slurm host helper and the
# lexichron terminal UI inside the image. Usage: lexichron-ui [lexichron.yaml]
set -u
$PRELUDE
# One bridge directory per UI session, so two sessions (another terminal, a
# tmux window, another login node) never serve each other's requests.
# Directories left on this host by sessions whose launcher is gone are removed.
host="\$(hostname -s 2>/dev/null || hostname)"
for d in "\$HOME"/.lexichron/bridge/"\$host"-*/; do
  [ -d "\$d" ] || continue
  pid="\${d%/}"; pid="\${pid##*-}"
  case "\$pid" in *[!0-9]*|"") continue ;; esac
  kill -0 "\$pid" 2>/dev/null || rm -rf "\$d"
done
BRIDGE_DIR="\$HOME/.lexichron/bridge/\$host-\$\$"
mkdir -p "\$BRIDGE_DIR"
bash "\$HOME/.lexichron/host_bridge.sh" "\$BRIDGE_DIR" &
BRIDGE_PID=\$!
stop_bridge() { touch "\$BRIDGE_DIR/stop"; kill \$BRIDGE_PID 2>/dev/null; wait \$BRIDGE_PID 2>/dev/null; rm -rf "\$BRIDGE_DIR"; }
trap stop_bridge EXIT
# (no exec: the EXIT trap above must run to stop the helper)
rc=0
"\$runtime" exec \$binds --env LEXICHRON_BRIDGE_DIR="\$BRIDGE_DIR" --env LEXICHRON_CAN_UPDATE=1 "\$img" lexichron ui "\$@" || rc=\$?
if [ \$rc -eq 75 ]; then
  # The UI asked for the newer release it was shown: install it, which writes
  # this command again, and open the UI on the new image.
  stop_bridge; trap - EXIT
  bash "\$HOME/.lexichron/host_update.sh" --image "\$img" --bin $(printf '%q' "$BIN_DIR") --runtime "\$runtime" --yes || exit \$?
  exec "\$0" "\$@"
fi
exit \$rc
LAUNCHER
chmod 755 "$BIN_DIR/lexichron-ui"

echo "Installed $BIN_DIR/lexichron and $BIN_DIR/lexichron-ui"
echo "  image: $IMAGE"
echo "  re-pull reference: oras://$REF"
case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "Note: $BIN_DIR is not on your PATH; add this to ~/.bashrc:"
       echo "      export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac
