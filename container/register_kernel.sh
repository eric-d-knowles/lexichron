#!/usr/bin/env bash
# register_kernel.sh
#
# Register this lexichron container image as a Jupyter kernel, so the
# notebooks in notebooks/ can be run against the image from JupyterLab,
# Positron or VS Code without installing anything in a conda environment.
#
# This script is shipped INSIDE the image and is run through Apptainer:
#
#   apptainer run --app register-kernel lexichron-0.2.0.sif [options]
#
# Options:
#   --bind DIR     Additional host directory to make visible inside the
#                  container. May be repeated. Common cluster data roots
#                  (/scratch, /vast, /gpfs, /work, /project, /projects, /data)
#                  are bound automatically when they exist on the host and
#                  are not already bound by the site configuration.
#   --name NAME    Kernel identifier (default: "lexichron"; it holds no
#                  version, so registering a newer image replaces the kernel).
#   --display NAME Display name in the kernel menu
#                  (default: "Python (lexichron 0.2.0)").
#   --python PATH  Python interpreter to run inside the container (default:
#                  the image's own). Used by the new-project app to point a
#                  kernel at a project's virtual environment.
#   --env K=V      Environment variable to set inside the container whenever
#                  the kernel or launcher runs. May be repeated.
#   --launcher P   Where to write the host-side launcher script (default:
#                  inside the kernelspec directory). The launcher runs the
#                  chosen Python inside the image with the right binds and
#                  environment, so it can be called by path from Slurm
#                  scripts: `/path/to/launcher script.py`.
#   --kernel-command P
#                  What the kernelspec runs (default: the launcher). The
#                  new-project app passes <project>/.venv/host-kernel, which
#                  starts the Slurm host bridge and then the launcher.
#
# Afterwards, restart Jupyter (or reload the VS Code / Positron window) and
# pick the kernel from the kernel menu.

set -euo pipefail

usage() { sed -n '2,37p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }

EXTRA_BINDS=()
KERNEL_NAME=""
DISPLAY_NAME=""
PYTHON="python"
ENVS=()
LAUNCHER=""
KERNEL_COMMAND=""

while [ $# -gt 0 ]; do
    case "$1" in
        --bind)    EXTRA_BINDS+=("$2"); shift 2 ;;
        --name)    KERNEL_NAME="$2"; shift 2 ;;
        --display) DISPLAY_NAME="$2"; shift 2 ;;
        --python)  PYTHON="$2"; shift 2 ;;
        --env)     ENVS+=("$2"); shift 2 ;;
        --launcher) LAUNCHER="$2"; shift 2 ;;
        --kernel-command) KERNEL_COMMAND="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $1"; usage ;;
    esac
done

# ---------------------------------------------------------------------------
# Which image are we running from? Apptainer sets this for every container.
# ---------------------------------------------------------------------------
IMAGE="${APPTAINER_CONTAINER:-${SINGULARITY_CONTAINER:-}}"
if [ -z "$IMAGE" ]; then
    echo "Error: this script must be run inside the lexichron image:"
    echo "  apptainer run --app register-kernel lexichron-<version>.sif"
    exit 1
fi

# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------
BASENAME="$(basename "$IMAGE" .sif)"                 # lexichron-0.2.0
VERSION="${BASENAME#lexichron-}"                     # 0.2.0 (or the basename if no prefix)
# The name carries no version: registering a newer image replaces the kernel
# under the name notebooks already hold. The menu's label says the version.
[ -n "$KERNEL_NAME" ]  || KERNEL_NAME="lexichron"
[ -n "$DISPLAY_NAME" ] || DISPLAY_NAME="Python (lexichron ${VERSION})"

# ---------------------------------------------------------------------------
# Bind mounts. Paths the site binds system-wide are visible in /proc/mounts
# right now; re-binding those only produces a warning at every kernel start,
# so they are recorded and skipped. Everything else is decided on the host at
# kernel start, by the small wrapper written into the kernelspec, so a data
# root that exists on the host is bound and one that does not is ignored.
# ---------------------------------------------------------------------------
SYSTEM_BOUND=""
MOUNTS="$(awk '{print $2}' /proc/mounts)"
for d in /scratch /vast /gpfs /work /project /projects /data "${EXTRA_BINDS[@]}"; do
    # Already visible if it, or a parent of it, is a mount point in here.
    p="$d"
    while [ "$p" != "/" ]; do
        if printf '%s\n' "$MOUNTS" | grep -qx "$p"; then
            SYSTEM_BOUND="$SYSTEM_BOUND $d"
            break
        fi
        p="$(dirname "$p")"
    done
done

CANDIDATES=""
for d in /scratch /vast /gpfs /work /project /projects /data "${EXTRA_BINDS[@]}"; do
    case " $CANDIDATES " in *" $d "*) continue ;; esac
    CANDIDATES="$CANDIDATES $d"
done
CANDIDATES="${CANDIDATES# }"

# ---------------------------------------------------------------------------
# Write the host-side launcher, then a kernelspec that calls it.
# ---------------------------------------------------------------------------
KERNEL_DIR="${JUPYTER_DATA_DIR:-$HOME/.local/share/jupyter}/kernels/${KERNEL_NAME}"
mkdir -p "$KERNEL_DIR"
[ -n "$LAUNCHER" ] || LAUNCHER="$KERNEL_DIR/launcher"
mkdir -p "$(dirname "$LAUNCHER")"
[ -n "$KERNEL_COMMAND" ] || KERNEL_COMMAND="$LAUNCHER"

ENV_ARGS=""
for kv in "${ENVS[@]-}"; do
    [ -n "$kv" ] && ENV_ARGS="$ENV_ARGS --env $(printf '%q' "$kv")"
done

cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
# Generated by lexichron register-kernel. Runs the project's Python inside the
# container image, with data roots bound and the project environment set:
#   $LAUNCHER script.py        (any python arguments)
#   $LAUNCHER -m pip install x
# Runs on the host. Regenerate by re-running register-kernel / new-project.
img=$(printf '%q' "$IMAGE")
py=$(printf '%q' "$PYTHON")
binds=""
for d in ${CANDIDATES}; do
  case " ${SYSTEM_BOUND} " in *" \$d "*) continue ;; esac
  [ -d "\$d" ] && binds="\$binds --bind \$d"
done
# NVIDIA GPUs: --nv makes the host's driver and devices visible inside the
# container. Decided here, at each start, because the same launcher runs on
# CPU nodes (where --nv only warns) and GPU nodes, and on GPU nodes in jobs
# that were given none of the GPUs (the driver is there, nvidia-smi lists no
# device). LEXICHRON_NV=1 forces it on, LEXICHRON_NV=0 off. Without a GPU,
# JAX is told to use the CPU (unless JAX_PLATFORMS is already set), so it
# does not print a CUDA traceback each time it starts while looking for one.
nv=""
case "\${LEXICHRON_NV:-auto}" in
  1) nv=" --nv" ;;
  0) ;;
  *) if [ -e /dev/nvidiactl ]; then
       if command -v nvidia-smi >/dev/null 2>&1; then
         nvidia-smi -L 2>/dev/null | grep -q '^GPU ' && nv=" --nv"
       else
         nv=" --nv"
       fi
     fi ;;
esac
[ -n "\$nv" ] || [ -n "\${JAX_PLATFORMS:-}" ] || nv=" --env JAX_PLATFORMS=cpu"
runtime=apptainer
command -v apptainer >/dev/null 2>&1 || { command -v singularity >/dev/null 2>&1 && runtime=singularity; }
exec "\$runtime" exec\$nv \$binds${ENV_ARGS} "\$img" "\$py" "\$@"
EOF
chmod 755 "$LAUNCHER"

python3 - "$KERNEL_DIR/kernel.json" "$KERNEL_COMMAND" "$DISPLAY_NAME" <<'EOF'
import json, sys
out, command, display = sys.argv[1:]
spec = {
    "argv": [command, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    "display_name": display,
    "language": "python",
    "metadata": {"debugger": True},
}
with open(out, "w") as fh:
    json.dump(spec, fh, indent=2)
    fh.write("\n")
EOF

echo "Registered kernel '${KERNEL_NAME}' -> ${KERNEL_DIR}/kernel.json"
echo "  image:          ${IMAGE}"
echo "  python:         ${PYTHON}"
echo "  launcher:       ${LAUNCHER}"
echo "  environment:    ${ENVS[*]:-(none)}"
echo "  display name:   ${DISPLAY_NAME}"
echo "  bound by site:  ${SYSTEM_BOUND:-(none)}"
echo "  bound on start: ${CANDIDATES} (whichever exist on this machine)"
echo ""
echo "Restart Jupyter (or reload the window in Positron/VS Code) and select"
echo "'${DISPLAY_NAME}' from the kernel menu."
echo ""
echo "To remove it later: jupyter kernelspec remove ${KERNEL_NAME}"
