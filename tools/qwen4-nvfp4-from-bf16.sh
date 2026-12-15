#!/bin/bash
# Runs qwen4-nvfp4-from-bf16.py in the recipe's container image.
set -uo pipefail

TOOLS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$TOOLS")"
RECIPE="$REPO/recipes/qwen4-35b-a3b-nvfp4-fast.yaml"
HF="${HF_HOME:-$HOME/.cache/huggingface}"
RED=$'\e[1;31m' CYAN=$'\e[1;36m' DIM=$'\e[2m' OFF=$'\e[0m'
[ -t 2 ] || RED= CYAN= DIM= OFF=

mkdir -p "$REPO/logs" 2>/dev/null
LOGNAME_="nvfp4-$(date +%Y%m%d-%H%M%S).log"
LOG="$REPO/logs/$LOGNAME_"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') wrapper: $*" >> "$LOG" 2>/dev/null; }
die() {
    log "ERROR $1 | hint: ${2:-} | exit ${3:-1}"
    echo "${RED}✖ $1${OFF}" >&2; [ -n "${2:-}" ] && echo "${CYAN}→ $2${OFF}" >&2
    echo "${DIM}log: $LOG${OFF}" >&2
    exit "${3:-1}"
}

case "${1:-}" in
    ""|-h|--help)
        echo "usage: $(basename "$0") SOURCE [--name NAME] [--check-only] [--force] [--plain] ..."
        echo "  SOURCE: Hugging Face repo id or a folder with BF16 safetensors"
        echo "  Writes \$HF_HOME/local/NAME-NVFP4 and recipes/local/NAME.yaml and NAME-lean.yaml."
        [ -z "${1:-}" ] && exit 2 || exit 0 ;;
esac

log "args: $*"
log "repo $REPO HF_HOME $HF free $(df -h --output=avail "$HF" 2>/dev/null | tail -1 | tr -d ' ')"
ln -sfn "$LOGNAME_" "$REPO/logs/latest.log" 2>/dev/null
command -v docker >/dev/null || die "docker is not installed" "install Docker with the NVIDIA container toolkit"
docker info >/dev/null 2>&1 || die "cannot talk to the Docker daemon" "start Docker, or add yourself to the docker group"
IMAGE=$(sed -n 's/^container: *//p' "$RECIPE" | head -1)
[ -n "$IMAGE" ] || die "no container: line in $RECIPE"
log "image $IMAGE"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "${CYAN}LINK${OFF} ${DIM}▸${OFF} pulling $IMAGE (about 42 GB, once)" >&2
    log "pulling $IMAGE"
    docker pull "$IMAGE" || die "could not pull $IMAGE" "check the network and disk space, then run again"
fi

if docker ps --format '{{.Image}} {{.Names}}' | grep -q 'vllm'; then
    log "vLLM container running: $(docker ps --format '{{.Names}}' | grep vllm | tr '\n' ' ')"
    echo "${RED}!${OFF} a vLLM container is running: $(docker ps --format '{{.Names}}' | grep vllm | tr '\n' ' ')" >&2
    echo "  The build needs about 20 GB of memory; stop it first: ./launch-cluster.sh --solo stop" >&2
    if [ -t 0 ]; then
        read -r -p "  Continue anyway? [y/N] " ans || ans=
        log "continue anyway? $ans"
        [[ "$ans" =~ ^[Yy]$ ]] || die "stopped: a vLLM container is running" "./launch-cluster.sh --solo stop, then run again"
    fi
fi

mkdir -p "$HF" || die "cannot create $HF"
MOUNTS=(-v "$HF:/hf" -v "$REPO:/repo")
PATHS="/hf=$HF;/repo=$REPO"
ARGS=()
for arg in "$@"; do
    if [ ${#ARGS[@]} -eq 0 ] && [ -d "$arg" ]; then
        src="$(cd "$arg" && pwd)"
        case "$src/" in
            "$HF"/*) arg="/hf/${src#"$HF"/}" ;;
            *) MOUNTS+=(-v "$src:/source:ro"); PATHS+=";/source=$src"; arg=/source ;;
        esac
    elif [[ "${prev:-}" == "--out" || "${prev:-}" == "--radix" ]]; then
        abs="$(realpath -m "$arg")"
        case "$abs/" in
            "$HF"/*) arg="/hf/${abs#"$HF"/}" ;;
            *) die "$prev must be under $HF when run in the container" "or run the .py directly with your own Python" ;;
        esac
    fi
    ARGS+=("$arg")
    prev="$arg"
done

log "docker args: ${ARGS[*]}"
TTY=()
[ -t 0 ] && [ -t 1 ] && TTY=(-it)
docker run --rm "${TTY[@]}" --gpus all --ipc=host \
    --user "$(id -u):$(id -g)" -v /etc/localtime:/etc/localtime:ro -e HOME=/tmp -e HF_HOME=/hf -e PYTHONDONTWRITEBYTECODE=1 \
    -e FORGE_LOG="/repo/logs/$LOGNAME_" -e FORGE_IMAGE="$IMAGE" \
    -e TERM="${TERM:-xterm-256color}" -e COLORTERM="${COLORTERM:-}" -e FORGE_PATHS="$PATHS" -e FORGE_REPO_NAME="$(basename "$REPO")" \
    "${MOUNTS[@]}" -w /repo --entrypoint python3 "$IMAGE" \
    /repo/tools/qwen4-nvfp4-from-bf16.py "${ARGS[@]}" 2> >(tee -a "$LOG" >&2)
rc=$?
log "container exit $rc"
case $rc in
    0|1|2|130) exit $rc ;;
    125) die "docker could not start the container" "check that the NVIDIA container toolkit works: docker run --rm --gpus all $IMAGE nvidia-smi" $rc ;;
    137) die "the build was killed, most likely out of memory" "stop the vLLM server (./launch-cluster.sh --solo stop) and run again" $rc ;;
    *) die "the build exited with code $rc" "run again with --debug for details" $rc ;;
esac
