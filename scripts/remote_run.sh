#!/usr/bin/env bash
source "$(dirname "$0")/btp_common.sh"
usage() {
    echo "Usage: $0 --list | [--tmux] [--approved-expensive] [--gpu INDEX MIN_FREE_MIB MAX_UTIL_PERCENT] NAME -- COMMAND [ARGS...]" >&2
    exit 2
}
mode=foreground
approved=no
gpu=
memory=0
limit=0
while (($#)); do
    case $1 in
        --list)
            [[ $# == 1 ]] || usage
            remote 'tmux -L "$namespace" list-sessions' | display
            exit ;;
        --tmux) mode=tmux ;;
        --approved-expensive) approved=yes ;;
        --gpu)
            [[ ${2:-} =~ ^[0-9]+$ && ${3:-} =~ ^[1-9][0-9]{0,5}$ && ${4:-} =~ ^(100|[1-9]?[0-9])$ ]] || usage
            gpu=$2; memory=$3; limit=$4; shift 3 ;;
        -*) usage ;;
        *) break ;;
    esac
    shift
done
[[ $# -ge 3 && $2 == -- ]] || usage
name=$1
valid_name "$name"
shift 2
[[ $1 != -* ]] || usage
if [[ $approved == no ]]; then
    [[ -z $gpu ]] || { echo "GPU use requires --approved-expensive" >&2; exit 2; }
    for arg in "$@"; do
        # A reminder, not a sandbox. Do not match unrelated paths like pretrained/.
        if [[ ${arg,,} =~ (^|[./_-])(train(ing)?|finetune|torchrun|deepspeed|accelerate)([0-9]*)([./_-]|$) ]]; then
            echo "Explicit expensive-job approval required" >&2; exit 2
        fi
    done
fi
# Command arguments become part of the reproducibility record.
for arg in "$@"; do
    case ${arg,,} in
        *password=*|*api_key=*|*api-key=*|*access_token=*|--token|--token=*|--password|--api-key|*://*:*@*)
            echo "Do not pass credentials to remote jobs" >&2; exit 2 ;;
    esac
done
revision=$(git rev-parse --verify HEAD)
inventory=$(python3 -I scripts/btp_sync.py --inventory)
gpu_check() {
    timeout -k 3 15 nvidia-smi || return 1
    local sample free busy
    sample=$(timeout -k 3 15 nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits) || return 1
    [[ $sample =~ ^([0-9]+),[[:space:]]*([0-9]+)$ ]] || return 1
    free=${BASH_REMATCH[1]}; busy=${BASH_REMATCH[2]}
    echo "GPU $gpu: $free MiB free, $busy% busy. Snapshot only, not reserved."
    (( free >= memory && busy <= limit )) || { echo "GPU thresholds not met" >&2; return 1; }
}
record_job() {
    python -I -B - "$revision" "$inventory" "$memory" "$limit" "$@" <<'PY'
import datetime, hashlib, importlib.metadata, json, os, pathlib, platform, re, sys
root = pathlib.Path.cwd()
revision, inventory, memory, limit, *argv = sys.argv[1:]
sources = {}
for name in json.loads(inventory):
    path = pathlib.Path(name)
    sources[name] = None
    if (path.resolve() == path.absolute() and path.is_file()
            and path.stat().st_nlink == 1 and path.stat().st_size <= 2097152):
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
files = {}
for i, arg in enumerate(argv):
    name = arg.split("=", 1)[-1]
    if i and argv[i-1] == "-m":
        name = name.replace(".", "/") + ".py"
    path = pathlib.Path(name)
    if (not re.fullmatch(r"[\w/-][\w./-]*", name) or path.is_absolute()
            or any(part.startswith(".") for part in path.parts)
            or re.search("secret|credential|password|auth|token|key|creds", name, re.I)
            or path.suffix not in {".py", ".sh", ".yaml", ".yml", ".toml", ".json", ".cfg", ".ini"}):
        continue
    if path.resolve() == path.absolute() and path.is_file() and path.stat().st_size <= 2097152:
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
info = dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            argv=argv, cwd=str(root), laptop_head=revision, remote_input_sha256=files, remote_sources=sources,
            python=sys.executable, version=platform.python_version(), host=platform.node(),
            gpu=os.environ["CUDA_VISIBLE_DEVICES"], min_free_mib=int(memory), max_util=int(limit),
            packages={d.name:d.version for d in importlib.metadata.distributions() if d.name})
with (pathlib.Path(os.environ["BTP_RUN_DIR"]) / "run.json").open("x") as f:
    json.dump(info, f, indent=2, sort_keys=True)
PY
}
run_job() {
    set -euo pipefail
    umask 077
    run=$1; gpu=$2; memory=$3; limit=$4; revision=$5; inventory=$6
    shift 6
    safe_path "$run"
    set -C
    trap 'printf "%s\n" "$?" > "$run/exit-code"' EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM
    safe_path "$run/output.log"
    safe_path "$run/artifacts"
    exec 8>"$run/output.log"
    exec 9<.
    flock -sn 9 || exit 75
    export BTP_RUN_DIR="$PWD/$run" BTP_OUTPUT_DIR="$PWD/$run/artifacts"
    export WANDB_MODE=offline SWANLAB_MODE=offline CUDA_VISIBLE_DEVICES="$gpu"
    mkdir "$BTP_OUTPUT_DIR"
    local arg
    local -a cmd=()
    for arg in "$@"; do
        case $arg in
            '{output}'|'{output}/'*) arg="$BTP_OUTPUT_DIR${arg:8}" ;;
            '{run}'|'{run}/'*) arg="$BTP_RUN_DIR${arg:5}" ;;
        esac
        cmd+=("$arg")
    done
    {
        record_job "${cmd[@]}"
        if [[ -n $gpu ]]; then gpu_check || exit 75; fi
        "${cmd[@]}"
    } 2>&1 | tee /proc/self/fd/8
}
remote "$(declare -f gpu_check record_job run_job)"'
mode=$1; run=$runs/$2; shift 2
safe_path "$run"
mkdir -p "$runs"
mkdir "$run"
if [[ $mode == tmux ]]; then
    job="set -eo pipefail; source \"\$1\"; conda activate \"\$2\"; shift 2; $(declare -f safe_path gpu_check record_job run_job); run_job \"\$@\""
    tmux -L "$namespace" new-session -d -s "${run##*/}" -c "$PWD" -e "PATH=$PATH" \
        -e PYTHONUNBUFFERED=1 -e PYTHONNOUSERSITE=1 \
        bash -c "$job" btp "$conda_init" "$conda_env" "$run" "$@"
    echo "Submitted $run; inspect output.log and exit-code"
else
    run_job "$run" "$@"
fi' "$mode" "$name" "$gpu" "$memory" "$limit" "$revision" "$inventory" "$@" | display
