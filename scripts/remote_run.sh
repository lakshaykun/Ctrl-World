#!/usr/bin/env bash
source "$(dirname "$0")/btp_common.sh"
usage() {
    echo "Usage: $0 --list | [--experiment EXPERIMENT] [--tmux] [--approved-expensive] [--gpu INDEX MIN_FREE_MIB MAX_UTIL_PERCENT] NAME -- COMMAND [ARGS...]" >&2
    exit 2
}
mode=foreground
experiment=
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
        --experiment) valid_name "${2:-}"; experiment=$2; shift ;;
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
plan=null
if [[ -n $experiment ]]; then
    plan=$(python3 -B scripts/record_experiment.py plan "$experiment" "$name" --dispatch)
fi
inventory="[$inventory,$plan]"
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
names, plan = json.loads(inventory)
for name in names:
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
run = pathlib.Path(os.environ["BTP_RUN_DIR"])
info.update(run_id=run.name, run_dir=str(run), output_dir=os.environ["BTP_OUTPUT_DIR"],
            log=str(run / "output.log"), kernel=platform.release(),
            os_release=platform.freedesktop_os_release().get("PRETTY_NAME"))
if plan:
    identity = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    if identity != plan["source_id"]:
        sys.exit("Remote source differs from recorded inventory")
    sys.path.insert(0, str(root))
    from scripts.experiment_runtime import environment, preflight, write_new
    environment(info)
    info["runtime_flags"] = {k: os.environ[k] for k in
                             ("WANDB_MODE", "SWANLAB_MODE", "PYTHONDONTWRITEBYTECODE")}
    preflight(plan, info)
    write_new(run / "run.json", info)
else:
    with (run / "run.json").open("x") as f:
        json.dump(info, f, indent=2, sort_keys=True)
PY
}
finish_job() {
    local code=$1 evidence_failed=0
    trap - EXIT
    set +e
    if [[ ${BTP_MANAGED:-} == 1 && -f $run/run.json ]]; then
        python -I -B - "$run" "$code" <<'PYFINAL'
import pathlib, sys
sys.path.insert(0, str(pathlib.Path.cwd()))
from scripts.experiment_runtime import finalize
finalize(pathlib.Path(sys.argv[1]), int(sys.argv[2]))
PYFINAL
        if [[ $? != 0 ]]; then
            echo "Incomplete evidence" >&2
            evidence_failed=1
        fi
    fi
    date -u +%FT%TZ > "$run/finished-utc"
    printf "%s\n" "$code" > "$run/exit-code" || exit 125
    if (( evidence_failed && code == 0 )); then exit 125; fi
    exit "$code"
}
run_job() {
    set -euo pipefail
    umask 077
    run=$1; gpu=$2; memory=$3; limit=$4; revision=$5; inventory=$6
    shift 6
    safe_path "$run"
    set -C
    unset BTP_MANAGED
    if [[ $inventory != *,null] ]]; then
        export BTP_MANAGED=1 PYTHONDONTWRITEBYTECODE=1
        unset PYTHONPATH
    fi
    trap 'finish_job "$?"' EXIT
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
        if [[ -n $gpu ]]; then gpu_check || exit 75; fi
        record_job "${cmd[@]}" || exit 78
        "${cmd[@]}"
    } 2>&1 | tee /proc/self/fd/8
}
remote "$(declare -f gpu_check record_job finish_job run_job)"'
mode=$1; run=$runs/$2; shift 2
safe_path "$run"
mkdir -p "$runs"
mkdir "$run"
if [[ $mode == tmux ]]; then
    job="set -eo pipefail; source \"\$1\"; conda activate \"\$2\"; shift 2; $(declare -f safe_path gpu_check record_job finish_job run_job); run_job \"\$@\""
    tmux -L "$namespace" new-session -d -s "${run##*/}" -c "$PWD" -e "PATH=$PATH" \
        -e PYTHONUNBUFFERED=1 -e PYTHONNOUSERSITE=1 \
        bash -c "$job" btp "$conda_init" "$conda_env" "$run" "$@"
    echo "Submitted $run; inspect output.log and exit-code"
else
    run_job "$run" "$@"
fi' "$mode" "$name" "$gpu" "$memory" "$limit" "$revision" "$inventory" "$@" | display
