#!/usr/bin/env bash
source "$(dirname "$0")/btp_common.sh"
batch=history-20261220a
mode=summary
while (($#)); do
    case $1 in
        --batch) batch=${2:?}; shift ;;
        --logs|--details|--json|--success) mode=$1 ;;
        *) echo "Usage: scripts/check_history.sh [--batch NAME] [--details|--json|--logs|--success]" >&2; exit 2 ;;
    esac
    shift
done
valid_name "$batch"
if [[ $mode == --logs ]]; then exec scripts/remote_logs.sh "$batch"; fi
remote '
run=$runs/$1
safe_path "$run/artifacts/status.json"
safe_path "$run/exit-code"
session=no
if tmux -L "$namespace" has-session -t "=$1" 2>/dev/null; then session=yes; fi
python -I -B - "$run" "$session" "$2" << "PY"
import json,sys,time
from pathlib import Path
root=Path(sys.argv[1])
session=sys.argv[2]=="yes"
mode=sys.argv[3]
path=root/"artifacts/status.json"
exit_file=root/"exit-code"
code=exit_file.read_text().strip() if exit_file.exists() else None
data=json.loads(path.read_text()) if path.exists() else dict(batch=root.name,state="QUEUED" if session else "NOT_STARTED",jobs={})
data.update(reachable=True,session=session,exit_code=code)
if path.exists():
    import hashlib
    data["status_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
if not session and root.exists() and code is None:
    data["state"]="INTERRUPTED"
elif code not in (None,"0"):
    data["state"]="FAILED" if data["state"]!="BLOCKED" else "BLOCKED"
elif code=="0" and data["state"]!="COMPLETED":
    data["state"]="INCOMPLETE"
elif data["state"]=="COMPLETED" and code is None:
    data["state"]="FINALIZING"
jobs=data["jobs"]
if data["state"]=="INTERRUPTED":
    for j in jobs.values():
        if j["state"]=="RUNNING":j["state"]="INTERRUPTED"
ok=data["state"]=="COMPLETED" and code=="0" and bool(jobs) and all(j["state"]=="COMPLETED" and j.get("validated") for j in jobs.values() if j["total"])
data["required_success"]=ok
if mode=="--json":
    print(json.dumps(data))
else:
    print("Reachable:",root,"state:",data["state"],"tmux:",session,"exit:",code,"runnable suite validated:",ok)
    print("GPU:",data.get("gpu"),"PID:",data.get("pid"),"log:",root/"output.log","results:",root/"artifacts")
    if "started" in data: print("Elapsed seconds:",int(data.get("ended",time.time())-data["started"]),"last update:",data["updated"])
    if data.get("error"):print(data["error"])
    if data.get("status_sha256"):print("Status SHA256:",data["status_sha256"])
    print("Completed units:",sum(j["done"] for j in jobs.values()),"/",sum(j["total"] for j in jobs.values()))
    for name,j in jobs.items():
        if mode=="--details" or j["state"] not in ("PLANNED","COMPLETED"):
            print(name,j["state"],j["done"],"/",j["total"],j.get("error",""))
if mode=="--success" and not ok:sys.exit(1)
PY' "$batch" "$mode" | display
