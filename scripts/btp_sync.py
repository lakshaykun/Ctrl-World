"""Laptop-only source selection, preview and guarded rsync."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import sys

SETTINGS = dict(line.split("=", 1) for line in Path(__file__).with_name("btp.conf").read_text().splitlines()
                if line and not line.startswith("#"))
HOST, ROOT = SETTINGS["host"], SETTINGS["project"]
if not re.fullmatch(r"[\w][\w.-]*", HOST) or not re.fullmatch(r"/[\w./-]+", ROOT) or ".." in ROOT:
    raise ValueError("Unsafe SSH target")
SSH = shlex.split("ssh -o BatchMode=yes -o ForwardAgent=no -o ClearAllForwardings=yes -o ConnectTimeout=12")
LOCAL = {"scripts/" + name for name in (
    "btp.conf", "btp_common.sh", "btp_sync.py", "sync.sh", "remote_run.sh", "remote_info.sh",
    "record_experiment.py", "reconcile.py", "gpu_status.sh", "fetch_results.sh", "remote_logs.sh", "check_history.sh", "test_btp.py")}
DATA_CODE = {"dataset/__init__.py", "dataset/dataset_droid_exp33.py"}
BLOCK = re.compile(r"(^|/)(data(set)?s?|dataset_example|dataset_meta_info|retrieval_data|synthetic_traj|remote-results|droid_benchmark_v1|evaluation_results|"
                   r"envs?|venv|virtualenv|node_modules|site-packages|logs?|wandb|swanlog|weights?|"
                   r"outputs?|results?|runs?|artifacts?|checkpoints?|model_ckpt|ckpt|cache|build|dist)(/|$)"
                   r"|(?:^|/)(?:dataset|checkpoint|weights|ckpt|venv|secrets?)[_.-]|secret|creds?|password|private.key|api.key|token|auth|id_rsa|id_ed25519|credentials", re.I)
SECRET = re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY|sk-[a-zA-Z0-9_-]{20,}|AKIA[A-Z0-9]{16}|"
                    rb"(?im:^\s*(?:api[_-]?key|password|access[_-]?key|token|secret)\s*:\s*\S+)|"
                    rb"gh[pousr]_[a-zA-Z0-9]{20,}|://[^/\s:]+:[^/\s]+@|"
                    rb'''(?i:(?:api[_-]?key|password|access[_-]?key|token|secret)\s*["']?\s*[:=]\s*["'][^"']+["'])''')
PACKAGES = {"pyproject.toml", "setup.cfg", "Pipfile", "Pipfile.lock", "poetry.lock",
            "uv.lock", "environment.yml", "environment.yaml", "Makefile", "Dockerfile"}


def allowed(name, explicit=False):
    if name in LOCAL or not re.fullmatch(r"[A-Za-z0-9_+@-][\w.+@-]*(/[A-Za-z0-9_+@-][\w.+@-]*)*", name, re.ASCII):
        return False
    p = Path(name)
    if (name not in DATA_CODE and BLOCK.search(name)) or any((parent / "pyvenv.cfg").exists() or
                                 (parent / "conda-meta").exists() for parent in p.parents):
        return False
    if name in DATA_CODE:
        return True
    if explicit:
        return p.suffix.lower() in {".md", ".rst", ".cpp", ".cu", ".h", ".hpp", ".c", ".ini",
                                    ".toml", ".cfg", ".jinja", ".py", ".sh", ".yaml", ".yml", ".json"} or p.name in PACKAGES
    if p.suffix in {".py", ".pyi", ".sh", ".bash"} and p.parts[0] not in {"docs", "vendor", "third_party"}:
        return True
    root = len(p.parts) == 1 or p.parts[0] in {
        "scripts", "models", "eval", "src", "configs", "config", "experiments", "tests", "requirements"}
    return root and (p.suffix in {".yaml", ".yml", ".json", ".toml", ".ini", ".cfg"} or p.name in PACKAGES
                     or re.fullmatch(r"(requirements|constraints)[\w.-]*\.(txt|in)", p.name))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_names():
    names = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"])
    # Unstaged deletions are still listed by --cached. Keep symlinks for
    # snapshot's explicit rejection, including dangling links.
    paths = (os.fsdecode(name) for name in names.split(b"\0") if name)
    return {name for name in paths if allowed(name) and os.path.lexists(name)}


def snapshot(dest, extras, only=()):
    selected = set(only) if only else source_names()
    for name in only:
        if not allowed(name) and not allowed(name, True):
            raise ValueError(f"Unsafe source: {name!r}")
    for name in extras:
        if not allowed(name, True):
            raise ValueError(f"Not approved source type/path: {name!r}")
        selected.add(name)
    if len({n.casefold() for n in selected}) != len(selected):
        raise ValueError("Ambiguous names on Windows-backed storage")
    result = {}
    for name in sorted(selected):
        path = Path(name)
        if path.resolve() != path.absolute():
            raise ValueError(f"Symlink refused: {name}")
        if not path.exists() and name not in extras and not only:
            continue  # Local deletions never propagate.
        if not path.is_file() or path.stat().st_size > 2**21 or path.stat().st_nlink != 1:
            raise ValueError(f"Unsafe file or over 2 MiB: {name}")
        data = path.read_bytes()
        if b"\0" in data or SECRET.search(data):
            raise ValueError(f"Possible credential or binary: {name}")
        data.decode("utf8")
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        target.chmod(0o755 if os.access(path, os.X_OK) else 0o644)
        result[name] = digest(data)
    return result


# Fixed SSH inspection command. Only relative names and hashes cross during review.
CHECK = """
import hashlib,json,pathlib,sys
root=pathlib.Path.cwd()
def check(name):
    p=root/name
    if p.resolve()!=p or p.is_symlink() or root not in p.parents:
        sys.exit("Unsafe remote path: "+name)
    if not p.exists(): return None
    if not p.is_file() or p.stat().st_nlink!=1 or p.stat().st_size>2097152:
        sys.exit("Unsafe remote file: "+name)
    return hashlib.sha256(p.read_bytes()).hexdigest()
expected=json.load(sys.stdin)
actual={n:check(n) for n in expected}
if len(sys.argv)>1:
    if actual!=expected: sys.exit("Remote changed; preview again")
    backup=root/sys.argv[1]
    if backup.resolve()!=backup: sys.exit("Unsafe backup path")
    backup.mkdir(parents=True,exist_ok=False)
else: print(json.dumps(actual))
"""


def changes(local, remote, baseline):
    return {n: ("NEW" if remote[n] is None and n not in baseline else
                "UPDATE" if remote[n] == baseline.get(n) else "CONFLICT")
            for n in local if remote[n] != local[n]}


def receipt_path(identity):
    if not re.fullmatch("[a-f0-9]{64}", identity):
        raise ValueError("Invalid source ID")
    target = digest(f"{HOST}:{ROOT}".encode())[:16]
    return Path(subprocess.check_output(
        ["git", "rev-parse", "--git-path", f"btp-approved-{target}-{identity}.json"],
        text=True).strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", action="append", default=[], metavar="FILE")
    parser.add_argument("--inventory", action="store_true", help="Print eligible local names only")
    parser.add_argument("--include", action="append", default=[], metavar="FILE")
    parser.add_argument("--apply", metavar="REVIEW_ID")
    parser.add_argument("--allow-conflict", action="append", default=[], metavar="FILE")
    parser.add_argument("--snapshot", help="Require this full recorded source identity")
    args = parser.parse_args()
    if args.inventory:
        print(json.dumps(sorted(source_names())))
        return
    if args.only and args.include:
        parser.error("Use --only or --include, not both")
    target_id = digest(f"{HOST}:{ROOT}".encode())[:16]
    state = Path(subprocess.check_output(["git", "rev-parse", "--git-path", f"btp-baseline-{target_id}.json"], text=True).strip())
    with tempfile.TemporaryDirectory() as tmp:
        local = snapshot(Path(tmp), args.include, args.only)
        identity = digest(json.dumps(local, sort_keys=True).encode())
        if args.snapshot and identity != args.snapshot:
            parser.error("Selected files differ from recorded source snapshot")
        print("source ID:", identity)
        prefix = f'cd {ROOT} && test "$(pwd -P)" = {ROOT} && '
        raw = subprocess.check_output([*SSH, HOST, prefix + "python3 -I -c " + shlex.quote(CHECK)],
                                      input=json.dumps(local).encode())
        remote = json.loads(raw)
        if remote.keys() != local.keys() or any(
                value is not None and not re.fullmatch("[0-9a-f]{64}", value)
                for value in remote.values()):
            raise ValueError("Incomplete remote inventory")
        base = json.loads(state.read_text()) if state.exists() else {}
        for name in local.keys() - base.keys():
            old = subprocess.run(["git", "show", "HEAD:" + name], capture_output=True)
            if not old.returncode:
                base[name] = digest(old.stdout)
        plan = changes(local, remote, base)
        review = digest(json.dumps([HOST, ROOT, local, remote, plan, args.snapshot, args.only, args.include], sort_keys=True).encode())[:20]
        for name, status in plan.items():
            print(status, name, remote[name] or "-", "->", local[name])
        print(f"{len(local)} sources checked; {len(plan)} changes; review ID: {review}", flush=True)
        if not args.apply:
            return
        if args.apply != review or set(args.allow_conflict) != {n for n in plan if plan[n] == "CONFLICT"}:
            parser.error("Preview changed or conflict list not explicitly approved")
        if plan:
            backup = ".btp-backups/" + os.urandom(16).hex()
            expected = json.dumps(remote)
            guard = f"printf %s {shlex.quote(expected)} | python3 -I -c {shlex.quote(CHECK)} {backup} && exec rsync \"$@\""
            receiver = prefix + "flock -n . bash -c " + shlex.quote(guard) + " btp"
            subprocess.run(["rsync", "-e", shlex.join(SSH), "-ic", "--no-links", "--from0",
                            "--files-from=-", "--backup", "--backup-dir=" + backup,
                            "--rsync-path=" + receiver, tmp + "/", HOST + ":" + ROOT + "/"],
                           input=b"".join(n.encode() + b"\0" for n in plan), check=True)
            print("Remote backup:", backup)
        with tempfile.NamedTemporaryFile(dir=state.parent, mode="w", delete=False) as f:
            json.dump({**base, **local}, f)
        os.replace(f.name, state)
        if args.snapshot:
            receipt = receipt_path(identity)
            with tempfile.NamedTemporaryFile(dir=receipt.parent, mode="w", delete=False) as f:
                json.dump(dict(source_id=identity, review_id=review, changes=plan), f)
            os.replace(f.name, receipt)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Sync stopped: {error}")
