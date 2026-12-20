"""Offline tests: no network, GPU, training or project writes."""
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace
import zipfile

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parent))
from scripts import btp_sync as sync, record_experiment as ledger


def command(*args, **kwargs):
    return subprocess.run(args, text=True, capture_output=True, **kwargs)


class Workflow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(contextlib.chdir(tmp.name))
        self.root = Path.cwd()
        self.remote = self.root / ".receiver"
        self.remote.mkdir()
        self.enterContext(patch.object(sync, "ROOT", str(self.remote)))
        command("git", "init", "-q", check=True)
        self.enterContext(patch.dict(os.environ, TEST_ROOT=tmp.name, PATH=tmp.name + ":" + os.environ["PATH"]))
        self.fake("ssh", 'while [[ $1 != btp-server ]]; do shift; done; shift; exec bash -c "$*"')

    def fake(self, name, script):
        path = self.root / name
        path.write_text("#!/bin/bash\n" + script + "\n")
        path.chmod(0o755)

    def review(self, *args):
        out = io.StringIO()
        with patch.object(sys, "argv", ["sync", *args]), contextlib.redirect_stdout(out):
            sync.main()
        return re.search("review ID: (.*)", out.getvalue())[1]

    def test_experiment_record(self):
        spec = Path("configs/experiments/pilot.json")
        spec.parent.mkdir(parents=True)
        spec.write_text(json.dumps(dict(experiment="pilot", dataset="droid", seed=42,
                                       architecture="SeedProbe", module="tests.synthetic_experiment", options={"--pairs": "input.txt"})))
        source = Path("tests/synthetic_experiment.py")
        source.parent.mkdir()
        source.write_text("pass")
        real = subprocess.check_output
        with patch.object(ledger.subprocess, "check_output") as call:
            call.side_effect = lambda args, **kw: "abc" if args[1] == "rev-parse" else real(args, **kw)
            run = ledger.start("pilot", "first", "v1")
            with self.assertRaises(FileExistsError):
                ledger.start("pilot", "first", "v1")
        with zipfile.ZipFile(run / "source.zip") as archive:
            self.assertEqual(archive.read(str(source)), b"pass")
        self.assertEqual(json.loads((run / "metadata.json").read_text())["seed"], 42)
        with self.assertRaises(ValueError):
            ledger.finish("pilot", "first", 0, {"log": "../outside"})
        (run / "metrics.json").write_text("{}")
        ledger.finish("pilot", "first", 19, {"training_metrics": "metrics.json"})
        self.assertEqual(json.loads((run / "completion.json").read_text())["status"], "failed")
        with self.assertRaises(FileExistsError):
            ledger.finish("pilot", "first", 0, {})

    def test_incomplete_start_and_missing_digest(self):
        config = Path("configs/experiments/probe.json")
        config.parent.mkdir(parents=True)
        config.write_text(json.dumps(dict(experiment="probe", dataset="sample", seed=1,
            architecture="SeedProbe", module="tests.synthetic_experiment", options={"--pairs": "input.txt"})))
        Path("tests").mkdir()
        Path("tests/synthetic_experiment.py").write_text("pass")
        real = subprocess.check_output
        with patch.object(ledger.subprocess, "check_output") as call:
            call.side_effect = lambda args, **kw: "abc" if args[1] == "rev-parse" else real(args, **kw)
            run = ledger.start("probe", "missing", "label")
            self.assertIsNone(json.loads((run / "metadata.json").read_text())["expected_input_sha256"])
            with self.assertRaisesRegex(ValueError, "UNVERIFIED"):
                ledger.plan("probe", "missing")
            with patch.object(ledger, "write_new", side_effect=OSError("interrupted")):
                with self.assertRaises(OSError):
                    ledger.start("probe", "partial", "v1")
            with self.assertRaises(FileExistsError):
                ledger.start("probe", "partial", "v1")
            with self.assertRaises(ValueError):
                ledger.finish("probe", "partial", 0, {})
            Path("input.txt").write_bytes(b"one")
            with self.assertRaisesRegex(ValueError, "digest"):
                ledger.start("probe", "wrong", "0" * 64)

    def test_snapshot_binding(self):
        Path("new.py").write_text("pass")
        with self.assertRaises(SystemExit):
            self.review("--snapshot", "0" * 64)
        review = self.review()
        with self.assertRaises(SystemExit):
            self.review("--only", "new.py", "--apply", review)
        self.assertFalse((self.remote / "new.py").exists())

    def test_experiment_boundaries(self):
        for name in ("..", "/tmp", "a/b", ".hidden"):
            with self.assertRaises(ValueError):
                ledger.run_path("pilot", name)
        Path("outputs").symlink_to(self.remote)
        with self.assertRaises(ValueError):
            ledger.run_path("pilot", "first")

    def test_untracked(self):
        for name in ("models/new/layers/m.py", "configs/a.yaml", "experiments/b.json",
                     "scripts/new.sh", "pyproject.toml", "requirements-dev.txt", "setup.cfg"):
            self.assertTrue(sync.allowed(name), name)
        self.assertTrue(sync.allowed("native/kernel.cu", True))
        for name in ("../bad.py", ".git/config", "models/.env.json", "data/a.py", "weights/a.json",
                     "remote-results/fetch/sample.py", "droid_benchmark_v1/meta.json", "scripts/record_experiment.py",
                     "dataset_example/foo.json", "configs/credentials.json", "eval/results/config.json",
                     "models/venv/bin/x.py", "checkpoints/x.pt", "scripts/btp_sync.py"):
            self.assertFalse(sync.allowed(name, True), name)

    def test_venv(self):
        Path("models").mkdir()
        Path("models/pyvenv.cfg").touch()
        self.assertFalse(sync.allowed("models/lib/a.py"))

    def test_secret(self):
        Path("config.json").write_text('{"api_key":"do-not-send"}')
        with self.assertRaises(ValueError):
            self.review()

    def test_local_symlink(self):
        Path("a.py").symlink_to("/etc/hosts")
        with self.assertRaises(ValueError):
            self.review()

    def test_remote_symlink(self):
        Path("models").mkdir()
        Path("models/a.py").touch()
        (self.remote / "models").symlink_to(self.root)
        with self.assertRaises(subprocess.CalledProcessError):
            self.review()

    def test_local_receiver(self):
        src = Path("models/new/a.py")
        src.parent.mkdir(parents=True)
        src.write_text("one")
        dest = self.remote / src
        review = self.review()
        self.assertFalse(dest.exists())
        src.write_text("changed")
        with self.assertRaises(SystemExit):
            self.review("--apply", review)
        self.review("--apply", self.review())
        self.assertEqual(dest.read_text(), "changed")
        src.write_text("next")
        review = self.review()
        dest.write_text("remote edit")
        with self.assertRaises(SystemExit):
            self.review("--apply", review)
        with self.assertRaises(SystemExit):
            self.review("--apply", self.review())
        self.review("--apply", self.review(), "--allow-conflict", str(src))
        self.assertEqual(dest.read_text(), "next")
        self.assertEqual(next((self.remote / ".btp-backups").glob("*/models/new/a.py")).read_text(), "remote edit")

    def test_invalid_arguments(self):
        for script, args in [
            ("remote_logs", ["../bad"]), ("fetch_results", ["results/../bad"]),
            ("remote_run", ["job", "--", "python", "-m", "training.train_wm"]),
            ("remote_run", ["--gpu", "0", "100", "10", "test", "--", "true"]),
            ("remote_run", ["--gpu", "0", "100", "101", "test", "--", "true"]),
            ("remote_run", ["test", "--", "true", "--password"]),
            ("fetch_results", [".git/config"]), ("fetch_results", ["--run", "../x"])]:
            self.assertEqual(command(HERE / (script + ".sh"), *args).returncode, 2)

    def test_remote_lock(self):
        import fcntl
        Path("a.py").write_text("hello")
        review = self.review()
        fd = os.open(self.remote, os.O_RDONLY)
        self.addCleanup(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_SH)
        with self.assertRaises(subprocess.CalledProcessError):
            self.review("--apply", review)
        self.assertFalse((self.remote / "a.py").exists())

    def test_extra(self):
        Path("kernel.cu").write_text("example")
        self.assertNotIn("kernel.cu", sync.snapshot(self.remote, []))
        self.assertIn("kernel.cu", sync.snapshot(self.remote, ["kernel.cu"]))

    def test_only(self):
        Path("one.py").touch()
        Path("two.py").touch()
        self.assertEqual(list(sync.snapshot(self.remote, [], ["two.py"])), ["two.py"])
        with self.assertRaises(ValueError):
            sync.snapshot(self.remote, [], ["../bad.py"])

    def test_pipelines(self):
        self.fake("python", 'printf "%s\\n" "$CUDA_VISIBLE_DEVICES:$*"')
        for version in (1, 2):
            script = HERE / "experiments" / f"run_inference_eval_v{version}.sh"
            env = dict(os.environ, BTP_OUTPUT_DIR=str(self.root / "artifacts"),
                       BTP_RUN_DIR=str(self.root), LPIPS_WEIGHTS="dummy", CUDA_VISIBLE_DEVICES="")
            self.assertEqual(command("bash", script, env=env).returncode, 2)
            env["CUDA_VISIBLE_DEVICES"] = "2"
            result = command("bash", script, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("2:-m inference.replay_dynamic_memory", result.stdout)
            self.assertIn("artifacts/rollouts", result.stdout)
            self.assertIn("artifacts/evaluation", result.stdout)

    def test_inventory_uses_working_files(self):
        source = Path("training/train_wm.py")
        source.parent.mkdir()
        source.touch()
        command("git", "add", str(source), check=True)  # disposable fixture repository
        source.unlink()
        current = Path("inference/replay_baseline.py")
        current.parent.mkdir()
        current.touch()
        self.assertNotIn(str(source), sync.source_names())
        self.assertIn(str(current), sync.source_names())
        self.assertFalse(sync.allowed("dataset_example/tool.py", True))
        self.assertFalse(sync.allowed("dataset_meta_info/tool.py", True))

    def test_windows_alias(self):
        Path("example.py").touch()
        Path("Example.py").touch()
        with self.assertRaises(ValueError):
            self.review()

    def mock_runner(self):
        # Replace only remote setup; execute the real transmitted Bash payload.
        (self.root / "python").symlink_to(sys.executable)
        self.fake("conda", "exit 0")
        self.fake("run", """printf '%s\\n' "$1"; echo error >&2; exit 19""")
        self.fake("ssh", """cmd=${!#}
cmd=${cmd//\\/mnt\\/d\\/Lakshay\\/Ctrl-World/$TEST_ROOT}
cmd=${cmd//\\/apps\\/miniforge3\\/etc\\/profile.d\\/conda.sh/\\/dev\\/null}
exec bash -c "$cmd" """)

    def test_managed_lifecycle(self):
        """Exercise real laptop commands and WSL payload against disposable files."""
        import shutil
        from scripts.reconcile import reconcile
        from scripts.experiment_runtime import digest_file, read
        from configs.experiment import PROBE, validate

        self.mock_runner()
        git = shutil.which("git")
        self.fake("git", f'if [[ $1 == rev-parse && ${{!#}} == HEAD ]]; then echo fixture; else exec {git} "$@"; fi')
        for name in ("scripts/__init__.py", "scripts/btp.conf", "scripts/btp_common.sh",
                     "scripts/btp_sync.py", "scripts/remote_run.sh", "scripts/record_experiment.py",
                     "scripts/experiment_runtime.py", "scripts/reconcile.py", "configs/__init__.py",
                     "configs/experiment.py", "tests/__init__.py", "tests/synthetic_experiment.py"):
            path = Path(name)
            path.parent.mkdir(exist_ok=True)
            shutil.copy(HERE.parent / name, path)
        spec = dict(experiment="probe", dataset="fixture", seed=17, architecture="SeedProbe",
                    module=PROBE, options={"--pairs": "input.txt"}, dependencies={"pip": "*"})
        config = Path("configs/experiments/probe.json")
        config.parent.mkdir()
        config.write_text(json.dumps(spec))
        Path("input.txt").write_text("synthetic")
        local = ledger.start("probe", "sample", "local")
        self.assertTrue(read(local / "metadata.json")["eligible_changes"])
        evidence = Path("logs/lakshay-btp/sample")
        runner = ["scripts/remote_run.sh", "--experiment", "probe", "sample", "--", *validate(spec)]
        self.assertNotEqual(command(*runner).returncode, 0)  # no reviewed snapshot yet
        identity = read(local / "metadata.json")["source_id"]
        # The fixture SSH endpoint already has identical files. Exercise the
        # zero-change review and approval path against this local copy only.
        with patch.object(sync, "ROOT", sync.SETTINGS["project"]):
            approval = self.review("--snapshot", identity)
            self.review("--snapshot", identity, "--apply", approval)
        result = command(*runner)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

        def verify(folder):
            return reconcile(local, folder, None, ledger.verify_archive)

        report = verify(evidence)
        self.assertEqual(report["status"], "PASS", report)
        self.assertEqual(read(evidence / "effective.json")["seeds"], {"python": 17})
        self.assertEqual(read(evidence / "execution.json")["exit_code"], 0)
        original = digest_file(evidence / "artifacts/sample.bin")
        cli = [sys.executable, "scripts/record_experiment.py", "verify", "probe", "sample", "--json"]
        result = command(*cli, "--evidence", evidence)
        self.assertEqual(json.loads(result.stdout), report)
        self.assertEqual(result.returncode, 0)
        for name, change, key, expected in [
            ("artifacts/sample.bin", b"changed", "checkpoint", "FAIL"),
            ("artifacts/sample.bin", None, "checkpoint", "FAIL"),
            ("artifacts/metrics.json", b'{"length":999}', "metrics", "FAIL"),
            ("artifacts/metrics.json", None, "metrics", "FAIL"),
            ("exit-code", b"19", "completion", "FAIL"),
            ("exit-code", b"130", "completion", "FAIL"),
            ("execution.json", None, "completion", "UNVERIFIED"),
            ("effective.json", None, "effective", "UNVERIFIED"),
        ]:
            with self.subTest(file=name, key=key, value=change), tempfile.TemporaryDirectory() as tmp:
                copy = Path(tmp) / "copy"
                shutil.copytree(evidence, copy)
                target = copy / name
                if change is None:
                    target.unlink()
                else:
                    target.write_bytes(change)
                altered = verify(copy)
                self.assertEqual(altered["checks"][key]["status"], expected, altered)
                self.assertNotEqual(altered["status"], "PASS")
                if change == b"changed":
                    failed = command(*cli, "--evidence", copy)
                    self.assertEqual(failed.returncode, 1)
                    self.assertEqual(json.loads(failed.stdout)["status"], "FAIL")
        for name, key, value, check in [
            ("run.json", "remote_sources", {}, "source"),
            ("run.json", "packages", {}, "dependencies"),
            ("inputs.json", "sha256", "bad", "dataset"),
            ("effective.json", "parsed", {"weight_decay": 1e-5}, "effective"),
            ("effective.json", "seeds", {"python": 1}, "randomness"),
            ("artifacts.json", "files", {}, "manifest"),
        ]:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                copy = Path(tmp) / "copy"
                shutil.copytree(evidence, copy)
                target = copy / name
                obj = read(target)
                obj[key] = value
                target.write_text(json.dumps(obj))
                self.assertEqual(verify(copy)["checks"][check]["status"], "FAIL")
        self.assertEqual(digest_file(evidence / "artifacts/sample.bin"), original)
        self.assertEqual(verify(evidence), report)
        # A partial retrieval cannot be mistaken for a verified checkpoint.
        with tempfile.TemporaryDirectory() as tmp:
            partial = Path(tmp) / "partial"
            shutil.copytree(evidence, partial, ignore=shutil.ignore_patterns("artifacts"))
            self.assertEqual(verify(partial)["status"], "UNVERIFIED")

        # Deliberately change only the input between laptop recording and execution.
        ledger.start("probe", "changed", "local")
        Path("input.txt").write_text("different")
        runner[3] = "changed"
        self.assertNotEqual(command(*runner).returncode, 0)
        self.assertFalse(Path("logs/lakshay-btp/changed/artifacts/sample.bin").exists())
        # Simulate a receiver-side deletion after the local plan has been checked.
        Path("input.txt").write_text("synthetic")
        ledger.start("probe", "missingfile", "local")
        runner[3] = "missingfile"
        remote_source = Path("tests/synthetic_experiment.py")
        ssh = (self.root / "ssh").read_text()
        try:
            (self.root / "ssh").write_text(ssh.replace("cmd=", "mv tests/synthetic_experiment.py .held\ncmd=", 1))
            result = command(*runner)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Remote source differs", result.stdout + result.stderr)
        finally:
            if Path(".held").exists():
                Path(".held").rename(remote_source)
            (self.root / "ssh").write_text(ssh)
        Path("input.txt").write_text("synthetic")
        for action in ("edit", "delete", "add"):
            with self.subTest(action=action):
                path = Path("tests/synthetic_experiment.py")
                saved = path.read_bytes()
                if action == "edit":
                    path.write_text("pass")
                elif action == "delete":
                    path.unlink()
                else:
                    Path("tests/added.py").touch()
                with self.assertRaises(ValueError):
                    ledger.plan("probe", "sample")
                path.write_bytes(saved)

    def test_generic_outputs(self):
        self.mock_runner()
        result = command(HERE / "remote_run.sh", "custom", "--", "python", "-c",
                         "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2])",
                         "{output}/score.json", "pretrained/weights")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        run = Path("logs/lakshay-btp/custom")
        self.assertEqual((run / "artifacts/score.json").read_text(), "pretrained/weights")
        meta = json.loads((run / "run.json").read_text())
        self.assertEqual(meta["gpu"], "")
        self.assertEqual(meta["argv"][-2], str((run / "artifacts/score.json").absolute()))
        self.assertEqual(meta["argv"][-1], "pretrained/weights")

    def test_foreground(self):
        self.mock_runner()
        result = command(HERE / "remote_run.sh", "job", "--", "run", "$(false); $HOME")
        self.assertEqual(result.returncode, 19, result.stderr)
        self.assertIn("$(false); $HOME", result.stdout)
        self.assertIn("error", result.stdout)
        self.assertEqual(Path("logs/lakshay-btp/job/exit-code").read_text().strip(), "19")
        tail = command(HERE / "remote_logs.sh", "job")
        self.assertEqual(tail.returncode, 0, tail.stderr)
        self.assertIn("$(false); $HOME", tail.stdout)
        self.assertEqual(command(HERE / "remote_logs.sh", "job", "--status").returncode, 19)
        self.assertEqual(command(HERE / "remote_logs.sh", "missing", "--status").returncode, 125)
        self.assertNotEqual(command(HERE / "remote_run.sh", "job", "--", "true").returncode, 0)

    def test_fetch_paths(self):
        import shutil
        self.mock_runner()
        scripts = self.root / "scripts"
        scripts.mkdir()
        for name in ("btp_common.sh", "btp.conf", "fetch_results.sh"):
            shutil.copy(HERE / name, scripts)
        result = self.root / "novel" / "exp1"
        result.mkdir(parents=True)
        (result / "score.json").write_text("{}")
        (result / "link").symlink_to("/etc/hosts")
        self.fake("rsync", 'printf "%s\\n" "${@: -2:1}"')
        for path in ("novel/exp1", "novel/exp1/score.json"):
            out = command(scripts / "fetch_results.sh", path)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn(path, out.stdout)
        self.assertNotEqual(command(scripts / "fetch_results.sh", "novel/exp1/link").returncode, 0)

    def test_thresholds(self):
        body = (HERE / "remote_run.sh").read_text().split("gpu_check() {")[1].split("\n}")[0]
        self.fake("python", "exit 0")
        for sample, ok in [("2000, 10", True), ("1999, 10", False), ("2000, 11", False), ("N/A", False)]:
            self.fake("nvidia-smi", f"echo '{sample}'")
            result = command("bash", "-c", "gpu=1; memory=2000; limit=10; gpu_check() {" + body + "\n}; gpu_check")
            self.assertEqual(result.returncode == 0, ok)

    def test_training_paths(self):
        tree = ast.parse((HERE.parent / "training" / "train_wm.py").read_text())
        scope = dict(wm_args=lambda: SimpleNamespace(output_dir="original"), os=os,
                     get_logger=Mock(), swanlab=Mock(), Accelerator=Mock(side_effect=StopIteration))
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(tree, "train_wm.py", "exec"), scope)
        parse = scope["parse_args"]
        self.assertEqual(parse([]).output_dir, "original")
        with self.assertRaises(SystemExit):
            parse(["--output-dir=a", "--output_dir=b"])
        args = parse(["--output_dir", "custom"])
        args.gradient_accumulation_steps = 1
        args.mixed_precision = "no"
        with self.assertRaises(StopIteration):
            scope["main"](args)
        self.assertTrue(Path("custom").is_dir())
        self.assertEqual(scope["Accelerator"].call_args.kwargs["project_dir"], "custom")
        self.assertEqual(scope["swanlab"].sync_wandb.call_args.kwargs["log_dir"], str(Path("custom").absolute()))


    def test_checkpoint_and_video(self):
        # Execute actual save statements without importing the GPU model stack.
        tree = ast.parse((HERE.parent / "training" / "train_wm.py").read_text())
        assignments = {n.targets[0].id: n for n in ast.walk(tree)
                       if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
        calls = {ast.unparse(n.value.func): n for n in ast.walk(tree)
                 if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)}
        scope = dict(args=SimpleNamespace(output_dir="custom", _explicit_output=True),
                     global_step=21, train_steps=21, id=3, os=os, model=Mock(),
                     torch=Mock(), accelerator=Mock(), mediapy=Mock(), videos=Mock())
        nodes = [assignments["save_path"], calls["torch.save"], assignments["videos_dir"],
                 assignments["filename"], calls["mediapy.write_video"]]
        exec(compile(ast.Module(nodes, []), "train_wm.py", "exec"), scope)
        self.assertEqual(scope["torch"].save.call_args.args[1], "custom/checkpoint-21.pt")
        self.assertEqual(scope["mediapy"].write_video.call_args.args[0],
                         "custom/samples/train_steps_21_3.mp4")


if __name__ == "__main__":
    unittest.main()
