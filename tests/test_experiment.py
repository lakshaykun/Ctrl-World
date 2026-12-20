"""CPU-only contract, input integrity and observation tests."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from configs.experiment import PAIR, SET, parser, validate
from scripts import experiment_runtime as runtime
from scripts.btp_sync import allowed

ROOT = Path(__file__).resolve().parents[1]


class Specification(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((ROOT / "configs/experiments/pairwise_droid_pilot.json").read_text())

    def test_archived_defaults(self):
        for module, epochs, batch, patience in ((PAIR, 50, 256, 8), (SET, 60, 128, 10)):
            args = parser(module).parse_args([])
            self.assertEqual((args.epochs, args.batch_size, args.patience), (epochs, batch, patience))
            self.assertEqual((args.weight_decay, args.learning_rate, args.seed), (0.0001, 0.0001, 42))
            self.assertEqual((args.device, args.margin, args.val_fraction), ("auto", 0.2, 0.2))

    def test_nondefault_weight_decay_is_forwarded(self):
        self.spec["options"]["--weight-decay"] = 1e-5
        self.assertEqual(parser(PAIR).parse_args(validate(self.spec)[3:]).weight_decay, 1e-5)

    def test_archive_round_trip_preserves_exact_command(self):
        self.assertEqual(validate(self.spec), validate(json.loads(json.dumps(self.spec, sort_keys=True))))

    def test_required_fields(self):
        for key in ("experiment", "dataset", "module", "architecture", "options", "seed"):
            spec = deepcopy(self.spec)
            del spec[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(spec)

    def test_wrong_parameters(self):
        for flag, value in [("--epoch", 2), ("--epochs", True), ("--batch-size", 0),
                            ("--learning-rate", "0.01"), ("--device", "auto"),
                            ("--output-dir", "other"), ("--seed", 0), ("--pairs", "../bad"),
                            ("--pairs", "/etc/hosts"), ("--pairs", ".hidden"),
                            ("--pairs", "data/private.key"), ("--margin", float("nan"))]:
            spec = deepcopy(self.spec)
            spec["options"][flag] = value
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                validate(spec)

    def test_wrong_metadata(self):
        for key, value in [("optimizer", "SGD"), ("module", "unknown"), ("loss", "mse"),
                           ("architecture", "other"), ("resources", {"min_ram_mib": -1}),
                           ("dependencies", {"torch": 5}), ("evaluation", "different"),
                           ("seed", False), ("unknown", True)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(self.spec | {key: value})

    def test_preflight_rejects_overrides_before_reading_data(self):
        info = dict(argv=validate(self.spec), output_dir="{output}", run_id="probe",
                    gpu="", packages={})
        plan = dict(spec="configs/experiments/pairwise_droid_pilot.json",
                    config_id=runtime.fingerprint(self.spec), run_id="probe")
        altered = list(info["argv"])
        altered[altered.index("--weight-decay") + 1] = "0.00001"
        with self.assertRaisesRegex(ValueError, "arguments"):
            runtime.preflight(plan, info | {"argv": altered})
        with self.assertRaisesRegex(ValueError, "dependency"):
            runtime.preflight(plan, info)

    def test_no_sensitive_sources(self):
        for name in ("remote-results/run/config.json", ".aws/key.py", "outputs/code.py",
                     "configs/password.json", "data/model.py", "scripts/btp.conf"):
            self.assertFalse(allowed(name, True))


class Evidence(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "example.npz"

    def test_streamed_and_changed(self):
        self.file.write_bytes(b"abc" * 1000000)
        first = runtime.dataset(self.file, "sample")
        self.assertEqual(first["size"], 3000000)
        self.assertEqual(first["sha256"], runtime.digest_file(self.file))
        self.file.write_bytes(b"modified")
        self.assertNotEqual(first["sha256"], runtime.dataset(self.file, "sample", first)["sha256"])

    def test_directory_manifest(self):
        self.file.write_bytes(b"a")
        other = self.root / "other.csv"
        other.write_text("a,b\n1,2")
        original = runtime.dataset(self.root, "sample")
        with patch.object(runtime, "digest_file", side_effect=AssertionError):
            self.assertEqual(original, runtime.dataset(self.root, "sample", original))
        other.unlink()
        self.assertNotEqual(original["sha256"], runtime.dataset(self.root, "sample", original)["sha256"])

    def test_missing_and_unsafe(self):
        self.assertEqual(runtime.dataset(self.file, "sample")["status"], "UNVERIFIED")
        self.file.symlink_to(self.root)
        with self.assertRaises(ValueError):
            runtime.dataset(self.root, "sample")
        with self.assertRaises(ValueError):
            runtime.artifacts(self.root)

    def test_artifact_formats(self):
        for name in ("weights.pt", "features.npz", "video.mp4"):
            (self.root / name).write_bytes(b"not executable")
        (self.root / "metrics.csv").write_text("acc\n0.7\n")
        items = runtime.artifacts(self.root)
        self.assertEqual(len(items), 4)
        self.assertEqual(items["metrics.csv"]["values"], [{"acc": "0.7"}])
        for name, info in items.items():
            self.assertEqual(info["sha256"], runtime.digest_file(self.root / name))

    def test_atomic_no_replace(self):
        runtime.write_new(self.file, {"ok": True})
        with self.assertRaises(FileExistsError):
            runtime.write_new(self.file, {"ok": False})
        self.assertEqual(runtime.read(self.file), {"ok": True})
        self.assertEqual(list(self.root.iterdir()), [self.file])

    def test_status(self):
        self.assertEqual([runtime.status(i) for i in (0, 1, 130, 143)],
                         ["completed", "failed", "interrupted", "interrupted"])
