import json
import unittest
from scripts.experiments.history_batch import SPEC, plan, schedule, feasible

try:
    import torch
except ImportError:
    torch = None


class Batch(unittest.TestCase):
    def test_dependencies(self):
        cfg = json.loads(SPEC.read_text())
        for failure in ("smoke-baseline", "smoke-srhs", None):
            state = plan(cfg)

            def execute(key, j):
                if key == failure:
                    return
                j.update(done=j["total"], validated=True)

            schedule(state, execute, lambda: None, lambda j: True)
            self.assertEqual(state["state"], "FAILED" if failure else "COMPLETED")
            self.assertEqual(
                state["jobs"]["full-srhs"]["state"],
                "BLOCKED" if failure else "COMPLETED",
            )
            self.assertEqual(
                state["jobs"]["full-recent"]["state"],
                "BLOCKED" if failure == "smoke-baseline" else "COMPLETED",
            )
        self.assertFalse(
            feasible(
                dict(total=1, seconds=100, bytes=100, peak_mib=20),
                dict(total=12),
                20,
                10**12,
                cfg,
            )
        )
        cfg["full"]["ids"] = cfg["fit"]["ids"]
        with self.assertRaises(ValueError):
            plan(cfg)


@unittest.skipUnless(torch, "requires PyTorch")
class HistoryTests(unittest.TestCase):
    def setUp(self):
        from models.memory.history_selection.replay import Boundary, context

        torch.set_num_threads(1)
        torch.manual_seed(1)
        self.records = [
            Boundary(
                i * 4, torch.full((1, 4, 72, 40), float(i)), torch.full((7,), float(i))
            )
            for i in range(10)
        ]
        self.plan = torch.full((5, 7), 9.0)
        self.ctx = context(self.records, self.plan)

    def test_alignment(self):
        from models.memory.history_selection.replay import choose, pack, slots, context

        for n in range(10):
            c = context(self.records[: n + 1], torch.full((5, 7), float(n)))
            idx, _ = choose("baseline", c, 0)
            actual = [0] * 24 + list(range(1, n + 1))
            self.assertEqual(idx, [actual[k] for k in (0, 0, -8, -6, -4, -2)])
        state = torch.get_rng_state()
        idx, _ = choose("random", self.ctx, 4)
        self.assertEqual(idx, choose("random", self.ctx, 4)[0])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        h, p = pack(self.records, idx, self.plan)
        self.assertEqual(p[:6, 0].tolist(), idx)
        for view in (0, 24, 48):
            self.assertEqual(h[0, :, 0, view, 0].tolist(), idx)
        for bad in ([1, 1], [2, 1], [-1], [9]):
            with self.assertRaises(ValueError):
                slots(bad, 9)
        with self.assertRaises(ValueError):
            context(self.records, self.plan + 1)
        with self.assertRaises(ValueError):
            context(self.records[::-1], self.plan)
        with self.assertRaises(ValueError):
            context([], self.plan)

    def test_methods(self):
        from models.memory.history_selection import METHODS, Oracle
        from models.memory.history_selection.replay import choose

        def predictor(current, actions, memory, *, seed, edges):
            return torch.ones(5, 2) * (
                len(memory["end"]) + seed + (0 if edges is None else edges.sum())
            )

        y = torch.zeros(5, 2)
        oracle = Oracle(predictor, self.ctx, y, alternative=(self.plan, y))
        for name, cls in METHODS.items():
            with self.subTest(name=name):
                net = cls(48, 7, 7)
                kwargs = dict(invalidation=torch.zeros(9, 9)) if name == "simr" else {}
                loss = net.train_step(self.ctx, oracle, 2, **kwargs)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                idx, _ = choose(name, self.ctx, 1, net.eval(), predictor)
                self.assertEqual(len(idx), 6)
                self.assertEqual(sorted(idx), idx)
                self.assertLessEqual(max(idx), 9)
                self.assertEqual(idx, choose(name, self.ctx, 1, net, predictor)[0])
        with self.assertRaises(ValueError):
            choose("srhs", self.ctx, 1, net)
        with self.assertRaises(RuntimeError):
            METHODS["atdr"](48, 7, 7).load_state_dict(net.state_dict())

    def test_invalid(self):
        from dataclasses import replace
        from models.memory.history_selection import METHODS
        from models.memory.history_selection.replay import choose

        for bad in (
            dict(current_time=31),
            dict(a=self.ctx.a * float("inf")),
            dict(z=self.ctx.z * float("nan")),
        ):
            with self.assertRaises(ValueError):
                replace(self.ctx, **bad)
        net = METHODS["srhs"](48, 7, 7).eval()
        with torch.no_grad():
            net.q_proj.weight.fill_(float("nan"))
        with self.assertRaises(ValueError):
            choose("srhs", self.ctx, 1, net)

    def test_replay_never_uses_next_reference(self):
        from unittest.mock import patch
        import tempfile
        from pathlib import Path
        import numpy as np
        from inference.history_replay import replay
        from eval.scripts.data_loader import load_sample

        class Fake:
            device = "cpu"
            seen = []

            def get_traj_info(self, identity, steps, split):
                views = [torch.full((steps, 4, 24, 40), 99.0) for _ in range(3)]
                for v in views:
                    v[0] = 0
                return np.zeros((steps, 7)), None, None, views, "test", np.arange(steps)

            def forward_wm(self, cond, reference, current, his_cond, **kwargs):
                self.seen.append(current.mean().item())
                assert his_cond.max() < 99
                gt = np.zeros((3, 5, 192, 320, 3), dtype=np.uint8)
                return (
                    None,
                    gt,
                    gt + 1,
                    torch.full((3, 5, 4, 24, 40), float(len(self.seen))),
                )

        fake = Fake()
        with tempfile.TemporaryDirectory() as d, patch("torch.cuda.synchronize"):
            result = replay(fake, "baseline", None, "test", 3, 17, Path(d))
            self.assertEqual(fake.seen, [0, 1, 2])
            self.assertEqual(len(result["frames"]), 36)
            self.assertEqual(result["means"]["mse"], 1)
            self.assertEqual(
                load_sample(next(Path(d).glob("*.npz"))).trajectory_id, "test"
            )


class Resume(unittest.TestCase):
    def test_reuse_and_tamper(self):
        from scripts.experiments.history_batch import reuse, digest, write
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            old = Path(d) / "old"
            folder = old / "smoke-baseline"
            folder.mkdir(parents=True)
            file = folder / "metrics.json"
            file.write_text("{}")
            catalog = folder / "artifacts.json"
            write(catalog, {file.name: digest(file)})

            def batch():
                return dict(
                    plan(json.loads(SPEC.read_text())), source_id="a", input_id="b"
                )

            original = batch()
            original["jobs"]["smoke-baseline"].update(
                state="COMPLETED", validated=True, catalog_sha256=digest(catalog)
            )
            write(old / "status.json", original)
            pin = digest(old / "status.json")
            new = batch()
            reuse(new, Path(d) / "new", old, pin)
            self.assertTrue(new["jobs"]["smoke-baseline"]["validated"])
            file.write_text("corrupted")
            with self.assertRaises(ValueError):
                reuse(batch(), Path(d) / "bad", old, pin)


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
class Device(unittest.TestCase):
    def test_gpu(self):
        from models.memory.history_selection.replay import Boundary, context, choose
        from models.memory.history_selection import SRHS

        record = Boundary(
            0,
            torch.zeros(1, 4, 72, 40, device="cuda", dtype=torch.bfloat16),
            torch.zeros(7, device="cuda"),
        )
        ctx = context([record], torch.zeros(5, 7, device="cuda"))
        self.assertEqual(
            choose("srhs", ctx, 0, SRHS(48, 7, 7).cuda().eval())[0], [0] * 6
        )


class Monitor(unittest.TestCase):
    def test_status_requires_exit_and_validation(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        # Execute the same isolated, stdlib-only status reader as the SSH monitor.
        source = (
            Path("scripts/check_history.sh")
            .read_text()
            .split('<< "PY"\n', 1)[1]
            .split("\nPY'", 1)[0]
        )
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "run"

            def check(session="no"):
                out = subprocess.check_output(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        "-c",
                        source,
                        str(root),
                        session,
                        "--json",
                    ]
                )
                return json.loads(out)

            self.assertEqual(check()["state"], "NOT_STARTED")
            (root / "artifacts").mkdir(parents=True)
            self.assertEqual(check("yes")["state"], "QUEUED")
            status = root / "artifacts/status.json"
            job = dict(state="RUNNING", total=1, done=0)
            status.write_text(json.dumps(dict(state="RUNNING", jobs=dict(smoke=job))))
            self.assertEqual(check()["jobs"]["smoke"]["state"], "INTERRUPTED")
            self.assertEqual(check("yes")["state"], "RUNNING")
            job.update(state="COMPLETED", done=1, validated=True)
            status.write_text(json.dumps(dict(state="COMPLETED", jobs=dict(smoke=job))))
            self.assertFalse(check()["required_success"])
            (root / "exit-code").write_text("0")
            self.assertTrue(check()["required_success"])
            (root / "exit-code").write_text("1")
            self.assertFalse(check()["required_success"])
