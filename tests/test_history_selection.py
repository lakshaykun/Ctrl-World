import json
import unittest
from scripts.experiments.history_batch import SPEC, plan, schedule, feasible

try:
    import torch
except ImportError:
    torch = None


class Batch(unittest.TestCase):
    def test_diversity_plan(self):
        from scripts.experiments.history_batch import DIVERSITY_SPEC, configuration, sources

        cfg = configuration(DIVERSITY_SPEC)
        jobs = plan(cfg)["jobs"]
        self.assertEqual(sum(j["total"] for j in jobs.values()), 85)
        self.assertEqual(len(jobs["full-sample"]["dependencies"]), 5)
        self.assertIn(str(DIVERSITY_SPEC), sources(DIVERSITY_SPEC))
        cfg["full"]["seeds"].append(29)
        with self.assertRaises(ValueError):
            plan(cfg)

    def test_clip_plan(self):
        from scripts.experiments.history_batch import CLIP_SPEC, configuration

        cfg = configuration(CLIP_SPEC)
        jobs = plan(cfg)["jobs"]
        self.assertEqual(len(jobs), 75)
        self.assertEqual(len(jobs["pilot-baseline"]["dependencies"]), 25)
        for k in range(1, 13):
            for rule in ("clip", "recent"):
                self.assertEqual(jobs[f"smoke-{rule}_{k}"]["dependencies"], ["smoke-baseline"])
        cfg["k_values"].pop()
        with self.assertRaises(ValueError):
            plan(cfg)

    def test_phhs_followup(self):
        from scripts.experiments.history_batch import PHHS_SPEC, sources

        cfg = json.loads(PHHS_SPEC.read_text())
        original = json.loads(SPEC.read_text())
        used = {i for stage in ("fit", "smoke", "pilot", "full")
                for i in original[stage]["ids"]}
        self.assertFalse(used.intersection(cfg["group_hashes"]))
        self.assertIn(str(PHHS_SPEC), sources(PHHS_SPEC))
        self.assertNotIn(str(PHHS_SPEC), sources())
        jobs = plan(cfg)["jobs"]
        self.assertEqual(jobs["fit-phhs"]["total"], 2400)
        self.assertNotIn("fit-spaced", jobs)
        self.assertEqual(sum(j["total"] for j in jobs.values()), 2910)
        self.assertGreater(cfg["smoke"]["steps"], 7)
        cfg["fit"]["offsets"] = [0, 36]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            plan(cfg)
        cfg["fit"]["offsets"] = [0, 40]
        groups = cfg["group_hashes"]
        groups[cfg["pilot"]["ids"][0]] = groups[cfg["fit"]["ids"][0]]
        with self.assertRaisesRegex(ValueError, "recording group"):
            plan(cfg)

    def test_eviction_plan(self):
        from scripts.experiments.history_batch import EVICTION_SPEC, configuration, sources

        cfg = configuration(EVICTION_SPEC)
        jobs = plan(cfg)["jobs"]
        self.assertEqual(sum(j["total"] for j in jobs.values()), 141)
        self.assertFalse(any(k.startswith("fit-") for k in jobs))
        self.assertIn("full-fifo", jobs["full-visual"]["dependencies"])
        self.assertIn(str(EVICTION_SPEC), sources(EVICTION_SPEC))
        cfg["cache_prefix"] = True
        with self.assertRaisesRegex(ValueError, "uncached"):
            plan(cfg)

    def test_anchor_plan(self):
        from scripts.experiments.history_batch import (
            ANCHOR_SPEC, PHHS_SPEC, configuration, sources,
        )

        cfg = configuration(ANCHOR_SPEC)
        self.assertIn(str(PHHS_SPEC), sources(ANCHOR_SPEC))
        self.assertEqual(len(cfg["full"]["ids"]), 15)
        self.assertEqual(cfg["full_groups"], 10)
        self.assertGreaterEqual(cfg["smoke"]["steps"], 9)
        jobs = plan(cfg)["jobs"]
        self.assertEqual(len(jobs), 28)
        self.assertEqual(sum(j["total"] for j in jobs.values()), 2823)
        self.assertEqual(jobs["smoke-phhs_2_past"]["dependencies"],
                         ["smoke-baseline", "fit-phhs"])
        self.assertEqual(jobs["smoke-spaced_2_repeat"]["dependencies"], ["smoke-baseline"])
        self.assertEqual(jobs["full-phhs_0_repeat"]["dependencies"],
                         ["pilot-phhs_0_repeat", "full-baseline"])
        groups = cfg["group_hashes"]
        groups[cfg["full"]["ids"][0]] = groups[cfg["smoke"]["ids"][0]]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            plan(cfg)

    def test_anchor_teacher_provenance(self):
        import tempfile
        from pathlib import Path
        from scripts.experiments.history_batch import (
            ANCHOR_SPEC, configuration, digest, source_id, verified_teacher_hashes, write,
        )

        cfg = configuration(ANCHOR_SPEC)
        hashes = {f"{i}.json": "0" * 64 for i in range(200)}
        prior = {"root/train/0": "abc", "root/val/1": "def"}
        job = dict(state="COMPLETED", validated=True, teacher_hashes=hashes)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "artifacts"
            root.mkdir()
            (root.parent / "exit-code").write_text("0")
            write(root / "inputs.json", prior)
            write(root / "status.json", dict(state="COMPLETED", input_id=source_id(prior),
                  jobs={"fit-phhs": job}, config=cfg))
            cfg["teacher_status_sha256"] = digest(root / "status.json")
            self.assertEqual(verified_teacher_hashes(root, cfg, {"root/train/0": "abc"}), hashes)
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                verified_teacher_hashes(root, cfg, {})
            (root / "status.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                verified_teacher_hashes(root, cfg, prior)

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

    def test_windows(self):
        from training.history_selection import window_order
        from scripts.experiments.history_batch import PHHS_SPEC

        config = json.loads(PHHS_SPEC.read_text())["fit"]
        schedule = list(window_order(config))
        self.assertEqual(schedule, list(window_order(config)))
        self.assertEqual(len(schedule), 2400)
        self.assertNotEqual(schedule[0][0], schedule[200][0])
        for epoch in range(12):
            self.assertEqual(
                sorted((i, t) for _, i, t, e in schedule if e == epoch),
                sorted((i, t) for i in config["ids"] for t in (0, 40)),
            )
        legacy = list(window_order(json.loads(SPEC.read_text())["fit"]))
        self.assertEqual([i for i, *_ in legacy], [k // 12 for k in range(96)])

    def test_training_window_offset(self):
        from unittest.mock import patch
        import numpy as np
        from training.history_selection import training_window

        class Model:
            device = "cpu"

            def get_traj_info(self, identity, start_idx, steps, split):
                times = np.arange(start_idx, start_idx + steps)
                views = torch.tensor(times).float()[:, None, None, None]
                poses = np.repeat(times[:, None], 7, axis=1)
                return poses, None, None, [views.expand(-1, 4, 24, 40)] * 3, "test", times

        with patch("training.history_selection.predictor"):
            ctx, oracle = training_window(Model(), "1", 40, 8, 72)
        self.assertEqual(ctx.current_time, 32)
        self.assertEqual(ctx.actions[:, 0].tolist(), [72, 73, 74, 75, 76])
        self.assertEqual(oracle.y.shape, (5, 11520))
        self.assertEqual(oracle.y[:, 0].tolist(), [72, 73, 74, 75, 76])

    def test_teacher_cache_equivalence(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from training.history_selection import fit

        calls = []

        def teacher(current, actions, memory, **kwargs):
            calls.append(1)
            return torch.full((5, 11520), float(memory["end"].sum()) / 100)

        config = dict(ids=["1"], offsets=[0, 40], seed=71, epochs=2,
                      boundaries=8, lr=0.001)
        inputs = torch.ones(37, 7), [torch.ones(37, 4, 24, 40)] * 3, "test"
        with tempfile.TemporaryDirectory() as tmp, patch(
            "training.history_selection.episode", return_value=inputs
        ), patch("training.history_selection.predictor", return_value=teacher):
            args = (type("Model", (), {"device": "cpu"})(), "phhs", config, lambda _: None)
            expected, losses = fit(*args)
            hashes = {}
            for warm in (False, True):
                calls.clear()
                actual, observed = fit(*args, cache_dir=Path(tmp), cache_hashes=hashes)
                self.assertEqual(observed, losses)
                self.assertEqual(len(calls), 0 if warm else 68)
                for a, b in zip(expected.parameters(), actual.parameters()):
                    self.assertTrue(torch.equal(a, b))
            (Path(tmp) / "0.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                fit(*args, cache_dir=Path(tmp), cache_hashes=hashes)

    def test_anchor_constraints(self):
        from models.memory.history_selection import PHHS
        from models.memory.history_selection.replay import choose_matched, context, pack
        from scripts.experiments.history_batch import ANCHOR_ARMS

        selector = PHHS(48, 7, 7).eval()
        for n in range(10):
            records = self.records[:n+1]
            poses = torch.full((5, 7), float(n))
            ctx = context(records, poses)
            for rule, options in ANCHOR_ARMS.values():
                indices, info = choose_matched(rule, ctx, 17, selector, **options)
                reserve = options["anchors"]
                repeat = int(options["repeat_current"] and n > 0)
                used = min(max(n-1, 0), 6-reserve-repeat) + repeat
                self.assertEqual(len(indices), 6)
                self.assertEqual(indices.count(0), 6-used)
                self.assertEqual(info["warmup_slots"], 6-used-reserve)
                self.assertEqual(len(set(indices) - {0}), used)
                if n:
                    self.assertEqual(indices.count(n), repeat)
                self.assertTrue(all(0 <= i <= n for i in indices))
                _, conditions = pack(records, indices, poses)
                self.assertEqual(conditions[:6, 0].tolist(), indices)
                self.assertTrue(all(max(row["ids"]) < n-1 for row in info.get("trace", [])))

    def test_eviction(self):
        from models.memory.history_selection.replay import Boundary, update_bank

        def entry(i, z):
            return Boundary(i * 4, z, torch.zeros(7))

        zero = torch.zeros(1, 4, 72, 40)
        for method in ("fifo", "temporal", "visual"):
            bank = []
            for i in range(1, 12):
                detail = update_bank(bank, entry(i, zero), method)
            self.assertEqual(detail["retained"], list(range(24, 45, 4)))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            update_bank(bank, entry(12, zero + float("nan")), "visual")
        torch.manual_seed(7)
        bank = [entry(i, torch.randn_like(zero)) for i in range(1, 7)]
        detail = update_bank(bank, entry(7, bank[3].latent), "visual")
        self.assertEqual(detail["pair"], [16, 28])
        self.assertEqual(detail["evicted"], 16)
        self.assertEqual(detail["retained"], [4, 8, 12, 20, 24, 28])

    def test_eviction_training_audit(self):
        import numpy as np
        from unittest.mock import Mock, patch
        from inference.history_replay import audit_eviction

        model = Mock()
        model.get_traj_info.return_value = (
            np.zeros((37, 7)), None, np.zeros((3, 37, 2, 2, 3), dtype=np.uint8),
            [torch.zeros(37, 4, 24, 40)] * 3, "test", np.arange(37),
        )
        scores = [{"lpips": i // 15} for i in range(45)]
        with patch("eval.scripts.history_metrics.lpips_model", return_value=(model, None)), \
             patch("eval.scripts.metrics.perceptual_metrics.compute_lpips", return_value=scores):
            audit = audit_eviction(model, "5121", 17)
        self.assertEqual(audit["visual"][-1]["lpips_diversity"], [0, 1, 2])
        self.assertEqual(audit["temporal"][-1]["retained"], [16, 20, 24, 28, 32, 36])

    def test_clip_views(self):
        from types import SimpleNamespace
        from models.memory.history_selection.replay import clip_frame

        class Encoder(torch.nn.Linear):
            def forward(self, pixels):
                return SimpleNamespace(image_embeds=pixels[:, 0, 0])

        def decode(x, num_frames):
            self.assertEqual(num_frames, 1)
            return SimpleNamespace(sample=x[:, :3])

        def processor(images, **kwargs):
            return SimpleNamespace(pixel_values=torch.stack([torch.tensor(i) for i in images]))

        pipeline = SimpleNamespace(image_encoder=Encoder(3, 3), feature_extractor=processor,
                                   vae=SimpleNamespace(config=SimpleNamespace(scaling_factor=1),
                                                       decode=decode))
        latent = torch.full((1, 4, 72, 40), -1.)
        for camera in range(3):
            latent[0, camera, 24*camera:24*(camera+1)] = 1
        torch.testing.assert_close(clip_frame(pipeline, latent), torch.eye(3).flatten() / 3**0.5)

    def test_diversity_selectors(self):
        from itertools import combinations
        from models.memory.history_selection.replay import choose_clip

        frames = torch.nn.functional.normalize(torch.randn(13, 8))
        def select(policy):
            return choose_clip(list(frames), 7, policy=policy, seed=42)[0]
        self.assertEqual(select("uniform"), [0, 2, 4, 6, 7, 9, 11])
        self.assertEqual(select("anchored"), [0, 6, 7, 8, 9, 10, 11])
        self.assertEqual(select("sample"), select("sample"))
        self.assertEqual(select("similar"), sorted((frames[:-1] @ frames[-1]).topk(7).indices.tolist()))
        distances = 1 - frames[:-1] @ frames[:-1].T
        def score(ids):
            return sum(float(distances[i, j]) for i, j in combinations(ids, 2))
        self.assertAlmostEqual(score(select("diverse")), max(
            score(ids) for ids in combinations(range(12), 7)), places=5)

    def test_clip_order(self):
        from models.memory.history_selection.replay import choose_clip

        x, y = torch.eye(2)
        frames = [y, -x, y, x]
        indices, trace = choose_clip(frames, 2)
        self.assertEqual(indices, [0, 1])
        self.assertEqual(trace["distances"], [1, 2, 1])
        self.assertEqual(trace["pairwise"], 1)
        self.assertEqual(choose_clip(frames, 2, recent=True)[0], [1, 2])
        with self.assertRaises(ValueError):
            choose_clip(frames, 4)

    def test_clip_dense_replay(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from inference.history_replay import replay

        class Agent:
            device = "cpu"
            model = SimpleNamespace(pipeline=None)

            def get_traj_info(self, identity, **kwargs):
                poses = torch.arange(21.)[:, None].expand(-1, 7)
                return poses, None, None, [torch.zeros(21, 4, 24, 40)] * 3, "", list(range(21))

            def forward_wm(self, cond, reference, current, his_cond, history_length, **kwargs):
                k = history_length or 6
                assert his_cond.shape == (1, k, 4, 72, 40)
                assert (his_cond[0, :, 0, 0, 0].numpy() == cond[:k, 0]).all()
                z = torch.tensor(cond[k:, 0]).view(1, 5, 1, 1, 1).expand(3, 5, 4, 24, 40)
                return None, z.numpy(), z.numpy(), z

        with patch("torch.cuda.synchronize"), patch(
            "inference.history_replay.clip_frame", return_value=torch.ones(1)
        ), patch("eval.scripts.history_metrics.evaluate", return_value={}):
            cache = {}
            with tempfile.TemporaryDirectory() as folder:
                def run(policy, memo):
                    return replay(Agent(), policy, None, "1", 5, 17, Path(folder),
                                  clip_k=7, prefix_cache=memo, verify_clip=True)["history"]
                run("similar", cache)
                cached = run("anchored", cache)
                fresh = run("anchored", None)
                self.assertEqual([r["prefix_cache_hit"] for r in cached], [True]*3 + [False]*2)
                for a, b in zip(cached, fresh):
                    for field in ("times", "reference_hash", "warmup_hash", "distances"):
                        self.assertEqual(a.get(field), b.get(field))
            for k in range(1, 13):
                with tempfile.TemporaryDirectory() as folder:
                    data = replay(Agent(), "clip", None, "1", 5, 17, Path(folder), clip_k=k)
                self.assertEqual(data["history"][3]["times"], list(range(k)))
                self.assertEqual(len(data["history"][4]["distances"]), 16)

    def test_alignment(self):
        from models.memory.history_selection.replay import choose, pack, slots, context

        for n in range(10):
            c = context(self.records[: n + 1], torch.full((5, 7), float(n)))
            idx, _ = choose("baseline", c, 0)
            spaced, _ = choose("spaced", c, 0)
            self.assertEqual(spaced.count(0), max(6 - n, 0))
            self.assertEqual(len(set(spaced) - {0}), min(n, 6))
            self.assertEqual(spaced[-1], n)
            if n == 9:
                self.assertEqual(spaced, [1, 3, 4, 6, 7, 9])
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

            def get_traj_info(self, identity, steps, split, start_idx=0):
                views = [torch.full((steps, 4, 24, 40), 99.0) for _ in range(3)]
                for v in views:
                    v[0] = 0
                poses = np.zeros((steps, 7))
                poses[:, 0] = np.arange(steps)
                return poses, None, None, views, "test", np.arange(start_idx, start_idx + steps)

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

            with patch("eval.scripts.history_metrics.evaluate", return_value={}):
                for method in ("fifo", "visual"):
                    fake.seen.clear()
                    data = replay(fake, method, None, "test", 12, 17, Path(d))
                    self.assertEqual(fake.seen, list(range(12)))
                    h = data["history"]
                    self.assertEqual(h[7]["times"], [4, 8, 12, 16, 20, 24])
                    for previous, read in zip(h[7:], h[8:]):
                        self.assertEqual(read["times"], previous["write"]["retained"])
                        self.assertEqual(read["indices"], [t // 4 for t in read["times"]])
                        self.assertEqual(read["pose_l2"], read["ages"])
                    self.assertEqual([i for i, row in enumerate(h) if "prefix" in row],
                                     list(range(8)))
                prefix = {}
                fake.seen.clear()
                replay(fake, "recent", None, "test", 8, 17, Path(d), prefix_cache=prefix)
                self.assertEqual(len(prefix), 7)
                result = replay(fake, "spaced", None, "test", 8, 17, Path(d), prefix_cache=prefix)
                self.assertEqual(len(fake.seen), 9)
                self.assertEqual([h["prefix_cache_hit"] for h in result["history"]],
                                 [True] * 7 + [False])
                replay(fake, "spaced", None, "test", 1, 29, Path(d), prefix_cache=prefix)
                self.assertEqual(len(fake.seen), 10)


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
