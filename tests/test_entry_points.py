"""Check canonical module discovery without loading GPU dependencies."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "configs": "world_model policy_eval",
    "models.memory": "dynamic_memory_v1 dynamic_memory_v2",
    "preprocessing": ("build_droid_benchmark create_meta_info extract_latent "
                      "extract_latent_optimized extract_latent_optimized_v2"),
    "training": "train_wm train_pairwise_retriever train_contextual_set_scorer",
    "inference": ("replay_baseline replay_dynamic_memory rollout_keyboard "
                  "rollout_interact_pi rollout_interact_pi_eval"),
    "retrieval": ("build_retrieval_manifest audit_retrieval_manifest build_retrieval_features "
                  "generate_teacher_pilot analyze_teacher_pairs build_contextual_set_pairs"),
    "eval.scripts": "compare_retriever_models",
    "eval.scripts.legacy": "ctrl_world_replay_auto_eval evaluate_video_metrics",
}


class EntryPointTests(unittest.TestCase):
    def test_module_locations(self):
        for package, names in MODULES.items():
            for name in names.split():
                module = f"{package}.{name}"
                with self.subTest(module=module):
                    path = ROOT.joinpath(*package.split("."), name + ".py")
                    self.assertEqual(Path(importlib.util.find_spec(module).origin), path)
                    if package not in {"configs", "models.memory"}:
                        self.assertIn("__main__", path.read_text())

    def test_launcher_locations(self):
        for version in (1, 2):
            path = ROOT / "scripts/experiments" / f"run_inference_eval_v{version}.sh"
            self.assertIn("python -m inference.replay_dynamic_memory", path.read_text())

    def test_cli_help(self):
        for module in ("preprocessing.build_droid_benchmark", "retrieval.build_retrieval_manifest"):
            help_text = subprocess.check_output(
                [sys.executable, "-m", module, "--help"], cwd=ROOT, text=True)
            self.assertIn("--dataset-root", help_text)

    def test_experiment_options_match_trainer(self):
        import ast
        import json

        spec = json.loads((ROOT / "configs/experiments/pairwise_droid_pilot.json").read_text())
        source = ROOT.joinpath(*spec["module"].split(".")).with_suffix(".py")
        flags = {arg.value for node in ast.walk(ast.parse(source.read_text()))
                 if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument"
                 for arg in node.args if isinstance(arg, ast.Constant)}
        self.assertFalse((set(spec["options"]) | {"--seed", "--output-dir"}) - flags)
