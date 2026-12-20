import ast
from pathlib import Path
import unittest


class ConfigPaths(unittest.TestCase):
    def test_bundled_resources(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("world_model", "policy_eval"):
            tree = ast.parse((root / "configs" / (name + ".py")).read_text())
            paths = {node.targets[0].id: node.value.value for node in ast.walk(tree)
                     if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                     and isinstance(node.value, ast.Constant)}
            self.assertTrue((root / paths["action_adapter"]).is_file())
        self.assertTrue((root / "dataset_meta_info/droid_subset/val_sample.json").is_file())
