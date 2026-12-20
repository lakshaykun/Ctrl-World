"""Check project dependencies even when GPU packages are absent."""
import ast
from pathlib import Path
import unittest


class Imports(unittest.TestCase):
    def test_local_imports(self):
        root = Path(__file__).resolve().parents[1]
        packages = "configs dataset eval inference models preprocessing retrieval training".split()
        for package in packages:
            for path in (root / package).rglob("*.py"):
                for node in ast.walk(ast.parse(path.read_text())):
                    if not isinstance(node, ast.ImportFrom) or not node.module:
                        continue
                    parts = node.module.split(".")
                    if not node.level and parts[0] not in packages:
                        continue
                    base = path.parents[node.level - 1] if node.level else root
                    target = base.joinpath(*parts)
                    self.assertTrue(target.is_dir() or target.with_suffix(".py").is_file(),
                                    f"{path}: missing {node.module}")

    def test_package_graph(self):
        from graphlib import TopologicalSorter
        from importlib.util import resolve_name

        root = Path(__file__).resolve().parents[1]
        packages = "configs dataset eval inference models preprocessing retrieval training".split()
        graph = TopologicalSorter()
        for package in packages:
            for path in (root / package).rglob("*.py"):
                self.assertTrue((path.parent / "__init__.py").is_file(), path)
                module = ".".join(path.relative_to(root).with_suffix("").parts)
                for node in ast.walk(ast.parse(path.read_text())):
                    if isinstance(node, ast.Import):
                        targets = [item.name for item in node.names]
                    elif isinstance(node, ast.ImportFrom):
                        prefix = resolve_name("." * node.level + (node.module or ""),
                                              module.rpartition(".")[0])
                        targets = [prefix] + [prefix + "." + item.name for item in node.names]
                    else:
                        continue
                    for target in targets:
                        if target.split(".")[0] in packages and target != module:
                            graph.add(module, target)
        graph.prepare()  # raises CycleError if an explicit import cycle exists
