from __future__ import annotations

import sys
import ast
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from assemble_checkpoints import ARCHITECTURE_MODELS, BASE_MODELS, assemble


class CheckpointAssemblyTests(unittest.TestCase):
    def test_training_checkpoint_registry_is_scalar(self):
        source = Path(__file__).resolve().parents[1] / "src/train_audit_sota_loso.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        save_calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                      and isinstance(node.func, ast.Attribute) and node.func.attr == "save"
                      and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"]
        self.assertEqual(len(save_calls), 1)
        checkpoint = save_calls[0].args[0]
        expression = next(value for key, value in zip(checkpoint.keys, checkpoint.values)
                          if isinstance(key, ast.Constant) and key.value == "builder_registry")
        code = compile(ast.Expression(expression), str(source), "eval")
        for enabled, expected in ((False, "legacy-compatible"), (True, "architecture-specific")):
            self.assertEqual(eval(code, {"args": SimpleNamespace(architecture_builders=enabled)}), expected)

    def test_missing_input_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                assemble(root / "base", root / "architecture", root / "combined")
            self.assertFalse((root / "combined").exists())

    def test_exact_copy_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kind, models in (("base", BASE_MODELS), ("architecture", ARCHITECTURE_MODELS)):
                for model in models:
                    for fold in range(1, 10):
                        path = root / kind / "checkpoints" / model / f"fold_{fold}.pt"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(f"synthetic:{model}:{fold}".encode())
            self.assertEqual(assemble(root / "base", root / "architecture", root / "combined"), 162)
            for model in (*BASE_MODELS, *ARCHITECTURE_MODELS):
                for fold in range(1, 10):
                    path = root / "combined/checkpoints" / model / f"fold_{fold}.pt"
                    self.assertEqual(path.read_bytes(), f"synthetic:{model}:{fold}".encode())
            with self.assertRaises(FileExistsError):
                assemble(root / "base", root / "architecture", root / "combined")
