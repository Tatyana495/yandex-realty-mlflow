"""Проверки очистки, нормализации и структуры ноутбука без обращения к БД."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import test_cleaning_and_features as cases
import test_snapshot as snapshot


def notebook_structure():
    notebook = json.loads((ROOT / "model_improvement/model_improvement.ipynb").read_text(encoding="utf8"))
    tags = [c for c in notebook["cells"] if "eda_conclusions" in c["metadata"].get("tags", [])]
    assert len(tags) == 1
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "notebook", "exec")
            assert not any(o["output_type"] == "error" for o in cell["outputs"])


if __name__ == "__main__":
    tests = [getattr(module, k) for module in (cases, snapshot) for k in dir(module) if k.startswith("test_")]
    suite = unittest.TestSuite(unittest.FunctionTestCase(f) for f in tests + [notebook_structure])
    sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
