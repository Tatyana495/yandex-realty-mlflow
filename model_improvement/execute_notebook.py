"""Выполняет ноутбук до конца анализа данных или до итогового сравнения моделей."""
import argparse
import sys
from pathlib import Path

import mlflow
import nbformat
from dotenv import load_dotenv
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ml.tracking import ART, setup


class ReportingExecutor(ExecutePreprocessor):
    def preprocess_cell(self, cell, resources, index):
        if cell.cell_type == "code":
            print(f"Выполняется ячейка {index}")
        return super().preprocess_cell(cell, resources, index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", choices=("eda", "final"), default="final")
    args = parser.parse_args()
    load_dotenv(ROOT / "mlflow_server/.env")
    setup()
    notebook = nbformat.read(ROOT / "model_improvement/model_improvement.ipynb", 4)
    eda = next(i for i, cell in enumerate(notebook.cells)
               if "eda_conclusions" in cell.metadata.get("tags", []))
    if args.through == "eda":
        notebook.cells = notebook.cells[:eda + 1]
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    executor = ReportingExecutor(timeout=-1, kernel_name="mle-improvement")
    executor.preprocess(notebook, {"metadata": {"path": str(ROOT)}})
    notebook.cells[eda].source = (ART / "eda_conclusions.md").read_text(encoding="utf-8")
    nbformat.validate(notebook)
    run_id = (ART / "eda_run_id.txt").read_text().strip()
    output = ROOT / "outputs" / f"{args.through}_{run_id}.ipynb"
    nbformat.write(notebook, output)
    mlflow.tracking.MlflowClient().log_artifact(run_id, str(output), "notebook")
    print(f"Результат сохранён в {output}")


if __name__ == "__main__":
    main()
