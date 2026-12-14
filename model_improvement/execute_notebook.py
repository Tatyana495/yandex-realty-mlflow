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
    # Не переносим выводы и идентификаторы прошлого эксперимента в новый отчёт.
    notes = {
        4: "Базовые метрики показаны в таблице выше.",
        10: "Вариант выбирается по средней MAE на групповых разбиениях.",
        13: "Сравнение прямого и обратного отбора приведено выше.",
        16: "Результаты поиска записаны в MLflow.",
        19: "Итоговые метрики рассчитаны для текущего запуска.",
    }
    for index, note in notes.items():
        if index < len(notebook.cells):
            notebook.cells[index].source = note
    notebook.cells[0].source = notebook.cells[0].source.split("### Как читать результаты")[0]
    eda_code = notebook.cells[eda - 1]
    eda_code.source = "\n".join(
        line for line in eda_code.source.splitlines()
        if not line.strip().startswith("conclusions +=")
    )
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
    if args.through == "final":
        import json
        run_id = json.loads((ART / "stage5_result.json").read_text())["summary"]
    mlflow.tracking.MlflowClient().log_artifact(run_id, str(output), "notebook")
    print(f"Результат сохранён в {output}")


if __name__ == "__main__":
    main()
