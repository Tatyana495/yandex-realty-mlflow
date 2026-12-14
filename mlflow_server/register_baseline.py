"""Расчёт метрик на тесте и регистрация базового CatBoost в MLflow."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.catboost
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.ml.features import normalize_building_type, prepare_catboost_features


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "real_estate_price_catboost_baseline")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "real_estate_price_prediction")


def calculate_metrics(y_true: pd.Series, y_pred) -> dict[str, float]:
    return {
        "mae_rub": float(mean_absolute_error(y_true, y_pred)),
        "rmse_rub": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5003")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    model_path = ROOT / "models" / "price_model.joblib"
    test_path = ROOT / "data" / "ml" / "test.csv"
    params_path = ROOT / "params.yaml"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Не найдена обученная модель: {model_path}. "
            "Для обучения выполните python -m src.ml.train."
        )
    if not test_path.is_file():
        raise FileNotFoundError(
            f"Не найдена тестовая выборка: {test_path}. "
            "Используйте test.csv из того же разбиения, что и при оценке модели."
        )

    with params_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    saved = joblib.load(model_path)
    test = pd.read_csv(test_path)
    features = saved["features"]
    missing = sorted(set(features + ["price"]) - set(test.columns))
    if missing:
        raise ValueError(f"В test.csv отсутствуют обязательные столбцы: {missing}")

    x = test[features].copy()
    categorical = ["building_type_int"]
    numeric = [col for col in features if col not in categorical]
    x[numeric] = x[numeric].apply(pd.to_numeric, errors="coerce")
    x["building_type_int"] = normalize_building_type(x["building_type_int"])
    y = pd.to_numeric(test["price"], errors="raise")
    catboost_x = prepare_catboost_features(x)[saved["catboost_features"]]
    catboost_model = saved["catboost"]
    predictions = catboost_model.predict(catboost_x)
    metrics = calculate_metrics(y, predictions)

    # В реестр попадает CatBoost. Ridge сохраняется как артефакт того же запуска.
    ridge_predictions = saved["model"].predict(x)
    ridge_metrics = calculate_metrics(y, ridge_predictions)

    input_example = catboost_x.head(min(5, len(catboost_x)))
    signature = infer_signature(input_example, catboost_model.predict(input_example))
    ridge_input = x.head(min(5, len(x)))
    ridge_signature = infer_signature(ridge_input, saved["model"].predict(ridge_input))

    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="baseline_catboost_registration") as run:
        mlflow.set_tags({
            "project": "yandex_real_estate_price_prediction",
            "stage": "stage_1_baseline_registration",
            "model_role": "baseline",
            "framework": "CatBoost",
        })
        cb = config["train"]["catboost"]
        params = {
            "model_type": "CatBoostRegressor",
            "loss_function": "MAE",
            "eval_metric": "MAE",
            "iterations": int(saved["catboost_trees"]),
            "depth": int(cb["depth"]),
            "learning_rate": float(cb["learning_rate"]),
            "l2_leaf_reg": float(cb["l2_leaf_reg"]),
            "random_seed": int(cb["random_seed"]),
            "validation_size": float(cb["validation_size"]),
            "early_stopping_rounds": int(cb["early_stopping_rounds"]),
            "test_rows": int(len(test)),
            "feature_count": int(len(saved["catboost_features"])),
        }
        mlflow.log_params(params)
        mlflow.log_metrics({f"catboost_{key}": value for key, value in metrics.items()})
        mlflow.log_metrics({f"ridge_{key}": value for key, value in ridge_metrics.items()})

        from hashlib import sha256
        for split in ("train", "test"):
            path = ROOT / "data" / "ml" / f"{split}.csv"
            mlflow.log_param(f"{split}_sha256", sha256(path.read_bytes()).hexdigest())

        mlflow.catboost.log_model(
            cb_model=catboost_model,
            artifact_path="catboost_model",
            signature=signature,
            input_example=input_example,
            registered_model_name=MODEL_NAME,
            pip_requirements=["mlflow<3", "catboost>=1.2.8,<2", "numpy", "pandas"],
        )
        mlflow.sklearn.log_model(
            sk_model=saved["model"],
            artifact_path="ridge_comparison_model",
            signature=ridge_signature,
            input_example=ridge_input,
            pip_requirements=["mlflow<3", "scikit-learn", "numpy", "pandas"],
        )

        mlflow.log_artifact(str(model_path), artifact_path="source_artifacts")
        mlflow.log_artifact(str(params_path), artifact_path="source_artifacts")
        metrics_path = ROOT / "reports" / "metrics.json"
        if metrics_path.is_file():
            mlflow.log_artifact(str(metrics_path), artifact_path="source_artifacts")
        mlflow.log_dict(
            {
                "test_rows": int(len(test)),
                "catboost": metrics,
                "ridge": ridge_metrics,
                "model_name": MODEL_NAME,
                "experiment_name": EXPERIMENT_NAME,
                "tracking_uri": "configured via MLFLOW_TRACKING_URI",
            },
            "baseline_evaluation.json",
        )
        print(f"MLflow run_id: {run.info.run_id}")
        print(f"Эксперимент: {EXPERIMENT_NAME}")
        print(f"Модель в реестре: {MODEL_NAME}")
        print("CatBoost на тесте:", json.dumps(metrics, ensure_ascii=False))
        print("Ridge на тесте:", json.dumps(ridge_metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
