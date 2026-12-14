"""Загрузка выборок, расчёт метрик и регистрация версий модели в MLflow."""

import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import os
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

from src.ml.evaluate import metrics

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'outputs' / 'artifacts'


def model_name():
    return os.getenv('MLFLOW_MODEL_NAME', 'real_estate_price_catboost_baseline')


def setup():
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5003'))
    mlflow.set_experiment(os.getenv('MLFLOW_EXPERIMENT_NAME', 'real_estate_price_prediction'))
    ART.mkdir(parents=True, exist_ok=True)


def load_data():
    import joblib

    train = pd.read_csv(ROOT / 'data/ml/train.csv')
    test = pd.read_csv(ROOT / 'data/ml/test.csv')
    saved = joblib.load(ROOT / 'models/price_model.joblib')
    assert train.building_id.notna().all() and test.building_id.notna().all()
    assert set(train.building_id).isdisjoint(test.building_id)
    cols = saved['features']
    assert not {'price', 'flat_id', 'building_id'}.intersection(cols)
    # В разных CSV один и тот же тип дома может быть записан как 1 или 1.0.
    from src.ml.features import normalize_building_type

    def x(df):
        frame = df[cols].copy()
        numeric = frame.columns.difference(['building_type_int'])
        frame[numeric] = frame[numeric].apply(pd.to_numeric, errors='coerce').astype(float)
        frame['building_type_int'] = normalize_building_type(frame['building_type_int'])
        return frame

    return (
        x(train), x(test), train.price.astype(float), test.price.astype(float),
        train.building_id, saved,
    )


def model_requirements():
    packages = ['mlflow', 'numpy', 'pandas', 'scipy', 'scikit-learn',
                'catboost', 'cloudpickle', 'joblib', 'autofeat', 'numba']
    requirements = []
    for name in packages:
        try:
            requirements.append(f"{name}=={package_version(name)}")
        except PackageNotFoundError:
            if name not in {'autofeat', 'numba'}:
                raise
    return requirements


def existing_baseline(Xt, yt, saved):
    """Сверяет метрики базовой версии на текущем тесте с метриками исходного запуска."""
    import mlflow.catboost
    from src.ml.features import prepare_catboost_features

    client = mlflow.tracking.MlflowClient()
    number = os.getenv('MLFLOW_BASELINE_VERSION', '1')
    version = client.get_model_version(model_name(), number)
    if version.status != 'READY':
        raise RuntimeError(f"Базовая модель ещё не готова. Статус версии {number} в MLflow — {version.status}")
    run = client.get_run(version.run_id)
    if run.info.status != "FINISHED":
        raise ValueError("Запуск базовой модели не завершён")
    experiment = client.get_experiment_by_name(
        os.getenv('MLFLOW_EXPERIMENT_NAME', 'real_estate_price_prediction')
    )
    if run.info.experiment_id != experiment.experiment_id:
        raise ValueError("Базовая версия зарегистрирована в другом эксперименте")
    model = mlflow.catboost.load_model(f'models:/{model_name()}/{number}')
    frame = prepare_catboost_features(Xt).loc[:, saved['catboost_features']]
    start = time.perf_counter()
    predictions = model.predict(frame)
    seconds = time.perf_counter() - start
    scores = metrics(yt, predictions)
    for key, score in scores.items():
        previous = run.data.metrics[f'catboost_{key}']
        if not np.isclose(score, previous, rtol=1e-5, atol=0.0001):
            raise ValueError(f"Расхождение по {key}. На текущем тесте {score}, в MLflow {previous}")
    client.set_model_version_tag(model_name(), number, 'stage', '01_baseline')
    scores.update(stage='01_baseline', version=number, run_id=version.run_id,
                  predict_seconds=seconds, predict_ms_per_row=seconds * 1000 / len(Xt))
    return scores


def log_context():
    for name in ('train', 'test'):
        path = ROOT / 'data/ml' / f'{name}.csv'
        mlflow.log_param(f'{name}_sha256', hashlib.sha256(path.read_bytes()).hexdigest())
    mlflow.log_artifact(str(ROOT / 'requirements.txt'), 'environment')
    mlflow.log_artifact(str(ROOT / 'requirements-improvement.txt'), 'environment')
    mlflow.log_text('\n'.join(model_requirements()) + '\n', 'environment/model_runtime.txt')
    mlflow.log_artifact(str(ROOT / 'params.yaml'), 'configuration')


def register(stage, model, X, y, Xt, yt, fit=True, params=None, extra_artifacts=()):
    with mlflow.start_run(run_name=stage) as run:
        mlflow.set_tag('stage', stage)
        log_context()
        if params:
            mlflow.log_params(params)
        fit_seconds = None
        if fit:
            start = time.perf_counter()
            model.fit(X, y)
            fit_seconds = time.perf_counter() - start
            mlflow.log_metric('fit_seconds', fit_seconds)
        start = time.perf_counter()
        pred = model.predict(Xt)
        seconds = time.perf_counter() - start
        scores = metrics(yt, pred)
        scores.update(predict_seconds=seconds, predict_ms_per_row=seconds * 1000 / len(Xt))
        mlflow.log_metrics(scores)
        for path in extra_artifacts:
            mlflow.log_artifact(str(path))
        # Для загрузки Pipeline на другой машине понадобятся классы из src.
        example = X.head(5)
        mlflow.sklearn.log_model(
            model, 'model',
            signature=infer_signature(example, model.predict(example)),
            input_example=example,
            code_paths=[str(ROOT / 'src')],
            pip_requirements=model_requirements(),
        )
        version = mlflow.register_model(f'runs:/{run.info.run_id}/model', model_name())
        client = mlflow.tracking.MlflowClient()
        client.set_model_version_tag(model_name(), version.version, 'stage', stage)
        scores.update(stage=stage, version=version.version, run_id=run.info.run_id, fit_seconds=fit_seconds)
        return scores
