"""Преобразование признаков и обучение CatBoost в составе Pipeline."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, KBinsDiscretizer, StandardScaler
from catboost import CatBoostRegressor

from src.ml.features import prepare_catboost_features

CAT = 'building_type_int'


class CatBoostAdapter(RegressorMixin, BaseEstimator):
    """Обёртка CatBoost для отбора признаков и поиска параметров в scikit-learn."""

    def __init__(self, iterations=250, depth=6, learning_rate=.07, l2_leaf_reg=5., random_seed=42):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.random_seed = random_seed

    def fit(self, X, y):
        self.model_ = CatBoostRegressor(
            iterations=self.iterations, depth=self.depth,
            learning_rate=self.learning_rate, l2_leaf_reg=self.l2_leaf_reg,
            loss_function='MAE', random_seed=self.random_seed, thread_count=4,
            verbose=False, allow_writing_files=False,
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class FrozenCatBoost(RegressorMixin, BaseEstimator):
    """Интерфейс predict для обученного CatBoost."""

    def __init__(self, model):
        self.model = model

    def __sklearn_is_fitted__(self):
        return self.model.is_fitted()

    def predict(self, X):
        return self.model.predict(X)


class FeatureFrame(BaseEstimator, TransformerMixin, RegressorMixin):
    """Рассчитывает признаки по каждой квартире и оставляет выбранные столбцы."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        frame = prepare_catboost_features(X)
        return frame if self.columns is None else frame.loc[:, list(self.columns)]


class AutoFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, max_rows=3000, seed=42):
        self.max_rows = max_rows
        self.seed = seed

    def fit(self, X, y=None):
        from autofeat import AutoFeatLight
        from sklearn.preprocessing import MinMaxScaler

        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(X), min(len(X), self.max_rows), replace=False)

        sample = X[idx]
        self.active_ = np.ptp(sample, axis=0) > 1e-10

        # В отношениях, которые строит AutoFeatLight, знаменатель должен быть ненулевым.
        self.scaler_ = MinMaxScaler(feature_range=(2, 3), clip=True)
        sample = self.scaler_.fit_transform(sample[:, self.active_])

        self.columns_ = [f"x{i}" for i in range(sample.shape[1])]
        self.model_ = AutoFeatLight()
        self.model_.fit(pd.DataFrame(sample, columns=self.columns_))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        X = self.scaler_.transform(X[:, self.active_])
        frame = pd.DataFrame(X, columns=self.columns_)
        return np.asarray(self.model_.transform(frame), dtype=float)


def numeric_columns(X):
    return list(range(1, X.shape[1]))


def make_estimator(use_auto=False, iterations=250, depth=6, learning_rate=.07, l2_leaf_reg=5., random_seed=42):
    """Собирает Pipeline для набора, в котором первым столбцом идёт тип дома."""
    numeric = numeric_columns

    # При отборе признаков mlxtend передаёт массив без имён столбцов.
    def numeric_pipe(extra):
        return Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)), *extra])

    branches = [
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), [0]),
        ('num', numeric_pipe([]), numeric),
        ('poly', numeric_pipe([
            ('scale', StandardScaler()),
            ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ]), numeric),
        ('bins', numeric_pipe([
            ('bins', KBinsDiscretizer(
                n_bins=8, encode='ordinal', strategy='quantile', subsample=20000, random_state=42,
            )),
        ]), numeric),
    ]
    if use_auto:
        branches.append(('auto', numeric_pipe([
            ('scale', StandardScaler()),
            ('auto', AutoFeatures()),
        ]), numeric))

    return Pipeline([
        ('preprocess', ColumnTransformer(branches, sparse_threshold=0)),
        ('model', CatBoostAdapter(
            iterations=iterations, depth=depth, learning_rate=learning_rate,
            l2_leaf_reg=l2_leaf_reg, random_seed=random_seed,
        )),
    ])


def wrap_estimator(columns, estimator):
    return Pipeline([('features', FeatureFrame(tuple(columns))), ('estimator', estimator)])
