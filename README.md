# Оценка стоимости квартир по данным Яндекс Недвижимости

[Ноутбук с результатами](model_improvement/model_improvement.ipynb) · [Сравнение моделей](artifacts/model_comparison.csv)

На тестовой выборке из 26 362 квартир средняя абсолютная ошибка CatBoost снизилась с 4 205 322,58 до **4 145 909,84 ₽**. Разница составила 59 412,74 ₽, или 1,41 %.

## Что изменилось после каждого этапа

| Версия | Этап | MAE, ₽ | RMSE, ₽ | R² | Время прогноза, с |
|:---:|:---|---:|---:|---:|---:|
| 1 | Базовый CatBoost | 4 205 322,58 | 15 843 854,69 | 0,8033 | 0,076 |
| 2 | Генерация признаков | 4 321 815,78 | 17 314 597,96 | 0,7651 | 0,779 |
| 3 | Отбор признаков | 4 265 874,37 | 16 662 061,00 | 0,7824 | 0,291 |
| 4 | Подбор гиперпараметров | **4 145 909,84** | **15 663 878,42** | **0,8077** | 0,408 |

У версии 2 с дополнительными признаками MAE на 2,77 % выше, чем у базовой модели. После прямого отбора осталось 13 из 21 входного признака. Ошибка сократилась, но всё ещё превышала базовую на 60 551,79 ₽. Лучший результат дала версия 4 с параметрами, которые подобрал `RandomizedSearchCV`. В ней 800 деревьев глубиной 8 при `learning_rate=0.04` и `l2_leaf_reg=5`.

Время в таблице относится ко всей тестовой выборке. Для версии 1 признаки рассчитаны до вызова `predict`. У версий 2–4 в замер вошли и преобразования внутри `Pipeline`. По этим значениям нельзя напрямую сравнить скорость самих моделей.

## Данные и проверка качества

После очистки осталось 131 940 квартир с ценой от 20 тыс. до 5 млн ₽ за м². Я разделила данные по домам, чтобы квартиры из одного здания не попали одновременно в обучение и тест. В обучающую выборку вошли 105 578 квартир из 19 661 дома, в тестовую — 26 362 квартиры из 4 916 домов.

Для отбора признаков и подбора гиперпараметров я взяла из обучающей выборки 2 794 дома (14 691 квартиру). Варианты сравнивала по средней MAE на трёх разбиениях `GroupKFold`. Затем обучала каждую выбранную модель на всех 105 578 квартирах и оценивала на одном и том же тесте.

При очистке нулевые значения жилой площади и площади кухни заменяли медианами по числу комнат ещё до разбиения по домам. Поэтому при заполнении части пропусков в обучающей выборке учитывались площади квартир из теста. Все четыре версии использовали одни и те же очищенные данные.

## Результаты эксперимента

- [Выводы по данным](artifacts/eda_conclusions.md) и [графики](artifacts/).
- [Сравнение вариантов с AutoFeatLight и без него](artifacts/engineering.json), [состав признаков после отбора](artifacts/selection.json) и [их важность](artifacts/feature_importance.png).
- Результаты 12 испытаний [Optuna](artifacts/optuna_trials.csv) и 12 испытаний [случайного поиска](artifacts/random_search.csv). [Лучшие параметры](artifacts/tuning.json) указаны для каждого метода.
- [Метрики базового CatBoost, Ridge и медианного прогноза](reports/metrics.json).

### MLflow

Эксперимент `real_estate_price_prediction` имеет ID `1`. В реестре MLflow все четыре версии модели `real_estate_price_catboost_baseline` получили статус `READY`.

| Запуск | Версия модели | Run ID |
|:---|:---:|:---|
| `baseline_catboost_registration` | 1 | `4351e81016e44ffe8170f139dc66d884` |
| `02_eda` | — | `7949bf01eff545f5a08fd7c8487e0ded` |
| `03_feature_engineering` | 2 | `1b9bf16b59d04c1eb22c87c2d736af8f` |
| `04_feature_selection` | 3 | `36f1605fbecd4c0a8b894fe2c83d9347` |
| `05_optuna` | — | `ca29225a40bf4a4cbf7b778b89642d75` |
| `05_random_search` | — | `3ea2523bf93548b99381b6815b7350fd` |
| `05_final` | 4 | `671e4e68237542158c77845aeef5ebeb` |
| `06_summary` | — | `ac64efd6e38d41fb95e7cf2a71df70db` |

Сервер MLflow 2.22.5 работал на учебной ВМ по адресу `http://127.0.0.1:5002`. Метаданные запусков и реестр моделей хранились на той же ВМ в базе PostgreSQL `mlflow_recovery`. Модели, графики и таблицы записаны в Yandex Object Storage под префиксом `s3://mle-20261119-8ec13b9749c1/mlflow-recovery/`.

12 декабря 2026 года я проверила чтение всех 133 объектов из `mlflow-recovery/1/`. Каждый файл удалось прочитать полностью, размеры совпали с данными S3.

После остановки ВМ я продолжила расчёт с сохранёнными результатами отбора признаков и Optuna. В таблицах и ноутбуке остались метрики, время и идентификаторы этого эксперимента. При повторном запуске код выполняет все этапы заново, а MLflow присваивает запускам новые ID.

## Как повторить эксперимент

Готовый ноутбук можно просмотреть без подключения к MLflow. Для повторного обучения понадобятся выгрузки из курса, отдельная база PostgreSQL с правом создания таблиц и бакет S3 с доступом на чтение и запись. Исходные выгрузки, обученные модели, дамп базы и файлы с паролями в архив не входят.

Все команды выполняются в Bash из корня проекта.

### 1. Установить зависимости

На учебной ВМ использовались Ubuntu 22.04 и Python 3.10. Для создания окружений нужен пакет `python3.10-venv`. Библиотека `autofeat==2.1.3` требует NumPy ниже 2.0, поэтому для ноутбука я создала отдельное окружение. Оба файла установки подключают общие зависимости из [requirements.txt](requirements.txt).

| Окружение | Файл установки | Назначение | NumPy |
|:---|:---|:---|:---|
| `.venv` | [mlflow_server/requirements.txt](mlflow_server/requirements.txt) | Tracking Server, обучение и регистрация базовой модели | 2.2.6 |
| `.venv-improvement` | [requirements-improvement.txt](requirements-improvement.txt) | Ноутбук и подбор параметров | 1.26.4 |

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r mlflow_server/requirements.txt
.venv/bin/python -m pip check

python3.10 -m venv .venv-improvement
.venv-improvement/bin/python -m pip install -r requirements-improvement.txt
.venv-improvement/bin/python -m pip check
.venv-improvement/bin/python -m ipykernel install --user --name mle-improvement
```

### 2. Подготовить выборки и обучить базовую модель

Доступа к прежнему хранилищу DVC не было, поэтому я заново обучила базовый CatBoost на выгрузках из курса. Положите в `data/raw/` два файла с исходными именами.

- `sp_1_project_flats_202402291420.csv`
- `sp_1_project_buildings_202402291420.csv`

Скрипт [prepare_csv.py](src/ml/prepare_csv.py) соединит квартиры с домами по `building_id`, выполнит [очистку](src/cleaning.py) и сохранит результат в `data/ml/clean.csv`.

```bash
source .venv/bin/activate
python tests/run_checks.py
python -m src.ml.prepare_csv
```

Если таблица `real_estate_dataset_clean` уже есть в PostgreSQL, последнюю команду замените на `python -m src.ml.export_data`. Настройки этой базы задаются в разделе `database` файла [params.yaml](params.yaml), пароль — в переменной `POSTGRES_PASSWORD`. Для подготовки таблицы через Airflow сначала выполняется [real_estate_etl](dags/real_estate_etl.py), затем [real_estate_cleaning](dags/real_estate_cleaning.py). Оба DAG используют подключение `real_estate_db`. При работе с CSV Airflow не нужен.

Следующие команды разделяют данные по домам, обучают модели и сохраняют метрики. Файл `models/price_model.joblib` понадобится при регистрации и запуске ноутбука.

```bash
python -m src.ml.split_data
sha256sum data/ml/train.csv data/ml/test.csv
python -m src.ml.train
python -m src.ml.evaluate
```

При запуске на исходных выгрузках получились следующие контрольные суммы SHA-256.

| Файл | SHA-256 |
|---|---|
| train.csv | `5c484d7d0c31918c317ba594cf15f2201ffd64550ae4cba6660d8a2fd52099f1` |
| test.csv | `418fd3aa58b0af683d6cdb2ba729b9545620e53746f91baf16490b8b04b57632` |

### 3. Запустить MLflow и зарегистрировать базовую модель

Создайте локальный файл настроек из [шаблона](mlflow_server/.env.example).

```bash
cp -n mlflow_server/.env.example mlflow_server/.env
chmod 600 mlflow_server/.env
```

В `mlflow_server/.env` укажите адрес базы MLflow в `MLFLOW_BACKEND_STORE_URI`, замените `YOUR_BUCKET` в `MLFLOW_ARTIFACT_ROOT` и задайте ключи S3. Закодируйте специальные символы логина и пароля в формате URL. Значения с символами оболочки заключите в одинарные кавычки. Клиенты MLflow обращаются к S3 напрямую.

Для нового эксперимента используйте пустую базу и отдельный префикс в бакете. Ноутбук загружает из реестра версию 1, поэтому базовый CatBoost нужно зарегистрировать первым.

В первом терминале запустите [сервер](mlflow_server/start_mlflow.sh) и оставьте его работать.

```bash
source .venv/bin/activate
bash mlflow_server/start_mlflow.sh
```

Во втором терминале проверьте ответ `/health` и выполните [регистрацию](mlflow_server/register_baseline.py). Если базовая модель уже зарегистрирована в этом эксперименте под номером 1, пропустите последнюю команду.

```bash
source .venv/bin/activate
curl --fail --max-time 10 http://127.0.0.1:5002/health
set -a
source mlflow_server/.env
set +a
python -m mlflow_server.register_baseline
```

### 4. Выполнить ноутбук

Во втором терминале переключитесь на окружение ноутбука. [Скрипт запуска](model_improvement/execute_notebook.py) использует ядро `mle-improvement`. Преобразования признаков описаны в [improvement.py](src/ml/improvement.py), работа с реестром и запись метрик — в [tracking.py](src/ml/tracking.py).

```bash
source .venv-improvement/bin/activate
python -u model_improvement/execute_notebook.py --through final
```

Для проверки загрузки модели и анализа данных достаточно заменить `--through final` на `--through eda`. Оба режима требуют зарегистрированной версии 1 и файла `models/price_model.joblib`.

Результат появится в `outputs/final_<ID запуска EDA>.ipynb` или `outputs/eda_<ID запуска EDA>.ipynb`. Графики и таблицы последнего запуска сохраняются в `outputs/artifacts/`. Файлы исходного эксперимента в `artifacts/` остаются без изменений.
