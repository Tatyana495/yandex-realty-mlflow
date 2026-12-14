"""Проверка сохранённого эксперимента без подключения к MLflow."""
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts'


def read(name):
    return json.loads((ART / name).read_text(encoding='utf-8'))


def table(name):
    with (ART / name).open(encoding='utf-8') as file:
        return list(csv.DictReader(file))


def test_search():
    trials = []
    for name in ['random_search.csv', 'optuna_trials.csv']:
        rows = table(name)
        assert len(rows) == 12
        for row in rows:
            folds = json.loads(row['fold_mae'])
            assert len(folds) == 3
            assert math.isclose(statistics.mean(folds), float(row['cv_mae']))
            assert math.isclose(statistics.pstdev(folds), float(row['cv_std']))
        trials.extend(rows)
    best = min(trials, key=lambda r: float(r['cv_mae']))
    chosen = read('tuning.json')['chosen']
    assert chosen['method'] == best['method'] and chosen['number'] == int(best['number'])
    assert chosen['cv_mae'] == float(best['cv_mae'])
    for key, value in chosen['params'].items():
        assert math.isclose(float(best['params.' + key]), value)


def test_selection():
    for name in ['engineering', 'selection', 'forward', 'backward']:
        for row in read(name + '.json'):
            assert math.isclose(statistics.mean(row['fold_mae']), row['cv_mae'])
    chosen = min(read('selection.json'), key=lambda row: row['cv_mae'])
    tuning = read('tuning.json')
    assert chosen['features'] == tuning['features']
    assert chosen['cv_mae'] == tuning['reference']['cv_mae']
    assert not {'building_id', 'flat_id', 'price'}.intersection(chosen['features'])


def test_snapshot():
    rows = table('model_comparison.csv')
    runs = read('mlflow_runs.json')
    nb = json.loads((ROOT/'model_improvement/model_improvement.ipynb').read_text(encoding='utf8'))
    outputs = [o for c in nb['cells'] for o in c.get('outputs', [])]
    assert sum('image/png' in o.get('data', {}) for o in outputs) == 9
    assert len(rows) == 4 and len(set(runs.values())) == 39
    text = json.dumps(outputs)
    for row in rows:
        assert row['run_id'] == runs[row['stage']] and row['run_id'] in text
        gain = 100*(1 - float(row['mae_rub']) / float(rows[0]['mae_rub']))
        assert math.isclose(gain, float(row['mae_gain_pct']), abs_tol=1e-8)
    assert rows[-1]['run_id'] == '1c864ed38dd9411c8d0e2776fb4e73fa'
