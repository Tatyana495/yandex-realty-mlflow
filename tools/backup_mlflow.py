"""Экспорт артефактов завершённых запусков проекта из MLflow в личную папку."""
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile
from datetime import datetime, timezone

def export(client, runs, destination):
    manifest = {}
    destination.mkdir(exist_ok=True, parents=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=destination) as folder:
        root = Path(folder)
        for label, rid in runs.items():
            run = client.get_run(rid)
            if run.info.status != 'FINISHED':
                raise RuntimeError(f'Проверьте статус {label}')
            print('Выгрузка', label, flush=True)
            files = {}
            queue = ['']
            while queue:
                for item in client.list_artifacts(rid, queue.pop()):
                    rel = Path(item.path)
                    if rel.is_absolute() or '..' in rel.parts:
                        raise ValueError('Небезопасный путь артефакта')
                    if item.is_dir:
                        queue.append(item.path)
                        continue
                    target = root / rid / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=root) as tmp:
                        source = Path(client.download_artifacts(rid, item.path, tmp))
                        if not source.resolve().is_relative_to(Path(tmp).resolve()):
                            raise ValueError('Неожиданный путь загрузки')
                        source.replace(target)
                    if item.file_size is not None and item.file_size != target.stat().st_size:
                        raise IOError('Размер загруженного файла не совпадает')
                    files[item.path] = hashlib.sha256(target.read_bytes()).hexdigest()
            if label in {'01_baseline','03_feature_engineering','04_feature_selection','05_final'}:
                prefix = 'catboost_model' if label == '01_baseline' else 'model'
                if prefix+'/MLmodel' not in files or len([k for k in files if k.startswith(prefix+'/')]) < 2:
                    raise RuntimeError(f'Не найдена модель {label}')
            manifest[label] = dict(run_id=rid, sha256=files)
        (root/'manifest.json').write_text(json.dumps(manifest, indent=2))
        name = 'mlflow_artifacts_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f') + '.tar.gz'
        archive = destination/name
        with tarfile.open(archive, 'x:gz') as out:
            for path in root.rglob('*'):
                if path.is_file():
                    out.add(path, arcname=str(path.relative_to(root)))
        with tarfile.open(archive) as saved:
            for info in manifest.values():
                for key, expected in info['sha256'].items():
                    with saved.extractfile(info['run_id']+'/'+key) as stream:
                        if hashlib.sha256(stream.read()).hexdigest() != expected:
                            raise IOError('Ошибка контрольной суммы')
        print('Проверено запусков', len(manifest), 'Файлов', sum(len(x['sha256']) for x in manifest.values()))
        print('Готово', archive)
        return archive

if __name__ == '__main__':
    import mlflow
    from dotenv import load_dotenv
    os.umask(0o077)
    load_dotenv(Path.home()/'.config/mlflow-local/mlflow.env')
    load_dotenv(Path('mlflow_server/.env'))
    os.environ.setdefault('AWS_DEFAULT_REGION','ru-central1')
    runs = json.loads((Path(__file__).resolve().parents[1]/'artifacts/mlflow_runs.json').read_text())
    client = mlflow.MlflowClient(tracking_uri='http://127.0.0.1:5003')
    export(client, runs, Path.home()/'realty_final_backup')
