#!/usr/bin/env bash
set -Eeuo pipefail

# MLFLOW_ENV_FILE позволяет выбрать другой файл настроек для сервера.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${MLFLOW_ENV_FILE:-${ROOT_DIR}/mlflow_server/.env}"
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

: "${MLFLOW_BACKEND_STORE_URI:?Укажите MLFLOW_BACKEND_STORE_URI в файле настроек MLflow}"
: "${MLFLOW_ARTIFACT_ROOT:?Укажите MLFLOW_ARTIFACT_ROOT (s3://bucket/prefix) в файле настроек MLflow}"
: "${MLFLOW_S3_ENDPOINT_URL:?Укажите MLFLOW_S3_ENDPOINT_URL в файле настроек MLflow}"
: "${AWS_ACCESS_KEY_ID:?Укажите AWS_ACCESS_KEY_ID в файле настроек MLflow}"
: "${AWS_SECRET_ACCESS_KEY:?Укажите AWS_SECRET_ACCESS_KEY в файле настроек MLflow}"

export MLFLOW_S3_ENDPOINT_URL AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-ru-central1}"

HOST="${MLFLOW_HOST:-127.0.0.1}"
PORT="${MLFLOW_PORT:-5002}"

exec mlflow server \
  --backend-store-uri "${MLFLOW_BACKEND_STORE_URI}" \
  --default-artifact-root "${MLFLOW_ARTIFACT_ROOT%/}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --no-serve-artifacts
