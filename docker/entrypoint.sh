#!/bin/sh
set -eu

echo "Waiting for Postgres at ${DB_HOST}:${DB_PORT}..."
python - <<'PY'
import os
import sys
import time

import psycopg2

host = os.environ.get("DB_HOST", "postgres")
port = int(os.environ.get("DB_PORT", "5432"))
user = os.environ["DB_USER"]
password = os.environ["DB_PASSWORD"]
dbname = os.environ["DB_NAME"]

for _ in range(60):
    try:
        conn = psycopg2.connect(
            host=host, port=port, user=user, password=password, dbname=dbname
        )
        conn.close()
        sys.exit(0)
    except psycopg2.OperationalError as exc:
        print(f"postgres not ready: {exc.__class__.__name__}", flush=True)
        time.sleep(2)

sys.exit("Postgres did not become ready")
PY

python -m intelligence_audience_segmentation.db_setup

python - <<'PY'
import subprocess
import sys

from intelligence_audience_segmentation.config import db_connection_scope, get_config
from intelligence_audience_segmentation.db_setup import validate_schema_name

cfg = get_config().db
schema = validate_schema_name(cfg.schema)
with db_connection_scope(cfg) as conn, conn.cursor() as cur:
    cur.execute(f"SELECT COUNT(*) FROM {schema}.customer_features")
    features = cur.fetchone()[0]
    cur.execute(f"SELECT COUNT(*) FROM {schema}.customers")
    customers = cur.fetchone()[0]

if features == 0:
    print("customer_features is empty; generating synthetic customers", flush=True)
    subprocess.check_call([sys.executable, "-m", "intelligence_audience_segmentation.synthetic_data"])
    subprocess.check_call([sys.executable, "-m", "intelligence_audience_segmentation.synthetic_customers"])
elif customers == 0:
    print("customers table is empty; generating consent records", flush=True)
    subprocess.check_call([sys.executable, "-m", "intelligence_audience_segmentation.synthetic_customers"])
else:
    print(
        f"Data already loaded ({features} feature rows, {customers} customer rows); leaving it in place",
        flush=True,
    )
PY

python -m src.train

python - <<'PY'
import subprocess
import sys
from pathlib import Path

if not any(Path("models").glob("*.joblib")):
    print("No saved model file; training again so scoring can load it", flush=True)
    subprocess.check_call([sys.executable, "-m", "src.train", "--force"])
PY

exec python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
