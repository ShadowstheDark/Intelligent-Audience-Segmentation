from pathlib import Path
import csv
import os
from dotenv import load_dotenv
load_dotenv(Path(".env"))

# Prefer audience_segmentation if we can connect; else use .env db
import psycopg2

def try_connect(dbname):
    return psycopg2.connect(
        host=os.getenv("DB_HOST","localhost"),
        port=int(os.getenv("DB_PORT","5432")),
        dbname=dbname,
        user=os.getenv("DB_USER","postgres"),
        password=os.getenv("DB_PASSWORD","postgres"),
    )

csv_path = Path("customer_features.csv")
# read with utf-8-sig in case of BOM; share mode via pandas if locked
import pandas as pd
df = pd.read_csv(csv_path)
expected = list(df.columns)
print("rows", len(df), "cols", len(expected))
print("columns:", expected)
print("dtypes:\n", df.dtypes.to_string())
print("null_counts_nonzero:")
nc = df.isna().sum()
print(nc[nc>0].to_string())
print("sample_row0:")
print(df.iloc[0].to_dict())

# Check empty strings in raw CSV for numeric cols
with open(csv_path, newline="", encoding="utf-8-sig") as f:
    r = csv.DictReader(f)
    header = r.fieldnames
    print("header_len", len(header))
    empty_intish = 0
    bad_examples = []
    for i, row in enumerate(r):
        for col in ["age","referral_count","days_since_purchase","total_purchases","total_sessions","total_time_spent_minutes"]:
            v = row.get(col, "")
            if v == "":
                empty_intish += 1
                if len(bad_examples) < 5:
                    bad_examples.append((i+2, col, row.get("subject_id")))
        if i > 5000 and empty_intish:
            break
    print("empty_integer_fields_seen", empty_intish, "examples", bad_examples)

for dbname in ["audience_segmentation", os.getenv("DB_NAME","postgres")]:
    print("=== DB", dbname, "===")
    try:
        conn = try_connect(dbname)
    except Exception as e:
        print("connect_fail", e)
        continue
    cur = conn.cursor()
    cur.execute("""
        SELECT column_name, data_type, udt_name, is_nullable
        FROM information_schema.columns
        WHERE table_schema='app_data' AND table_name='customer_features'
        ORDER BY ordinal_position
    """)
    cols = cur.fetchall()
    print("table_cols", len(cols))
    if not cols:
        print("NO_TABLE")
        conn.close()
        continue
    db_names = [c[0] for c in cols]
    print("missing_in_table", [c for c in expected if c not in db_names])
    print("extra_in_table", [c for c in db_names if c not in expected])
    print("order_match", db_names == expected)
    cur.execute("SELECT COUNT(*) FROM app_data.customer_features")
    print("current_count", cur.fetchone()[0])

    # Reproduce COPY error on a temp table or truncate+copy in transaction then rollback
    try:
        cur.execute("BEGIN")
        cur.execute("CREATE TEMP TABLE _import_probe (LIKE app_data.customer_features INCLUDING ALL) ON COMMIT DROP")
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            # skip header
            next(f)
            cur.copy_expert(
                "COPY _import_probe FROM STDIN WITH (FORMAT csv, HEADER false, NULL '')",
                f,
            )
        cur.execute("SELECT COUNT(*) FROM _import_probe")
        print("COPY_OK", cur.fetchone()[0])
        cur.execute("ROLLBACK")
    except Exception as e:
        print("COPY_FAIL", type(e).__name__, str(e))
        conn.rollback()
    conn.close()
