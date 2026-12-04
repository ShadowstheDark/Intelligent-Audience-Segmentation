"""
Synthetic `customers` table for IA-US-02 (Lookalike Audience).

One row per existing `customer_features.subject_id`, with status, gender, and consent flags.
Consent is mixed (roughly 60-80% opted in) and leans on behaviour, so hard consent rules
actually remove people and do not remove them at random.

    python -m intelligence_audience_segmentation.synthetic_customers
"""
from __future__ import annotations

import argparse
import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from intelligence_audience_segmentation.config import DatabaseConfig, db_connection_scope, get_config
from intelligence_audience_segmentation.db_setup import CUSTOMERS_COLUMNS, validate_schema_name
from intelligence_audience_segmentation.synthetic_data import (
    _dataframe_to_db_tuples,
    _execute_batch_insert,
)

logger = logging.getLogger(__name__)

REFERENCE_TIME = datetime(2026, 10, 1, 12, 0, 0)
FIRST_NAMES_F = ("Olivia", "Amelia", "Isla", "Ava", "Mia", "Priya", "Sofia", "Grace", "Zara", "Emily")
FIRST_NAMES_M = ("Oliver", "George", "Arthur", "Noah", "Leo", "Arjun", "Jack", "Harry", "Omar", "Lucas")
LAST_NAMES = ("Smith", "Jones", "Taylor", "Brown", "Williams", "Patel", "Khan", "Wilson", "Evans", "Thomas")
NATIONALITIES = ("British", "Irish", "Indian", "Polish", "American", "French")

# Target opt-in shares before the behaviour adjustment.
CONSENT_BASE_RATES = {
    "consent_marketing": 0.72,
    "consent_email": 0.68,
    "consent_sms": 0.62,
    "consent_gdpr": 0.78,
    "consent_letter": 0.45,
    "consent_mms": 0.35,
    "consent_landline": 0.30,
    "consent_mobile": 0.60,
}


def generate_customers(features: pd.DataFrame, random_seed: int = 42, id_offset: int = 0) -> pd.DataFrame:
    """Build the 27-column customers frame from customer_features rows.

    `features` needs subject_id, age, email_engagement_rate, churn_probability.
    `id_offset` shifts the numbers in emails, phones and address ids so appended rows don't
    repeat ones already in the table.
    """
    rng = np.random.default_rng(random_seed)
    n = len(features)
    if n == 0:
        raise ValueError("customer_features is empty; load it before generating customers")

    engagement = features["email_engagement_rate"].fillna(features["email_engagement_rate"].median()).to_numpy()
    churn = features["churn_probability"].to_numpy()
    age = features["age"].to_numpy()

    gender = rng.choice(["Female", "Male", "Other"], size=n, p=[0.49, 0.48, 0.03])
    status = np.where(
        rng.random(n) < 0.04, "Suspended", np.where(rng.random(n) < 0.05 + 0.25 * churn, "Inactive", "Active")
    )
    ctype = np.where(rng.random(n) < 0.05, "Business", "Individual")

    data = {"subject_id": features["subject_id"].to_numpy(), "customer_status": status, "person_gender": gender}

    nudge = (engagement - engagement.mean()) * 0.5
    for col, base in CONSENT_BASE_RATES.items():
        data[col] = rng.random(n) < np.clip(base + nudge, 0.02, 0.98)
    email_rate = np.where(data["consent_marketing"], 0.85, 0.15) + nudge
    data["consent_email"] = rng.random(n) < np.clip(email_rate, 0.02, 0.98)

    first = np.where(
        gender == "Female", rng.choice(FIRST_NAMES_F, size=n), rng.choice(FIRST_NAMES_M + FIRST_NAMES_F, size=n)
    )
    middle = np.where(rng.random(n) < 0.3, rng.choice(FIRST_NAMES_M + FIRST_NAMES_F, size=n), None)
    last = rng.choice(LAST_NAMES, size=n)
    title = np.where(gender == "Female", rng.choice(["Ms", "Mrs", "Miss", "Dr"], size=n),
                     np.where(gender == "Male", rng.choice(["Mr", "Dr"], size=n), "Mx"))
    idx = np.arange(id_offset + 1, id_offset + n + 1)

    birth_days = (age * 365.25 + rng.integers(0, 365, size=n)).astype(int)
    data.update(
        customer_type=ctype,
        person_full_name=[f"{f} {l}" for f, l in zip(first, last)],
        person_first_name=first,
        person_last_name=last,
        person_title=title,
        person_middle_name=middle,
        person_birth_date=[REFERENCE_TIME - pd.Timedelta(days=int(d)) for d in birth_days],
        person_nationality=rng.choice(NATIONALITIES, size=n, p=[0.6, 0.08, 0.12, 0.08, 0.06, 0.06]),
        person_ni_number=[f"QQ{rng.integers(0, 999999):06d}{'ABCD'[i % 4]}" for i in idx],
        person_is_employee=rng.random(n) < 0.01,
        telephone_number=np.where(rng.random(n) < 0.4, [f"020 7{i:07d}"[:13] for i in idx], None),
        mobile_number=[f"07{i:09d}" for i in idx],
        email_address=[f"{f.lower()}.{l.lower()}{i}@example.com" for f, l, i in zip(first, last, idx)],
        contact_address_id=[f"ADDR-{i:07d}" for i in idx],
        organisation_name=np.where(ctype == "Business", [f"{l} Trading Ltd" for l in last], None),
        organisation_vat_number=np.where(ctype == "Business", [f"GB{i:09d}" for i in idx], None),
    )
    df = pd.DataFrame(data)
    return df[[c for c, _ in CUSTOMERS_COLUMNS]]


def load_customers_table(
    df: pd.DataFrame, db_config: Optional[DatabaseConfig] = None, truncate_first: bool = True, conn=None
) -> int:
    """Insert into `<schema>.customers`, refusing rows whose subject_id is not in customer_features."""
    cfg = db_config or get_config().db
    schema = validate_schema_name(cfg.schema)
    cols = [c for c, _ in CUSTOMERS_COLUMNS]
    insert_sql = f"INSERT INTO {schema}.customers ({', '.join(cols)}) VALUES %s"
    records = _dataframe_to_db_tuples(df[cols])

    def _execute(active) -> None:
        with active.cursor() as cur:
            cur.execute(f"SELECT subject_id FROM {schema}.customer_features")
            known = {r[0] for r in cur.fetchall()}
            orphans = set(df["subject_id"]) - known
            if orphans:
                raise ValueError(f"{len(orphans)} customers rows have no customer_features match")
            if truncate_first:
                cur.execute(f"TRUNCATE TABLE {schema}.customers;")
            _execute_batch_insert(cur, insert_sql, records)

    if conn is not None:
        _execute(conn)
        conn.commit()
    else:
        with db_connection_scope(cfg) as managed:
            _execute(managed)
    logger.info("Loaded %d rows into %s.customers", len(records), schema)
    return len(records)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Generate and load the IA-US-02 customers table.")
    parser.add_argument("--seed", type=int, default=get_config().synthetic.random_seed)
    args = parser.parse_args()

    cfg = get_config().db
    schema = validate_schema_name(cfg.schema)
    cols = ["subject_id", "age", "email_engagement_rate", "churn_probability"]
    with db_connection_scope(cfg) as conn, conn.cursor() as cur:
        cur.execute(f"SELECT {', '.join(cols)} FROM {schema}.customer_features ORDER BY subject_id")
        features = pd.DataFrame(cur.fetchall(), columns=cols)
    for col in cols[1:]:
        features[col] = pd.to_numeric(features[col])
    customers = generate_customers(features, random_seed=args.seed)
    load_customers_table(customers, cfg)
    shares = customers[list(CONSENT_BASE_RATES)].mean().round(3).to_dict()
    logger.info("Consent opt-in shares: %s", shares)


if __name__ == "__main__":
    main()
