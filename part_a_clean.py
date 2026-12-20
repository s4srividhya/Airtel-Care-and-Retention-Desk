"""Part A: audit the raw data (Task 3), clean it (Task 5) and test the imputation choice (Task 6)."""
import hashlib
import json
import os
import random

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all

MISSING_WORDS = ["", "NA", "null", "None"]
CLEAN_SUBSCRIBERS = "data/clean/subscribers.csv"
CLEAN_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
    "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed", "billing_mismatch",
    "signup_date_invalid",
]
TICKET_COLUMNS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city", "agent_id",
                  "resolution_hours", "text"]


# ---------- Task 3: audit ----------


def read_raw():
    """Read every cell as plain text, so placeholders such as 'NA' stay visible."""
    return pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)


def is_missing(column):
    """True where a cell is empty after trimming, or holds a placeholder word."""
    return column.str.strip().isin(MISSING_WORDS)


def to_number(column):
    """Text to numbers; anything unreadable becomes NaN instead of crashing."""
    return pd.to_numeric(column.str.strip(), errors="coerce")


def audit(raw, plans):
    """Count what is wrong in the raw export. Changes nothing."""
    without_exact = raw.drop_duplicates()

    tenure = to_number(raw["tenure_months"])
    charges = to_number(raw["monthly_charges_inr"])
    total = to_number(raw["total_billed_inr"])

    tenure_ok = tenure.between(1, 72)
    charges_ok = charges > 0
    mismatch = tenure_ok & charges_ok & (total != tenure * charges)

    dates = pd.to_datetime(raw["signup_date"], format="%Y-%m-%d", errors="coerce")

    plan_id = raw["plan_id"].str.strip()
    unknown_plan = ~is_missing(raw["plan_id"]) & ~plan_id.isin(plans["plan_id"])

    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", raw.duplicated().sum()),
        ("key_duplicate_rows_after_exact", without_exact.duplicated("subscriber_id").sum()),
        ("missing_tenure_months", is_missing(raw["tenure_months"]).sum()),
        ("missing_monthly_charges_inr", is_missing(raw["monthly_charges_inr"]).sum()),
        ("missing_support_calls_30d", is_missing(raw["support_calls_30d"]).sum()),
        ("missing_plan_id", is_missing(raw["plan_id"]).sum()),
        ("contract_distinct_raw", raw["contract"].nunique()),
        ("city_distinct_raw", raw["city"].nunique()),
        ("tenure_out_of_range", (tenure.notna() & ~tenure_ok).sum()),
        ("monthly_charges_not_positive", (charges <= 0).sum()),
        ("billing_total_mismatch", mismatch.sum()),
        ("unparseable_signup_date", dates.isna().sum()),
        ("unknown_plan_id", unknown_plan.sum()),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


# ---------- Task 5: clean the subscribers (rules 1 to 10) ----------

def trim_text(df):
    """Rule 1: trim every column and collapse repeated inner spaces."""
    df = df.copy()
    for col in df.columns:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def mark_missing(df):
    """Rule 2: placeholders become missing, except in cancellation_reason."""
    df = df.copy()
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].mask(df[col].isin(MISSING_WORDS))
    return df


def standardise_text(df):
    """Rule 3: one spelling for each name, phone, contract and city."""
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    contract = df["contract"].str.lower().str.replace(" ", "-")
    df["contract"] = contract.replace("mnth-to-month", "month-to-month")
    df["city"] = df["city"].str.title()
    return df


def drop_duplicate_rows(df):
    """Rule 4: drop exact copies, then keep the latest row of each subscriber_id."""
    no_exact = df.drop_duplicates(keep="first")
    # A stable sort keeps file order on a tie, so keep="last" picks the later row in the file.
    latest = no_exact.sort_values("last_updated", kind="stable").drop_duplicates("subscriber_id", keep="last")
    latest = latest.sort_index()
    return latest, len(df) - len(no_exact), len(no_exact) - len(latest)


def reject_bad_plans(df, plans):
    """Rule 5: split off rows whose plan_id is missing or unknown."""
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(plans["plan_id"])
    rejected = [("subscriber", sid, "missing_plan_id") for sid in df.loc[missing, "subscriber_id"]]
    rejected += [("subscriber", sid, "unknown_plan_id") for sid in df.loc[unknown, "subscriber_id"]]
    return df[~missing & ~unknown].copy(), rejected


def convert_numbers(df):
    """Rule 6: text to numbers; impossible values become missing."""
    df = df.copy()
    for col in ["tenure_months", "monthly_charges_inr", "total_billed_inr", "support_calls_30d",
                "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["tenure_months"] = df["tenure_months"].where(df["tenure_months"].between(1, 72))
    df["monthly_charges_inr"] = df["monthly_charges_inr"].where(df["monthly_charges_inr"] > 0)
    return df


def impute(df):
    """Rule 7: flag the gaps, then fill them with a median."""
    df = df.copy()
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[col + "_imputed"] = df[col].isna()  # must come before filling
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df


def fix_dates(df):
    """Rule 8: write YYYY-MM-DD; an unreadable date becomes empty and is flagged."""
    df = df.copy()
    dates = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce")
    df["signup_date_invalid"] = dates.isna()
    df["signup_date"] = dates.dt.strftime("%Y-%m-%d").fillna("")
    return df


def flag_billing(df):
    """Rule 9: flag totals that do not add up, only where both inputs are real values."""
    df = df.copy()
    real = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    expected = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = real & (df["total_billed_inr"] != expected)
    return df


def finalise(df):
    """Rule 10: whole numbers as integers, sorted, with exactly the required columns."""
    df = df.copy()
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].astype(int)
    return df.sort_values("subscriber_id").reset_index(drop=True)[CLEAN_COLUMNS]


def clean_subscribers(raw, plans):
    """Apply rules 1 to 10 in order. Returns the clean table, the rejected rows and the counts."""
    df = trim_text(raw)
    df = mark_missing(df)
    df = standardise_text(df)
    df, exact_dropped, stale_dropped = drop_duplicate_rows(df)
    df, rejected = reject_bad_plans(df, plans)
    df = convert_numbers(df)
    df = impute(df)
    df = fix_dates(df)
    df = flag_billing(df)
    df = finalise(df)
    counts = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": len(df),
    }
    return df, rejected, counts


# ---------- Task 5: clean the tickets and the usage ----------

def clean_tickets(ticket_rows, valid_ids):
    """Drop tickets of unknown subscribers; open tickets keep an empty resolution_hours."""
    df = pd.DataFrame(ticket_rows, columns=TICKET_COLUMNS)
    keep = df["subscriber_id"].isin(valid_ids)
    rejected = [("ticket", tid, "orphan_subscriber") for tid in df.loc[~keep, "ticket_id"]]
    df = df[keep].copy()
    df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    return df.sort_values("ticket_id").reset_index(drop=True), rejected


def clean_usage(usage, valid_ids):
    """Drop usage rows of unknown subscribers."""
    keep = usage["subscriber_id"].isin(valid_ids)
    bad = usage[~keep]
    rejected = [("monthly_usage", sid + "|" + month, "orphan_subscriber")
                for sid, month in zip(bad["subscriber_id"], bad["month"])]
    return usage[keep].reset_index(drop=True), rejected


# ---------- Task 6: what does the imputation choice cost? ----------

def imputation_experiment(subscribers):
    """Hide 200 known charges, guess them three ways, and measure the average error in rupees."""
    known = subscribers[~subscribers["monthly_charges_inr_imputed"]]
    known = known.sort_values("subscriber_id").reset_index(drop=True)

    rng = random.Random(7)
    hidden_rows = rng.sample(range(len(known)), 200)
    hidden = known.loc[hidden_rows]
    rest = known.drop(index=hidden_rows)  # the guesses may use only these rows

    truth = hidden["monthly_charges_inr"]
    plan_medians = rest.groupby("plan_id")["monthly_charges_inr"].median()
    guesses = {
        "global_mean": rest["monthly_charges_inr"].mean(),
        "global_median": rest["monthly_charges_inr"].median(),
        "plan_median": hidden["plan_id"].map(plan_medians),
    }
    rows = [(name, round((truth - guess).abs().mean(), 2)) for name, guess in guesses.items()]
    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


# ---------- Run everything ----------

def save_csv(df, path):
    """Same bytes on Windows, Mac and Linux, so the hash is comparable."""
    df.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_cleaning():
    """One full cleaning run, from the raw files to the clean files. Returns the counts."""
    os.makedirs("data/clean", exist_ok=True)
    plans = pd.read_csv("data/plans.csv", dtype=str)
    subscribers, rejected_subs, counts = clean_subscribers(read_raw(), plans)
    valid_ids = set(subscribers["subscriber_id"])

    ticket_rows, _ = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    tickets, rejected_tickets = clean_tickets(ticket_rows, valid_ids)
    usage, rejected_usage = clean_usage(pd.read_csv("data/monthly_usage.csv"), valid_ids)

    save_csv(subscribers, CLEAN_SUBSCRIBERS)
    save_csv(tickets, "data/clean/tickets.csv")
    save_csv(usage, "data/clean/monthly_usage.csv")
    rejected = pd.DataFrame(rejected_subs + rejected_tickets + rejected_usage,
                            columns=["entity", "record_id", "reason"])
    save_csv(rejected, "outputs/rejected_rows.csv")

    counts["tickets_out"] = len(tickets)
    counts["usage_rows_out"] = len(usage)
    counts["rejected_tickets"] = len(rejected_tickets)
    counts["rejected_usage_rows"] = len(rejected_usage)
    return counts


def main():
    os.makedirs("outputs", exist_ok=True)
    plans = pd.read_csv("data/plans.csv", dtype=str)
    save_csv(audit(read_raw(), plans), "outputs/audit_report.csv")

    log = run_cleaning()
    log["sha256_run1"] = sha256_of(CLEAN_SUBSCRIBERS)
    run_cleaning()
    log["sha256_run2"] = sha256_of(CLEAN_SUBSCRIBERS)
    if log["sha256_run1"] != log["sha256_run2"]:
        raise RuntimeError("The two cleaning runs wrote different files")

    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(log, indent=2))

    experiment = imputation_experiment(pd.read_csv(CLEAN_SUBSCRIBERS))
    save_csv(experiment, "outputs/imputation_experiment.csv")
    print(experiment.to_string(index=False))


if __name__ == "__main__":
    main()