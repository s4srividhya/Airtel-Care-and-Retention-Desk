"""Part B, Task 4: recompute the SQL answers in pandas and DuckDB, compare them, and time the engines.

Why the tolerance is 0.01 + 1e-9 and not exactly 0.01:
SQL rounds a half away from zero (-15.625 -> -15.63) while pandas rounds it to the even digit
(-15.625 -> -15.62). On an exact half the two engines therefore differ by 0.01 (subscriber S1861 in q08),
and floating point stores that difference as 0.010000000000001563, slightly more than a literal 0.01.
"""
import re
import shutil
import sqlite3
import statistics
import time

import duckdb
import numpy as np
import pandas as pd

TOLERANCE = 0.01 + 1e-9
REPEATS = 5


def connect():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_queries():
    """Return {name: sql} from queries.sql, so that no query is written twice."""
    with open("queries.sql", encoding="utf-8") as f:
        parts = re.split(r"^-- name: (\w+)\s*$", f.read(), flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


# ---------- The same questions in pandas ----------

def q02_pandas(plans, subscribers):
    joined = plans.merge(subscribers, on="plan_id", how="inner")
    out = joined.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                        avg_charges_inr=("monthly_charges_inr", "mean"),
                                        churn_rate_pct=("churned", "mean")).reset_index()
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = (100 * out["churn_rate_pct"]).round(2)
    return out


def q03_pandas(plans, subscribers):
    joined = plans.merge(subscribers[["plan_id", "subscriber_id"]], on="plan_id", how="left")
    # count() skips missing values, so the unused plan gets 0
    return joined.groupby(["plan_id", "plan_name"])["subscriber_id"].count().reset_index(name="subscribers")


def q05_pandas(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def q07_pandas(subscribers):
    df = subscribers[["city", "subscriber_id", "monthly_charges_inr"]].sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    by_city = df.groupby("city")["monthly_charges_inr"]
    df = df.assign(row_num=by_city.cumcount() + 1,
                   rnk=by_city.rank(method="min", ascending=False).astype(int),
                   dense_rnk=by_city.rank(method="dense", ascending=False).astype(int),
                   city_avg_charges_inr=by_city.transform("mean").round(2))
    return df[df["row_num"] <= 3].reset_index(drop=True)


def q08_pandas(usage):
    df = usage.sort_values(["subscriber_id", "month"])
    by_subscriber = df.groupby("subscriber_id")["data_gb"]
    previous = by_subscriber.shift(1)
    moving_avg = by_subscriber.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df = df.assign(usage_oct_gb=df["data_gb"], usage_sep_gb=previous,
                   usage_change_pct=(100 * (df["data_gb"] - previous) / previous).round(2),
                   usage_3m_avg_gb=moving_avg.round(2))
    columns = ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]
    return df.loc[df["month"] == "2026-10", columns].reset_index(drop=True)


# ---------- Compare and time ----------

def tables_match(a, b):
    """Same columns, same number of rows, equal text, and numbers within the tolerance."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            x, y = a[col].to_numpy(dtype=float), b[col].to_numpy(dtype=float)
            if not np.isclose(x, y, atol=TOLERANCE, rtol=0, equal_nan=True).all():
                return False
        elif a[col].astype(str).tolist() != b[col].astype(str).tolist():
            return False
    return True


def median_seconds(function):
    """Run several times and take the median, so that one slow run does not decide the result."""
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return round(statistics.median(times), 6)


def main():
    queries = load_queries()
    con = connect()
    plans = pd.read_csv("data/plans.csv")
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    monthly_usage = pd.read_csv("data/clean/monthly_usage.csv")

    # Tell DuckDB which DataFrame each table name in the SQL refers to.
    duckdb.register("subscribers", subscribers)
    duckdb.register("monthly_usage", monthly_usage)
    q07_sql, q08_sql = queries["q07_top_per_city"], queries["q08_usage_trend"]
    q07_duckdb = duckdb.sql(q07_sql).df()

    others = [
        ("q02_plan_summary", "pandas", q02_pandas(plans, subscribers)),
        ("q03_plan_leftjoin", "pandas", q03_pandas(plans, subscribers)),
        ("q05_set_operations", "pandas", q05_pandas(tickets)),
        ("q07_top_per_city", "pandas", q07_pandas(subscribers)),
        ("q08_usage_trend", "pandas", q08_pandas(monthly_usage)),
        ("q07_top_per_city", "duckdb", q07_duckdb),
    ]
    rows = []
    for name, engine, other in others:
        from_sql = pd.read_sql_query(queries[name], con)
        match = str(tables_match(from_sql, other)).lower()
        rows.append((name, engine, len(from_sql), len(other), match))
    report = pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])
    report.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    print(report.to_string(index=False))

    # q01 without LIMIT and OFFSET
    unpaged_sql = re.sub(r"\bLIMIT\b.*", "", queries["q01_filter"], flags=re.S)
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{len(pd.read_sql_query(unpaged_sql, con))}\n")

    timings = [
        ("sqlite", "q07", median_seconds(lambda: pd.read_sql_query(q07_sql, con))),
        ("pandas", "q07", median_seconds(lambda: q07_pandas(subscribers))),
        ("duckdb", "q07", median_seconds(lambda: duckdb.sql(q07_sql).df())),
        ("sqlite", "q08", median_seconds(lambda: pd.read_sql_query(q08_sql, con))),
        ("pandas", "q08", median_seconds(lambda: q08_pandas(monthly_usage))),
        ("duckdb", "q08", median_seconds(lambda: duckdb.sql(q08_sql).df())),
    ]
    speed = pd.DataFrame(timings, columns=["engine", "query", "seconds"])
    speed.to_csv("outputs/engine_comparison.csv", index=False)
    print(speed.to_string(index=False))
    con.close()

    # Part D trains on this copy of the q09 output.
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")


if __name__ == "__main__":
    main()
