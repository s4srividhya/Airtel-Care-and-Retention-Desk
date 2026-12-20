"""Part B, Tasks 1 and 2: build data/care.db, load the clean files, prove the constraints work."""
import csv
import os
import sqlite3

DB_PATH = "data/care.db"
TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]

# table: (source file, columns to load). Parents come before their children.
SOURCES = {
    "plans": ("data/plans.csv", ["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"]),
    "agents": ("data/agents.csv", ["agent_id", "agent_name", "city", "hours_before", "hours_after"]),
    "subscribers": ("data/clean/subscribers.csv", [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
        "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned"]),
    "tickets": ("data/clean/tickets.csv", [
        "ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city", "agent_id",
        "resolution_hours", "text"]),
    "monthly_usage": ("data/clean/monthly_usage.csv", ["subscriber_id", "month", "data_gb"]),
}


def connect():
    """Open the database with foreign keys switched on (SQLite leaves them off by default)."""
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def insert(con, table, record):
    """Insert one dictionary. The ? marks keep the values separate from the SQL."""
    columns = ", ".join(record)
    marks = ", ".join("?" for _ in record)
    con.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", list(record.values()))


def load_table(con, table):
    path, columns = SOURCES[table]
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            record = {col: (row[col] if row[col] != "" else None) for col in columns}  # empty cell -> NULL
            if table == "subscribers":
                record["autopay"] = {"Yes": 1, "No": 0}[record["autopay"]]
            insert(con, table, record)


def count_rows(con):
    return [(table, con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]) for table in TABLES]


def constraint_tests(con):
    """Try five bad inserts and one good one. Every insert is rolled back."""
    # A valid subscriber; each test breaks exactly one thing.
    good = {"subscriber_id": "S9001", "name": "Test User", "phone": "1000000001", "city": "Pune", "plan_id": "P01",
            "contract": "one-year", "tenure_months": 12, "monthly_charges_inr": 299, "autopay": 1,
            "retention_offer_declined": 0, "churned": 0}
    ticket = {"ticket_id": "T9001", "subscriber_id": "S9999", "created_at": "2026-10-01T10:00:00",
              "category": "billing", "channel": "app", "priority": "Low", "city": "Pune", "agent_id": "A01",
              "text": "Test ticket"}
    used_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]

    bad_inserts = [
        ("fk_unknown_plan", "subscribers", {**good, "plan_id": "P99"}),
        ("pk_duplicate", "subscribers", {**good, "subscriber_id": "S0001"}),
        ("unique_phone", "subscribers", {**good, "phone": used_phone}),
        ("not_null_name", "subscribers", {**good, "name": None}),
        ("fk_unknown_subscriber", "tickets", ticket),
    ]
    results = []
    for test, table, record in bad_inserts:
        try:
            insert(con, table, record)
            results.append((test, "false", ""))
        except sqlite3.IntegrityError as error:
            results.append((test, "true", str(error)))
        finally:
            con.rollback()

    insert(con, "subscribers", good)  # no country and no support_calls_30d given
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9001'").fetchone()
    results.append(("defaults", "false", f"country={country};support_calls_30d={calls}"))
    con.rollback()
    return results


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main():
    os.makedirs("outputs", exist_ok=True)
    con = connect()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    for table in SOURCES:
        load_table(con, table)
    con.commit()

    counts = count_rows(con)
    tests = constraint_tests(con)
    if count_rows(con) != counts:
        raise RuntimeError("A constraint test left rows behind")
    con.close()

    write_csv("outputs/db_counts.csv", ["table", "rows"], counts)
    write_csv("outputs/constraint_tests.csv", ["test", "raised", "message"], tests)
    for row in counts + tests:
        print(*row, sep=",")


if __name__ == "__main__":
    main()
