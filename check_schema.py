"""Self-check for schema_check.py.  Run:  python check_schema.py
A helper for you, not a file the brief asks for."""
import csv
import os

from schema_check import SCHEMA, validate_record

results = []


def check(name, got, want):
    ok = got == want
    results.append(ok)
    print("PASS" if ok else "FAIL", "|", name, "" if ok else "| got %r, expected %r" % (got, want))


GOOD = {"subscriber_id": "S0001", "plan_id": "P01", "contract": "one-year", "tenure_months": "12",
        "monthly_charges_inr": "499", "support_calls_30d": "0", "autopay": "Yes"}


def broken(**changes):
    return validate_record({**GOOD, **changes}, SCHEMA)


check("a good record has no problems", broken(), [])
check("empty tenure -> required only", broken(tenure_months=""), [("tenure_months", "required")])
check("'NA' charges -> required only", broken(monthly_charges_inr="NA"), [("monthly_charges_inr", "required")])
check("'abc' tenure -> type, no crash", broken(tenure_months="abc"), [("tenure_months", "type")])
check("'12.5' tenure -> type (not a whole number)", broken(tenure_months="12.5"), [("tenure_months", "type")])
check("tenure 1 is allowed", broken(tenure_months="1"), [])
check("tenure 0 -> min", broken(tenure_months="0"), [("tenure_months", "min")])
check("tenure 72 is allowed", broken(tenure_months="72"), [])
check("tenure 73 -> max", broken(tenure_months="73"), [("tenure_months", "max")])
check("'One-Year' -> allowed (no fixing)", broken(contract="One-Year"), [("contract", "allowed")])
check("' one-year' -> allowed (no trimming)", broken(contract=" one-year"), [("contract", "allowed")])
check("two problems are both reported", broken(plan_id="P99", autopay=""),
      [("plan_id", "allowed"), ("autopay", "required")])

with open("outputs/validation_report.csv", newline="", encoding="utf-8") as f:
    report = {(r["stage"], r["field"], r["rule"]): int(r["violations"]) for r in csv.DictReader(f)}
check("raw stage matches the brief", {k[1:]: v for k, v in report.items() if k[0] == "raw"}, {
    ("contract", "allowed"): 1136, ("monthly_charges_inr", "min"): 8, ("monthly_charges_inr", "required"): 60,
    ("plan_id", "allowed"): 7, ("plan_id", "required"): 5, ("support_calls_30d", "required"): 25,
    ("tenure_months", "max"): 3, ("tenure_months", "min"): 3, ("tenure_months", "required"): 90,
    ("ALL", "rows_with_any_violation"): 1255})
if os.path.exists("data/clean/subscribers.csv"):
    check("clean stage has 0 violations", {k[1:]: v for k, v in report.items() if k[0] == "clean"},
          {("ALL", "rows_with_any_violation"): 0})
else:
    print("SKIP | clean stage: data/clean/subscribers.csv is written in Task 5")
print("\n%d of %d checks passed" % (sum(results), len(results)))