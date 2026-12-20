"""Part A, Task 4: check every subscriber record against a schema. Reports problems, fixes nothing."""
import csv
import math
import os
from collections import Counter

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_WORDS = ("", "NA", "null", "None")
RAW_PATH = "data/raw_subscribers.csv"
CLEAN_PATH = "data/clean/subscribers.csv"
REPORT_PATH = "outputs/validation_report.csv"


def safe_int(text):
    """Return a whole number, or None if the text is not one."""
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def safe_float(text):
    """Return a number, or None if the text is not one ('nan' and 'inf' are not)."""
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def is_missing(value):
    return value is None or str(value).strip() in MISSING_WORDS


def validate_record(record, schema):
    """Return a list of (field, rule) pairs, one for every rule the record breaks."""
    problems = []
    for field, rules in schema.items():
        value = record.get(field)

        if is_missing(value):
            if rules.get("required"):
                problems.append((field, "required"))
            continue  # nothing more to check on this field

        if rules["type"] == "int":
            value = safe_int(value)
        elif rules["type"] == "float":
            value = safe_float(value)
        if value is None:  # the conversion failed
            problems.append((field, "type"))
            continue

        if "min" in rules and value < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and value > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems


def read_records(path):
    """Read a CSV as a list of dictionaries in which every value is a string."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarise(stage, records):
    """Return the report rows for one stage (raw or clean)."""
    counts = Counter()
    bad_records = 0
    for record in records:
        problems = validate_record(record, SCHEMA)
        counts.update(problems)
        if problems:
            bad_records += 1
    rows = [(stage, field, rule, n) for (field, rule), n in sorted(counts.items())]
    rows.append((stage, "ALL", "rows_with_any_violation", bad_records))
    return rows


def main():
    rows = summarise("raw", read_records(RAW_PATH))
    if os.path.exists(CLEAN_PATH):
        rows += summarise("clean", read_records(CLEAN_PATH))
    else:
        print("Note: %s does not exist yet, so only the raw stage was checked." % CLEAN_PATH)

    os.makedirs("outputs", exist_ok=True)
    with open(REPORT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "field", "rule", "violations"])
        writer.writerows(rows)
    for row in rows:
        print(*row, sep=",")


if __name__ == "__main__":
    main()