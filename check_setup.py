"""Setup check: confirms the generated data matches numbers published in the brief.
Run after generate_data.py:  python check_setup.py
This is a helper for you, not a file the brief asks for."""
import csv
import json

with open("data/raw_subscribers.csv", newline="", encoding="utf-8") as f:
    subs = list(csv.DictReader(f))
with open("data/ticket_store.json", encoding="utf-8") as f:
    tickets = json.load(f)

bad_plan = {s["subscriber_id"] for s in subs if s["plan_id"] in ("", "P99")}
kept = [t for t in tickets if t["subscriber_id"] not in bad_plan]

checks = [
    ("subscriber rows", len(subs), 2450),
    ("tickets", len(tickets), 3582),
    ("distinct raw contract spellings", len({s["contract"] for s in subs}), 13),
    ("distinct raw city spellings", len({s["city"] for s in subs}), 32),
    ("tickets with a valid subscriber", len(kept), 3568),
    ("open tickets among those", sum(t["resolution_hours"] is None for t in kept), 76),
    ("characters in the first 300 ticket texts", sum(len(t["text"]) for t in kept[:300]), 30747),
]
ok = True
for name, got, want in checks:
    ok = ok and got == want
    print("PASS" if got == want else "FAIL", "|", name, "| got", got, "| expected", want)
print("ALL GOOD" if ok else "SOMETHING IS WRONG: check the provided files")
