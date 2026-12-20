"""Part E1: read tickets with the language model, check every reply, and retry with feedback."""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

SAMPLE_SIZE = 300
SHIPPED_ATTEMPTS = 2
EXPECTED_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                  "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Ask, check, and ask again with the reason. After the last attempt the ticket is rejected."""
    feedback = ""
    failure_reason = ""
    prompt_chars = 0
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as error:
            failure_reason, details = "parse", f"not a JSON object ({error})"
        else:
            problems = check(result)
            if not problems:
                return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                        "prompt_chars": prompt_chars}
            failure_reason, details = "validation", "; ".join(problems)
        feedback = "Your previous response was invalid: " + details
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": failure_reason, "result": None,
            "prompt_chars": prompt_chars}


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print("\n" + path + "\n" + json.dumps(data, indent=2))


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(SAMPLE_SIZE)
    texts = [clean_for_prompt(text) for text in tickets["text"]]

    tradeoff, shipped = [], []
    for max_attempts in (1, 2, 3):
        runs = [extract(ticket_id, text, max_attempts) for ticket_id, text in zip(tickets["ticket_id"], texts)]
        accepted = sum(run["status"] == "accepted" for run in runs)
        calls = sum(run["attempts"] for run in runs)
        tradeoff.append((max_attempts, accepted, len(runs) - accepted, round(calls / len(runs), 4),
                         sum(run["prompt_chars"] for run in runs)))
        if max_attempts == SHIPPED_ATTEMPTS:
            shipped = runs

    table = pd.DataFrame(tradeoff, columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"])
    table.to_csv("outputs/extraction_tradeoff.csv", index=False)
    print(table.to_string(index=False))

    rows = []
    for ticket_id, run in zip(tickets["ticket_id"], shipped):
        result = run["result"] or {}
        rows.append((ticket_id, run["status"], run["attempts"], run["failure_reason"],
                     result.get("issue_type", ""), result.get("urgency", "")))
    pd.DataFrame(rows, columns=["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]).to_csv(
        "outputs/extraction_results.csv", index=False)

    before, after = int(tickets["text"].str.len().sum()), sum(len(text) for text in texts)
    save_json({"chars_before": before, "chars_after": after,
               "reduction_pct": round(100 * (before - after) / before, 2)}, "outputs/prompt_cleaning.json")

    agreed = [run["result"]["issue_type"] == EXPECTED_ISSUE[category]
              for category, run in zip(tickets["category"], shipped) if run["result"]]
    save_json({"accepted": len(agreed), "issue_type_agreement": round(sum(agreed) / len(agreed), 4)},
              "outputs/extraction_quality.json")


if __name__ == "__main__":
    main()
