"""Part E5: decide whom to call first. Compare an urgency-only queue with a risk-aware queue."""
import json

import pandas as pd

QUEUE_SIZE = 25
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def load_candidates():
    """Accepted tickets from E1, with their subscriber's risk from Part D."""
    extracted = pd.read_csv("outputs/extraction_results.csv")
    tickets = pd.read_csv("data/clean/tickets.csv", usecols=["ticket_id", "subscriber_id", "created_at"])
    scores = pd.read_csv("outputs/churn_scores.csv")
    accepted = extracted[extracted["status"] == "accepted"]
    df = accepted.merge(tickets, on="ticket_id").merge(scores, on="subscriber_id")
    df["urgency_rank"] = df["urgency"].map(URGENCY_ORDER)
    df["band_rank"] = df["risk_band"].map(BAND_ORDER)
    return df


def build_queue(df, sort_keys):
    return df.sort_values(sort_keys).head(QUEUE_SIZE)


def churn_rate(queue, churned):
    """Share of the queue's distinct subscribers who really left."""
    people = queue["subscriber_id"].unique()
    return len(people), churned.loc[people].mean()


def main():
    candidates = load_candidates()
    churned = pd.read_csv("outputs/subscriber_features.csv").set_index("subscriber_id")["churned"]

    urgency_only = build_queue(candidates, ["urgency_rank", "created_at", "ticket_id"])
    risk_aware = build_queue(candidates, ["urgency_rank", "band_rank", "created_at", "ticket_id"])

    columns = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    risk_aware[columns].to_csv("outputs/priority_queue.csv", index=False)
    print(risk_aware[columns].to_string(index=False))

    base = churned.mean()
    people_urgency, rate_urgency = churn_rate(urgency_only, churned)
    people_risk, rate_risk = churn_rate(risk_aware, churned)
    evaluation = {
        "base_churn_rate": round(float(base), 4),
        "urgency_only_distinct_subscribers": people_urgency,
        "urgency_only_churn_rate": round(float(rate_urgency), 4),
        "risk_aware_distinct_subscribers": people_risk,
        "risk_aware_churn_rate": round(float(rate_risk), 4),
        "risk_aware_lift": round(float(rate_risk / base), 2),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)
    print("\n" + json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
