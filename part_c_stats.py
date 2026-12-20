"""Part C: statistical evidence on the closed tickets. This version: Tasks 1 to 4."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed_tickets():
    """Closed tickets are the rows with a resolution time. File order is kept: the seeds depend on it."""
    tickets = pd.read_csv("data/clean/tickets.csv")
    return tickets[tickets["resolution_hours"].notna()].reset_index(drop=True)


def save(rows, columns, path):
    table = pd.DataFrame(rows, columns=columns)
    table.to_csv(path, index=False)
    print("\n" + path)
    print(table.to_string(index=False))


# ---------- Task 1: describe and flag outliers ----------

def describe(hours):
    return [
        ("n", len(hours)),
        ("mean", hours.mean()),
        ("median", hours.median()),
        ("std_sample", hours.std(ddof=1)),      # divides by n - 1
        ("std_population", hours.std(ddof=0)),  # divides by n
        ("skew", hours.skew()),
        ("q1", hours.quantile(0.25)),
        ("q3", hours.quantile(0.75)),
    ]


def count_outliers(hours):
    q1, q3 = hours.quantile(0.25), hours.quantile(0.75)
    iqr = q3 - q1
    rows = [("iqr", k, int((hours > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
    z = (hours - hours.mean()) / hours.std(ddof=0)
    rows.append(("z_score", 3, int((z.abs() > 3).sum())))
    return rows


# ---------- Task 2: sampling and the central limit theorem ----------

def compare_samples(df):
    """Draw about 400 tickets in three ways; measure how well each one represents all tickets."""
    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    true_mean = df["resolution_hours"].mean()
    true_shares = df["city"].value_counts(normalize=True)
    rows = []
    for method, sample in samples.items():
        mean_error = abs(sample["resolution_hours"].mean() - true_mean)
        shares = sample["city"].value_counts(normalize=True).reindex(true_shares.index, fill_value=0)
        city_tvd = (shares - true_shares).abs().sum() / 2
        rows.append((method, len(sample), mean_error, city_tvd))
    return rows


def central_limit_theorem(hours):
    """Take 500 samples of 50 and look at how their means are spread."""
    rng = np.random.default_rng(42)
    values = hours.to_numpy()
    means = pd.Series([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    empirical = means.std(ddof=1)
    theoretical = values.std(ddof=0) / np.sqrt(50)
    return {
        "empirical_sd_of_means": float(empirical),
        "theoretical_se": float(theoretical),
        "ratio": float(empirical / theoretical),
        "skew_of_means": float(means.skew()),
        "skew_of_population": float(hours.skew()),
    }


# ---------- Task 3: five hypothesis tests ----------

def two_sided_p(t, df):
    """The chance of a t value at least this far from 0, in either direction, if H0 is true."""
    return 2 * stats.t.sf(abs(t), df)


def one_sample_t(values, claimed_mean):
    """Return (t, degrees of freedom) for H0: the mean equals claimed_mean."""
    n = len(values)
    standard_error = np.std(values, ddof=1) / np.sqrt(n)
    return (np.mean(values) - claimed_mean) / standard_error, n - 1


def hypothesis_tests(closed, agents):
    results = []

    # T1 one-sample: is the mean resolution time 24 hours?
    t, df = one_sample_t(closed["resolution_hours"].to_numpy(), 24)
    results.append(("T1", "one-sample t: mean resolution time is 24 hours", t, df, two_sided_p(t, df)))

    # T2 two-sample: do weekday and weekend tickets take equally long?
    is_weekend = pd.to_datetime(closed["created_at"]).dt.day_of_week >= 5  # Monday = 0 ... Sunday = 6
    a = closed.loc[~is_weekend, "resolution_hours"].to_numpy()
    b = closed.loc[is_weekend, "resolution_hours"].to_numpy()
    standard_error = np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b))
    t = (np.mean(a) - np.mean(b)) / standard_error
    df = len(a) + len(b) - 2  # the simplification the brief asks for
    results.append(("T2", "two-sample t: weekday and weekend means are equal", t, df, two_sided_p(t, df)))

    # T3 paired: did the training change each agent's hours? One-sample test on the differences.
    differences = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t, df = one_sample_t(differences, 0)
    results.append(("T3", "paired t: mean of hours before minus after training is 0", t, df, two_sided_p(t, df)))

    # T4 ANOVA: do the four metro cities have the same mean?
    metro = closed[closed["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == city, "resolution_hours"] for city in METROS]
    f, p = stats.f_oneway(*groups)
    results.append(("T4", "one-way ANOVA: the four metro cities have equal means", f, len(groups) - 1, p))

    # T5 chi-square: is the channel mix the same in the four cities?
    counts = pd.crosstab(metro["city"], metro["channel"])
    chi2, p, df, _ = stats.chi2_contingency(counts)
    results.append(("T5", "chi-square: channel does not depend on city", chi2, df, p))

    return [row + ("reject_H0" if row[4] < ALPHA else "fail_to_reject_H0",) for row in results]


# ---------- Task 4: confidence intervals and error rates ----------

def confidence_intervals(closed):
    """95% interval for the mean resolution time of each metro city."""
    rows = []
    for city in METROS:
        hours = closed.loc[closed["city"] == city, "resolution_hours"]
        n, mean = len(hours), hours.mean()
        margin = stats.t.ppf(0.975, n - 1) * hours.std(ddof=1) / np.sqrt(n)
        rows.append((city, n, mean, mean - margin, mean + margin))
    return rows


def rejection_rate(hours, true_mean, sample_size, studies=2000):
    """Simulate many studies of H0: mean = 24 and return the share that reject it."""
    values = hours.to_numpy()
    population = values - values.mean() + true_mean  # same shape, but now we know the true mean
    critical = stats.t.ppf(1 - ALPHA / 2, sample_size - 1)
    rng = np.random.default_rng(11)  # a fresh generator for every scenario
    rejected = 0
    for _ in range(studies):
        sample = rng.choice(population, size=sample_size, replace=True)
        t, _ = one_sample_t(sample, 24)
        if abs(t) > critical:
            rejected += 1
    return rejected / studies


def main():
    os.makedirs("outputs", exist_ok=True)
    closed = load_closed_tickets()
    hours = closed["resolution_hours"]

    save(describe(hours), ["metric", "value"], "outputs/descriptives.csv")
    save(count_outliers(hours), ["method", "parameter", "count"], "outputs/outliers.csv")
    save(compare_samples(closed), ["method", "n", "mean_error", "city_tvd"], "outputs/sampling.csv")

    clt = central_limit_theorem(hours)
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt, f, indent=2)
    print("\noutputs/clt.json\n" + json.dumps(clt, indent=2))

    agents = pd.read_csv("data/agents.csv")
    save(hypothesis_tests(closed, agents),
         ["test_id", "description", "statistic", "df", "p_value", "decision"], "outputs/hypothesis_tests.csv")

    save(confidence_intervals(closed), ["city", "n", "mean", "ci_low", "ci_high"], "outputs/confidence_intervals.csv")

    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]
    save([(m, n, rejection_rate(hours, m, n)) for m, n in scenarios],
         ["true_mean", "sample_size", "rejection_rate"], "outputs/error_rates.csv")


if __name__ == "__main__":
    main()