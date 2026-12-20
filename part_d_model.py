"""Part D: churn model. Split, leakage, model comparison, imbalance, threshold, scores."""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
LEAKS = ["retention_offer_declined", "cancellation_reason"]

CONTACT_COST = 500      # INR per subscriber contacted
RETAINED_SHARE = 0.35   # share of contacted churners who stay
RETAINED_VALUE = 4800   # INR per retained subscriber
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]


def load_features():
    """Read the feature table in its file order; the split depends on that order."""
    df = pd.read_csv("outputs/subscriber_features.csv")
    for col in ["tickets_90d", "high_priority_tickets"]:
        df[col] = df[col].fillna(0)  # an empty count means no ticket
    df["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)  # 1 = a reason was recorded
    return df


def encode(df):
    """The clean feature set: text columns become 0/1 columns, 12 in total."""
    return pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True).astype(float)


def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def build_pipeline(model):
    """Fill gaps, scale, then model. Everything is learned from the training rows only."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def save_csv(rows, columns, path):
    table = pd.DataFrame(rows, columns=columns)
    table.to_csv(path, index=False)
    print("\n" + path)
    print(table.to_string(index=False))
    return table


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print("\n" + path + "\n" + json.dumps(data, indent=2))


# ---------- Task 1: split and baseline ----------

def split_and_baseline(y_train, y_test):
    """Score the lazy model, which says 'does not churn' for everyone."""
    lazy = np.zeros(len(y_test), dtype=int)
    return {
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(accuracy_score(y_test, lazy)),
        "lazy_recall": float(recall_score(y_test, lazy)),
    }


# ---------- Task 2: hunt for leakage ----------

def leakage_scan(df):
    """How well does each column predict churn on its own? 0.5 = useless, 1.0 = perfect."""
    rows = []
    for col in NUMERIC + LEAKS:
        values = df[col].fillna(df[col].median())
        auc = roc_auc_score(df["churned"], values)
        auc = max(auc, 1 - auc)  # a column that predicts in reverse is just as informative
        rows.append((col, auc, str(auc >= 0.90).lower()))
    return sorted(rows, key=lambda row: -row[1])


def leakage_comparison(X, df, y):
    """Train the same model without and with the two suspicious columns."""
    rows = []
    for variant, features in (("clean", X), ("with_leaks", X.join(df[LEAKS].astype(float)))):
        X_train, X_test, y_train, y_test = split(features, y)
        model = build_pipeline(LogisticRegression(max_iter=1000, random_state=SEED)).fit(X_train, y_train)
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        sizes = np.sort(np.abs(model[-1].coef_[0]))
        rows.append((variant, auc, sizes[-1], np.median(sizes[:-1])))
    return rows


# ---------- Task 3: compare sixteen models ----------

def candidate_models():
    models = {"lr": LogisticRegression(max_iter=1000, random_state=SEED)}
    for k in (3, 5, 7, 9, 11):
        models[f"knn_k{k}"] = KNeighborsClassifier(n_neighbors=k)
    models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in (10, 20, 50, 100):
        models[f"rf_{n}"] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for rate in (0.1, 0.5):
        models[f"gb_lr{rate}"] = GradientBoostingClassifier(learning_rate=rate, max_depth=3, n_estimators=100,
                                                            random_state=SEED)
    return models


def compare_models(X_train, y_train):
    """5-fold cross-validation on the training rows; the test rows stay untouched."""
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in candidate_models().items():
        cv = cross_validate(build_pipeline(model), X_train, y_train, cv=folds,
                            scoring=["f1", "roc_auc", "accuracy"], return_train_score=True)
        f1, auc = cv["test_f1"], cv["test_roc_auc"]
        auc_std = auc.std(ddof=1)
        rows.append((name, f1.mean(), f1.std(ddof=1), auc.mean(), auc_std, auc.mean() - 2 * auc_std,
                     auc.mean() + 2 * auc_std, cv["test_accuracy"].mean(), cv["train_accuracy"].mean(),
                     cv["fit_time"].mean()))
    return rows


# ---------- Task 4: handle the imbalance three ways ----------

def compare_imbalance(X_train, X_test, y_train, y_test):
    """Return the comparison rows and the training labels after SMOTE."""
    prepare = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_train)
    train, test = prepare.transform(X_train), prepare.transform(X_test)
    # SMOTE invents extra churners from the training rows only; the test rows stay real.
    smote_X, smote_y = SMOTE(random_state=SEED).fit_resample(train, y_train)

    experiments = [
        ("none", None, train, y_train),
        ("class_weight_balanced", "balanced", train, y_train),
        ("smote", None, smote_X, smote_y),
    ]
    rows = []
    for name, class_weight, features, labels in experiments:
        model = LogisticRegression(max_iter=1000, random_state=SEED, class_weight=class_weight).fit(features, labels)
        predicted = model.predict(test)
        rows.append((name, accuracy_score(y_test, predicted), precision_score(y_test, predicted),
                     recall_score(y_test, predicted), f1_score(y_test, predicted),
                     roc_auc_score(y_test, model.predict_proba(test)[:, 1])))
    return rows, smote_y


# ---------- Task 5: choose the threshold by money ----------

def net_value(tp, fp, contact_cost=CONTACT_COST):
    """Money earned from retained churners minus the cost of every contact, in INR."""
    return tp * RETAINED_SHARE * RETAINED_VALUE - (tp + fp) * contact_cost


def threshold_rows(y_test, probability, contact_cost=CONTACT_COST):
    actual = y_test.to_numpy()
    rows = []
    for threshold in THRESHOLDS:
        contacted = probability >= threshold
        tp = int((contacted & (actual == 1)).sum())   # contacted, and would have left
        fp = int((contacted & (actual == 0)).sum())   # contacted, but was staying anyway
        fn = int((~contacted & (actual == 1)).sum())  # missed: left without a call
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn)
        f1 = 2 * tp / (2 * tp + fp + fn)
        rows.append((threshold, tp, fp, fn, precision, recall, f1, round(net_value(tp, fp, contact_cost), 2)))
    return rows


def choose_threshold(table):
    """idxmax returns the first maximum, so a tie goes to the lower threshold."""
    best_value = table.loc[table["net_value_inr"].idxmax()]
    best_f1 = table.loc[table["f1"].idxmax()]
    return {
        "threshold": float(best_value["threshold"]),
        "net_value_inr": float(best_value["net_value_inr"]),
        "f1_optimal_threshold": float(best_f1["threshold"]),
        "net_value_at_f1_optimal_inr": float(best_f1["net_value_inr"]),
    }


# ---------- Task 6: read the model and score everyone ----------

def risk_band(probability, threshold):
    if probability >= threshold:
        return "High"
    if probability >= threshold / 2:
        return "Medium"
    return "Low"


def score_everyone(df, X, y, threshold):
    """Out-of-fold scores: each subscriber is scored by a model that never saw them."""
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    pipeline = build_pipeline(LogisticRegression(max_iter=1000, random_state=SEED))
    probability = cross_val_predict(pipeline, X, y, cv=folds, method="predict_proba")[:, 1]

    scores = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": probability.round(4)})
    scores["risk_band"] = [risk_band(p, threshold) for p in scores["churn_probability"]]

    churn_by_band = y.groupby(scores["risk_band"])
    bands = ["High", "Medium", "Low"]
    summary = {
        "oof_roc_auc": float(roc_auc_score(y, probability)),
        "threshold": threshold,
        "rows_per_band": {band: int(churn_by_band.size()[band]) for band in bands},
        "churn_rate_per_band": {band: float(churn_by_band.mean()[band]) for band in bands},
    }
    return scores, summary


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_features()
    X, y = encode(df), df["churned"]
    X_train, X_test, y_train, y_test = split(X, y)

    imbalance_rows, smote_y = compare_imbalance(X_train, X_test, y_train, y_test)
    baseline = split_and_baseline(y_train, y_test)
    baseline["smote_train_rows"] = len(smote_y)
    baseline["smote_train_churners"] = int(smote_y.sum())
    save_json(baseline, "outputs/split_and_baseline.json")

    save_csv(leakage_scan(df), ["feature", "single_feature_auc", "flagged"], "outputs/leakage_scan.csv")
    save_csv(leakage_comparison(X, df, y),
             ["variant", "test_auc", "largest_abs_coefficient", "median_abs_other_coefficients"],
             "outputs/leakage_model_comparison.csv")

    save_csv(compare_models(X_train, y_train),
             ["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std", "cv_auc_low", "cv_auc_high",
              "cv_accuracy_mean", "train_accuracy_mean", "fit_seconds_mean"], "outputs/model_comparison.csv")

    save_csv(imbalance_rows, ["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"],
             "outputs/imbalance_comparison.csv")

    model = build_pipeline(LogisticRegression(max_iter=1000, random_state=SEED)).fit(X_train, y_train)
    probability = model.predict_proba(X_test)[:, 1]
    columns = ["threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"]
    table = save_csv(threshold_rows(y_test, probability), columns, "outputs/threshold_table.csv")
    chosen = choose_threshold(table)
    save_json(chosen, "outputs/chosen_threshold.json")
    # Extra file for README answer D-4: the same table if a contact cost twice as much.
    save_csv(threshold_rows(y_test, probability, 2 * CONTACT_COST), columns,
             "outputs/threshold_table_double_cost.csv")

    save_csv(zip(X.columns, model[-1].coef_[0]), ["feature", "coefficient"], "outputs/lr_coefficients.csv")
    scores, summary = score_everyone(df, X, y, chosen["threshold"])
    scores.to_csv("outputs/churn_scores.csv", index=False)
    save_json(summary, "outputs/churn_scores_summary.json")


if __name__ == "__main__":
    main()