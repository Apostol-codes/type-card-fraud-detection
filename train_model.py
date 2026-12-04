"""
Train and compare two fraud models on the synthetic transactions.

1. Logistic regression: a simple, explainable baseline.
2. Gradient boosting: a stronger model that can learn combinations
   (e.g. "night-time AND new merchant AND online").

We split by TIME (train on the first 70 days, test on the last 20) because
a real fraud model is always used on future transactions it has never seen.

Fraud is rare (about 0.3% of payments), so accuracy is meaningless: a model
that says "never fraud" would be 99.7% accurate. Instead we report:
  - Precision: of the payments we flag, how many really are fraud?
  - Recall: of all the fraud, how much do we catch?
  - PR-AUC: how good the model is across every possible alert threshold.

Output: results/results.json (read by the dashboard) and a printed summary.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["amount", "card_present", "distance_from_home_km", "foreign", "hour",
           "is_night", "txns_last_1h", "txns_last_24h", "amount_vs_usual",
           "new_merchant", "hours_since_last"]
CATEGORICAL = ["category"]
FEATURES = NUMERIC + CATEGORICAL

FRIENDLY = {
    "amount": "Payment amount", "card_present": "Card physically present",
    "distance_from_home_km": "Distance from home", "foreign": "Foreign payment",
    "hour": "Hour of day", "is_night": "Night-time (midnight to 6am)",
    "txns_last_1h": "Payments in last hour", "txns_last_24h": "Payments in last 24h",
    "amount_vs_usual": "Amount vs customer's usual", "new_merchant": "New merchant for this card",
    "hours_since_last": "Time since previous payment", "category": "Merchant category",
}


def load():
    df = pd.read_csv("data/transactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed")
    df["amount"] = np.log1p(df["amount"])                 # tame very large amounts
    df["amount_vs_usual"] = np.log1p(df["amount_vs_usual"].clip(upper=200))
    df["distance_from_home_km"] = np.log1p(df["distance_from_home_km"])
    cutoff = df.timestamp.min() + pd.Timedelta(days=70)
    return df[df.timestamp < cutoff], df[df.timestamp >= cutoff], df


def models():
    logreg = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    gbm = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])),
        ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                               max_leaf_nodes=31, l2_regularization=1.0,
                                               random_state=42)),
    ])
    return {"Logistic regression": logreg, "Gradient boosting": gbm}


def threshold_table(y, p, raw_amount):
    """Precision / recall / workload at many alert thresholds, for the slider."""
    rows = []
    for t in np.round(np.arange(0.02, 0.99, 0.01), 2):
        flag = p >= t
        tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
        fn = int((~flag & (y == 1)).sum()); tn = int((~flag & (y == 0)).sum())
        rows.append({
            "threshold": float(t), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else 1.0,
            "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
            "fraud_value_caught": round(float(raw_amount[flag & (y == 1)].sum()), 2),
            "fraud_value_missed": round(float(raw_amount[~flag & (y == 1)].sum()), 2),
        })
    return rows


def main():
    train, test, full = load()
    X_tr, y_tr = train[FEATURES], train.is_fraud.values
    X_te, y_te = test[FEATURES], test.is_fraud.values
    raw_amount = np.expm1(test["amount"].values)
    print(f"Train: {len(train):,} payments ({y_tr.sum()} fraud) | "
          f"Test: {len(test):,} payments ({y_te.sum()} fraud)")

    out = {"dataset": {
        "transactions": int(len(full)), "fraud": int(full.is_fraud.sum()),
        "fraud_rate": round(float(full.is_fraud.mean()), 5),
        "customers": int(full.customer_id.nunique()),
        "train_size": int(len(train)), "test_size": int(len(test)),
        "test_fraud": int(y_te.sum()),
        "fraud_by_pattern": full[full.is_fraud == 1].fraud_pattern.value_counts().to_dict(),
        "fraud_rate_by_hour": full.groupby("hour").is_fraud.mean().round(5).tolist(),
        "fraud_rate_by_category": full.groupby("category").is_fraud.mean()
                                     .sort_values(ascending=False).round(5).to_dict(),
    }, "models": {}}

    for name, model in models().items():
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_te)[:, 1]
        prec, rec, _ = precision_recall_curve(y_te, p)
        # Thin the curve to ~200 points for the dashboard
        idx = np.unique(np.linspace(0, len(prec) - 1, 200).astype(int))
        imp = permutation_importance(model, X_te, y_te, scoring="average_precision",
                                     n_repeats=3, random_state=42, n_jobs=-1)
        importance = sorted(
            [{"feature": FRIENDLY[f], "importance": round(float(m), 4)}
             for f, m in zip(FEATURES, imp.importances_mean)],
            key=lambda d: -d["importance"])

        # Recall by fraud pattern at a 0.5 threshold: which fraud types slip through?
        flagged = p >= 0.5
        by_pattern = {}
        for pat in test[test.is_fraud == 1].fraud_pattern.unique():
            m = (test.fraud_pattern == pat).values
            by_pattern[pat] = round(float(flagged[m].mean()), 3)

        out["models"][name] = {
            "pr_auc": round(float(average_precision_score(y_te, p)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, p)), 4),
            "pr_curve": [{"precision": round(float(prec[i]), 4),
                          "recall": round(float(rec[i]), 4)} for i in idx],
            "thresholds": threshold_table(y_te, p, raw_amount),
            "importance": importance,
            "recall_by_pattern_at_0_5": by_pattern,
        }
        print(f"{name}: PR-AUC {out['models'][name]['pr_auc']}, "
              f"ROC-AUC {out['models'][name]['roc_auc']}, recall by pattern {by_pattern}")

    Path("results").mkdir(exist_ok=True)
    Path("results/results.json").write_text(json.dumps(out, indent=1))
    print("Saved results/results.json")


if __name__ == "__main__":
    main()
