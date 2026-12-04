"""
Turn the model results into small JSON files for the interactive dashboard.

Each file is {rows, meta}: the rows the dashboard draws, plus the code that
produced them so anyone can check how every number was made.

Run after generate_data.py. It retrains both models (about 30 seconds) so it
can score every test payment and work out, for each alert threshold, how
much of each fraud pattern gets caught.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import train_model as tm

OUT = Path("dashboard_data")
MODEL_IDS = {"Logistic regression": "logreg", "Gradient boosting": "gbm"}
THRESHOLDS = np.round(np.arange(0.02, 0.99, 0.01), 2)
PATTERN_NAMES = {"card_testing": "Card testing", "online_spree": "Online spending spree",
                 "cloned_card_abroad": "Cloned card used abroad",
                 "quiet": "Quiet fraud (looks normal)"}
CODE = [{"label": f, "value": Path(f).read_text(), "type": "code", "lang": "python"}
        for f in ["generate_data.py", "train_model.py", "export_dashboard_data.py"]]


def save(name, rows, note):
    OUT.mkdir(exist_ok=True)
    meta = [{"label": "Data", "value": "Synthetic card transactions made by generate_data.py (seed 42)"},
            {"label": "What this is", "value": note}] + CODE
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}))
    print(f"{name}: {len(rows)} rows")


def main():
    train, test, full = tm.load()
    X_tr, y_tr = train[tm.FEATURES], train.is_fraud.values
    X_te, y_te = test[tm.FEATURES], test.is_fraud.values
    raw_amount = np.expm1(test["amount"].values)
    patterns = test.fraud_pattern.values

    thresholds, pattern_rows, summary, importance = [], [], [], []
    for name, model in tm.models().items():
        mid = MODEL_IDS[name]
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_te)[:, 1]
        summary.append({"model_id": mid, "model": name,
                        "pr_auc": round(float(tm.average_precision_score(y_te, p)), 4),
                        "roc_auc": round(float(tm.roc_auc_score(y_te, p)), 4)})
        for t in THRESHOLDS:
            flag = p >= t
            tp = int((flag & (y_te == 1)).sum()); fp = int((flag & (y_te == 0)).sum())
            fn = int((~flag & (y_te == 1)).sum()); tn = int((~flag & (y_te == 0)).sum())
            key = f"{mid}-{t:.2f}"
            thresholds.append({
                "key": key, "model_id": mid, "model": name, "threshold": float(t),
                "caught": tp, "false_alarms": fp, "missed": fn, "correctly_cleared": tn,
                "alerts": tp + fp,
                "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                "recall": round(tp / (tp + fn), 4),
                "fraud_value_caught": round(float(raw_amount[flag & (y_te == 1)].sum()), 2),
                "fraud_value_missed": round(float(raw_amount[~flag & (y_te == 1)].sum()), 2),
            })
            for pat, label in PATTERN_NAMES.items():
                m = patterns == pat
                pattern_rows.append({
                    "key": f"{key}-{pat}", "model_id": mid, "threshold": float(t),
                    "pattern": label, "fraud_payments": int(m.sum()),
                    "caught": int(flag[m].sum()),
                    "share_caught": round(float(flag[m].mean()), 4)})
        imp = tm.permutation_importance(model, X_te, y_te, scoring="average_precision",
                                        n_repeats=3, random_state=42, n_jobs=-1)
        for f, v in zip(tm.FEATURES, imp.importances_mean):
            importance.append({"key": f"{mid}-{f}", "model_id": mid,
                               "feature": tm.FRIENDLY[f], "importance": round(float(v), 4)})
        print(name, "done")

    save("thresholds", thresholds,
         "For each model and alert threshold on the 20-day test period: fraud caught, "
         "false alarms, precision, recall and the money involved (GBP).")
    save("patterns", pattern_rows,
         "Share of each kind of fraud caught, by model and alert threshold (test period).")
    save("models", summary, "Overall score of each model on the test period (PR-AUC and ROC-AUC).")
    save("importance", importance,
         "Permutation importance: how much each model's PR-AUC drops when one signal is shuffled.")

    cat = full.groupby("category").agg(payments=("is_fraud", "size"), fraud=("is_fraud", "sum"))
    cat["fraud_rate"] = (cat.fraud / cat.payments).round(5)
    save("by_category", cat.reset_index().sort_values("fraud_rate", ascending=False)
         .to_dict("records"), "Payments and fraud by merchant category, all 90 days.")

    hr = full.groupby("hour").agg(payments=("is_fraud", "size"), fraud=("is_fraud", "sum"))
    hr["fraud_rate"] = (hr.fraud / hr.payments).round(5)
    save("by_hour", hr.reset_index().to_dict("records"),
         "Payments and fraud by hour of day, all 90 days.")

    save("dataset", [{
        "payments": int(len(full)), "fraud": int(full.is_fraud.sum()),
        "fraud_rate": round(float(full.is_fraud.mean()), 5),
        "customers": int(full.customer_id.nunique()), "days": 90,
        "train_payments": int(len(train)), "test_payments": int(len(test)),
        "test_fraud": int(y_te.sum())}], "Size of the synthetic dataset and the train/test split.")


if __name__ == "__main__":
    main()
