import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

df = pd.read_csv("data/processed/features.csv", parse_dates=["order_purchase_timestamp"])
df["slack_route"] = df["promised_days"] - df["route_avg_days"]
# no seller history -> treat as an average seller (0)
df["seller_rel"] = (df["seller_avg_days"] - df["route_avg_days"]).fillna(0)
FEATS = ["slack_route"]

# Sep-Oct 2018 contain only ~20 orders, so the usable data ends in August
df = df[df["order_purchase_timestamp"] < "2018-09-01"].copy()
ts = df["order_purchase_timestamp"]
df["month"] = ts.dt.to_period("M")


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=1000),
    )


BUDGET = 0.10
rows = []
for m in pd.period_range("2017-07", "2018-08", freq="M"):
    tr = df[ts < m.start_time - pd.Timedelta(days=30)]  # labels arrive late
    te = df[df["month"] == m]
    y = te["is_late"].values
    s = make_model().fit(tr[FEATS], tr["is_late"]).predict_proba(te[FEATS])[:, 1]
    k = int(len(y) * BUDGET)
    top = np.argsort(-s)[:k]
    tp = int(y[top].sum())
    rows.append({
        "month": str(m),
        "late_rate": y.mean(),
        "auc": roc_auc_score(y, s),
        "precision@10%": tp / k,
        "recall@10%": tp / y.sum(),
        "lift@10%": (tp / k) / y.mean(),
        # value of flagging vs doing nothing, per 1000 orders, if a missed late
        # order costs R times one intervention (R is an assumption)
        "value_R10": (10 * tp - k) / len(y) * 1000,
        "value_R20": (20 * tp - k) / len(y) * 1000,
    })

bt = pd.DataFrame(rows).set_index("month")
print(bt.round(3).to_string())
print("\nMeans:")
print(bt.mean().round(3).to_string())
print("\nMonths with positive value at R=10:", int((bt["value_R10"] > 0).sum()), "of", len(bt))
print("Months with positive value at R=20:", int((bt["value_R20"] > 0).sum()), "of", len(bt))
bt.round(4).to_csv("reports/backtest_final_model.csv")

# ---------- final model + lookup tables for the API ----------
model = make_model().fit(df[FEATS], df["is_late"])
coefs = dict(zip(FEATS, model[-1].coef_[0].round(3)))
print("\nStandardised coefficients (positive = riskier):", coefs)

orders = pd.read_csv(
    "data/olist_orders_dataset.csv",
    usecols=["order_id", "order_delivered_customer_date"],
    parse_dates=["order_delivered_customer_date"],
)
d = df.merge(orders, on="order_id", how="left")
d["delivery_days"] = (
    d["order_delivered_customer_date"] - d["order_purchase_timestamp"]
).dt.total_seconds() / 86400
d["route"] = d["seller_state"].astype(str) + ">" + d["customer_state"].astype(str)

seller_days = d.groupby("seller_id")["delivery_days"].mean().to_dict()
seller_state = d.groupby("seller_id")["seller_state"].first().to_dict()
route_days = d.groupby("route")["delivery_days"].mean().to_dict()

# "High risk" cut-off: score at the top-10% mark over the last 3 months
recent = df[df["order_purchase_timestamp"] >= "2018-06-01"]
recent_scores = model.predict_proba(recent[FEATS])[:, 1]
cutoff = float(np.quantile(recent_scores, 1 - BUDGET))
print(f"high-risk cutoff score: {cutoff:.3f}")

joblib.dump(
    {
        "model": model, "features": FEATS, "high_risk_cutoff": cutoff,
        "seller_days": seller_days, "seller_state": seller_state,
        "route_days": route_days, "trained_through": "2018-08-31",
    },
    "models/final_bundle.joblib",
)
Path("reports/final_summary.json").write_text(json.dumps({
    "mean_auc": float(bt["auc"].mean()),
    "mean_lift_top10": float(bt["lift@10%"].mean()),
    "coefficients": {k: float(v) for k, v in coefs.items()},
}, indent=2))
print("\nSaved models/final_bundle.joblib, reports/backtest_final_model.csv")