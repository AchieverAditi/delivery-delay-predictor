import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/processed/features.csv", parse_dates=["order_purchase_timestamp"])
df["slack_route"] = df["promised_days"] - df["route_avg_days"]
df["seller_rel"] = (df["seller_avg_days"] - df["route_avg_days"]).fillna(0)
df = df[df["order_purchase_timestamp"] < "2018-09-01"].copy()
ts = df["order_purchase_timestamp"]
df["month"] = ts.dt.to_period("M")

SETS = {"1 feature: slack_route": ["slack_route"],
        "2 features: + seller_rel": ["slack_route", "seller_rel"]}

rows = []
for m in pd.period_range("2017-07", "2018-08", freq="M"):
    tr = df[ts < m.start_time - pd.Timedelta(days=30)]
    te = df[df["month"] == m]
    y = te["is_late"].values
    k = int(len(y) * 0.10)
    for name, feats in SETS.items():
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=1000))
        s = model.fit(tr[feats], tr["is_late"]).predict_proba(te[feats])[:, 1]
        top = np.argsort(-s)[:k]
        rows.append({"month": str(m), "set": name,
                     "auc": roc_auc_score(y, s),
                     "lift": (y[top].mean()) / y.mean()})

r = pd.DataFrame(rows)
print(r.pivot(index="month", columns="set", values="auc").round(3).to_string())
print("\nMean over all months:")
print(r.groupby("set")[["auc", "lift"]].mean().round(3).to_string())
print("\nMean over 2018-06 to 2018-08:")
print(r[r["month"] >= "2018-06"].groupby("set")[["auc", "lift"]].mean().round(3).to_string())