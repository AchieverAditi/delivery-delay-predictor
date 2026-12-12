from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DATA = Path("data")
PROC = DATA / "processed"

df = pd.read_csv(
    PROC / "dataset.csv",
    parse_dates=["order_purchase_timestamp", "order_estimated_delivery_date"],
)
orders = pd.read_csv(
    DATA / "olist_orders_dataset.csv",
    usecols=["order_id", "order_delivered_customer_date"],
    parse_dates=["order_delivered_customer_date"],
)
df = df.merge(orders, on="order_id", how="left")
df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)

df["delivery_days"] = (
    df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
).dt.total_seconds() / 86400

df["seller_key"] = df["seller_id"].astype(str)
df["route_key"] = df["seller_state"].astype(str) + ">" + df["customer_state"].astype(str)

prior = df.loc[df["split"] == "train", "is_late"].mean()
K = 10  # smoothing strength: how many "pseudo orders" at the global rate


def add_history(df, key_col, name):
    """Stats from orders DELIVERED strictly before each order's purchase time."""
    events = df.sort_values("order_delivered_customer_date")
    ev = {
        k: (
            g["order_delivered_customer_date"].values,
            np.concatenate([[0], np.cumsum(g["is_late"].values)]),
            np.concatenate([[0], np.cumsum(g["delivery_days"].values)]),
        )
        for k, g in events.groupby(key_col)
    }
    n = np.zeros(len(df))
    late = np.zeros(len(df))
    days = np.zeros(len(df))
    purchase = df["order_purchase_timestamp"].values

    for k, idx in df.groupby(key_col).indices.items():
        times, cum_late, cum_days = ev[k]
        pos = np.searchsorted(times, purchase[idx], side="left")
        n[idx] = pos
        late[idx] = cum_late[pos]
        days[idx] = cum_days[pos]

    df[f"{name}_n_past"] = n
    df[f"{name}_late_rate"] = (late + K * prior) / (n + K)
    df[f"{name}_avg_days"] = np.where(n > 0, days / np.maximum(n, 1), np.nan)


add_history(df, "seller_key", "seller")
add_history(df, "route_key", "route")

df = df.drop(columns=[
    "seller_key", "route_key", "order_delivered_customer_date", "delivery_days",
])
df.to_csv(PROC / "features.csv", index=False)

print("rows:", len(df))
print("\nHistory features (describe):")
print(df[[
    "seller_n_past", "seller_late_rate", "seller_avg_days",
    "route_n_past", "route_late_rate", "route_avg_days",
]].describe().round(3))

# Sanity check: does each feature alone predict lateness on validation?
val = df[df["split"] == "val"]
for col in ["seller_late_rate", "route_late_rate", "promised_days", "distance_km"]:
    sub = val.dropna(subset=[col])
    auc = roc_auc_score(sub["is_late"], sub[col])
    print(f"{col:18s} AUC on val: {auc:.3f}")

print("\nSaved data/processed/features.csv")