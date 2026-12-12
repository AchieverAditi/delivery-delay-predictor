from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")  # save plots to files, no pop-up windows
import matplotlib.pyplot as plt

DATA = Path("data")
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)

DATE_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

orders = pd.read_csv(DATA / "olist_orders_dataset.csv", parse_dates=DATE_COLS)
items = pd.read_csv(DATA / "olist_order_items_dataset.csv")
customers = pd.read_csv(DATA / "olist_customers_dataset.csv")
sellers = pd.read_csv(DATA / "olist_sellers_dataset.csv")

print("=== SHAPES ===")
for name, df in [("orders", orders), ("items", items),
                 ("customers", customers), ("sellers", sellers)]:
    print(f"{name:10s} {df.shape}")

print("\n=== ORDER STATUS ===")
print(orders["order_status"].value_counts())

print("\n=== MISSING VALUES IN ORDERS ===")
print(orders.isna().sum())

print("\n=== DATE RANGE ===")
print(orders["order_purchase_timestamp"].min(), "->",
      orders["order_purchase_timestamp"].max())

print("\n=== DUPLICATE CHECKS ===")
print("duplicate order_ids in orders:", orders["order_id"].duplicated().sum())
print("items per order:\n", items.groupby("order_id").size().describe())

# --- Define the target: late = delivered AFTER the promised date ---
delivered = orders[orders["order_status"] == "delivered"].copy()
delivered = delivered.dropna(subset=["order_delivered_customer_date"])
delivered["is_late"] = (
    delivered["order_delivered_customer_date"]
    > delivered["order_estimated_delivery_date"]
).astype(int)
delivered["delivery_days"] = (
    delivered["order_delivered_customer_date"]
    - delivered["order_purchase_timestamp"]
).dt.days
delivered["promised_days"] = (
    delivered["order_estimated_delivery_date"]
    - delivered["order_purchase_timestamp"]
).dt.days

print("\n=== TARGET ===")
print("delivered orders used:", len(delivered))
print(f"late rate: {delivered['is_late'].mean():.1%}")
print(delivered[["delivery_days", "promised_days"]].describe())

# --- Orders per month: helps choose the time-based split ---
monthly = (
    delivered.groupby(delivered["order_purchase_timestamp"].dt.to_period("M"))
    .agg(orders=("order_id", "count"), late_rate=("is_late", "mean"))
)
print("\n=== MONTHLY VOLUME AND LATE RATE ===")
print(monthly.round(3))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
monthly["orders"].plot(ax=ax[0], title="Delivered orders per month")
monthly["late_rate"].plot(ax=ax[1], title="Late rate per month")
plt.tight_layout()
plt.savefig(REPORTS / "monthly_overview.png", dpi=110)
print("\nSaved reports/monthly_overview.png")