import pandas as pd

cols = [
    "order_purchase_timestamp",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]
o = pd.read_csv("data/olist_orders_dataset.csv", parse_dates=cols)
o["month"] = o["order_purchase_timestamp"].dt.to_period("M")
o["promised_days"] = (
    o["order_estimated_delivery_date"] - o["order_purchase_timestamp"]
).dt.days
o["delivered"] = o["order_status"] == "delivered"

print("last purchase in data:", o["order_purchase_timestamp"].max())
print("last delivery in data:", o["order_delivered_customer_date"].max())

rows = []
for m, g in o[o["month"] >= "2018-03"].groupby("month"):
    d = g[g["delivered"] & g["order_delivered_customer_date"].notna()]
    rows.append({
        "month": str(m),
        "all_orders": len(g),
        "delivered_share": round(g["delivered"].mean(), 3),
        "promised_all": round(g["promised_days"].mean(), 1),
        "promised_delivered": round(d["promised_days"].mean(), 1),
        "p90_promised_all": g["promised_days"].quantile(0.9),
        "p90_promised_delivered": d["promised_days"].quantile(0.9),
    })
print(pd.DataFrame(rows).to_string(index=False))