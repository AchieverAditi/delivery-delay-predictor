from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
OUT = DATA / "processed"
OUT.mkdir(parents=True, exist_ok=True)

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
products = pd.read_csv(DATA / "olist_products_dataset.csv")
trans = pd.read_csv(DATA / "product_category_name_translation.csv")
geo = pd.read_csv(DATA / "olist_geolocation_dataset.csv")
# keep only coordinates that fall inside Brazil
geo = geo[
    geo["geolocation_lat"].between(-34, 6)
    & geo["geolocation_lng"].between(-74, -34)
]

# --- Target: delivered orders only; late = after the promised date ---
df = orders[orders["order_status"] == "delivered"].dropna(
    subset=["order_delivered_customer_date"]
).copy()
df["is_late"] = (
    df["order_delivered_customer_date"] > df["order_estimated_delivery_date"]
).astype(int)
df = df[
    [
        "order_id", "customer_id", "order_purchase_timestamp",
        "order_estimated_delivery_date", "is_late",
    ]
]

# --- Zip-prefix -> average coordinates ---
zip_geo = (
    geo.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]]
    .mean()
    .rename(columns={"geolocation_lat": "lat", "geolocation_lng": "lng"})
)

# --- Item-level enrichment ---
items = items.merge(
    products[[
        "product_id", "product_category_name", "product_weight_g",
        "product_length_cm", "product_height_cm", "product_width_cm",
    ]],
    on="product_id", how="left",
)
items["volume_cm3"] = (
    items["product_length_cm"] * items["product_height_cm"] * items["product_width_cm"]
)
items = items.merge(trans, on="product_category_name", how="left")
items = items.merge(
    sellers[["seller_id", "seller_zip_code_prefix", "seller_state"]],
    on="seller_id", how="left",
)

# --- Order-level aggregates ---
agg = items.groupby("order_id").agg(
    n_items=("order_item_id", "count"),
    n_sellers=("seller_id", "nunique"),
    n_products=("product_id", "nunique"),
    price_total=("price", "sum"),
    freight_total=("freight_value", "sum"),
    weight_total_g=("product_weight_g", "sum"),
    volume_total_cm3=("volume_cm3", "sum"),
)

# First item's seller and category stand in for the "main" ones
first = (
    items.sort_values(["order_id", "order_item_id"])
    .groupby("order_id")
    .first()[[
        "seller_id", "product_category_name_english",
        "seller_zip_code_prefix", "seller_state",
    ]]
    .rename(columns={"product_category_name_english": "category"})
)

df = df.merge(agg, on="order_id", how="inner").merge(first, on="order_id", how="left")
df = df.merge(
    customers[["customer_id", "customer_zip_code_prefix", "customer_state"]],
    on="customer_id", how="left",
)

# --- Distance between seller and customer (haversine, km) ---
df = df.merge(
    zip_geo.add_prefix("seller_"),
    left_on="seller_zip_code_prefix", right_index=True, how="left",
).merge(
    zip_geo.add_prefix("cust_"),
    left_on="customer_zip_code_prefix", right_index=True, how="left",
)


def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, [lat1, lng1, lat2, lng2])
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    )
    return 6371 * 2 * np.arcsin(np.sqrt(a))


df["distance_km"] = haversine_km(
    df["seller_lat"], df["seller_lng"], df["cust_lat"], df["cust_lng"]
)

# --- Features known at purchase time ---
ts = df["order_purchase_timestamp"]
df["promised_days"] = (df["order_estimated_delivery_date"] - ts).dt.days
df["purchase_hour"] = ts.dt.hour
df["purchase_dow"] = ts.dt.day_of_week
df["purchase_month"] = ts.dt.month
df["freight_ratio"] = df["freight_total"] / (df["price_total"] + df["freight_total"])
df["same_state"] = (df["seller_state"] == df["customer_state"]).astype(int)

# --- Time-based split ---
df = df[ts >= "2017-01-01"].copy()
ts = df["order_purchase_timestamp"]
df["split"] = np.select(
    [ts < "2018-04-01", ts < "2018-06-01"], ["train", "val"], default="test"
)

df = df.drop(columns=[
    "seller_lat", "seller_lng", "cust_lat", "cust_lng",
    "seller_zip_code_prefix", "customer_zip_code_prefix",
])
df.to_csv(OUT / "dataset.csv", index=False)

print("rows:", len(df))
print(df.groupby("split").agg(
    orders=("order_id", "count"),
    late_rate=("is_late", "mean"),
    first=("order_purchase_timestamp", "min"),
    last=("order_purchase_timestamp", "max"),
))
print("\nMissing share per column:")
print(df.isna().mean().round(4).sort_values(ascending=False).head(8))
print("\nDistance (km):")
print(df["distance_km"].describe().round(1))
print("\nSaved data/processed/dataset.csv")