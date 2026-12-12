import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

df = pd.read_csv("data/processed/features.csv", parse_dates=["order_purchase_timestamp"])
df["slack_route"] = df["promised_days"] - df["route_avg_days"]
df["slack_seller"] = df["promised_days"] - df["seller_avg_days"]
df["days_per_100km"] = df["promised_days"] / (df["distance_km"] / 100 + 1)

NUM = [
    "n_items", "n_sellers", "n_products", "price_total", "freight_total",
    "weight_total_g", "volume_total_cm3", "distance_km", "promised_days",
    "purchase_hour", "purchase_dow", "freight_ratio", "same_state",
    "seller_late_rate", "seller_avg_days", "route_late_rate", "route_avg_days",
    "slack_route", "slack_seller", "days_per_100km",
]
CAT = ["category", "seller_state", "customer_state"]
FEATURES = NUM + CAT

cats = {c: df.loc[df["split"] == "train", c].dropna().unique() for c in CAT}
for c in CAT:
    df[c] = pd.Categorical(df[c], categories=cats[c])

train = df[df["split"] == "train"]
val = df[df["split"] == "val"]
test = df[df["split"] == "test"]
cal = val[val["order_purchase_timestamp"] < "2018-05-01"]   # April: calibration
thr = val[val["order_purchase_timestamp"] >= "2018-05-01"]  # May: threshold choice

PARAMS = dict(
    learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.8,
    subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
    random_state=42, verbose=-1,
)

# 1) find how many trees to use
probe = lgb.LGBMClassifier(n_estimators=2000, **PARAMS)
probe.fit(
    train[FEATURES], train["is_late"],
    eval_X=val[FEATURES], eval_y=val["is_late"],
    eval_metric="average_precision",
    callbacks=[lgb.early_stopping(100, verbose=False)],
)
n_trees = probe.best_iteration_
print("trees used:", n_trees)

# 2) refit on train only with a fixed tree count
model = lgb.LGBMClassifier(n_estimators=n_trees, **PARAMS)
model.fit(train[FEATURES], train["is_late"])

raw = {name: model.predict_proba(part[FEATURES])[:, 1]
       for name, part in [("cal", cal), ("thr", thr), ("test", test)]}

# 3) calibrate on April only
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
iso.fit(raw["cal"], cal["is_late"])
p_thr = iso.predict(raw["thr"])
p_test = iso.predict(raw["test"])

print("\n=== CALIBRATION CHECK on May (Brier, lower is better) ===")
print(f"raw {brier_score_loss(thr['is_late'], raw['thr']):.4f}  "
      f"calibrated {brier_score_loss(thr['is_late'], p_thr):.4f}  "
      f"constant {brier_score_loss(thr['is_late'], np.full(len(thr), cal['is_late'].mean())):.4f}")


# 4) cost-based threshold: a flag costs FP_COST (an intervention),
#    a late order we did not flag costs FN_COST (compensation, support, churn)
def total_cost(y, p, t, fn_cost, fp_cost):
    flagged = p >= t
    missed = (y == 1) & ~flagged
    return fp_cost * flagged.sum() + fn_cost * missed.sum()


def best_threshold(y, p, fn_cost, fp_cost):
    grid = np.linspace(0.02, 0.60, 117)
    costs = [total_cost(y, p, t, fn_cost, fp_cost) for t in grid]
    return float(grid[int(np.argmin(costs))])


def report(y, p, t, fn_cost, fp_cost):
    flagged = p >= t
    none_cost = fn_cost * y.sum()
    all_cost = fp_cost * len(y)
    cost = total_cost(y, p, t, fn_cost, fp_cost)
    tp = ((y == 1) & flagged).sum()
    return {
        "threshold": round(t, 3),
        "flagged_share": round(float(flagged.mean()), 3),
        "precision": round(float(tp / max(flagged.sum(), 1)), 3),
        "recall": round(float(tp / y.sum()), 3),
        "cost": float(cost),
        "cost_flag_none": float(none_cost),
        "cost_flag_all": float(all_cost),
        "saving_vs_none_%": round(100 * (none_cost - cost) / none_cost, 1),
    }


y_thr = thr["is_late"].values
y_test = test["is_late"].values

print("\n=== TEST SET (Jun-Aug 2018), scored once ===")
print(f"late rate {y_test.mean():.3f}")
print(f"ROC-AUC {roc_auc_score(y_test, p_test):.3f}  "
      f"PR-AUC {average_precision_score(y_test, p_test):.3f}  "
      f"Brier {brier_score_loss(y_test, p_test):.4f}")

bins = pd.qcut(p_test, 5, duplicates="drop")
print("\nCalibration on test (predicted vs actual late rate, 5 bins):")
print(pd.DataFrame({"pred": p_test, "actual": y_test}).groupby(bins, observed=True)
      .mean().round(3).to_string())

FN_COST, FP_COST = 10, 1
t_main = best_threshold(y_thr, p_thr, FN_COST, FP_COST)
main = report(y_test, p_test, t_main, FN_COST, FP_COST)
print(f"\nMain scenario (a missed late order costs {FN_COST}x one intervention):")
print(json.dumps(main, indent=2))

print("\nSensitivity to the cost ratio:")
sens = {}
for ratio in (5, 10, 20, 40):
    t = best_threshold(y_thr, p_thr, ratio, 1)
    sens[ratio] = report(y_test, p_test, t, ratio, 1)
print(pd.DataFrame(sens).T[
    ["threshold", "flagged_share", "precision", "recall", "saving_vs_none_%"]
].to_string())

joblib.dump(
    {"model": model, "calibrator": iso, "threshold": t_main, "features": FEATURES,
     "numeric": NUM, "categorical": CAT, "categories": cats,
     "cost_assumptions": {"fn": FN_COST, "fp": FP_COST}},
    "models/final_bundle.joblib",
)
Path("reports/test_metrics.json").write_text(json.dumps({"main": main, "sensitivity": sens}, indent=2))
print("\nSaved models/final_bundle.joblib and reports/test_metrics.json")