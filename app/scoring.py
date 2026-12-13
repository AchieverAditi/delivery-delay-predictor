import os
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd


class UnknownSeller(Exception):
    pass


@lru_cache(maxsize=1)
def load_bundle():
    path = os.getenv("MODEL_PATH", "models/final_bundle.joblib")
    bundle = joblib.load(path)
    bundle["global_route_days"] = float(np.mean(list(bundle["route_days"].values())))
    return bundle


def score_order(seller_id: str, customer_state: str, promised_days: float) -> dict:
    b = load_bundle()
    seller_state = b["seller_state"].get(seller_id)
    if seller_state is None:
        raise UnknownSeller(seller_id)

    route = f"{seller_state}>{customer_state}"
    typical = b["route_days"].get(route)
    known_route = typical is not None
    if not known_route:
        typical = b["global_route_days"]  # fall back to the overall average

    slack = promised_days - typical
    X = pd.DataFrame({"slack_route": [slack]})[b["features"]]
    risk = float(b["model"].predict_proba(X)[0, 1])

    return {
        "risk_score": round(risk, 4),
        "high_risk": risk >= b["high_risk_cutoff"],
        "route": route,
        "route_known": known_route,
        "typical_route_days": round(typical, 1),
        "promised_days": promised_days,
        "slack_days": round(slack, 1),
        "model_trained_through": b["trained_through"],
    }