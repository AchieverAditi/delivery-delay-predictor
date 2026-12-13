from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import scoring

app = FastAPI(title="Delivery Delay Risk API")
STATIC = Path(__file__).parent / "static"


class OrderIn(BaseModel):
    seller_id: str = Field(min_length=1)
    customer_state: str = Field(pattern=r"^[A-Z]{2}$", description="Two-letter state code, e.g. SP")
    promised_days: float = Field(ge=1, le=120, description="Days promised at purchase")


class OrderOut(BaseModel):
    risk_score: float
    high_risk: bool
    route: str
    route_known: bool
    typical_route_days: float
    promised_days: float
    slack_days: float
    model_trained_through: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/sample-sellers")
def sample_sellers():
    bundle = scoring.load_bundle()
    return {"sellers": list(bundle["seller_state"])[:8]}


@app.post("/predict", response_model=OrderOut)
def predict(order: OrderIn):
    try:
        return scoring.score_order(order.seller_id, order.customer_state, order.promised_days)
    except scoring.UnknownSeller:
        raise HTTPException(status_code=404, detail="Unknown seller_id")