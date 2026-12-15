# Delivery Delay Risk: Late-Order Prediction on Olist E-commerce Data

![CI](https://github.com/AchieverAditi/delivery-delay-predictor/actions/workflows/ci.yml/badge.svg)

**Live demo:** https://delivery-delay-predictor.onrender.com
(Hosted on a free instance. If it has been idle, the first load can take about a minute to wake up.)

Predicts whether an order will arrive after its promised date, using only information available at purchase time. The project focuses on **honest evaluation under drift**: time-based splits, a month-by-month backtest, and a documented failure.

## Summary

| | |
|---|---|
| Data | Olist Brazilian e-commerce, ~96k delivered orders, Jan 2017 to Aug 2018 |
| Target | Order delivered after the estimated delivery date (8.1% of orders overall, 1.4% to 21.4% by month) |
| Final model | Logistic regression on one feature: promised days minus the typical delivery time of the seller-state to customer-state route |
| Backtest (14 monthly retrains) | Mean ROC-AUC 0.636, range 0.53 to 0.79. Flagging the riskiest 10% of orders catches ~19% of late orders (1.9x lift) |
| Serving | FastAPI service and small demo page, Docker, CI with tests |

This is a modest model. Its value is in the evaluation and in showing where it breaks, not in a high score.

## Problem

Marketplaces promise a delivery date at purchase. Orders that miss it cause complaints and refunds. If the riskiest orders can be flagged early, operations can intervene (expedite, contact the customer, or reset expectations).

## Data

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (not included in this repo; download it into `data/`).

- Only delivered orders are used, since only they have an outcome (96,470 orders).
- Purchases before January 2017 are dropped (too sparse), and September to October 2018 contain only about 20 orders, so usable data ends in August 2018.
- Some geolocation points fall outside Brazil, which produced impossible seller-to-customer distances (up to 8,678 km). They are filtered, and the maximum distance is now 3,399 km.

## Method

**Features (all known at purchase time).** Order size, price, freight, product weight and volume, seller-to-customer distance, purchase hour and weekday, promised days, and seller and route history.

**No leakage.** Seller and route history only counts orders that were *delivered before* the current order's purchase time, with smoothing for sellers that have little history. Delivery dates, order status, and review scores are never used.

**Validation.** Time-based, never random.

| Split | Purchases | Orders | Late rate |
|---|---|---|---|
| Train | Jan 2017 to Mar 2018 | 64,053 | 9.2% |
| Validation | Apr to May 2018 | 13,547 | 6.8% |
| Test | Jun to Aug 2018 | 18,603 | 5.5% |

**Metrics.** Accuracy is meaningless at 8% late, so the project uses ROC-AUC, PR-AUC, and lift, precision, and recall within the riskiest 10% of orders (a realistic "flag budget").

## Results

### 1. A strong validation result that failed on the test set
After an ablation on validation (removing clock-like features such as purchase month and history counters, and adding "slack" features), LightGBM reached **ROC-AUC 0.745, PR-AUC 0.184, lift 3.1** on validation.

Scored once on the untouched test window (Jun to Aug 2018), it gave **ROC-AUC 0.492, which is chance level**. Probabilities were also miscalibrated: the safest-rated orders were late *more* often than the riskiest-rated ones. A cost-based threshold chosen on validation lost money on the test set at moderate cost ratios.

### 2. Diagnosis: month-by-month backtest
To find out whether the model was broken or the test window was unusual, I retrained the model for each month from July 2017 to August 2018, using data up to 30 days earlier (labels arrive with a delay).

- The full LightGBM worked in 13 of 14 months (mean ROC-AUC 0.666) and **collapsed in August 2018 (0.476)**.
- In August, several signals flipped direction (distance, route late rate), while the "slack" signal stayed strong.
- I checked whether late-delivered orders were missing from the data (selection bias). They were not. Promised delivery windows really did shorten sharply: the average promise was 27.4 days in June, 19.3 in July, and 14.8 in August 2018. **I do not know why the other signals flipped in August.**

### 3. Model comparison (monthly retraining, mean ROC-AUC)

| Model | All 14 months | Jul to Aug 2018 |
|---|---|---|
| Full LightGBM (23 features) | 0.666 | 0.544 |
| LightGBM with monotonic constraints (5 features) | 0.634 | 0.573 |
| Logistic regression on two slack features | 0.639 | 0.683 |
| **Final: logistic regression on `slack_route` only** | **0.636** | **0.738** |

The complex model is better on average but fragile under drift. The simple model gives up a little on average and held up in the months where the complex one failed. I chose the simple model for robustness and because it can be explained in one sentence: *an order is risky when the promise is tight compared with what this route usually takes.* The standardized coefficient is negative (-0.54), as expected.

### 4. Final model, backtest decision rule
Instead of a probability threshold (which does not transfer when the late rate swings from 1.4% to 21%), the decision rule is a **flag budget**: flag the riskiest 10% of orders.

- Mean precision at top 10%: 13%. Mean recall: 19%. Mean lift: 1.9x.
- If a missed late order costs *R* times one intervention, flagging has positive value in **13 of 14 months at R = 20** and **8 of 14 months at R = 10**. The only losing month at R = 20 was June 2018 (1.4% late).
- *R is an assumption.* The dataset contains no real intervention or compensation costs.

## Limitations

- **The backtest is not a clean holdout.** The feature set and the final model were chosen after I had seen the backtest results, so the reported numbers are somewhat optimistic.
- **One marketplace, 2016 to 2018.** There is no evidence the model transfers to other sellers, countries, or years.
- **The August 2018 break is unexplained.** The model should be monitored and retrained in any real use.
- **Cost ratios are assumed**, not measured.
- **Seller identity only appears through route and seller history features.** Sellers with no history fall back to overall averages, and the demo only accepts sellers seen in training.
- **Demo only.** Not suitable for real operational decisions.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/ for the demo page or http://127.0.0.1:8000/docs for the API.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"seller_id": "<a seller id from /sample-sellers>", "customer_state": "RJ", "promised_days": 12}'
```

Response fields: `risk_score`, `high_risk`, `route`, `route_known`, `typical_route_days`, `promised_days`, `slack_days`, `model_trained_through`.

## Reproduce the analysis

The training code needs extra packages (`pandas`, `scikit-learn`, `lightgbm`, `matplotlib`). Download the Olist CSVs into `data/`, then run from the project root:

```bash
python src/explore.py          # data quality, target definition, monthly late rate
python src/build_dataset.py    # joins and purchase-time features, time-based split
python src/build_features.py   # leakage-safe seller and route history features
python src/train.py            # baselines and first LightGBM
python src/experiments.py      # feature ablation
python src/final.py            # first test-set evaluation (the failure)
python src/check_censoring.py  # checks for selection bias in late months
python src/backtest.py         # month-by-month backtest
python src/backtest2.py        # model comparison under drift
python src/compare_final.py    # one feature vs. two
python src/final_model.py      # final model, backtest, and deployable bundle
```

## Tests and CI

```bash
python -m pytest -v
```

The tests build a small fake model, so they run without the dataset. GitHub Actions runs them on every push.

## Project structure

```
app/            FastAPI service, scoring logic, demo page
src/            data preparation, experiments, backtests, final model
tests/          API tests
models/         saved model bundle used by the API
reports/        backtest tables and metrics
Dockerfile      container for deployment
```

## What I would do next

- Investigate the August 2018 shift (promise policy, product mix, carrier changes).
- Add monitoring for the late rate and score distribution, with scheduled retraining.
- Add weather, holiday, and carrier features, which the data does not contain.
- Replace the assumed cost ratio with real intervention and compensation costs.