# Delivery Delay Risk: Late-Order Prediction on Olist E-commerce Data

![CI](https://github.com/AchieverAditi/delivery-delay-predictor/actions/workflows/ci.yml/badge.svg)

**Live demo:** https://delivery-delay-predictor.onrender.com
(Hosted on a free instance. If it has been idle, the first load can take about a minute to wake up.)

A tabular classification project that predicts whether an e-commerce order will arrive after its promised date, using only information available at purchase time. The focus is **honest, time-aware evaluation**: time-based splits, point-in-time features, a month-by-month backtest, and a documented failure on the first test set.

## Summary

| | |
|---|---|
| Data | Olist Brazilian e-commerce: about 96k delivered orders, Jan 2017 to Aug 2018 |
| Target | Order delivered after its estimated delivery date (8.1% of delivered orders overall; 1.4% to 21.4% depending on the month) |
| Final model | Logistic regression on one feature: promised days minus the typical delivery time of the seller-state to customer-state route |
| Backtest | 14 monthly retrains (Jul 2017 to Aug 2018): mean ROC-AUC 0.636 (range 0.53 to 0.79). Flagging the riskiest 10% of orders catches about 19% of late orders (1.9x lift) |
| Serving | FastAPI service with a small demo page, Docker, tests, and CI |

This is a modest model. The value of the project is in the evaluation and in showing where the model breaks.

## Problem

Marketplaces promise a delivery date at purchase. Orders that miss it cause complaints and refunds. If the riskiest orders can be flagged at purchase time, operations can intervene by expediting, contacting the customer, or resetting expectations.

## Data

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). The data is not included in this repo. Download it into `data/` and check the license terms on Kaggle.

- Only delivered orders are used, since only they have an outcome (96,470 orders).
- Purchases before January 2017 are dropped (too few orders). September and October 2018 contain only about 20 orders and none delivered, so usable data ends in August 2018.
- Some geolocation points fall outside Brazil, which produced impossible seller-to-customer distances (up to 8,678 km). They are filtered, and the maximum distance is now 3,399 km.

## Method

**Features.** The experiments used order size, price, freight, product weight and volume, seller-to-customer distance, purchase hour and weekday, promised days, and seller and route delivery history. The final deployed model uses a single feature, `slack_route` (see Results).

**No leakage.** Seller and route history only counts orders that were *delivered before* the current order's purchase time, with smoothing for sellers with little history. Delivery dates, order status, and review scores are never used as features.

**Validation.** Time-based, never random.

| Split | Purchases | Orders | Late rate |
|---|---|---|---|
| Train | Jan 2017 to Mar 2018 | 64,053 | 9.2% |
| Validation | Apr to May 2018 | 13,547 | 6.8% |
| Test | Jun to Aug 2018 | 18,603 | 5.5% |

**Metrics.** Accuracy is meaningless at 8% late, so the project uses ROC-AUC, PR-AUC, and lift, precision, and recall within the riskiest 10% of orders (a realistic "flag budget").

## Results

### 1. A good validation result that failed on the test set
An ablation on the validation set (LightGBM, Apr to May 2018) removed clock-like features and added "slack" features, which compare the promised time with what is typical for the route and seller:

| Feature set | ROC-AUC | PR-AUC |
|---|---|---|
| A. All features | 0.702 | 0.155 |
| B. A without purchase month | 0.685 | 0.135 |
| C. B without history counters | 0.721 | 0.172 |
| D. C plus slack features | 0.745 | 0.184 |

Scored once on the untouched test window (Jun to Aug 2018), the model with set D gave **ROC-AUC 0.492, which is chance level**. The predicted probabilities were also unreliable: the orders rated safest were late more often (6.6%) than the orders rated riskiest (5.9%). A cost-based probability threshold chosen on validation lost money on the test set at cost ratios from 5:1 to 20:1.

### 2. Diagnosis: month-by-month backtest
To find out whether the model was broken or the test window was unusual, I retrained the model for each month from July 2017 to August 2018, using only orders purchased at least 30 days before the month began (labels arrive with a delay).

- The full LightGBM scored ROC-AUC 0.60 to 0.76 in 13 of 14 months (mean 0.666) and **collapsed in August 2018 (0.476)**.
- In August, the distance and route-late-rate signals flipped direction, while the "slack" signal stayed strong.
- I checked whether late-delivered orders were missing from the data. They were not: delivered share was 97% to 99% each month. But the promised delivery window really did shorten sharply: the average promise was 27.4 days in June, 19.3 in July, and 14.8 in August 2018. **I do not know why the other signals flipped in August.**

### 3. Model comparison (monthly retraining, mean ROC-AUC)

| Model | All 14 months | Jul to Aug 2018 |
|---|---|---|
| Full LightGBM (23 features) | 0.666 | 0.544 |
| LightGBM with monotonic constraints (5 features) | 0.634 | 0.573 |
| Logistic regression on two slack features | 0.639 | 0.683 |
| **Final: logistic regression on `slack_route` only** | **0.636** | **0.738** |

The complex model is better on average but fragile under drift. The simple model gives up a little on average and held up in the months where the complex one failed. I chose it for that reason and because it can be explained in one sentence: *an order is risky when the promise is tight compared with what this route usually takes.* The standardized coefficient is negative (-0.54), as expected.

### 4. Final model and decision rule
A probability threshold does not transfer when the late rate swings from 1.4% to 21%, so the decision rule is a **flag budget**: flag the riskiest 10% of orders.

- Across the 14 backtest months: mean precision at top 10% is 13%, mean recall is 19%, and mean lift is 1.9x.
- Suppose a missed late order costs *R* times one intervention, and an intervention on a late order always works. Flagging then beats doing nothing in **13 of 14 months at R = 20** (the exception was June 2018, when only 1.4% of orders were late) and **8 of 14 months at R = 10**.
- *R is an assumption.* The dataset contains no real intervention or compensation costs.

## Limitations

- **The backtest is not a clean holdout.** The feature set and the final model were chosen after I had seen the backtest results, so the reported numbers are somewhat optimistic. The "simple model is more robust" conclusion rests on a few months.
- **One marketplace, 2016 to 2018.** There is no evidence the model transfers to other sellers, countries, or years.
- **The August 2018 break is unexplained.** In real use the model would need monitoring and retraining.
- **Cost ratios are assumed**, and the value calculation assumes every intervention on a late order succeeds.
- **Scores are not verified as calibrated probabilities.** I did not check calibration of the final model, so treat the demo's risk score as a ranking signal, not an exact probability.
- **The deployed lookup is static.** The typical route times are averages over all delivered orders through August 2018. In the backtest they were computed point-in-time from past orders only.
- **The deployed model is deliberately simple.** It does not model individual seller quality. Seller ID is only used to look up the seller's state, and the demo only accepts sellers seen in training. Unseen routes fall back to the overall average.
- **Slightly optimistic retraining labels.** A few very slow orders may have been delivered after a backtest retraining cutoff, so training labels were slightly more complete than they would be in real life.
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
  -d '{"seller_id": "<an id from /sample-sellers>", "customer_state": "RJ", "promised_days": 12}'
```

Response fields: `risk_score`, `high_risk` (score above the cutoff for the riskiest 10% of Jun to Aug 2018 orders), `route`, `route_known`, `typical_route_days`, `promised_days`, `slack_days`, `model_trained_through`.

## Reproduce the analysis

The analysis scripts need extra packages (`pandas`, `scikit-learn`, `lightgbm`, `matplotlib`). Download the Olist CSVs into `data/`, then run from the project root:

```bash
python src/explore.py          # data quality, target definition, monthly late rate
python src/build_dataset.py    # joins and purchase-time features, time-based split
python src/build_features.py   # leakage-safe seller and route history features
python src/train.py            # first baselines and LightGBM
python src/experiments.py      # feature ablation
python src/final.py            # first test-set evaluation (the failure)
python src/check_censoring.py  # checks for missing late-delivered orders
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
- Check calibration of the final model, and add monitoring of the late rate and score distribution with scheduled retraining.
- Add weather, holiday, and carrier features, which the dataset does not contain.
- Replace the assumed cost ratio with real intervention and compensation costs.