# Used car prices: should the dealer buy this car?

Predicts a used car's lot sale price with linear regression and uses the prediction to decide which cars to buy at auction.

## Run

```bash
pip install -r requirements.txt
python analysis.py                      # fits the model, prints every number, writes results/
python build_slides.py --name "Your Name" --repo "https://github.com/you/used-car-pricing"
```

## Files

| File | What it is |
|---|---|
| `data/used_car_sales.csv` | 240 cars the dealer sold in the last year (model fitting) |
| `data/auction_lots.csv` | 40 lots from one recent auction (decision test only) |
| `analysis.py` | 70/30 split (seed 42), OLS fit, feature check, test-set evaluation, buy/pass rule, chart |
| `build_slides.py` | Builds `slides.pdf` from `results/summary.json` |
| `results/summary.json` | All headline numbers |
| `results/auction_decisions.csv` | Per-lot predictions, buy/pass under each rule, profit |
| `results/pred_vs_actual.png` | Predicted vs actual sale price on the test cars |

## Results (seed 42)

- **Model v1:** Sale_Price ~ Mileage_K + Age_Years + Horsepower + Accident. Num_Owners dropped (p = 0.87); adjusted R² 0.869 → 0.870 without it.
- **Test set (72 cars):** baseline R² -0.01, RMSE $6,494; v1 R² 0.82, RMSE $2,716.
- **Auction (40 lots), buy if auction price + $1,500 < predicted price:**

| Rule | Cars bought | Money-losers | Total profit |
|---|---|---|---|
| Baseline (training average $25,851) | 14 | 10 | -$6,000 |
| Model v1 | 17 | 6 | +$15,800 |

No statsmodels needed: OLS, standard errors and p-values are computed directly with numpy/scipy (same formulas as statsmodels' default OLS).
