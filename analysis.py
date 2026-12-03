"""
Used car prices: should the dealer buy this car?

Reproduces every number on the slides.
Run:  python analysis.py
Needs: pandas, numpy, scipy, scikit-learn, matplotlib
Outputs: results/ (text summary, JSON of key numbers, per-lot decisions, chart)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42            # fixed so the random 70/30 split is reproducible
PREP_COST = 1500     # inspection, reconditioning, detailing, lot time per car
HERE = Path(__file__).parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


# ---------------------------------------------------------------- helpers
def prepare(df):
    """Turn Accident yes/no into a 0/1 dummy."""
    df = df.copy()
    df["Accident"] = (df["Accident"].str.strip().str.lower() == "yes").astype(int)
    return df


def ols(y, X, names):
    """Ordinary least squares with classic standard errors, p-values, R², adj. R²."""
    X1 = np.column_stack([np.ones(len(X)), X])
    n, k = X1.shape
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ beta
    sse = resid @ resid
    sst = ((y - y.mean()) ** 2).sum()
    sigma2 = sse / (n - k)
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X1.T @ X1)))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), df=n - k)
    r2 = 1 - sse / sst
    adj = 1 - (1 - r2) * (n - 1) / (n - k)
    table = pd.DataFrame({"coef": beta, "std_err": se, "t": t, "p_value": p},
                         index=["Intercept"] + list(names))
    return {"beta": beta, "names": list(names), "table": table,
            "r2": r2, "adj_r2": adj, "n": n, "rmse_resid": np.sqrt(sigma2)}


def predict(model, X):
    return model["beta"][0] + X @ model["beta"][1:]


def r2_score(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def rmse(y, yhat):
    return float(np.sqrt(((y - yhat) ** 2).mean()))


# ---------------------------------------------------------------- 1. split
sales = prepare(pd.read_csv(HERE / "data" / "used_car_sales.csv"))
train, test = train_test_split(sales, test_size=0.30, random_state=SEED)
print(f"Rows: {len(sales)}  train: {len(train)}  test: {len(test)}")

ALL = ["Mileage_K", "Age_Years", "Horsepower", "Accident", "Num_Owners"]
y_tr = train["Sale_Price"].to_numpy(float)
y_te = test["Sale_Price"].to_numpy(float)

# ---------------------------------------------------------------- 2. fit
full = ols(y_tr, train[ALL].to_numpy(float), ALL)
print("\nFull model (all five features), training fit")
print(full["table"].round(4).to_string())
print(f"R² {full['r2']:.4f}   adj R² {full['adj_r2']:.4f}")

# Drop any feature with p > 0.05 and compare adjusted R²
weak = [f for f in ALL if full["table"].loc[f, "p_value"] > 0.05]
print(f"\nFeatures with p > 0.05: {weak or 'none'}")
if weak:
    kept = [f for f in ALL if f not in weak]
    reduced = ols(y_tr, train[kept].to_numpy(float), kept)
    print("Reduced model, training fit")
    print(reduced["table"].round(4).to_string())
    print(f"R² {reduced['r2']:.4f}   adj R² {reduced['adj_r2']:.4f}")
    # Hand over the simpler model unless dropping costs adjusted R²
    v1 = reduced if reduced["adj_r2"] >= full["adj_r2"] else full
else:
    reduced, v1 = None, full
FEATS = v1["names"]
print(f"\nv1 uses: {FEATS}")

# ---------------------------------------------------------------- 3. test-set fit
base_price = float(y_tr.mean())                    # baseline: training average
yhat_base = np.full_like(y_te, base_price)
yhat_v1 = predict(v1, test[FEATS].to_numpy(float))
fit = {
    "baseline": {"r2": float(r2_score(y_te, yhat_base)), "rmse": rmse(y_te, yhat_base)},
    "v1": {"r2": float(r2_score(y_te, yhat_v1)), "rmse": rmse(y_te, yhat_v1)},
}
print(f"\nBaseline prediction (train mean): ${base_price:,.0f}")
for k, v in fit.items():
    print(f"Test set  {k:8s}  R² {v['r2']:.3f}   RMSE ${v['rmse']:,.0f}")


# ---------------------------------------------------------------- 4. decision
def decide_v1(car, auction_price):
    """Buy if auction price + prep cost is below v1's predicted sale price."""
    x = np.array([float(car[f]) if f != "Accident" else
                  float(str(car[f]).strip().lower() in ("yes", "1")) for f in FEATS])
    predicted = v1["beta"][0] + x @ v1["beta"][1:]
    return "buy" if auction_price + PREP_COST < predicted else "pass"


def decide_baseline(car, auction_price):
    """Buy if auction price + prep cost is below the training-set average sale price."""
    return "buy" if auction_price + PREP_COST < base_price else "pass"


lots = pd.read_csv(HERE / "data" / "auction_lots.csv")
lots["Pred_v1"] = predict(v1, prepare(lots)[FEATS].to_numpy(float)).round(0)
lots["Rule_v1"] = [decide_v1(r, r["Auction_Price"]) for _, r in lots.iterrows()]
lots["Rule_baseline"] = [decide_baseline(r, r["Auction_Price"]) for _, r in lots.iterrows()]
lots["Profit_if_bought"] = lots["Later_Sale_Price"] - lots["Auction_Price"] - PREP_COST


def score(col):
    b = lots[lots[col] == "buy"]
    return {"bought": int(len(b)),
            "money_losers": int((b["Profit_if_bought"] < 0).sum()),
            "total_profit": int(b["Profit_if_bought"].sum()),
            "profit_per_car": float(b["Profit_if_bought"].mean()) if len(b) else 0.0}


decision = {"baseline": score("Rule_baseline"), "v1": score("Rule_v1"),
            "buy_all_40": {"bought": 40,
                           "money_losers": int((lots["Profit_if_bought"] < 0).sum()),
                           "total_profit": int(lots["Profit_if_bought"].sum())}}
print("\nAuction (40 lots)")
for k, v in decision.items():
    print(f"  {k:10s} {v}")
lots.to_csv(OUT / "auction_decisions.csv", index=False)

# ---------------------------------------------------------------- 5. chart
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
fig, ax = plt.subplots(figsize=(6.0, 4.6), dpi=200)
lo, hi = 0, 50000
ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--", zorder=1)
ax.text(46500, 48300, "perfect prediction", color=MUTED, fontsize=8, ha="right", rotation=0)
ax.scatter(y_te, yhat_base, s=26, color=ORANGE, edgecolor="white", lw=0.8, zorder=2,
           label=f"Baseline (average): R² {fit['baseline']['r2']:.2f}, "
                 f"typical error ${fit['baseline']['rmse']:,.0f}")
ax.scatter(y_te, yhat_v1, s=26, color=BLUE, edgecolor="white", lw=0.8, zorder=3,
           label=f"Model v1: R² {fit['v1']['r2']:.2f}, typical error ${fit['v1']['rmse']:,.0f}")
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"${v/1000:.0f}k")
ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
ax.set_xlabel("Actual sale price", color=INK, fontsize=9)
ax.set_ylabel("Predicted sale price", color=INK, fontsize=9)
ax.set_title(f"{len(test)} test cars the model never saw", color=INK, fontsize=10,
             loc="left")
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#bbbbbb")
ax.tick_params(colors=MUTED, labelsize=8)
ax.legend(loc="upper left", fontsize=7.5, frameon=False, labelcolor=INK)
fig.tight_layout()
fig.savefig(OUT / "pred_vs_actual.png")

# ---------------------------------------------------------------- save numbers
summary = {
    "seed": SEED, "n_total": len(sales), "n_train": len(train), "n_test": len(test),
    "full_model": {"coef": full["table"].to_dict(orient="index"),
                   "r2": full["r2"], "adj_r2": full["adj_r2"]},
    "reduced_model": None if reduced is None else
        {"features": reduced["names"], "coef": reduced["table"].to_dict(orient="index"),
         "r2": reduced["r2"], "adj_r2": reduced["adj_r2"]},
    "v1_features": FEATS, "dropped": [f for f in ALL if f not in FEATS],
    "v1_adj_r2": v1["adj_r2"], "baseline_price": base_price,
    "test_fit": fit, "auction": decision,
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"\nSaved results to {OUT}/")
