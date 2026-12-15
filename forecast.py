"""Task 3 - weekly orders forecast."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

FORMULA = "orders ~ week_no + festival + ad_spend_k + discount_pct"
NO_FESTIVAL = "orders ~ week_no + ad_spend_k + discount_pct"


def load_weekly(path="data/weekly_orders.csv"):
    df = pd.read_csv(path, parse_dates=["week_start"])
    df["week_no"] = np.arange(1, len(df) + 1)
    return df


def time_split(df, test_weeks=16):
    return df.iloc[:-test_weeks].copy(), df.iloc[-test_weeks:].copy()


def fit_model(train, formula=FORMULA):
    return smf.ols(formula, data=train).fit()


def coef_table(results):
    ci = results.conf_int()
    table = pd.DataFrame({"coef": results.params, "ci_low": ci[0], "ci_high": ci[1],
                          "p_value": results.pvalues})
    return table.round(3)


def baseline_forecast(train, test):
    return pd.Series(train["orders"].tail(8).mean(), index=test.index)


def mae(actual, predicted):
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    return round(float(np.mean(np.abs(a - p))), 1)


def mape(actual, predicted):
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    return round(float(np.mean(np.abs(a - p) / np.abs(a)) * 100), 1)


def what_if(results, week_no, festival, ad_spend_k, discount_pct):
    row = pd.DataFrame({"week_no": [week_no], "festival": [festival],
                        "ad_spend_k": [ad_spend_k], "discount_pct": [discount_pct]})
    f = results.get_prediction(row).summary_frame(alpha=0.05)
    return (round(float(f["mean"].iloc[0])), round(float(f["obs_ci_lower"].iloc[0])),
            round(float(f["obs_ci_upper"].iloc[0])))


def main(argv=None):
    df = load_weekly()
    train, test = time_split(df)
    res = fit_model(train)
    print(f"Train weeks: {len(train)}, test weeks: {len(test)}")
    print(f"R-squared (train): {res.rsquared:.3f}")
    print(coef_table(res).to_string())
    pred = res.predict(test)
    base = baseline_forecast(train, test)
    print(f"Model:    MAE {mae(test['orders'], pred)}, MAPE {mape(test['orders'], pred)}%")
    print(f"Baseline: MAE {mae(test['orders'], base)}, MAPE {mape(test['orders'], base)}%")
    nf = fit_model(train, NO_FESTIVAL)
    print(f"ad_spend_k coefficient without festival: {nf.params['ad_spend_k']:.3f}")
    full = fit_model(df)
    fc, low, high = what_if(full, 107, 1, 25, 15)
    print(f"Pongal 2026 forecast: {fc} orders (95% prediction interval {low} to {high})")
    out = Path("out")
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["week_start"], df["orders"], label="Actual", color="#1f3864")
    ax.plot(test["week_start"], pred, label="Model forecast", color="#e07b39")
    ax.plot(test["week_start"], base, label="Baseline (last 8 weeks mean)", color="grey", linestyle="--")
    ax.set_title("Weekly orders: actual vs forecast")
    ax.set_ylabel("Orders")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "forecast.png", dpi=120)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
