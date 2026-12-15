"""Task 2 - checkout A/B test analysis."""
import math
import sys
from statistics import NormalDist

import pandas as pd
from scipy import stats


def load_experiment(path="data/experiment.csv"):
    return pd.read_csv(path)


def sample_size_per_group(p_base, mde, alpha=0.05, power=0.80):
    p1, p2 = p_base, p_base + mde
    p_bar = (p1 + p2) / 2
    z_a = NormalDist().inv_cdf(1 - alpha / 2)
    z_b = NormalDist().inv_cdf(power)
    top = z_a * math.sqrt(2 * p_bar * (1 - p_bar)) + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return math.ceil((top / mde) ** 2)


def srm_check(n_a, n_b):
    return round(float(stats.chisquare([n_a, n_b]).pvalue), 4)


def proportion_test(conv_a, n_a, conv_b, n_b):
    rate_a, rate_b = conv_a / n_a, conv_b / n_b
    diff = rate_b - rate_a
    pooled = (conv_a + conv_b) / (n_a + n_b)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = diff / se_pooled
    p_value = 2 * (1 - NormalDist().cdf(abs(z)))
    se = math.sqrt(rate_a * (1 - rate_a) / n_a + rate_b * (1 - rate_b) / n_b)
    return {
        "rate_a": round(rate_a, 4), "rate_b": round(rate_b, 4), "diff": round(diff, 4),
        "z": round(z, 3), "p_value": round(p_value, 4),
        "ci_low": round(diff - 1.96 * se, 4), "ci_high": round(diff + 1.96 * se, 4),
    }


def test_groups(df):
    a, b = df[df["group"] == "A"], df[df["group"] == "B"]
    return proportion_test(int(a["converted"].sum()), len(a), int(b["converted"].sum()), len(b))


def revenue_test(df):
    a = df.loc[df["group"] == "A", "revenue"]
    b = df.loc[df["group"] == "B", "revenue"]
    res = stats.ttest_ind(b, a, equal_var=False)
    return {"mean_a": round(float(a.mean()), 2), "mean_b": round(float(b.mean()), 2),
            "t": round(float(res.statistic), 3), "p_value": round(float(res.pvalue), 4)}


def segment_report(df, by="device"):
    segments = sorted(df[by].unique())
    rows = {}
    for seg in segments:
        sub = df[df[by] == seg]
        a, b = sub[sub["group"] == "A"], sub[sub["group"] == "B"]
        t = proportion_test(int(a["converted"].sum()), len(a), int(b["converted"].sum()), len(b))
        rows[seg] = {
            "users_a": len(a), "users_b": len(b),
            "rate_a_pct": round(t["rate_a"] * 100, 2), "rate_b_pct": round(t["rate_b"] * 100, 2),
            "diff_pts": round((b["converted"].mean() - a["converted"].mean()) * 100, 2),
            "p_value": t["p_value"],
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    k = len(segments)
    table["p_bonferroni"] = (table["p_value"] * k).clip(upper=1).round(4)
    return table


def main(argv=None):
    df = load_experiment()
    n_a, n_b = int((df["group"] == "A").sum()), int((df["group"] == "B").sum())
    t = test_groups(df)
    r = revenue_test(df)
    print(f"Users: A {n_a}, B {n_b} (SRM p-value {srm_check(n_a, n_b):.4f})")
    print(f"Needed per group for a 0.8-point lift from 4%: {sample_size_per_group(0.04, 0.008)}")
    print(f"Conversion: A {t['rate_a'] * 100:.2f}%, B {t['rate_b'] * 100:.2f}%, "
          f"lift {t['diff'] * 100:+.2f} points (95% CI {t['ci_low'] * 100:+.2f} to {t['ci_high'] * 100:+.2f})")
    print(f"z = {t['z']:.3f}, p-value = {t['p_value']:.4f}")
    print(f"Revenue per user: A Rs {r['mean_a']:.2f}, B Rs {r['mean_b']:.2f} (Welch p-value {r['p_value']:.4f})")
    print(segment_report(df).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
