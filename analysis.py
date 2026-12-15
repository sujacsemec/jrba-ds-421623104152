"""Task 1 - Nesavu Handlooms: clean orders, KPIs, courier table, SQL, charts."""
import sqlite3
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLUMNS = ["order_id", "order_date", "customer_id", "state", "zone", "category",
           "quantity", "unit_price", "payment", "courier", "delivered_late", "returned"]


def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_orders(raw, removed=None):
    """Apply rules R1-R8 in order. Returns a NEW DataFrame; raw is not changed.
    If `removed` (a dict) is given, it is filled with rows dropped by R6 and R7."""
    df = raw.copy()
    # R1 strip spaces in every value
    df = df.apply(lambda s: s.str.strip())
    # R2 category Title case, payment UPPER case
    df["category"] = df["category"].str.title()
    df["payment"] = df["payment"].str.upper()
    # R3 unit_price -> whole number ("Rs 1,250" -> 1250)
    df["unit_price"] = (df["unit_price"].str.replace("Rs", "", case=False, regex=False)
                        .str.replace(",", "", regex=False).str.strip().astype(float).astype(int))
    # R4 order_date: YYYY-MM-DD or DD-MM-YYYY
    iso = df["order_date"].str.match(r"^\d{4}-\d{2}-\d{2}$")
    dates = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    dates[iso] = pd.to_datetime(df.loc[iso, "order_date"], format="%Y-%m-%d")
    dates[~iso] = pd.to_datetime(df.loc[~iso, "order_date"], format="%d-%m-%Y")
    df["order_date"] = dates
    # R5 Yes/No -> 1/0
    for col in ["delivered_late", "returned"]:
        df[col] = (df[col].str.lower() == "yes").astype(int)
    # R6 drop repeated order_id, keep first
    n0 = len(df)
    df = df.drop_duplicates(subset="order_id", keep="first")
    if removed is not None:
        removed["R6"] = n0 - len(df)
    # R7 quantity must be a whole number >= 1
    n1 = len(df)
    qty = pd.to_numeric(df["quantity"], errors="coerce")
    df = df[qty >= 1].copy()
    df["quantity"] = qty[df.index].astype(int)
    if removed is not None:
        removed["R7"] = n1 - len(df)
    # R8 revenue + column order + reset index
    df["revenue"] = (df["quantity"] * df["unit_price"]).astype(int)
    return df[COLUMNS + ["revenue"]].reset_index(drop=True)


def kpis(df):
    orders = len(df)
    revenue = int(df["revenue"].sum())
    per_cust = df.groupby("customer_id").size()
    return {
        "orders": orders,
        "customers": int(df["customer_id"].nunique()),
        "revenue": revenue,
        "aov": round(revenue / orders, 2),
        "repeat_customer_pct": round((per_cust >= 2).mean() * 100, 1),
        "late_pct": round(df["delivered_late"].mean() * 100, 1),
        "return_pct": round(df["returned"].mean() * 100, 1),
    }


def late_rate_table(df):
    zones = ["Tamil Nadu", "Other South", "Rest of India"]
    by_zone = df.groupby(["courier", "zone"])["delivered_late"].mean().unstack() * 100
    table = by_zone.reindex(columns=zones)
    table["All"] = df.groupby("courier")["delivered_late"].mean() * 100
    return table.sort_index().round(1)


# AI-assisted (Claude), checked by me
def run_queries(df, sql_path="queries.sql"):
    """Load df into an in-memory SQLite table called orders and run every '-- name:' query in sql_path."""
    con = sqlite3.connect(":memory:")
    table = df.copy()
    table["order_date"] = table["order_date"].dt.strftime("%Y-%m-%d")
    table.to_sql("orders", con, index=False)
    results, name, lines = {}, None, []
    for line in open(sql_path, encoding="utf-8").read().splitlines() + ["-- name: END"]:
        if line.strip().lower().startswith("-- name:"):
            if name and "".join(lines).strip():
                results[name] = pd.read_sql_query("\n".join(lines), con)
            name, lines = line.split(":", 1)[1].strip(), []
        else:
            lines.append(line)
    con.close()
    return results


def monthly_chart(clean, path):
    monthly = clean.groupby(clean["order_date"].dt.strftime("%Y-%m"))["revenue"].sum()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(monthly.index, monthly.values, color="#1f3864")
    ax.set_title("Revenue by month, 2025")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue (Rs)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def courier_chart(table, path):
    fig, ax = plt.subplots(figsize=(9, 4))
    table.T.plot(kind="bar", ax=ax, color=["#e07b39", "#1f3864"])
    ax.set_title("Late deliveries (%) by zone and courier")
    ax.set_xlabel("Zone")
    ax.set_ylabel("Late %")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Courier")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else "data/orders.csv"
    raw = load_raw(path)
    clean = clean_orders(raw)
    k = kpis(clean)
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Revenue: Rs {k['revenue']}")
    print(f"Average order value: Rs {k['aov']:.2f}")
    print(f"Repeat customers: {k['repeat_customer_pct']:.1f}%")
    print(f"Late deliveries: {k['late_pct']:.1f}%")
    out = Path("out")
    out.mkdir(exist_ok=True)
    to_save = clean.copy()
    to_save["order_date"] = to_save["order_date"].dt.strftime("%Y-%m-%d")
    to_save.to_csv(out / "orders_clean.csv", index=False)
    monthly_chart(clean, out / "monthly_revenue.png")
    courier_chart(late_rate_table(clean), out / "late_by_courier.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
