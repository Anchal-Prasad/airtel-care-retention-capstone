# SQL rounds a half away from zero while pandas rounds it to the even digit,
# so the two engines can differ by 0.01 on an exact half (e.g., S1861 in q08:
# SQLite -15.63 vs pandas -15.62). We therefore use atol = 0.01 + 1e-9.

import shutil
import sqlite3
import time
import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def frames_match(df_sql, df_other, key_cols):
    if len(df_sql) != len(df_other) or list(df_sql.columns) != list(df_other.columns):
        return False
    a = df_sql.sort_values(key_cols).reset_index(drop=True)
    b = df_other.sort_values(key_cols).reset_index(drop=True)
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            if not np.all(np.isclose(a[col].to_numpy(dtype=float), b[col].to_numpy(dtype=float), atol=TOL, rtol=0, equal_nan=True)):
                return False
        else:
            if not (a[col].astype(str) == b[col].astype(str)).all():
                return False
    return True


def main():
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")

    # Unpaged q01 count
    q01_unpaged = con.execute("""
        SELECT COUNT(*) FROM subscribers
        WHERE city IN ('Delhi', 'Pune')
          AND monthly_charges_inr BETWEEN 600 AND 900
          AND name LIKE 'A%'
    """).fetchone()[0]
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{q01_unpaged}\n")

    # Load base tables for pandas & DuckDB
    plans = pd.read_sql_query("SELECT * FROM plans", con)
    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

    rec_rows = []

    # q02 pandas
    sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
    pd_q02 = (
        subs.merge(plans, on="plan_id", how="inner")
        .groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", lambda s: round(s.mean(), 2)),
            churn_rate_pct=("churned", lambda s: round(100.0 * s.mean(), 2)),
        )
        .sort_values("plan_id")
    )
    rec_rows.append({"query": "q02_plan_summary", "engine": "pandas", "rows_sql": len(sql_q02), "rows_other": len(pd_q02), "match": frames_match(sql_q02, pd_q02, ["plan_id"])})

    # q03 pandas
    sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
    pd_q03 = (
        plans.merge(subs[["plan_id", "subscriber_id"]], on="plan_id", how="left")
        .groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
        .sort_values("plan_id")
    )
    rec_rows.append({"query": "q03_plan_leftjoin", "engine": "pandas", "rows_sql": len(sql_q03), "rows_other": len(pd_q03), "match": frames_match(sql_q03, pd_q03, ["plan_id"])})

    # q05 pandas
    sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")
    b_set = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    r_set = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    pd_q05 = pd.DataFrame([{
        "n_union_all": len(b_set) + len(r_set),
        "n_union": len(b_set | r_set),
        "n_intersect": len(b_set & r_set),
        "n_billing_only": len(b_set - r_set),
    }])
    rec_rows.append({"query": "q05_set_operations", "engine": "pandas", "rows_sql": len(sql_q05), "rows_other": len(pd_q05), "match": frames_match(sql_q05, pd_q05, ["n_union_all"])})

    # q07 pandas + DuckDB + timing
    sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
    q07_sql_text = """
        WITH ranked AS (
            SELECT
                city, subscriber_id, monthly_charges_inr,
                ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
            FROM subs
        )
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
        FROM ranked WHERE row_num <= 3 ORDER BY city ASC, row_num ASC
    """
    t0 = time.perf_counter()
    pd.read_sql_query(q07_sql_text.replace("FROM subs", "FROM subscribers"), con)
    t_q07_sqlite = time.perf_counter() - t0

    t0 = time.perf_counter()
    s7 = subs.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    s7["row_num"] = s7.groupby("city").cumcount() + 1
    s7["rnk"] = s7.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    s7["dense_rnk"] = s7.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    s7["city_avg_charges_inr"] = s7.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    pd_q07 = s7[s7["row_num"] <= 3][["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]].reset_index(drop=True)
    t_q07_pandas = time.perf_counter() - t0

    t0 = time.perf_counter()
    duck_q07 = duckdb.sql(q07_sql_text).df()
    t_q07_duck = time.perf_counter() - t0

    rec_rows.append({"query": "q07_top_per_city", "engine": "pandas", "rows_sql": len(sql_q07), "rows_other": len(pd_q07), "match": frames_match(sql_q07, pd_q07, ["city", "row_num"])})
    rec_rows.append({"query": "q07_top_per_city", "engine": "duckdb", "rows_sql": len(sql_q07), "rows_other": len(duck_q07), "match": frames_match(sql_q07, duck_q07, ["city", "row_num"])})

    # q08 pandas + timing
    sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")
    q08_sql_text = """
        WITH usage_win AS (
            SELECT
                subscriber_id, month, data_gb,
                LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ASC) AS prev_data_gb,
                AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ASC ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg_3m
            FROM usage
        )
        SELECT subscriber_id, data_gb AS usage_oct_gb, prev_data_gb AS usage_sep_gb,
               ROUND(100.0 * (data_gb - prev_data_gb) / prev_data_gb, 2) AS usage_change_pct,
               ROUND(avg_3m, 2) AS usage_3m_avg_gb
        FROM usage_win WHERE month = '2026-10' ORDER BY subscriber_id ASC
    """
    t0 = time.perf_counter()
    pd.read_sql_query(q08_sql_text.replace("FROM usage\n", "FROM monthly_usage\n"), con)
    t_q08_sqlite = time.perf_counter() - t0

    t0 = time.perf_counter()
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    u["usage_sep_gb"] = u.groupby("subscriber_id")["data_gb"].shift(1)
    u["usage_3m_avg_gb"] = u.groupby("subscriber_id")["data_gb"].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True).round(2)
    u["usage_change_pct"] = (100.0 * (u["data_gb"] - u["usage_sep_gb"]) / u["usage_sep_gb"]).round(2)
    pd_q08 = u[u["month"] == "2026-10"][["subscriber_id", "data_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]].rename(columns={"data_gb": "usage_oct_gb"}).reset_index(drop=True)
    t_q08_pandas = time.perf_counter() - t0

    t0 = time.perf_counter()
    duckdb.sql(q08_sql_text).df()
    t_q08_duck = time.perf_counter() - t0

    rec_rows.append({"query": "q08_usage_trend", "engine": "pandas", "rows_sql": len(sql_q08), "rows_other": len(pd_q08), "match": frames_match(sql_q08, pd_q08, ["subscriber_id"])})

    con.close()

    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    comp_df = pd.DataFrame([
        {"engine": "sqlite", "query": "q07_top_per_city", "seconds": round(t_q07_sqlite, 6)},
        {"engine": "pandas", "query": "q07_top_per_city", "seconds": round(t_q07_pandas, 6)},
        {"engine": "duckdb", "query": "q07_top_per_city", "seconds": round(t_q07_duck, 6)},
        {"engine": "sqlite", "query": "q08_usage_trend", "seconds": round(t_q08_sqlite, 6)},
        {"engine": "pandas", "query": "q08_usage_trend", "seconds": round(t_q08_pandas, 6)},
        {"engine": "duckdb", "query": "q08_usage_trend", "seconds": round(t_q08_duck, 6)},
    ])
    comp_df.to_csv("outputs/engine_comparison.csv", index=False)

    print("Reconciliation:")
    print(rec_df.to_string(index=False))
    print("\nEngine timing:")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()