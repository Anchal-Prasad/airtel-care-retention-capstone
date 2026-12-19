import json
import os
import numpy as np
import pandas as pd
from scipy import stats

os.makedirs("outputs", exist_ok=True)
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def main():
    tickets = pd.read_csv("data/clean/tickets.csv")
    agents = pd.read_csv("data/agents.csv")
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    vals = closed["resolution_hours"].to_numpy(dtype=float)

    # 1. Descriptives & Outliers
    n = len(vals)
    mean = float(np.mean(vals))
    median = float(np.median(vals))
    std_s = float(np.std(vals, ddof=1))
    std_p = float(np.std(vals, ddof=0))
    skew_val = float(closed["resolution_hours"].skew())
    q1 = float(np.percentile(vals, 25))
    q3 = float(np.percentile(vals, 75))
    iqr = q3 - q1

    desc_rows = [
        ("n", n),
        ("mean", round(mean, 2)),
        ("median", round(median, 2)),
        ("std_sample", round(std_s, 2)),
        ("std_population", round(std_p, 2)),
        ("skew", round(skew_val, 2)),
        ("q1", round(q1, 2)),
        ("q3", round(q3, 2)),
    ]
    pd.DataFrame(desc_rows, columns=["metric", "value"]).to_csv("outputs/descriptives.csv", index=False)

    z_scores = np.abs((vals - mean) / std_p)
    outliers_rows = [
        {"method": "iqr", "parameter": 1.0, "count": int(np.sum(vals > q3 + 1.0 * iqr))},
        {"method": "iqr", "parameter": 1.5, "count": int(np.sum(vals > q3 + 1.5 * iqr))},
        {"method": "iqr", "parameter": 3.0, "count": int(np.sum(vals > q3 + 3.0 * iqr))},
        {"method": "zscore", "parameter": 3, "count": int(np.sum(z_scores > 3))},
    ]
    pd.DataFrame(outliers_rows).to_csv("outputs/outliers.csv", index=False)

    # 2. Sampling & CLT
    pop_city_shares = closed["city"].value_counts(normalize=True)

    def city_tvd(sample_df):
        samp_shares = sample_df["city"].value_counts(normalize=True)
        all_cities = pop_city_shares.index.union(samp_shares.index)
        return float(0.5 * sum(abs(samp_shares.get(c, 0.0) - pop_city_shares.get(c, 0.0)) for c in all_cities))

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = []
    for name, sdf in [("srs", srs), ("stratified", stratified), ("convenience", convenience)]:
        sampling_rows.append({
            "method": name,
            "n": len(sdf),
            "mean_error": round(abs(float(sdf["resolution_hours"].mean()) - mean), 4),
            "city_tvd": round(city_tvd(sdf), 4),
        })
    pd.DataFrame(sampling_rows).to_csv("outputs/sampling.csv", index=False)

    rng = np.random.default_rng(42)
    sample_means = np.array([rng.choice(vals, size=50, replace=True).mean() for _ in range(500)])
    emp_sd = float(np.std(sample_means, ddof=1))
    theo_se = float(std_p / np.sqrt(50))
    clt_out = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(skew_val, 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_out, f, indent=2)

    # 3. Five Hypothesis Tests (alpha = 0.05)
    alpha = 0.05
    ht_rows = []

    # T1: one-sample vs 24 hours
    t1_stat = (mean - 24.0) / (std_s / np.sqrt(n))
    t1_df = n - 1
    t1_p = float(2 * stats.t.sf(abs(t1_stat), df=t1_df))
    ht_rows.append({
        "test_id": "T1",
        "description": "One-sample t-test: mean resolution hours vs 24",
        "statistic": round(float(t1_stat), 4),
        "df": t1_df,
        "p_value": t1_p,
        "decision": "reject_H0" if t1_p < alpha else "fail_to_reject_H0",
    })

    # T2: two-sample weekday vs weekend (Welch SE, df = n1 + n2 - 2)
    dt = pd.to_datetime(closed["created_at"])
    wk = closed[dt.dt.dayofweek < 5]["resolution_hours"].to_numpy(dtype=float)
    we = closed[dt.dt.dayofweek >= 5]["resolution_hours"].to_numpy(dtype=float)
    n1, n2 = len(wk), len(we)
    s1, s2 = float(np.std(wk, ddof=1)), float(np.std(we, ddof=1))
    t2_stat = (float(np.mean(wk)) - float(np.mean(we))) / np.sqrt((s1 ** 2) / n1 + (s2 ** 2) / n2)
    t2_df = n1 + n2 - 2
    t2_p = float(2 * stats.t.sf(abs(t2_stat), df=t2_df))
    ht_rows.append({
        "test_id": "T2",
        "description": "Two-sample t-test: weekday vs weekend resolution hours",
        "statistic": round(float(t2_stat), 4),
        "df": t2_df,
        "p_value": t2_p,
        "decision": "reject_H0" if t2_p < alpha else "fail_to_reject_H0",
    })

    # T3: paired agents hours_before - hours_after
    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    n3 = len(diff)
    t3_stat = float(np.mean(diff)) / (float(np.std(diff, ddof=1)) / np.sqrt(n3))
    t3_df = n3 - 1
    t3_p = float(2 * stats.t.sf(abs(t3_stat), df=t3_df))
    ht_rows.append({
        "test_id": "T3",
        "description": "Paired t-test: agent hours_before vs hours_after",
        "statistic": round(float(t3_stat), 4),
        "df": t3_df,
        "p_value": t3_p,
        "decision": "reject_H0" if t3_p < alpha else "fail_to_reject_H0",
    })

    # T4: one-way ANOVA across 4 metro cities
    metro_df = closed[closed["city"].isin(METROS)]
    groups = [metro_df[metro_df["city"] == c]["resolution_hours"].to_numpy(dtype=float) for c in METROS]
    f_stat, f_p = stats.f_oneway(*groups)
    ht_rows.append({
        "test_id": "T4",
        "description": "One-way ANOVA: resolution hours across 4 metro cities",
        "statistic": round(float(f_stat), 4),
        "df": len(METROS) - 1,
        "p_value": float(f_p),
        "decision": "reject_H0" if f_p < alpha else "fail_to_reject_H0",
    })

    # T5: chi-square test of independence (4 metro cities vs channel)
    ct = pd.crosstab(metro_df["city"], metro_df["channel"])
    chi2_stat, chi2_p, chi2_df, _ = stats.chi2_contingency(ct)
    ht_rows.append({
        "test_id": "T5",
        "description": "Chi-square test: channel mix independence across 4 metro cities",
        "statistic": round(float(chi2_stat), 4),
        "df": int(chi2_df),
        "p_value": float(chi2_p),
        "decision": "reject_H0" if chi2_p < alpha else "fail_to_reject_H0",
    })

    pd.DataFrame(ht_rows).to_csv("outputs/hypothesis_tests.csv", index=False)

    # 4. Confidence Intervals & Error Rates
    ci_rows = []
    for c in METROS:
        g = metro_df[metro_df["city"] == c]["resolution_hours"].to_numpy(dtype=float)
        ng = len(g)
        mg = float(np.mean(g))
        sg = float(np.std(g, ddof=1))
        t_crit = float(stats.t.ppf(0.975, df=ng - 1))
        margin = t_crit * sg / np.sqrt(ng)
        ci_rows.append({
            "city": c,
            "n": ng,
            "mean": round(mg, 2),
            "ci_low": round(mg - margin, 2),
            "ci_high": round(mg + margin, 2),
        })
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    err_rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        shifted = vals - mean + true_mean
        rng_s = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, df=sample_size - 1))
        samples = rng_s.choice(shifted, size=(2000, sample_size), replace=True)
        s_means = samples.mean(axis=1)
        s_stds = samples.std(axis=1, ddof=1)
        t_stats = np.abs((s_means - 24.0) / (s_stds / np.sqrt(sample_size)))
        rej_rate = float(np.mean(t_stats > t_crit))
        err_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(rej_rate, 4),
        })
    pd.DataFrame(err_rows).to_csv("outputs/error_rates.csv", index=False)

    print("Part C stats complete.")
    print(pd.DataFrame(desc_rows, columns=["metric", "value"]).to_string(index=False))
    print("\nHypothesis Tests:")
    print(pd.DataFrame(ht_rows)[["test_id", "statistic", "df", "decision"]].to_string(index=False))


if __name__ == "__main__":
    main()