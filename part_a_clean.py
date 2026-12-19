import hashlib
import json
import os
import random
import re
from collections import Counter
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, validate_record

MISSING_TOKENS = {"", "NA", "null", "None"}


def normalize_spaces(s):
    return re.sub(r"\s+", " ", str(s).strip())


def run_audit(raw_df, valid_plans):
    df = raw_df.copy()
    exact_dups = int(df.duplicated().sum())
    df_no_exact = df.drop_duplicates(keep="first")
    key_dups_after_exact = int(df_no_exact.duplicated(subset=["subscriber_id"]).sum())

    def is_missing(series):
        return series.str.strip().isin(MISSING_TOKENS)

    t_num = pd.to_numeric(df["tenure_months"], errors="coerce")
    c_num = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    b_num = pd.to_numeric(df["total_billed_inr"], errors="coerce")

    tenure_oor = int(((t_num < 1) | (t_num > 72)).sum())
    charges_np = int((c_num <= 0).sum())

    valid_for_bill = (t_num >= 1) & (t_num <= 72) & (c_num > 0)
    bill_mismatch = int((valid_for_bill & (b_num != t_num * c_num)).sum())

    unparseable_dates = int(pd.to_datetime(df["signup_date"], errors="coerce").isna().sum())
    plan_trimmed = df["plan_id"].str.strip()
    missing_plan = int(plan_trimmed.isin(MISSING_TOKENS).sum())
    unknown_plan = int((~plan_trimmed.isin(MISSING_TOKENS) & ~plan_trimmed.isin(valid_plans)).sum())

    checks = [
        ("rows", len(df)),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups_after_exact),
        ("missing_tenure_months", int(is_missing(df["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(is_missing(df["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(is_missing(df["support_calls_30d"]).sum())),
        ("missing_plan_id", missing_plan),
        ("contract_distinct_raw", int(df["contract"].nunique())),
        ("city_distinct_raw", int(df["city"].nunique())),
        ("tenure_out_of_range", tenure_oor),
        ("monthly_charges_not_positive", charges_np),
        ("billing_total_mismatch", bill_mismatch),
        ("unparseable_signup_date", unparseable_dates),
        ("unknown_plan_id", unknown_plan),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


def validate_df(df, stage):
    counts = Counter()
    rows_with_any = 0
    for rec in df.to_dict(orient="records"):
        v = validate_record(rec, SCHEMA)
        if v:
            rows_with_any += 1
        for field, rule in v:
            counts[(field, rule)] += 1

    out = [
        {"stage": stage, "field": f, "rule": r, "violations": c}
        for (f, r), c in sorted(counts.items())
    ]
    out.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any})
    return out


def clean_subscribers(raw_df, valid_plans):
    df = raw_df.copy()

    # 1. Trim and collapse inner spaces
    for col in df.columns:
        df[col] = df[col].apply(normalize_spaces)

    # 2. Missing placeholders -> NA (except cancellation_reason)
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].apply(lambda x: pd.NA if x in MISSING_TOKENS else x)

    # 3. Standardize text fields
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"})
    )
    df["city"] = df["city"].str.title()

    # 4. Drop exact duplicates, then stale key duplicates
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_dropped = before_exact - len(df)

    df["_orig_idx"] = range(len(df))
    df["_lu_dt"] = pd.to_datetime(df["last_updated"], errors="coerce")
    before_key = len(df)
    df = df.sort_values(by=["subscriber_id", "_lu_dt", "_orig_idx"], ascending=[True, True, True])
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_dropped = before_key - len(df)
    df = df.drop(columns=["_orig_idx", "_lu_dt"])

    # 5. Reject missing or unknown plan_id
    rejected = []
    keep_mask = []
    for _, row in df.iterrows():
        pid = row["plan_id"]
        if pd.isna(pid):
            rejected.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "missing_plan_id"})
            keep_mask.append(False)
        elif pid not in valid_plans:
            rejected.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "unknown_plan_id"})
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    df = df[keep_mask].copy()

    # 6. Numeric conversion and invalid -> missing
    t_num = pd.to_numeric(df["tenure_months"], errors="coerce")
    c_num = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    s_num = pd.to_numeric(df["support_calls_30d"], errors="coerce")
    b_num = pd.to_numeric(df["total_billed_inr"], errors="coerce")

    t_num = t_num.mask((t_num < 1) | (t_num > 72))
    c_num = c_num.mask(c_num <= 0)

    # 7. Impute + flags
    t_imp_flag = t_num.isna()
    c_imp_flag = c_num.isna()
    s_imp_flag = s_num.isna()

    t_num = t_num.fillna(t_num.median())
    s_num = s_num.fillna(s_num.median())
    plan_medians = c_num.groupby(df["plan_id"]).median()
    c_num = c_num.fillna(df["plan_id"].map(plan_medians))

    df["tenure_months"] = t_num.astype(int)
    df["monthly_charges_inr"] = c_num.astype(float)
    df["support_calls_30d"] = s_num.astype(int)
    df["tenure_months_imputed"] = t_imp_flag
    df["monthly_charges_inr_imputed"] = c_imp_flag
    df["support_calls_30d_imputed"] = s_imp_flag

    # 8. Parse signup_date
    sd_parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = sd_parsed.isna()
    df["signup_date"] = sd_parsed.dt.strftime("%Y-%m-%d").fillna("")

    # 9. billing_mismatch (only where neither tenure nor charges were imputed)
    eval_mask = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    df["billing_mismatch"] = eval_mask & (b_num != df["tenure_months"] * df["monthly_charges_inr"])

    # Cast integer columns
    df["retention_offer_declined"] = pd.to_numeric(df["retention_offer_declined"]).astype(int)
    df["churned"] = pd.to_numeric(df["churned"]).astype(int)

    # 10. Sort and select exact column order
    out_cols = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
        "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
        "tenure_months_imputed", "monthly_charges_inr_imputed",
        "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
    ]
    df = df.sort_values("subscriber_id").reset_index(drop=True)[out_cols]

    stats = {
        "exact_duplicates_dropped": int(exact_dropped),
        "stale_key_duplicates_dropped": int(stale_dropped),
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
    }
    return df, rejected, stats


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def run_imputation_experiment(clean_subs):
    valid = clean_subs[~clean_subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    n = len(valid)
    rng = random.Random(7)
    sample_idx = set(rng.sample(range(n), 200))

    train = valid.loc[[i for i in range(n) if i not in sample_idx]]
    test = valid.loc[sorted(sample_idx)]

    g_mean = train["monthly_charges_inr"].mean()
    g_median = train["monthly_charges_inr"].median()
    p_medians = train.groupby("plan_id")["monthly_charges_inr"].median()

    mae_mean = (test["monthly_charges_inr"] - g_mean).abs().mean()
    mae_median = (test["monthly_charges_inr"] - g_median).abs().mean()
    mae_plan = (test["monthly_charges_inr"] - test["plan_id"].map(p_medians)).abs().mean()

    return pd.DataFrame([
        {"strategy": "global_mean", "mae_inr": round(mae_mean, 2)},
        {"strategy": "global_median", "mae_inr": round(mae_median, 2)},
        {"strategy": "plan_median", "mae_inr": round(mae_plan, 2)},
    ])


def main():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    valid_plans = set(plans_df["plan_id"].str.strip())

    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)

    # Audit
    audit_df = run_audit(raw_df, valid_plans)
    audit_df.to_csv("outputs/audit_report.csv", index=False)

    # Clean Run 1 & Run 2 for SHA-256 repeatability
    clean_subs_1, rejected_subs, clean_stats = clean_subscribers(raw_df, valid_plans)
    out_sub_path = "data/clean/subscribers.csv"
    clean_subs_1.to_csv(out_sub_path, index=False)
    sha1 = sha256_file(out_sub_path)

    clean_subs_2, _, _ = clean_subscribers(raw_df, valid_plans)
    clean_subs_2.to_csv(out_sub_path, index=False)
    sha2 = sha256_file(out_sub_path)

    # Validation report (raw & clean as strings)
    val_rows = []
    val_rows.extend(validate_df(raw_df, "raw"))
    clean_as_str = clean_subs_1.astype(str)
    val_rows.extend(validate_df(clean_as_str, "clean"))
    pd.DataFrame(val_rows).to_csv("outputs/validation_report.csv", index=False)

    # Clean tickets
    valid_sub_ids = set(clean_subs_1["subscriber_id"])
    api = MockTicketAPI()
    ticket_rows, _ = fetch_all(api, per_page=50, sleep=lambda s: None)
    tickets_df = pd.DataFrame(ticket_rows)
    ticket_cols = [
        "ticket_id", "subscriber_id", "created_at", "category", "channel",
        "priority", "city", "agent_id", "resolution_hours", "text",
    ]
    rejected_tickets = []
    keep_t = []
    for _, row in tickets_df.iterrows():
        if row["subscriber_id"] in valid_sub_ids:
            keep_t.append(True)
        else:
            rejected_tickets.append({"entity": "ticket", "record_id": row["ticket_id"], "reason": "orphan_subscriber"})
            keep_t.append(False)
    clean_tickets = tickets_df[keep_t].sort_values("ticket_id").reset_index(drop=True)[ticket_cols]
    clean_tickets["created_at"] = pd.to_datetime(clean_tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    clean_tickets.to_csv("data/clean/tickets.csv", index=False)

    # Clean monthly_usage
    usage_df = pd.read_csv("data/monthly_usage.csv")
    rejected_usage = []
    keep_u = []
    for _, row in usage_df.iterrows():
        if row["subscriber_id"] in valid_sub_ids:
            keep_u.append(True)
        else:
            rejected_usage.append({
                "entity": "monthly_usage",
                "record_id": f"{row['subscriber_id']}|{row['month']}",
                "reason": "orphan_subscriber",
            })
            keep_u.append(False)
    clean_usage = usage_df[keep_u].reset_index(drop=True)
    clean_usage.to_csv("data/clean/monthly_usage.csv", index=False)

    # Rejected rows
    all_rejected = rejected_subs + rejected_tickets + rejected_usage
    pd.DataFrame(all_rejected, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )

    # Clean log
    clean_stats.update({
        "subscribers_out": len(clean_subs_1),
        "tickets_out": len(clean_tickets),
        "usage_rows_out": len(clean_usage),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
        "sha256_run1": sha1,
        "sha256_run2": sha2,
    })
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(clean_stats, f, indent=2)

    # Imputation experiment
    imp_df = run_imputation_experiment(clean_subs_1)
    imp_df.to_csv("outputs/imputation_experiment.csv", index=False)

    print("Part A clean complete. SHA-256 match:", sha1 == sha2)
    print(json.dumps(clean_stats, indent=2))


if __name__ == "__main__":
    main()