import json
import os
import time
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

os.makedirs("outputs", exist_ok=True)
SEED = 42


def main():
    # Read in file order (by subscriber_id) — do NOT sort or shuffle
    df = pd.read_csv("outputs/subscriber_features.csv")

    # Fill empty ticket counts with 0 before anything else
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    numeric_candidates = [
        "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
        "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
        "usage_change_pct", "usage_3m_avg_gb",
    ]
    candidates = numeric_candidates + ["line", "contract"]
    y = df["churned"].astype(int)

    # Encoding happens before the split (12 numeric columns)
    X = pd.get_dummies(df[candidates], columns=["line", "contract"], drop_first=True).astype(float)

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    # 1. Split & lazy baseline
    lazy_pred = np.zeros(len(y_test), dtype=int)
    split_baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_pred)), 4),
        "lazy_recall": int(recall_score(y_test, lazy_pred)),
    }

    # 2. Leakage scan (9 numeric candidates + retention_offer_declined + cancellation_reason)
    scan_rows = []
    for col in numeric_candidates:
        vals = df[col].copy()
        if col == "avg_resolution_hours":
            vals = vals.fillna(vals.median())
        auc = roc_auc_score(y, vals)
        sf_auc = max(auc, 1.0 - auc)
        scan_rows.append({
            "feature": col,
            "single_feature_auc": round(float(sf_auc), 4),
            "flagged": bool(sf_auc >= 0.90),
        })

    for col in ["retention_offer_declined", "cancellation_reason"]:
        if col == "cancellation_reason":
            vals = df[col].notna() & (df[col].astype(str).str.strip() != "")
            vals = vals.astype(float)
        else:
            vals = df[col].astype(float)
        auc = roc_auc_score(y, vals)
        sf_auc = max(auc, 1.0 - auc)
        scan_rows.append({
            "feature": col,
            "single_feature_auc": round(float(sf_auc), 4),
            "flagged": bool(sf_auc >= 0.90),
        })
    pd.DataFrame(scan_rows).to_csv("outputs/leakage_scan.csv", index=False)

    # Clean vs with_leaks LR comparison
    clean_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=SEED),
    )
    clean_pipe.fit(X_train, y_train)
    clean_probs = clean_pipe.predict_proba(X_test)[:, 1]
    clean_coefs = np.abs(clean_pipe.named_steps["logisticregression"].coef_[0])

    X_leak = X.copy()
    X_leak["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
    X_leak["cancellation_reason_present"] = (
        df["cancellation_reason"].notna() & (df["cancellation_reason"].astype(str).str.strip() != "")
    ).astype(float)
    Xl_train, Xl_test, yl_train, yl_test = train_test_split(
        X_leak, y, test_size=0.2, random_state=SEED, stratify=y
    )
    leak_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=SEED),
    )
    leak_pipe.fit(Xl_train, yl_train)
    leak_probs = leak_pipe.predict_proba(Xl_test)[:, 1]
    leak_coefs = np.abs(leak_pipe.named_steps["logisticregression"].coef_[0])

    def leak_row(variant, y_true, probs, abs_coefs):
        order = np.sort(abs_coefs)
        return {
            "variant": variant,
            "test_auc": round(float(roc_auc_score(y_true, probs)), 4),
            "largest_abs_coefficient": round(float(order[-1]), 4),
            "median_abs_other_coefficients": round(float(np.median(order[:-1])), 4),
        }

    pd.DataFrame([
        leak_row("clean", y_test, clean_probs, clean_coefs),
        leak_row("with_leaks", yl_test, leak_probs, leak_coefs),
    ]).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # 3. Compare 16 models via 5-fold StratifiedKFold on training rows
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models = {
        "lr": LogisticRegression(max_iter=1000, random_state=SEED),
        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=SEED),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=SEED),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=SEED),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=SEED),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "gb_lr0.1": GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=SEED),
        "gb_lr0.5": GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=SEED),
    }

    mc_rows = []
    for name, mdl in models.items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), mdl)
        res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        f1_m = float(np.mean(res["test_f1"]))
        f1_s = float(np.std(res["test_f1"], ddof=1))
        auc_m = float(np.mean(res["test_roc_auc"]))
        auc_s = float(np.std(res["test_roc_auc"], ddof=1))
        mc_rows.append({
            "model": name,
            "cv_f1_mean": round(f1_m, 4),
            "cv_f1_std": round(f1_s, 4),
            "cv_auc_mean": round(auc_m, 4),
            "cv_auc_std": round(auc_s, 4),
            "cv_auc_low": round(auc_m - 2 * auc_s, 4),
            "cv_auc_high": round(auc_m + 2 * auc_s, 4),
            "cv_accuracy_mean": round(float(np.mean(res["test_accuracy"])), 4),
            "train_accuracy_mean": round(float(np.mean(res["train_accuracy"])), 4),
            "fit_seconds_mean": round(float(np.mean(res["fit_time"])), 4),
        })
    pd.DataFrame(mc_rows).to_csv("outputs/model_comparison.csv", index=False)

    # 4. Imbalance handling (fitted imputer & scaler from train only)
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    Xtr_s = scl.fit_transform(imp.fit_transform(X_train))
    Xte_s = scl.transform(imp.transform(X_test))

    imb_rows = []
    # (a) none
    lr_none = LogisticRegression(max_iter=1000, random_state=SEED).fit(Xtr_s, y_train)
    p_none = lr_none.predict(Xte_s)
    pr_none = lr_none.predict_proba(Xte_s)[:, 1]
    imb_rows.append({
        "strategy": "none",
        "accuracy": round(float(accuracy_score(y_test, p_none)), 4),
        "precision": round(float(precision_score(y_test, p_none)), 4),
        "recall": round(float(recall_score(y_test, p_none)), 4),
        "f1": round(float(f1_score(y_test, p_none)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, pr_none)), 4),
    })

    # (b) class_weight_balanced
    lr_bal = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED).fit(Xtr_s, y_train)
    p_bal = lr_bal.predict(Xte_s)
    pr_bal = lr_bal.predict_proba(Xte_s)[:, 1]
    imb_rows.append({
        "strategy": "class_weight_balanced",
        "accuracy": round(float(accuracy_score(y_test, p_bal)), 4),
        "precision": round(float(precision_score(y_test, p_bal)), 4),
        "recall": round(float(recall_score(y_test, p_bal)), 4),
        "f1": round(float(f1_score(y_test, p_bal)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, pr_bal)), 4),
    })

    # (c) SMOTE on scaled training rows ONLY
    sm = SMOTE(random_state=SEED)
    Xtr_sm, ytr_sm = sm.fit_resample(Xtr_s, y_train)
    split_baseline["smote_train_rows"] = int(len(Xtr_sm))
    split_baseline["smote_train_churners"] = int(ytr_sm.sum())
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_baseline, f, indent=2)

    lr_sm = LogisticRegression(max_iter=1000, random_state=SEED).fit(Xtr_sm, ytr_sm)
    p_sm = lr_sm.predict(Xte_s)
    pr_sm = lr_sm.predict_proba(Xte_s)[:, 1]
    imb_rows.append({
        "strategy": "smote",
        "accuracy": round(float(accuracy_score(y_test, p_sm)), 4),
        "precision": round(float(precision_score(y_test, p_sm)), 4),
        "recall": round(float(recall_score(y_test, p_sm)), 4),
        "f1": round(float(f1_score(y_test, p_sm)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, pr_sm)), 4),
    })
    pd.DataFrame(imb_rows).to_csv("outputs/imbalance_comparison.csv", index=False)

    # 5. Threshold table by money
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    th_rows = []
    for t in thresholds:
        pred = (clean_probs >= t).astype(int)
        tp = int(np.sum((pred == 1) & (y_test == 1)))
        fp = int(np.sum((pred == 1) & (y_test == 0)))
        fn = int(np.sum((pred == 0) & (y_test == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        net_val = tp * 0.35 * 4800.0 - (tp + fp) * 500.0
        th_rows.append({
            "threshold": t,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "net_value_inr": round(net_val, 2),
        })
    th_df = pd.DataFrame(th_rows)
    th_df.to_csv("outputs/threshold_table.csv", index=False)

    best_nv_row = th_df.loc[th_df["net_value_inr"].idxmax()]
    chosen_t = float(best_nv_row["threshold"])
    max_f1 = th_df["f1"].max()
    best_f1_row = th_df[th_df["f1"] == max_f1].sort_values("threshold").iloc[0]

    chosen_out = {
        "threshold": chosen_t,
        "net_value_inr": float(best_nv_row["net_value_inr"]),
        "f1_optimal_threshold": float(best_f1_row["threshold"]),
        "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen_out, f, indent=2)

    # 6. Coefficients & Out-of-fold churn scores
    coef_df = pd.DataFrame({
        "feature": list(X.columns),
        "coefficient": np.round(clean_pipe.named_steps["logisticregression"].coef_[0], 4),
    })
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    oof_probs = cross_val_predict(
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        X, y, cv=cv, method="predict_proba",
    )[:, 1]
    oof_auc = float(roc_auc_score(y, oof_probs))

    def band(p):
        if p >= chosen_t:
            return "High"
        if p >= chosen_t / 2.0:
            return "Medium"
        return "Low"

    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": np.round(oof_probs, 4),
        "risk_band": [band(p) for p in oof_probs],
    })
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    merged = scores_df.copy()
    merged["churned"] = y.values
    rows_per_band = {b: int((merged["risk_band"] == b).sum()) for b in ["High", "Medium", "Low"]}
    churn_rate_per_band = {
        b: round(float(merged.loc[merged["risk_band"] == b, "churned"].mean()), 4)
        for b in ["High", "Medium", "Low"]
    }
    summary = {
        "oof_roc_auc": round(oof_auc, 4),
        "threshold": chosen_t,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Part D complete.")
    print("Split & baseline:", json.dumps(split_baseline))
    print("Chosen threshold:", json.dumps(chosen_out))
    print("OOF summary:", json.dumps(summary))


if __name__ == "__main__":
    main()