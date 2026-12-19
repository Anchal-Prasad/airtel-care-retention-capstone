import json
import os
import pandas as pd

os.makedirs("outputs", exist_ok=True)
URG_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def main():
    ext = pd.read_csv("outputs/extraction_results.csv")
    ext = ext[ext["status"] == "accepted"].copy()
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")[["subscriber_id", "churn_probability", "risk_band"]]
    feats = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]

    df = ext.merge(tickets, on="ticket_id").merge(scores, on="subscriber_id").merge(feats, on="subscriber_id")
    df["_urg_rank"] = df["urgency"].map(URG_ORDER)
    df["_band_rank"] = df["risk_band"].map(BAND_ORDER)

    q_urg = df.sort_values(["_urg_rank", "created_at", "ticket_id"]).head(25)
    q_risk = df.sort_values(["_urg_rank", "_band_rank", "created_at", "ticket_id"]).head(25)

    q_risk[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False
    )

    base_rate = float(feats["churned"].mean())
    urg_subs = q_urg.drop_duplicates("subscriber_id")
    risk_subs = q_risk.drop_duplicates("subscriber_id")
    urg_rate = float(urg_subs["churned"].mean())
    risk_rate = float(risk_subs["churned"].mean())

    eval_out = {
        "base_churn_rate": round(base_rate, 4),
        "urgency_only_distinct_subscribers": int(len(urg_subs)),
        "urgency_only_churn_rate": round(urg_rate, 4),
        "risk_aware_distinct_subscribers": int(len(risk_subs)),
        "risk_aware_churn_rate": round(risk_rate, 4),
        "risk_aware_lift": round(risk_rate / base_rate, 2),
        "urgency_only_low_band_tickets": int((q_urg["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)

    print("E5 Queue complete.")
    print(json.dumps(eval_out, indent=2))


if __name__ == "__main__":
    main()