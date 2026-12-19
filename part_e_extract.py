import json
import os
import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

os.makedirs("outputs", exist_ok=True)
CAT_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id, text, max_attempts):
    feedback = ""
    total_chars = 0
    last_reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        total_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            obj = parse(raw)
        except Exception as e:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: JSON parse error ({e})."
            continue

        problems = check(obj)
        if problems:
            last_reason = "validation"
            feedback = f"Your previous response was invalid: {'; '.join(problems)}."
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": obj["issue_type"],
            "urgency": obj["urgency"],
            "prompt_chars": total_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_chars,
    }


def main():
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).reset_index(drop=True)
    raw_texts = tickets["text"].tolist()
    cleaned_texts = [clean_for_prompt(t) for t in raw_texts]

    chars_before = sum(len(t) for t in raw_texts)
    chars_after = sum(len(t) for t in cleaned_texts)
    reduction_pct = round(100.0 * (chars_before - chars_after) / chars_before, 2)
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({
            "chars_before": chars_before,
            "chars_after": chars_after,
            "reduction_pct": reduction_pct,
        }, f, indent=2)

    tradeoff_rows = []
    results_2 = None
    for ma in (1, 2, 3):
        recs = [extract(tid, ctxt, ma) for tid, ctxt in zip(tickets["ticket_id"], cleaned_texts)]
        df_r = pd.DataFrame(recs)
        accepted = int((df_r["status"] == "accepted").sum())
        rejected = int((df_r["status"] == "rejected").sum())
        mean_attempts = round(float(df_r["attempts"].sum()) / 300.0, 4)
        prompt_chars = int(df_r["prompt_chars"].sum())
        tradeoff_rows.append({
            "max_attempts": ma,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": mean_attempts,
            "prompt_chars": prompt_chars,
        })
        if ma == 2:
            results_2 = df_r[["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]].copy()

    pd.DataFrame(tradeoff_rows).to_csv("outputs/extraction_tradeoff.csv", index=False)
    results_2.to_csv("outputs/extraction_results.csv", index=False)

    merged = results_2.merge(tickets[["ticket_id", "category"]], on="ticket_id")
    acc = merged[merged["status"] == "accepted"]
    agreement = float((acc["issue_type"] == acc["category"].map(CAT_MAP)).mean())
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({
            "accepted": int(len(acc)),
            "issue_type_agreement": round(agreement, 4),
        }, f, indent=2)

    print("E1 Extraction complete.")
    print(pd.DataFrame(tradeoff_rows).to_string(index=False))


if __name__ == "__main__":
    main()