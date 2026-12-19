import os
import sqlite3
import pandas as pd

os.makedirs("outputs", exist_ok=True)
DB_PATH = "data/care.db"


def get_conn():
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_data(con):
    plans = pd.read_csv("data/plans.csv")
    plans.to_sql("plans", con, if_exists="append", index=False)

    agents = pd.read_csv("data/agents.csv")
    agents.to_sql("agents", con, if_exists="append", index=False)

    subs = pd.read_csv("data/clean/subscribers.csv", keep_default_na=False)
    subs["autopay"] = subs["autopay"].map({"Yes": 1, "No": 0}).astype(int)
    subs["signup_date"] = subs["signup_date"].replace("", None)
    subs["cancellation_reason"] = subs["cancellation_reason"].replace("", None)
    sub_cols = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
        "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    ]
    subs[sub_cols].to_sql("subscribers", con, if_exists="append", index=False)

    tickets = pd.read_csv("data/clean/tickets.csv")
    tickets.to_sql("tickets", con, if_exists="append", index=False)

    usage = pd.read_csv("data/clean/monthly_usage.csv")
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)
    con.commit()


def run_constraint_tests(con):
    results = []
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]

    tests = [
        (
            "fk_unknown_plan",
            "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("S9991", "Test User", "9000000001", "Delhi", "P99", "month-to-month", 1, 299.0, 0, 0, 0, 0),
        ),
        (
            "pk_duplicate",
            "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("S0001", "Test User", "9000000002", "Delhi", "P01", "month-to-month", 1, 299.0, 0, 0, 0, 0),
        ),
        (
            "unique_phone",
            "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("S9992", "Test User", existing_phone, "Delhi", "P01", "month-to-month", 1, 299.0, 0, 0, 0, 0),
        ),
        (
            "not_null_name",
            "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("S9993", None, "9000000003", "Delhi", "P01", "month-to-month", 1, 299.0, 0, 0, 0, 0),
        ),
        (
            "fk_unknown_subscriber",
            "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, resolution_hours, text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("T9999", "S9999", "2026-10-01T10:00:00", "billing", "app", "Low", "Delhi", "A01", 10.0, "test"),
        ),
    ]

    for name, sql, params in tests:
        con.execute("SAVEPOINT sp")
        try:
            con.execute(sql, params)
            con.execute("ROLLBACK TO sp")
            results.append({"test": name, "raised": False, "message": ""})
        except sqlite3.IntegrityError as e:
            con.execute("ROLLBACK TO sp")
            results.append({"test": name, "raised": True, "message": str(e)})
        finally:
            con.execute("RELEASE sp")

    # Defaults test (rolled back)
    con.execute("SAVEPOINT sp_def")
    con.execute(
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("S9994", "Default User", "9000000004", "Delhi", "P01", "month-to-month", 1, 299.0, 0, 0, 0),
    )
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9994'"
    ).fetchone()
    con.execute("ROLLBACK TO sp_def")
    con.execute("RELEASE sp_def")
    results.append({
        "test": "defaults",
        "raised": False,
        "message": f"country={country};support_calls_30d={calls}",
    })

    pd.DataFrame(results).to_csv("outputs/constraint_tests.csv", index=False)


def main():
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    con = get_conn()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")

    load_data(con)
    run_constraint_tests(con)

    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    counts = [{"table": t, "rows": con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]} for t in tables]
    pd.DataFrame(counts).to_csv("outputs/db_counts.csv", index=False)
    con.close()

    print("Built data/care.db and wrote outputs/db_counts.csv + outputs/constraint_tests.csv")
    print(pd.DataFrame(counts).to_string(index=False))


if __name__ == "__main__":
    main()