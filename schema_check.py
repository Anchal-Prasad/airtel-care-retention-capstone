SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def safe_int(val):
    try:
        return int(val), True
    except (TypeError, ValueError):
        return None, False


def safe_float(val):
    try:
        return float(val), True
    except (TypeError, ValueError):
        return None, False


def validate_record(record, schema=SCHEMA):
    violations = []
    for field, rules in schema.items():
        raw_val = record.get(field, "")
        val_str = "" if raw_val is None else str(raw_val).strip()

        if rules.get("required") and val_str in MISSING_TOKENS:
            violations.append((field, "required"))
            continue

        expected_type = rules.get("type")
        parsed = val_str
        if expected_type == "int":
            parsed, ok = safe_int(val_str)
            if not ok:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            parsed, ok = safe_float(val_str)
            if not ok:
                violations.append((field, "type"))
                continue

        if "min" in rules and parsed < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and parsed > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and val_str not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations