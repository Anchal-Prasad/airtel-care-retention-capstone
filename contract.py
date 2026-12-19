import json

CONTRACT = {
    "reasoning": "string (one sentence)",
    "customer_name": "string or null",
    "product": "string or null",
    "issue_type": ["billing", "technical", "cancellation", "other"],
    "urgency": ["urgent", "normal", "low"],
    "refund_requested": "boolean",
    "amount_inr": "number or null",
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    lines = [
        "Write only valid JSON following this contract:",
        json.dumps(CONTRACT),
    ]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {text}")
    return "\n".join(lines)


def parse(raw):
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("Response is not a JSON object")
    return obj


def _is_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def check(result):
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key '{key}'")
            continue
        val = result[key]
        if key == "reasoning":
            if not isinstance(val, str):
                problems.append("reasoning must be a string")
        elif key in ("customer_name", "product"):
            if val is not None and not isinstance(val, str):
                problems.append(f"{key} must be a string or null")
        elif isinstance(rule, list):
            if val not in rule:
                problems.append(f"{key} must be one of {rule}")
        elif key == "refund_requested":
            if not isinstance(val, bool):
                problems.append("refund_requested must be a boolean")
        elif key == "amount_inr":
            if val is not None and not _is_number(val):
                problems.append("amount_inr must be a number or null")
    return problems