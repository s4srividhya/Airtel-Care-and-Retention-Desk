"""Part E1: one contract, used both to write the prompt and to check the reply."""
import json

# The single definition. Change a rule here and the prompt and the checker both follow.
CONTRACT = {
    "reasoning": {"type": "string", "nullable": False, "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "nullable": False, "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "nullable": False, "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    """Remove shouting and extra spaces, so that each prompt is shorter."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, contract, feedback (if any), and always the customer's message last."""
    lines = ["Write only valid JSON following this contract:", json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    """Turn the reply into a dictionary, or raise ValueError. Nothing is ever repaired."""
    result = json.loads(raw)  # bad JSON raises JSONDecodeError, which is a ValueError
    if not isinstance(result, dict):
        raise ValueError("the reply is JSON but not an object")
    return result


def has_type(value, type_name):
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "boolean":
        return isinstance(value, bool)
    # In Python True counts as a number, so it has to be ruled out.
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check(result):
    """Return a list of problems; an empty list means the reply follows the contract."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key {key}")
            continue
        value = result[key]
        if value is None:
            if not rule["nullable"]:
                problems.append(f"{key} must not be null")
        elif not has_type(value, rule["type"]):
            problems.append(f"{key} must be a {rule['type']}")
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"{key} must be one of {', '.join(rule['allowed'])}")
    return problems
