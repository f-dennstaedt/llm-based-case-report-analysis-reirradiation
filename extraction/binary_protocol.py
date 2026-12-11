"""The conditional routes and final-answer contract from the SLURM study."""
import re

UUID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
COMPARISON = re.compile(rf"({UUID})\s*==\s*({UUID})")
CHOICES = {"A": "TRUE", "B": "FALSE"}


def compile_topics(topics):
    earlier = {}
    compiled = []
    for topic in topics:
        cde_id = topic["id"]
        kind = topic["topic_data"]
        categories = topic["categories"]
        is_boolean = kind == ["TRUE", "FALSE"] and [c["name"] for c in categories] == kind
        if (cde_id in earlier or topic["include_unclear"] is not False
                or topic["maxTokens"] != 1024 or topic["choice_symbols"] != "alphabetical"
                or not (is_boolean or kind in ("number", "text") and not categories)):
            raise ValueError(f"Unexpected topic specification for {cde_id}")
        condition = topic["condition"].strip()
        if not re.fullmatch(r"[()&|\s]*", COMPARISON.sub("", condition)):
            raise ValueError(f"Unsupported condition for {cde_id}")
        for dependency, value_id in COMPARISON.findall(condition):
            if value_id not in earlier.get(dependency, {}):
                raise ValueError(f"Invalid condition dependency for {cde_id}")

        def render(match):
            dependency, value_id = match.groups()
            return f"answers.get({dependency!r}) == {earlier[dependency][value_id]!r}"

        expression = COMPARISON.sub(render, condition).replace("&&", " and ").replace("||", " or ")
        rule = compile(expression, cde_id, "eval") if expression else None
        prompt = topic["prompt"].replace("[TOPIC]", topic["name"]).replace("[CATEGORIES]", "A: TRUE, B: FALSE")
        earlier[cde_id] = {c["id"]: c["name"] for c in categories}
        compiled.append((topic, rule, prompt))
    return compiled


def normalize_answer(topic, raw):
    raw = raw.strip()
    wrapper = re.fullmatch(r"\{([^{}\r\n]+)\}", raw)
    inner = wrapper[1].strip() if wrapper else ""
    kind = topic["topic_data"]
    if not raw:
        return "", "no-final-answer"
    if (inner or raw).casefold().rstrip(".") == "unclear":
        return "", "unallowed-unclear"
    if isinstance(kind, list):
        return (CHOICES[inner], "answered") if inner in CHOICES else ("", "invalid-boolean")
    if not inner:
        return "", "invalid-format"
    if kind == "number" and not re.fullmatch(r"-?(?:\d+(?:\.\d+)?|\.\d+)", inner):
        return "", "invalid-number"
    if kind == "text" and not re.fullmatch(r"\d+(?:\.\d+)?[DWMY]", inner, re.IGNORECASE):
        return "", "invalid-interval"
    return inner, "answered"
