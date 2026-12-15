"""Closed-form answer parsing and SensorVQA scoring (RGB / auxiliary / Either / Mean)."""

CHOICE_ANSWERS = {"yes_no": ("Yes", "No"), "mcq4": ("A", "B", "C", "D")}

CHOICE_INSTRUCTIONS = {
    "yes_no": "Answer with exactly one word: Yes or No. Do not provide an explanation.",
    "mcq4": "Answer with only the option letter (A, B, C, or D). Do not provide an explanation.",
}

# Sensor a question needs: RGB only, the auxiliary sensor (thermal/depth) only, or either one.
GROUPS = ("RGB", "Aux", "Either")


def parse_choice_answer(question_type, text):
    """Accept a whole legal label, ignoring only surrounding whitespace and case."""
    if question_type not in CHOICE_ANSWERS:
        raise ValueError(f"Unsupported question_type: {question_type!r}")
    if not isinstance(text, str):
        return None
    return next((label for label in CHOICE_ANSWERS[question_type]
                 if label.casefold() == text.strip().casefold()), None)


def score(rows):
    """Accuracy per evidence group, overall accuracy (ALL) and the group Mean.

    ``rows`` need ``question_type``, ``answer``, ``prediction`` and ``group``.
    Questions without a reference answer are not scored.
    """
    groups = {name: {"samples": 0, "correct": 0} for name in GROUPS}
    unparsed = 0
    for row in rows:
        reference = parse_choice_answer(row["question_type"], row["answer"])
        if reference is None or row["group"] is None:
            continue
        prediction = parse_choice_answer(row["question_type"], row["prediction"])
        unparsed += prediction is None
        stats = groups[row["group"]]
        stats["samples"] += 1
        stats["correct"] += int(prediction == reference)
    present = [stats for stats in groups.values() if stats["samples"]]
    for stats in present:
        stats["accuracy"] = stats["correct"] / stats["samples"]
    samples = sum(stats["samples"] for stats in present)
    correct = sum(stats["correct"] for stats in present)
    if not samples:
        raise ValueError("No scorable questions")
    return {"samples": samples, "correct": correct, "ALL": correct / samples,
            "Mean": sum(stats["accuracy"] for stats in present) / len(present),
            "groups": groups, "unparsed": unparsed}
