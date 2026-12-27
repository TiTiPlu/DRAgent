"""Reference comparators (Supplementary Prompts 8–10). No implicit network access."""

import re
from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


def _text(number):
    return (PROMPTS / f"{number:02d}.txt").read_text(encoding="utf-8").strip()


def _fill(template, fields):
    return re.sub(r"\{\{(.*?)\}\}", lambda m: fields[m[1]], template.removeprefix("User: "))


def _call(complete, system, user):
    result = complete(system, user)
    if not isinstance(result, str) or not result.strip():
        raise ValueError("Missing model response")
    return result.strip()


def direct(case, grade, complete):
    """complete(system, user) returns text from one backbone."""
    return _call(complete, _text(8), f"DR grade: {grade}\nCase report: {case}")


def single_rag(case, grade, complete, retrieve):
    """retrieve(query) searches all five guidelines; return the last plan and review history."""
    stages = dict(line.split(": ", 1) for line in _text(9).splitlines())
    lines = _text(10).splitlines()

    def run(stage, previous="", feedback=""):
        fields = {"case report": case, "previous plan": previous, "DR grade": grade,
                  "stage instruction": _fill(stages[stage], {"feedback from this round": feedback})}
        query = _call(complete, lines[0], _fill(lines[1], fields))
        fields["retrieved context"] = retrieve(query)
        if not isinstance(fields["retrieved context"], str):
            raise ValueError("Retriever must return text")
        fields["extracted guidelines"] = _call(complete, lines[2], _fill(lines[3], fields))
        return _call(complete, "\n".join(lines[4:-1]), _fill(lines[-1], fields))

    plan = run("initial")
    reviews = []
    for _ in range(9):
        feedback = run("feedback", plan)
        reviews.append(feedback)
        answer = re.match(r"^(yes|no)\b", feedback, re.I)
        if not answer:
            raise ValueError("Expected an explicit Yes/No review")
        if answer[1].lower() == "yes":
            return {"plan": plan, "reviews": reviews, "converged": True}
        plan = run("refine", plan, feedback)
    return {"plan": plan, "reviews": reviews, "converged": False}
