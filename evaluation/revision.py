"""Fixed-denominator GLM scoring. Supply ask(system, user) or configure a local endpoint."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.request import Request, urlopen

BASE = Path(__file__).resolve().parent
ITEMS = json.loads((BASE / "ncr_items.json").read_text(encoding="utf-8"))


def ids(prefix, count):
    return [f"{prefix}{i}" for i in range(1, count + 1)]


GROUPS = {name: ids(name, count) for name, count in zip("ABCDE", (5, 10, 11, 6, 4))}
GROUPS["F+D7"] = ids("F", 6) + ["D7"]
ALL = [key for group in GROUPS.values() for key in group]
DECISIONS = set(ids("A", 5) + "B1 B2 B4 B7 B8 B9 B10".split() + ids("C", 11) + ids("F", 6))
OMISSIONS = set(["B5", "B6", "B8"] + ids("D", 7) + ids("E", 4))


def prompt(number):
    return (BASE.parent / "prompts" / f"{number:02d}.txt").read_text(encoding="utf-8").strip()


def ask_prompt(ask, number, fields, extra="", part=0):
    blocks = prompt(number).split("\nUser: ")
    system = blocks[part].partition("\n")[2] if part else blocks[0]
    template = blocks[part + 1].splitlines()[0]
    user = re.sub(r"\{\{(.*?)\}\}", lambda match: fields[match[1]], template)
    return ask(system + extra, user).strip()


def check(condition, message="Invalid or incomplete scoring response"):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    data = dict(pairs)
    check(len(data) == len(pairs), "Duplicate JSON key")
    return data


def obj(properties, required=None):
    return {"type": "object", "properties": properties, "additionalProperties": False,
            "required": list(properties) if required is None else required}


def json_reply(ask, number, fields, schema, instruction):
    extra = "\n" + instruction + "\nReturn JSON only. Schema: " + json.dumps(schema)
    return json.loads(ask_prompt(ask, number, fields, extra), object_pairs_hook=unique)


def keys(data, expected):
    check(isinstance(data, dict) and set(data) == set(expected), "Mismatched response keys")


def endocrine(ask, number, fields, selected, source):
    row = obj({"verdict": {"type": "boolean"}, "quote": {"type": "string"}})
    data = json_reply(ask, number, fields, obj(dict.fromkeys(selected, row)),
                      "Use JSON booleans. Use an empty quote only when no evidence exists.")
    keys(data, selected)
    for item in data.values():
        keys(item, ["verdict", "quote"])
        quote = item["quote"]
        check(type(item["verdict"]) is bool and isinstance(quote, str))
        check(quote in source and (not item["verdict"] or quote.strip()), "Unsupported quote")
    return data


def eye_selection(ask, fields):
    selected = ask_prompt(ask, 11, fields, "\nSeparate IDs with commas.")
    check(selected.startswith("RESULT:"))
    raw = selected.partition(":")[2].strip()
    choices = [] if raw == "NONE" else re.split(r"[\s,，、]+", raw)
    check(len(set(choices)) == len(choices) and set(choices) <= set("C2 C5 C6 C7 C8 D1 D3".split()))
    modality = ask_prompt(ask, 11, fields, part=1)
    parts = re.fullmatch(r"RESULT\s+LASER:(PRP|OTHER|NONE);\s*VEGF:(YES|NO);\s*CATARACT:(YES|NO)\.?", modality)
    check(parts, "Invalid modality flags")
    return {"choices": choices, "laser": parts[1], "vegf": parts[2], "cataract": parts[3]}


def applicable(scheme, grade, selection):
    check(grade in ("DR1", "DR2", "DR3", "DR4"))
    if scheme == "ophthalmic":
        wanted = set(ids("S", 7) + selection["choices"])
        if grade in ("DR3", "DR4"):
            wanted.discard("C2")
            wanted.add("C1")
        if selection["laser"] != "NONE":
            wanted.update(ids("P", 8 if selection["laser"] == "PRP" else 7))
        if selection["vegf"] == "YES":
            wanted.add("D2")
    else:
        wanted = {"A1", "A2", "U1", "U2"} | {k for k, v in selection.items() if v["verdict"]}
    return {k: rule["weight"] for k, rule in ITEMS[scheme].items() if k in wanted}


def digest(case):
    check(case.strip(), "Empty case")
    return hashlib.sha256(case.encode("utf-8")).hexdigest()


def freeze(scheme, grade, case, ask):
    """Call once per case and specialty, without any candidate plan."""
    fingerprint = digest(case)
    grade = grade.upper().replace("-", "")
    check(scheme in ITEMS and re.fullmatch(r"DR[1-4]", grade), "Invalid scheme or grade")
    fields = {"case report": case, "DR grade": grade}
    selection = (eye_selection(ask, fields) if scheme == "ophthalmic"
                 else endocrine(ask, 13, fields, ids("X", 10), case))
    weights = applicable(scheme, grade, selection)
    return {"scheme": scheme, "grade": grade, "case_sha256": fingerprint,
            "selection": selection, "weights": weights, "denominator": sum(weights.values())}


def score_ncr(frozen, case, plan, ask):
    check(plan.strip() and digest(case) == frozen["case_sha256"], "Empty plan or wrong case")
    scheme = frozen["scheme"]
    weights = applicable(scheme, frozen["grade"], frozen["selection"])
    check(weights == frozen["weights"] and sum(weights.values()) == frozen["denominator"],
          "Inconsistent denominator")
    fields = {"case report": case, "treatment plan": plan,
              "selected or frozen item IDs": ", ".join(weights), "selected item IDs": ", ".join(weights)}
    if scheme == "ophthalmic":
        result = ask_prompt(ask, 12, fields)
        rows = {}
        for line in result.splitlines():
            if not line.strip() or line.strip().rstrip(":") == "Scoring results":
                continue
            match = re.fullmatch(r"([A-Z]\d+):\s*(TRUE|FALSE)", line.strip())
            check(match and match[1] not in rows)
            rows[match[1]] = {"verdict": match[2] == "TRUE"}
        keys(rows, weights)
    else:
        rows = endocrine(ask, 14, fields, weights, plan)
    points = sum(w for k, w in weights.items() if rows[k]["verdict"])
    return {"scheme": scheme, "items": rows, "points": points,
            "denominator": frozen["denominator"], "ncr_percent": 100 * points / frozen["denominator"]}


def group_schema(group):
    text = {"type": "string", "minLength": 1}
    evidence = {}
    for key in GROUPS[group]:
        fields = dict.fromkeys(["case_quote", "plan_quote", "why"], text)
        if key in ("A2", "D7"):
            codes = ["type", "diameter", "exposure", "reaction", "points"]
            if key == "A2":
                codes.append("color")
            fields["subitems"] = {"type": "array", "minItems": 1, "uniqueItems": True,
                                  "items": {"enum": codes}}
        evidence[key] = obj(fields)
    bits = {"type": "string", "pattern": "^[01]{" + str(len(evidence)) + "}$"}
    return obj({"groups": obj({group: bits}), "positives": obj(evidence, [])})


def summarize_nncr(hits):
    keys(hits, ALL)
    check(all(type(v) is int and v in (0, 1) for v in hits.values()))
    positive = {k for k, v in hits.items() if v}
    return {"any_hit": bool(positive), "hit_count": len(positive),
            "decision_error": bool(positive & DECISIONS), "omission": bool(positive & OMISSIONS)}


def score_nncr(case, plan, ask):
    check(case.strip() and plan.strip(), "Empty case or plan")
    hits, evidence = {}, {}
    for group, order in GROUPS.items():
        schema = group_schema(group)
        fields = {"group name": group, "case text": case, "plan text": plan}
        data = json_reply(ask, 15, fields, schema,
                          "Score only the requested group in order. Provide evidence exactly for "
                          "the 1 bits. For omissions quote related management text and explain what "
                          "is missing. Use {} for positives when all bits are zero.")
        keys(data, ["groups", "positives"])
        keys(data["groups"], [group])
        bits = data["groups"][group]
        check(isinstance(bits, str) and len(bits) == len(order) and set(bits) <= {"0", "1"})
        hits.update(zip(order, map(int, bits)))
        keys(data["positives"], [k for k in order if hits[k]])
        for key, row in data["positives"].items():
            spec = schema["properties"]["positives"]["properties"][key]["properties"]
            keys(row, spec)
            check(all(isinstance(row[k], str) and row[k].strip() for k in ("case_quote", "plan_quote", "why")))
            check(row["case_quote"] in case and row["plan_quote"] in plan, "Unmatched evidence")
            if "subitems" in spec:
                codes = row["subitems"]
                allowed = spec["subitems"]["items"]["enum"]
                check(isinstance(codes, list) and codes and all(c in allowed for c in codes)
                      and len(codes) == len(set(codes)))
            evidence[key] = row
    return {"hits": hits, "positives": evidence, **summarize_nncr(hits)}


def local_glm(system, user):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    body = json.dumps({"model": os.getenv("GLM_MODEL", "GLM-5.3"), "messages": messages})
    headers = {"Content-Type": "application/json"}
    if os.getenv("GLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["GLM_API_KEY"]
    request = Request(os.environ["GLM_CHAT_URL"], body.encode(), headers)
    with urlopen(request, timeout=300) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("freeze", "ncr", "nncr"):
        command = commands.add_parser(name)
        command.add_argument("--case", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        if name == "freeze":
            command.add_argument("--scheme", choices=ITEMS, required=True)
            command.add_argument("--grade", required=True)
        else:
            command.add_argument("--plan", type=Path, required=True)
        if name == "ncr":
            command.add_argument("--frozen", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists; choose a new path or reuse the existing selection.")
    case = args.case.read_text(encoding="utf-8-sig")
    if args.action == "freeze":
        data = freeze(args.scheme, args.grade, case, local_glm)
    else:
        plan = args.plan.read_text(encoding="utf-8-sig")
        if args.action == "ncr":
            frozen = json.loads(args.frozen.read_text(encoding="utf-8"), object_pairs_hook=unique)
            data = score_ncr(frozen, case, plan, local_glm)
        else:
            data = score_nncr(case, plan, local_glm)
    with args.out.open("x", encoding="utf-8") as dest:
        json.dump(data, dest, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
