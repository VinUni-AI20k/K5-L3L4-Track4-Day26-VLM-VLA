"""Read the eval citations identified by the Day 26 report templates."""

import re
from collections import defaultdict

NUMBER = r"[+−-]?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?"
TAKEOVERS = r"(?:takeovers_mean|takeover\s*/\s*(?:lần|lượt))"
REJECTS = r"(?:rejects_after_handback_mean|reject sau hand-back|lần guard từ chối sau trả quyền)"
AB_LABEL = re.compile(r"^(?:[-+*]\s+)?(τ được chọn|tau được chọn|guard được chọn|biên được chọn|tn [ab])\b")
AB_SECTION = {"τ được chọn": "tau", "tau được chọn": "tau", "tn a": "tau"}


def metric_value(text, label):
    """Find the value next to a metric label, on either side of that label."""
    match = re.search(
        rf"(?:\b{label}\b\s*[:=]?\s*({NUMBER})(?!\w|[.,]\d)|(?<![\w.,])({NUMBER})\s+\b{label}\b)",
        text,
    )
    return (match[1] or match[2]) if match else None


def eval_citations(text, track):
    """Collect numeric fields under their experiment, condition and metric keys."""
    citations = defaultdict(list)
    second = "guard" if track == "av" else "margin"
    condition_columns = ("lúc ép", "handback") if track == "av" else ("handback", "đích dời", "operator")
    metric_columns = {"takeover/lần": "takeovers_mean", "takeover/lượt": "takeovers_mean"}
    if track == "av":
        metric_columns["reject sau hand-back"] = "rejects_after_handback_mean"
    else:
        metric_columns.update({"số bước": "steps_mean", "số bước/lượt": "steps_mean"})
    forces = {"không ép": "none", "bận": "busy", "vắng": "quiet", "none": "none", "busy": "busy", "quiet": "quiet"}
    header = {}
    table_split = None
    for raw in text.splitlines():
        line = raw.strip().lower().replace("`", "").replace("**", "").replace("__", "")
        ab = AB_LABEL.match(line)
        eval_parts = re.split(r"\beval\b", line, maxsplit=1)
        eval_text = eval_parts[-1] if len(eval_parts) == 2 else ""
        if ab and eval_text and (value := metric_value(eval_text, TAKEOVERS)):
            citations[f"{AB_SECTION.get(ab[1], second)}.takeovers_mean"].append(value)
        if track == "av" and eval_text and re.match(r"^(?:[-+*]\s+)?tn e\b", line):
            for clause in re.split(r"(?<=[.!?;])\s+", eval_text):
                force = re.search(r"\b(không ép|bận|vắng|none|busy|quiet)\b", clause)
                mode = re.search(r"\b(replan|resume)\b", clause)
                if force and (mode or forces[force[1]] == "none"):
                    condition = f"handback.{forces[force[1]]}.{mode[1] if mode else 'replan'}"
                    for label, key in ((TAKEOVERS, "takeovers_mean"), (REJECTS, "rejects_after_handback_mean")):
                        if value := metric_value(clause, label):
                            citations[f"{condition}.{key}"].append(value)
        if "|" not in line:
            header = {}
            if line.startswith("#"):
                table_split = None
            splits = re.findall(r"\b(?:tuning|eval)\b", line)
            if splits:
                table_split = splits[-1]
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if all(col in cells for col in condition_columns) and any(col in cells for col in metric_columns):
            header = {col: pos for pos, col in enumerate(cells)} if table_split == "eval" else {}
            continue
        if not header or len(cells) != len(header):
            continue
        conditions = [cells[header[col]] for col in condition_columns]
        if track == "av":
            force, mode = conditions
            if force not in forces or mode not in ("replan", "resume"):
                continue
            condition = f"handback.{forces[force]}.{mode}"
        else:
            mode, move, operator = conditions
            if mode not in ("replan", "resume") or move != "có" or operator != "expert":
                continue
            condition = f"handback.{mode}"
        for col, key in metric_columns.items():
            if col in header:
                citations[f"{condition}.{key}"].append(cells[header[col]])
    return citations


def matching_citations(text, track, metrics):
    citations = eval_citations(text, track)
    hits = []
    for key, expected in metrics.items():
        digits = (2, 3) if abs(expected) < 1 else (1, 2, 3) if track == "av" else (0, 1, 2, 3)
        accepted = {expected, *(round(expected, d) for d in digits)}
        for raw in citations.get(key, ()):
            if re.fullmatch(NUMBER, raw):
                value = float(raw.replace(",", ".").replace("−", "-"))
                if any(abs(value - target) < 1e-9 for target in accepted):
                    hits.append(key)
                    break
    return sorted(hits)
