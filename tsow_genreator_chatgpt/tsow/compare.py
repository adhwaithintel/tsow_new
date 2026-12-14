"""Python comparison of the three source results -> one review structure for the UI and the exporters."""
import re
from difflib import SequenceMatcher
from .config import SOURCE_PRIORITY, DEFAULTS_PREFILL
from .extractor import FIELD_ORDER
from . import rules


def _norm(v: str) -> str:
    """Normalize text for comparison without changing the displayed source values."""
    return re.sub(r"[\W_]+", " ", str(v or "")).casefold().strip()


def similar(a: str, b: str) -> float:
    """Estimate whether two candidate field values express substantially the same content."""
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    return 1.0 if a == b else SequenceMatcher(None, a, b).ratio()


def _nums(text: str):
    return set(re.findall(r"\d+(?:\.\d+)?", str(text)))


def combine(values) -> str:
    """Union of lines across sources, de-duplicated (used by the 'Combine' button).

    A line is dropped only when it is contained in a longer line AND carries no number the longer line lacks,
    so distinct numeric targets and conditions are never lost (order independent).
    """
    lines = []
    for v in values:
        for ln in str(v or "").split("\n"):
            ln = re.sub(r"^[\-\*•]\s*", "", ln).strip()
            if ln:
                lines.append(ln)
    uniq, seen = [], set()
    for ln in lines:
        k = _norm(ln)
        if k and k not in seen:
            seen.add(k)
            uniq.append(ln)
    keep = []
    for ln in uniq:
        k = _norm(ln)
        covered = any(len(_norm(o)) > len(k) + 3 and k in _norm(o) and _nums(ln) <= _nums(o) for o in uniq if o is not ln)
        if not covered:
            keep.append(ln)
    return "\n".join(f"- {x}" for x in keep) if len(keep) > 1 else (keep[0] if keep else "")


# Merge model candidates without discarding per-source provenance.
def build_review(results: dict) -> dict:
    """results: {source_name: SourceResult}. Returns {field: {candidates, rule, status, preselect, combined}}."""
    review = {}
    best = {}
    # Performance Metrics follows the Success Criteria source, so Success Criteria must be decided first.
    order = [k for k in FIELD_ORDER if k != "performance_metrics"] + (["performance_metrics"] if "performance_metrics" in FIELD_ORDER else [])
    for key in order:
        cands = {}
        for src in SOURCE_PRIORITY:
            r = results.get(src)
            if r and r["fields"].get(key, {}).get("value"):
                cands[src] = r["fields"][key]
        vals = [c["value"] for c in cands.values()]
        if not vals:
            status = "missing"
        elif len(vals) == 1:
            status = "single"
        elif all(similar(vals[0], v) >= 0.85 for v in vals[1:]):
            status = "agree"
        else:
            status = "conflict"
        pre = next((s for s in SOURCE_PRIORITY if s in cands), None)
        if key == "bu" and cands:
            # Explicit Intel BU assignment outranks deployment-inferred BU, regardless of source priority.
            explicit = [s for s, candidate in cands.items() if candidate.get("bu_basis") == "explicit"]
            if explicit:
                pre = next((s for s in SOURCE_PRIORITY if s in explicit), explicit[0])
        if key == "performance_metrics" and cands:
            # Same measures as Success Criteria: prefer the source that supplied the selected Success Criteria.
            sc_src = review.get("success_criteria", {}).get("preselect")
            if sc_src in cands:
                pre = sc_src
        review[key] = {"candidates": cands, "rule": None, "status": status, "preselect": pre,
                       "combined": combine(vals) if len(vals) > 1 else ""}
        best[key] = cands[pre]["value"] if pre else ""
    vp = review.get("value_proposition")
    if vp and vp.get("preselect") in vp.get("candidates", {}):
        chosen = (vp["candidates"][vp["preselect"]].get("value") or "")
        longer = [s for s, c in vp["candidates"].items() if s != vp["preselect"] and len(c.get("value") or "") >= max(2 * len(chosen), 300)]
        if len(chosen) < 200 and longer:
            vp["hint"] = f"The selected Value Proposition is short ({len(chosen)} characters). A fuller one is available from: " + ", ".join(longer) + "."
    review = {k: review[k] for k in FIELD_ORDER if k in review}   # keep the original field order for the UI/JSON
    for key, default in rules.derive_defaults(best).items():
        review[key]["rule"] = default
        if not review[key]["candidates"]:
            review[key]["status"] = "rule default"
        else:
            review[key]["status"] = review[key]["status"] + " + rule suggestion"
    return review


def initial_values(review: dict) -> dict:
    """Choose the initial field values from the review candidates or approved defaults."""
    out = {}
    for k, r in review.items():
        p = r["preselect"]
        # A source-backed candidate always wins. A rule default fills only a missing field.
        if p and p in r["candidates"]:
            out[k] = r["candidates"][p]["value"]
        elif r.get("rule") and DEFAULTS_PREFILL:
            out[k] = r["rule"]["value"]
        else:
            out[k] = ""
    return out


def build_provenance(run: dict, values: dict) -> dict:
    """Per final field: where did the value come from, and what changed it?"""
    prov = {}
    for key, v in (run.get("review") or {}).items():
        final = (values.get(key) or "").strip()
        cands = v.get("candidates", {})
        origin = "empty"
        if final:
            src = next((s for s, c in cands.items() if (c.get("value") or "").strip() == final), None)
            if src:
                origin = f"source:{src}"
            elif v.get("rule") and (v["rule"].get("value") or "").strip() == final:
                origin = "python_default"
            elif v.get("combined") and v["combined"].strip() == final:
                origin = "combined"
            else:
                origin = "manual_edit"
        entry = {"final_value": final, "origin": origin, "manually_edited": origin == "manual_edit",
                 "candidates": {s: {"raw_llm_value": c.get("python_processing", {}).get("raw_llm_value", ""),
                                    "cleaned_value": c.get("python_processing", {}).get("cleaned_value", ""),
                                    "evidence": c.get("evidence", ""), "evidence_status": c.get("evidence_status", "none"),
                                    "python_actions": c.get("python_processing", {}).get("actions", [])}
                                for s, c in cands.items()}}
        if v.get("rule"):
            entry["python_default"] = {k: v["rule"].get(k) for k in ("value", "reason", "origin", "source_confirmed")}
        prov[key] = entry
    return prov
