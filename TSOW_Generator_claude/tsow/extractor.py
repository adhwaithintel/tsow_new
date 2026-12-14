"""Source extraction and prompt construction for user prompt, questionnaire and transcript."""
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from .llm import LLMError
from . import rules
from .config import METRICS_FOLLOW_SUCCESS_CRITERIA, BU_PYTHON_FALLBACK, CONTEXT_GUARD, CONTEXT_CHARS_PER_TOKEN, CONTEXT_EXPECTED_OUTPUT_TOKENS

def _normalize_evidence_text(text: str) -> str:
    """Normalize typography, punctuation markers and whitespace for quote matching."""
    text = re.sub(r"[‘’]", "'", str(text or ""))
    text = re.sub(r"[“”]", '"', text)
    text = re.sub(r"[–—]", "-", text)
    text = re.sub(r"[•*_`>|]+", " ", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def verify_evidence(quote: str, source_text: str) -> str:
    """Classify a model-provided quote as verified, partial, unverified or absent."""
    normalized_quote = _normalize_evidence_text(quote)
    if not normalized_quote:
        return "none"
    normalized_source = _normalize_evidence_text(source_text)
    if normalized_quote in normalized_source:
        return "verified"
    if len(normalized_quote) < 12:
        return "unverified"
    match = SequenceMatcher(
        None, normalized_quote, normalized_source, autojunk=False
    ).find_longest_match(0, len(normalized_quote), 0, len(normalized_source))
    return "partial" if match.size >= 0.8 * len(normalized_quote) else "unverified"



def _source_has_explicit_bu(text: str) -> tuple[bool, str]:
    """True + value only for an explicit Intel BU assignment (see rules.explicit_bu)."""
    value, _ = rules.explicit_bu(text)
    return bool(value), value


def _source_guard(key: str, value, source_text: str, source_name: str = None) -> tuple:
    """Reject unsupported values using THIS source's text only. Returns (value, actions)."""
    actions = []
    if key == "bu":
        explicit, note = rules.explicit_bu(source_text)
        normalized = rules._clean_bu(value)
        if explicit:
            acts = [note]
            if normalized and normalized != explicit:
                acts.append(f"Model returned {normalized}; replaced by the explicit assignment {explicit}")
            return explicit, acts
        if note:  # conflicting explicit assignments in this source: leave BU empty for human review
            return "", [note + "; BU left empty for human review"]
        if not normalized:
            if BU_PYTHON_FALLBACK and source_name == "questionnaire":
                fb, fb_note = rules.infer_bu_from_deployment(source_text)
                if fb:
                    return fb, [fb_note + " (model returned no BU)"]
            return "", actions + ["No supported BU classification returned by LLM"]
        return normalized, actions + ["Deployment-based BU classification by LLM (no explicit Intel BU assignment in this source)"]
    if key == "company_name" and value and re.sub(r"[\s.,]+", " ", str(value)).strip().casefold() in ("intel", "intel corporation"):
        return "", ["Rejected company name: Intel is the partner, not the ISV"]
    if key == "os" and value:
        m = re.search(r"([A-Za-z][A-Za-z ]*?)\s*(\d+(?:\.\d+)?)?\s*(?:LTS)?\s*$", str(value).strip())
        name = (m.group(1).strip() if m else str(value)).casefold()
        num = m.group(2) if m else None
        low = source_text.casefold()
        if not name or name not in low or (num and num not in low):
            return "", [f"Rejected OS '{value}': not found in this source"]
    if key == "product_name" and value:
        ok, why = rules.product_name_supported(value, source_text)
        if not ok:
            return "", [f"Rejected product name: {why}"]
    if key in ("intel_contact", "isv_contact") and value:
        value, acts = rules.guard_contacts(value, source_text, intel=(key == "intel_contact"))
        actions.extend(acts)
    if key == "model_optimizations" and value:
        tokens = [re.sub(r"\s+", "", t).upper() for t in rules.PRECISION.findall(value)]
        kept = [t for t in dict.fromkeys(tokens) if rules.precision_in_source(t, source_text)]
        guarded = ", ".join(kept)
        if guarded != value:
            actions.append("Removed precision formats not explicitly present in this source")
        value = guarded
    if key == "intel_software_stack" and value:
        guarded = ", ".join(rules.software_items(value, source_text))
        if guarded != value:
            actions.append("Kept only Intel software products named in this source")
        value = guarded
    if key == "ai_workload" and value:
        value, acts = rules.guard_workload(value, source_text)
        actions.extend(acts)
    if key == "dependencies" and value:
        items = value if isinstance(value, list) else [x for x in str(value).split("\n") if x.strip()]
        value, acts = rules.guard_dependencies(items, source_text)
        actions.extend(acts)
    return value, actions


ASSETS_DIR = Path(__file__).parent / "assets"


def _folder(profile) -> str:
    return "7B_14B" if str(profile).lower() in {"7b", "14b", "7b/14b", "7b_14b"} else "4B"


_PROFILE_CACHE = {}


def profile_doc(profile):
    """Field guide for one model-size profile (assets/<profile>/field_instructions.json)."""
    folder = _folder(profile)
    if folder not in _PROFILE_CACHE:
        _PROFILE_CACHE[folder] = json.loads((ASSETS_DIR / folder / "field_instructions.json").read_text(encoding="utf-8"))
    return _PROFILE_CACHE[folder]


# Labels, field order, sections and source labels are identical in both profiles.
_BASE = profile_doc("7B_14B")
SECTIONS = _BASE["sections"]
SOURCES = _BASE["source_instructions"]
BY_KEY = {f["key"]: f for f in _BASE["fields"]}
FIELD_ORDER = [f["key"] for f in _BASE["fields"]]
LLM_FIELDS = list(FIELD_ORDER)
ARRAY_FIELDS = {"intel_contact", "isv_contact", "ai_workload", "intel_software_stack", "models", "model_optimizations", "intel_target_hardware", "performance_metrics", "success_criteria", "dependencies"}


def source_notes(source_name, profile) -> str:
    return profile_doc(profile)["source_instructions"][source_name]["notes"]


def system_prompt(profile="4B"):
    """Load the model-size-specific system prompt."""
    return (ASSETS_DIR / _folder(profile) / "system_prompt.txt").read_text(encoding="utf-8").strip()


def _render(fields_by_key, keys, use_aliases, examples=False):
    out = []
    for key in keys:
        f = fields_by_key[key]
        lines = [f'"{key}" ({f["label"]}): {f["definition"]}']
        lines.extend(f"  - {rule}" for rule in f["rules"])
        lines.append(f'  Format: {f["format"]}')
        if f.get("avoid"):
            lines.append("  Leave out: " + "; ".join(f["avoid"]))
        if use_aliases and f.get("aliases"):
            lines.append("  Form labels that mean this field: " + ", ".join(f["aliases"]))
        if examples and f.get("example"):
            lines.append("  Example (fictional, format only; never copy it): " + str(f["example"]))
        out.append("\n".join(lines))
    return "\n\n".join(out)


def render_field_guide(keys, profile="4B", use_aliases=False):
    """Render the compact field guide of the selected model-size profile."""
    prof = {f["key"]: f for f in profile_doc(profile)["fields"]}
    return _render(prof, keys, use_aliases, examples=True)


def json_schema(keys):
    """Build the JSON response schema for the requested field keys."""
    props = {}
    for key in keys:
        value_type = {"type": "array", "items": {"type": "string"}} if key in ARRAY_FIELDS else {"type": "string"}
        props[key] = {"type": "object", "properties": {"value": value_type, "evidence": {"type": "string"}},
                      "required": ["value", "evidence"], "additionalProperties": False}
    return {"type": "object", "properties": props, "required": list(keys), "additionalProperties": False}


_SPK_TEAMS = re.compile(r"^([^\n:\[\]]{2,60}?)\s{2,}\d{1,2}:\d{2}(?::\d{2})?\s*$", re.M)          # "Name  12:34" then the text
_SPK_BRACKET = re.compile(r"^\[?\d{1,2}:\d{2}(?::\d{2})?\]?\s*([^:\n(\[\]]{2,50}?)(?:\s*\(([^)\n]{1,40})\))?\s*:", re.M)  # "[12:34] Name (Org):"
_SPK_PLAIN = re.compile(r"^([A-Z][^:\n(]{1,40}?)(?:\s*\(([^)\n]{1,40})\))?:\s", re.M)          # "Name: text"
_INTEL_X = re.compile(r"[a-z]X$")                                                                    # Intel directory style: "Surname, FirstnameX"


def speaker_roster(text: str, max_speakers: int = 12) -> str:
    """List the speakers found in a transcript with the affiliation the LABEL itself shows. Read by Python, no guessing:
    a bracketed organisation is reported as written; a trailing capital X on a name is reported as Intel's directory
    convention; anything else is 'side not stated'. Returns '' when fewer than two speakers are found."""
    counts, org = {}, {}
    for rx in (_SPK_TEAMS, _SPK_BRACKET, _SPK_PLAIN):
        for m in rx.finditer(text):
            name = re.sub(r"\s+", " ", m.group(1)).strip()
            if len(name.split()) > 5 or len(name) < 2:
                continue
            counts[name] = counts.get(name, 0) + 1
            if m.lastindex and m.lastindex >= 2 and m.group(2):
                org[name] = m.group(2).strip()
        if len(counts) >= 2:
            break
    rows = list(counts.items())
    if len(rows) < 2:
        return ""
    lines = []
    for name, c in sorted(rows, key=lambda x: -x[1])[:max_speakers]:
        if name in org:
            aff = f"affiliation in the label: {org[name]}"
        elif _INTEL_X.search(name):
            aff = "Intel employee (name ends with X, Intel's directory style)"
        else:
            aff = "side not stated in the label"
        lines.append(f"- {name} ({c} turns): {aff}")
    return "\n".join(lines)


def build_messages(source_label, source_notes_text, document, keys=None, profile="4B", use_aliases=True):
    """Build the system and user messages for one source-specific extraction request."""
    keys = list(keys or LLM_FIELDS)
    roster = speaker_roster(document) if source_label == SOURCES["transcript"]["label"] else ""
    roster_block = ("SPEAKER LIST (read from the speaker labels by the program; treat as part of the document):\n" + roster + "\n\n") if roster else ""
    user = (
        f"SOURCE TYPE: {source_label}\n{source_notes_text.strip()}\n\n{roster_block}"
        "Extract every requested field in this one request. Do not skip a field because another is easier.\n"
        "GROUNDING RULES (highest priority):\n"
        "- Use only the DOCUMENT below. The field guide explains categories and format; it is NOT source material.\n"
        "- Never copy a company, product, person, hardware, model, metric, target or any other fact from the guide.\n"
        "- If the DOCUMENT does not support a field, return an empty string or empty array. Do not use industry knowledge, assumptions or typical values.\n"
        "- If you cannot copy an exact quote, leave evidence empty; never invent a quote.\n\n"
        f"FIELD GUIDE\n{render_field_guide(keys, profile=profile, use_aliases=use_aliases)}\n\n"
        f"DOCUMENT START\n{document.strip()}\nDOCUMENT END\n\n"
        "FINAL CHECK: every non-empty value must be supported by the text between DOCUMENT START and DOCUMENT END. "
        "If its only support is the field guide, return an empty value. "
        f"Return exactly these keys, in this order: {', '.join(keys)}. "
        'Each key holds {"value": <string or array as specified>, "evidence": "exact supporting quote or empty string"}. JSON only.'
    )
    return [{"role": "system", "content": system_prompt(profile)}, {"role": "user", "content": user}]


# Source-level extraction: one source document per model request, followed by
# evidence verification, deterministic cleanup, and CRM validation.
def extract_source(source_name, text, llm, profile="4B", progress=None):
    """Extract all fields from ONE source text in a single model call, clean each value, verify evidence, then scan CRM in Python."""
    spec = SOURCES[source_name]
    text = (text or "").strip()
    if not text:
        raise ValueError(f"No readable text in the {spec['label']} (scanned PDF? OCR is not included).")
    result = {"source": source_name, "label": spec["label"], "ok": False, "error": None,
              "fields": {k: {"value": "", "evidence": "", "evidence_status": "none", "python_processing": {"raw_llm_value": "", "cleaned_value": "", "actions": []}} for k in FIELD_ORDER},
              "meta": {"calls": [], "chars": len(text), "warnings": [], "profile": _folder(profile)}}
    errors = []
    keys = LLM_FIELDS
    messages = build_messages(spec["label"], source_notes(source_name, profile), text, keys, profile, spec["use_aliases"])
    prompt_tokens = sum(len(m["content"]) for m in messages) / CONTEXT_CHARS_PER_TOKEN
    expected_output = min(llm.max_tokens, CONTEXT_EXPECTED_OUTPUT_TOKENS)
    result["meta"]["estimated_prompt_tokens"] = int(prompt_tokens)
    parsed = None
    if prompt_tokens + expected_output > llm.num_ctx and CONTEXT_GUARD == "reject":
        msg = (f"Estimated prompt {int(prompt_tokens)} + expected output {int(expected_output)} tokens "
               f"exceeds the configured context {llm.num_ctx}. The request was NOT sent. Raise LLM_CONTEXT_LENGTH (and the server context) or shorten the source.")
        errors.append(msg)
        result["meta"]["calls"].append({"fields": keys, "error": msg, "rejected_by_context_guard": True})
    else:
        if prompt_tokens + llm.max_tokens > llm.num_ctx:
            result["meta"]["warnings"].append(f"Estimated {int(prompt_tokens + llm.max_tokens)} tokens > context {llm.num_ctx}. Raise the model context length or shorten the source.")
        if progress:
            progress(f"{spec['label']}: calling the model ...")
        try:
            parsed, meta = llm.chat_json(messages, json_schema(keys))
            result["meta"]["calls"].append({"fields": keys, **meta})
        except LLMError as exc:
            errors.append(str(exc))
            result["meta"]["calls"].append({"fields": keys, "error": str(exc)})
    missing = [k for k in keys if parsed is None or not isinstance(parsed.get(k), (dict, str, list))]
    if parsed is not None and len(missing) == len(keys):
        errors.append("The model returned none of the requested fields")
    elif parsed is not None:
        if missing:
            result["meta"]["warnings"].append("The model response omitted these fields (they are empty because of that, not because the source lacks them): " + ", ".join(missing))
        for key in keys:
            item = parsed.get(key, {})
            item = item if isinstance(item, dict) else {"value": str(item), "evidence": ""}
            raw_value = item.get("value", "")
            raw_display = "\n".join(str(x) for x in raw_value) if isinstance(raw_value, (list, tuple)) else str(raw_value or "")
            value = rules.clean_value(key, raw_value)
            value, guard_actions = _source_guard(key, value, text, source_name)
            if isinstance(value, list):
                value = "\n".join(f"- {x}" for x in value) if len(value) > 1 else (value[0] if value else "")
            actions = list(guard_actions)
            if raw_display.strip() != value.strip() and not actions:
                actions.append("Applied field cleaner / normalization")
            if key == "value_proposition" and value and len(value) < 200:
                actions.append(f"Value proposition is short ({len(value)} characters); expected a 3-5 sentence paragraph when the source supports it")
                result["meta"]["warnings"].append(f"value_proposition is short ({len(value)} characters).")
            quote = str(item.get("evidence", "") or "")
            status = verify_evidence(quote, text)
            if not value:
                quote, status = "", "none"
            if value and status != "verified":
                result["meta"]["warnings"].append(f"{key}: extracted value retained; evidence status is {status}.")
            if quote and status != "verified":
                actions.append(f"Evidence quote check: {status}; value retained for human review")
            result["fields"][key] = {"value": value, "evidence": quote, "evidence_status": status,
                "python_processing": {"raw_llm_value": raw_display, "cleaned_value": value, "actions": actions or ["No value change by Python cleaner"]},
                **({"bu_basis": "explicit" if _source_has_explicit_bu(text)[0] else "deployment_inferred"} if key == "bu" and value else {})}
    # Explicitly labelled statements are read by Python too, so a small model that skips or mis-spells them cannot lose them.
    if source_name in ("user_prompt", "questionnaire") and not errors:
        lab = rules.labelled_contacts(text)
        for key in ("intel_contact", "isv_contact"):      # validation: a person explicitly labelled for the other side is removed
            other = "isv_contact" if key == "intel_contact" else "intel_contact"
            if lab[other]:
                fo = result["fields"][key]
                trimmed = rules.remove_person(fo["value"], [n for n, _ in lab[other]])
                if trimmed != fo["value"]:
                    fo["python_processing"]["actions"].append("Removed a person who is explicitly labelled as belonging to the other side")
                    fo["value"] = trimmed
                    fo["python_processing"]["cleaned_value"] = trimmed
        for key in ("intel_contact", "isv_contact"):      # fallback: fill only what the model left empty
            fld = result["fields"][key]
            if lab[key] and not fld["value"]:
                names = ", ".join(n for n, _ in lab[key])
                fld["python_processing"]["actions"] = [a for a in fld["python_processing"]["actions"] if not a.startswith("No value change")] + [
                    "Model returned no valid contact; names read by Python from the explicit statement: " + lab[key][0][1]]
                fld["value"] = names
                fld["python_processing"]["cleaned_value"] = names
                fld["evidence"], fld["evidence_status"] = lab[key][0][1], verify_evidence(lab[key][0][1], text)
        aw = result["fields"]["ai_workload"]
        if not aw["value"]:
            val, quote = rules.labelled_workloads(text, allow_unlabelled_terms=(source_name == "user_prompt"))
            if val:
                aw["value"], aw["evidence"], aw["evidence_status"] = val, quote, verify_evidence(quote, text)
                aw["python_processing"]["cleaned_value"] = val
                aw["python_processing"]["actions"] = ["Model returned no AI Workload; category read by Python from the explicit wording in this source"]
    # Performance Metrics = the metric NAMES that appear in this source's Success Criteria (targets stay in Success Criteria).
    if METRICS_FOLLOW_SUCCESS_CRITERIA:
        pm = result["fields"]["performance_metrics"]
        before = pm["value"]
        new_value, acts = rules.align_metrics(result["fields"]["success_criteria"]["value"], before)
        if new_value != before or acts:
            if not new_value or not before:
                pm["evidence"], pm["evidence_status"] = "", "none"   # derived by Python: no model quote
            pm["value"] = new_value
            pm["python_processing"]["cleaned_value"] = new_value
            pm["python_processing"]["actions"] = [a for a in pm["python_processing"]["actions"] if not a.startswith("No value change")] + acts + ["Aligned with this source's Success Criteria (metric names only)"]
    # CRM is model-first, then Python validation/fallback. The model is asked in
    # the normal per-source extraction call; Python never receives other sources.
    crm_field = result["fields"]["crm_contact"]
    model_crm = (crm_field["value"] or "").strip()
    allow_bare_crm = source_name == "user_prompt"
    crm_actions = []
    if model_crm and not rules.crm_value_supported(model_crm, text, allow_bare=allow_bare_crm):
        crm_actions.append(
            f"Rejected the model's CRM value ({model_crm}): it is not a complete, source-supported Salesforce ID/URL"
        )
        model_crm = ""

    if model_crm:
        crm = model_crm
        quote = crm_field["evidence"] if verify_evidence(crm_field["evidence"], text) == "verified" else crm
        status = "verified"
        extraction_method = "llm_validated"
        crm_actions.append("Read by the model; LLM candidate accepted after Python exact-source and Salesforce-format validation")
    else:
        crm = rules.scan_crm(text, allow_bare=allow_bare_crm)
        quote, status = (crm, "verified") if crm else ("", "none")
        extraction_method = "python_fallback" if crm else "none"
        if crm:
            crm_actions.append("Python fallback found a complete Salesforce ID/URL after LLM returned no valid candidate")
        else:
            crm_actions.append("No supported Salesforce ID/URL found by the LLM or Python fallback")

    result["fields"]["crm_contact"] = {
        "value": crm,
        "evidence": quote,
        "evidence_status": status,
        "extraction_method": extraction_method,
        "python_processing": {
            "raw_llm_value": crm_field["python_processing"].get("raw_llm_value", ""),
            "cleaned_value": crm,
            "actions": crm_actions,
        },
    }
    result["ok"] = not errors
    result["error"] = "; ".join(errors) or None
    return result
