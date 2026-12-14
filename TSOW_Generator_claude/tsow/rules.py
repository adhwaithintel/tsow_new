"""Deterministic (Python) rules. These replace prompt instructions that small models follow unreliably.

Two stages:
  clean_value()      - applied to every value a model returns (per source): strips junk, enforces field rules.
  derive_defaults()  - applied once after merging: approved fallbacks for Model Optimizations and Intel Software Stack. Dependencies have no defaults.
"""
import re

EMPTY_WORDS = {"n/a", "na", "none", "null", "nil", "unknown", "not provided", "not mentioned", "not specified",
               "not stated", "not available", "tbd", "-", "--", "—"}


def _lines(value: str):
    """Split non-empty lines while trimming surrounding whitespace."""
    return [ln.strip() for ln in str(value or "").replace("\r", "").split("\n") if ln.strip()]


def _bullet(ln: str) -> str:
    """Remove a leading bullet marker from one extracted line."""
    return re.sub(r"^[\-\*•·]+\s*", "", ln).strip()


def _dedupe(items):
    """Remove duplicate values while preserving their original order."""
    seen, out = set(), []
    for i in items:
        k = re.sub(r"\W+", "", i).casefold()
        if k and k not in seen:
            seen.add(k)
            out.append(i)
    return out


# ------------------------------------------------------------------ per-field cleaners
INTEL_HW_WORDS = re.compile(r"intel|xeon|core\s*ultra|core\s*i\d|arc\b|battlemage|alchemist|gaudi|habana|granite|sapphire|"
                            r"emerald|sierra|clearwater|panther|lunar|meteor|arrow\s*lake|data\s*center\s*gpu|flex\s*\d|"
                            r"max\s*series|ponte|falcon\s*shores|jaguar\s*shores|crescent|npu|movidius|atom\b|\bgnr\b|\bspr\b|\bb(50|60|70|580|570)\b",
                            re.I)
PRECISION = re.compile(r"\b(INT\s?[0-9]{1,2}|UINT\s?[0-9]|FP\s?[0-9]{1,2}|BF\s?16|TF\s?32|NF4|MXFP4|W[48]A(?:8|16))\b", re.I)


def precision_in_source(token: str, source_text: str) -> bool:
    """True when a precision token appears in the source as a whole token (INT8 must not match PRINT8)."""
    chunks = re.findall(r"[A-Za-z]+|[0-9]+", str(token or ""))
    if not chunks:
        return False
    pattern = r"(?<![A-Za-z0-9])" + r"\s?".join(re.escape(c) for c in chunks) + r"(?![A-Za-z0-9])"
    return bool(re.search(pattern, str(source_text or ""), re.I))





SOFTWARE_ALIASES = [  # most specific first; one table used by the cleaner AND the source guard
    ("OpenVINO Model Server", r"\bopenvino\s+model\s+server\b|\bovms\b"),
    ("OpenVINO GenAI", r"\bopenvino\s+genai\b"),
    ("OpenVINO", r"\bopenvino\b"),
    ("Intel Extension for PyTorch (IPEX)", r"\bipex\b|\bintel extension for pytorch\b"),
    ("Intel Extension for Transformers", r"\bintel extension for transformers\b"),
    ("Optimum Intel", r"\boptimum[- ]intel\b"),
    ("Intel Neural Compressor", r"\bintel neural compressor\b|\bneural compressor\b"),
    ("NNCF", r"\bnncf\b|\bneural network compression framework\b"),
    ("DL Streamer", r"\bdl streamer\b|\bdeep learning streamer\b"),
    ("oneDNN", r"\bonednn\b|\bone\s+dnn\b"),
    ("oneAPI", r"\boneapi\b|\bone\s+api\b"),
    ("Intel MKL", r"\bintel mkl\b|\bmath kernel library\b|\bonemkl\b|\bmkl\b"),
    ("LLM-Scaler", r"\bllm[ -]scaler\b"),
]


def software_items(value, source_text=None):
    """Map each listed item to a recognised Intel software name. With source_text, the name must also be in the source."""
    low = str(source_text).casefold() if source_text is not None else None
    items = []
    for part in re.split(r"[,;\n]", str(value or "")):
        p = _bullet(part)
        if not p:
            continue
        for name, pattern in SOFTWARE_ALIASES:
            if re.search(pattern, p, re.I) and (low is None or re.search(pattern, low, re.I)):
                items.append(name)
                break
    return _dedupe(items)


def _clean_software(v):
    """Keep recognised Intel software products; drop non-Intel tools and Intel hardware."""
    return ", ".join(software_items(v))


def _clean_hardware(v):
    """Keep Intel hardware references and remove proposal/status wording."""
    keep = []
    for ln in _lines(v):
        item = _bullet(ln)
        if not INTEL_HW_WORDS.search(item):
            continue
        item = re.sub(r"\s*[-–—:]\s*(proposed|preferred|under evaluation|for evaluation|candidate|new proposal)\b.*$", "", item, flags=re.I)
        item = re.sub(r"\s*\((proposed|preferred|under evaluation|for evaluation|candidate)\)", "", item, flags=re.I)
        keep.append(item.strip())
    return "\n".join(_dedupe(keep))


def _clean_precision(v):
    """Extract and normalize supported model precision formats."""
    found = [re.sub(r"\s+", "", m.group(1)).upper() for m in PRECISION.finditer(v)]
    return ", ".join(_dedupe(found))


def _clean_bu(v):
    """Accept only explicit BU labels: Cloud, Edge, or Cloud, Edge."""
    low = re.sub(r"\s+", " ", str(v or "").strip().casefold())
    cloud = bool(re.search(r"\bcloud\b", low))
    edge = bool(re.search(r"\bedge\b", low))
    if cloud and edge:
        return "Cloud, Edge"
    if cloud:
        return "Cloud"
    if edge:
        return "Edge"
    return ""


_SHARE_VERBS = r"(?:shar(?:e|ed|ing)|provid(?:e|ed|ing)|send|sent|deliver(?:ed)?|suppl(?:y|ied)|packag(?:e|ed|ing)|hand(?:ed)? over|made available|make available|upload(?:ed)?)"
_HW_VERBS = r"(?:provid(?:e|ed|ing)|provision(?:ed|ing)?|allocat(?:e|ed|ing)|arrang(?:e|ed|ing)|made available|make available|giv(?:e|en|ing) access|access to)"


def _dependency_phrase_labels(low: str):
    """Approved dependency labels from free-text phrasing (verb before or after the object, active or passive)."""
    labels = []
    if (re.search(r"\bscripts?\b", low) and re.search(r"benchmark|inference|evaluation|client|customer|test", low)
            and (re.search(r"\bscripts?\b.{0,60}\b" + _SHARE_VERBS + r"\b", low) or re.search(r"\b" + _SHARE_VERBS + r"\b.{0,60}\bscripts?\b", low))):
        labels.append("Availability of client benchmarks/client scripts")
    hw = r"(?:hardware|servers?|(?<!virtual )machines?|nodes?|gpus?)"
    if re.search(r"\b" + _HW_VERBS + r"\b.{0,40}\b" + hw + r"\b", low) or re.search(r"\b" + hw + r"\b.{0,40}\b(?:provided|made available|allocated|arranged)\b", low):
        labels.append("Hardware availability")
    if re.search(r"\b(?:need|needs|needed|require|requires|required)\b.{0,30}\b" + hw + r"\b.{0,25}\bfrom (?:intel|you|your team)\b", low):
        labels.append("Hardware availability")
    vm = r"(?:vms?|virtual machines?)"
    if re.search(r"\b" + _HW_VERBS + r"\b.{0,40}\b" + vm + r"\b", low) or re.search(r"\b" + vm + r"\b.{0,40}\b(?:provided|made available|allocated|arranged|shared)\b", low):
        labels.append("Virtual machine availability")
    return labels


def _clean_dependencies(v):
    """Normalize only explicitly stated approved dependency/ownership labels."""
    out = []
    lines = [_bullet(ln) for ln in _lines(v)] or [str(v or "").strip()]
    canonical_labels = {
        "hardware availability": "Hardware availability",
        "virtual machine availability": "Virtual machine availability",
        "availability of client benchmarks/client scripts": "Availability of client benchmarks/client scripts",
        "self-optimization (customer-led)": "Self-optimization (customer-led)",
        "co-development optimization": "Co-development optimization",
        "tse-led optimization": "TSE-led optimization",
    }
    for txt in lines:
        low = txt.casefold().strip()
        if not low:
            continue
        if low in canonical_labels:
            out.append(canonical_labels[low])
            continue

        # Negated or merely hypothetical statements are not dependencies.
        if re.search(r"\b(not required|not needed|no need|not necessary|not available|"
                     r"not providing|ruled out|rejected|rather than|instead of)\b", low):
            continue
        if re.search(r"\b(could|might|may|possible|possibly|option|consider|hypothetical)\b", low):
            continue

        # Engagement ownership must be explicit.
        if re.search(r"\b(?:tse|intel)(?:[- ]led| led)\s+(?:optimization|optimisation)\b", low):
            out.append("TSE-led optimization")
        if re.search(r"\b(?:self|customer|client|isv)[- ]led\s+(?:optimization|optimisation)\b", low):
            out.append("Self-optimization (customer-led)")
        if re.search(r"\b(?:co-development|co-develop(?:ment)?|joint development|jointly develop)\b", low):
            out.append("Co-development optimization")

        # Client scripts: require an explicit provision/sharing requirement.
        has_script = bool(re.search(r"\b(?:benchmark|evaluation|inference|client|customer)?\s*scripts?\b", low))
        asks_for_script = bool(re.search(
            r"\b(?:must|needs? to|required to|is required to|please|should)\s+(?:provide|share|send|deliver|supply)\b|"
            r"\b(?:provide|share|send|deliver|supply|make available)\b.{0,55}\b(?:benchmark|evaluation|inference|client|customer)?\s*scripts?\b|"
            r"\bavailability of (?:the )?(?:(?:client|customer)\s+)?(?:(?:benchmark|benchmarks|evaluation|inference)\s+)?(?:/\s*)?(?:(?:client|customer)\s+)?scripts?\b",
            low
        ))
        if has_script and asks_for_script:
            out.append("Availability of client benchmarks/client scripts")

        # Hardware: recognize both common word orders and explicit access/provision.
        hardware_required = bool(re.search(
            r"\b(?:hardware availability|availability of (?:the )?hardware|"
            r"hardware (?:is )?(?:required|must be available|needs? to be available)|"
            r"(?:must|needs? to|required to) (?:provide|make available) (?:the )?hardware|"
            r"(?:access to|availability of) (?:the )?(?:server|servers|machine|machines|system|systems))\b",
            low
        ))
        if hardware_required:
            out.append("Hardware availability")

        # VM: likewise recognize both word orders.
        vm_required = bool(re.search(
            r"\b(?:vm availability|virtual machine availability|availability of (?:a )?(?:vm|virtual machine)|"
            r"access to (?:a )?(?:vm|virtual machine)|(?:must|needs? to|required to) (?:provide|make available) (?:a )?(?:vm|virtual machine)|"
            r"(?:vm|virtual machine) (?:is )?(?:required|must be available))\b",
            low
        ))
        if vm_required:
            out.append("Virtual machine availability")

        out.extend(_dependency_phrase_labels(low))

    order = ["Hardware availability", "Virtual machine availability", "Availability of client benchmarks/client scripts",
             "Self-optimization (customer-led)", "Co-development optimization", "TSE-led optimization"]
    return sorted(_dedupe(out), key=lambda x: order.index(x) if x in order else 99)





def _clean_crm_contact(v):
    """Validate a complete Salesforce ID or record URL returned by the CRM extractor."""
    text = str(v or "").strip()
    # Prefer a Salesforce record URL when the model returns one with explanatory text.
    url_match = re.search(r"https?://[^\s<>\"']+", text, re.I)
    if url_match:
        url = url_match.group(0).rstrip(".,;)")
        id_match = re.search(r"(?:/|%2F)([A-Za-z0-9]{15}(?:[A-Za-z0-9]{3})?)(?:[/?#]|$)", url, re.I)
        if id_match:
            return url
    # Extract only a standalone 15/18-character token from the LLM's CRM field.
    # The CRM prompt is responsible for establishing that it is a Salesforce ID.
    ids = re.findall(r"(?<![A-Za-z0-9])([A-Za-z0-9]{18}|[A-Za-z0-9]{15})(?![A-Za-z0-9])", text)
    return ids[0] if ids else ""

CLEANERS = {
    "intel_software_stack": _clean_software,
    "intel_target_hardware": _clean_hardware,
    "model_optimizations": _clean_precision,
    "bu": _clean_bu,
    "crm_contact": _clean_crm_contact,
    "dependencies": _clean_dependencies,
    "ai_workload": lambda v: _clean_ai_workload(v),   # defined further down
}
COMMA_FIELDS = {"intel_contact", "isv_contact", "models"}
LIST_FIELDS = {"use_case", "performance_metrics", "success_criteria", "dependencies", "intel_target_hardware"}


def clean_value(key: str, value) -> str:
    """Clean one extracted field immediately after its source-specific LLM response."""
    v = "\n".join(str(x) for x in value) if isinstance(value, (list, tuple)) else str(value or "")
    v = v.replace("\r", "").strip()
    v = re.sub(r"^```.*?\n|```$", "", v).strip()
    if v.casefold() in EMPTY_WORDS or re.fullmatch(r"(?:n/?a|not (?:provided|mentioned|specified|stated))\b.{0,40}", v, re.I):
        return ""
    if key in CLEANERS:
        cleaned = CLEANERS[key](v)
        if key == "intel_target_hardware":
            # Only capitalize the first character of each hardware item; preserve SKU/codename spelling.
            return "\n".join((line[0].upper() + line[1:]) if line else line for line in _lines(cleaned))
        return cleaned
    if key in ("company_name", "product_name"):
        return " ".join(v.split())
    if key == "os":
        # Only capitalize the first character; do not title-case product names or versions.
        return "\n".join((line[0].upper() + line[1:]) if line else line for line in _lines(v))
    if key in COMMA_FIELDS:
        items = []
        for part in re.split(r"[,;\n]", v):
            item = _bullet(part).strip()
            if item:
                item = item[0].upper() + item[1:]
                items.append(item)
        return ", ".join(_dedupe(items))
    if key in LIST_FIELDS:
        ls = _dedupe([_bullet(ln) for ln in _lines(v)])
        if key == "use_case" and len(ls) > 3:
            # Group related extracted actions rather than allowing the template box to overflow.
            group_size = (len(ls) + 2) // 3
            grouped = ["; ".join(ls[i:i + group_size]) for i in range(0, len(ls), group_size)]
            ls = grouped[:3]
        if len(ls) > 1:
            return "\n".join(f"- {x[0].upper() + x[1:] if x else x}" for x in ls)
        return ls[0] if ls else ""
    return v

# ------------------------------------------------------------------ explicit BU detection
_BU_VAL = r"(cloud\s*(?:,|and|&)\s*edge|edge\s*(?:,|and|&)\s*cloud|cloud|edge)"
_BU_PATTERNS = [
    re.compile(r"\b(?:intel\s+)?(?:business\s+unit|BU)\s*(?:is|:|=|under|->|-)\s*" + _BU_VAL + r"\b(?!\s*/\s*(?:cloud|edge)\b)", re.I),
    re.compile(r"\b(?:aligned|assigned)\b.{0,50}?\b" + _BU_VAL + r"\s+(?:BU|business\s+unit)\b", re.I),
    re.compile(r"\b" + _BU_VAL + r"\s+(?:BU|business\s+unit)\b", re.I),
]
# A "business unit" that belongs to the customer or a cloud vendor is not an Intel BU.
_OTHER_ORG_LEFT = re.compile(r"(?:customer|client|their|isv|partner|company|vendor|aws|azure|amazon|google|microsoft|oracle)\W{0,3}(?:s\W{0,2})?$", re.I)


def explicit_bu(text: str):
    """Return (value, note). value is Cloud / Edge / 'Cloud, Edge' only for an explicit BU assignment in this text."""
    t = re.sub(r"\s+", " ", str(text or ""))
    found = []
    for pat in _BU_PATTERNS:
        for m in pat.finditer(t):
            if _OTHER_ORG_LEFT.search(t[max(0, m.start() - 25):m.start()]):
                continue
            v = (m.group(m.lastindex) if m.lastindex else m.group(0)).casefold()
            c, e = "cloud" in v, "edge" in v
            found.append("Cloud, Edge" if c and e else ("Cloud" if c else "Edge"))
    distinct = list(dict.fromkeys(found))
    if not distinct:
        return "", ""
    if len(distinct) > 1:
        return "", "conflicting BU statements in this source: " + " / ".join(distinct)
    return distinct[0], "explicit Intel BU assignment found by Python"


# ------------------------------------------------------------------ source-grounding helpers (need the source text)
def _tokens(s):
    return re.sub(r"[^0-9a-z]+", " ", str(s or "").casefold()).split()


def product_name_supported(value: str, source_text: str):
    """(ok, reason). A product must be a short NAME present in the source; spacing/punctuation differences are tolerated."""
    vt = _tokens(value)
    if not vt:
        return False, "empty"
    if len(str(value).split()) > 6:
        return False, "looks like a description, not a name"
    st = _tokens(source_text)
    n = len(vt)
    if any(st[i:i + n] == vt for i in range(len(st) - n + 1)):
        return True, ""
    compact = "".join(vt)
    if n <= 4 and len(compact) >= 4:
        for w in range(1, 5):
            if any("".join(st[i:i + w]) == compact for i in range(len(st) - w + 1)):
                return True, ""
    return False, "name not present in this source"


def split_people(value: str):
    """Split a contact list on , ; newline but not inside parentheses."""
    out, depth, cur = [], 0, ""
    for ch in str(value or ""):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch in ",;\n" and depth == 0:
            if cur.strip():
                out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def guard_contacts(value: str, source_text: str, intel: bool):
    """Keep only people whose name is in the source; drop roles not in the source. Returns (value, actions)."""
    actions = []
    if not value:
        return "", actions
    low = re.sub(r"\s+", " ", source_text.casefold())
    src_tokens = set(_tokens(source_text))
    src_tokens |= {t[:-1] for t in src_tokens if len(t) > 4 and t.endswith("x")}   # Intel directory style: "RajeevX" -> "rajeev"
    if intel and "intel" not in low:
        return "", ["Removed Intel contacts: the word Intel does not appear in this source"]
    kept = []
    for person in split_people(value):
        name = re.sub(r"\s*\(.*$", "", person).strip(" -")
        nt = _tokens(name)
        if not nt or not all(t in src_tokens for t in nt):
            actions.append(f"Removed contact not found in this source: {name or person}")
            continue

        def keep_role(m):
            role = re.sub(r"\s+", " ", m.group(1).casefold()).strip()
            return m.group(0) if role and role in low else ""
        cleaned = re.sub(r"\s*\(([^()]*)\)", keep_role, person).strip()
        if cleaned != person:
            actions.append(f"Removed role/designation not stated in this source for {name}")
        kept.append(cleaned)
    return ", ".join(_dedupe(kept)), actions


WORKLOAD_CUES = {
    "LLM": r"\bLLMs?\b|language model|\bllama|qwen|gemma|mistral|\bgpt|chat|assistant|copilot|prompt|text generation|generat|summari[sz]|question answering|\bRAG\b|retrieval[- ]augmented|\btokens?\b",
    "NLP": r"\bNLP\b|natural language|\btext\b|language|\bBERT|sentence|document|transcri|speech|sentiment|intent|entity|embedding|semantic|translation|classification|summari[sz]",
    "GenAI": r"generative|\bgen\s?ai\b|\bgenai\b|diffusion|text[- ]to[- ]|generat|synthes|\bLLM|language model",
    "CV": r"computer vision|\bCV\b|\bimages?\b|\bvideo|\bcamera|\bOCR\b|segmentation|object detection|\bFPS\b|\bYOLO|ResNet|pixel|frames per second|face recognition",
    "VLM": r"\bVLM\b|vision[- ]language|visual[- ]language|multi-?modal|image[- ]text|\bLLaVA|Qwen-?VL|PaliGemma|\bCLIP\b|\bBLIP\b|Florence|vision llm",
    "GNN": r"\bGNN\b|graph neural|graph network|\bTGN\b|temporal graph|graph model",
}


def guard_workload(value: str, source_text: str):
    """Drop CV / VLM / GNN when the source contains no supporting cue. Returns (value, actions)."""
    actions, kept = [], []
    for item in [x.strip() for x in str(value or "").split(",") if x.strip()]:
        cue = WORKLOAD_CUES.get(item)
        if cue and not re.search(cue, source_text, re.I):
            actions.append(f"Removed {item}: no supporting wording in this source")
            continue
        kept.append(item)
    return ", ".join(kept), actions


DEPENDENCY_ANCHORS = {
    "Hardware availability": r"hardware|\bservers?\b|bare[- ]metal|\bnodes?\b|\bmachines?\b|\bgpus?\b|physical machine|\bdevices?\b",
    "Virtual machine availability": r"\bVMs?\b|virtual machine",
    "Availability of client benchmarks/client scripts": r"script|benchmark",
    "Self-optimization (customer-led)": r"self[- ]optimi|customer[- ]led|client[- ]led|isv[- ]led|their own optimi|optimi[sz]e (?:it|this|the (?:model|product|solution)) themselves|in-house|\bourselves\b|\bthemselves\b|on (?:our|their) own",
    "Co-development optimization": r"co-?develop|joint(?:ly)? develop|co-?optimi|co-?led|jointly|\btogether\b|\bcollaborat",
    "TSE-led optimization": r"\bTSE\b|technical solutions? engineer|intel[^.]{0,60}(?:(?:lead|own|drive|perform)[^.]{0,40}optimi|\btun(?:e|es|ed|ing)\b|\boptimi[sz](?:e|es|ed|ing)\b)",
}


def guard_dependencies(items, source_text: str):
    """Each approved dependency label needs a lexical anchor in the source. Returns (list, actions)."""
    kept, actions = [], []
    for it in items:
        cue = DEPENDENCY_ANCHORS.get(it)
        if cue and not re.search(cue, source_text, re.I):
            actions.append(f"Removed dependency '{it}': no supporting wording in this source")
            continue
        kept.append(it)
    return kept, actions


# ------------------------------------------------------------------ Performance Metrics <-> Success Criteria
# Performance Metrics are the NAMES of the measures that appear in Success Criteria. Success Criteria holds the targets.
_LAT = re.compile(r"(?:\b(p\s?(?:50|75|90|95|99|99\.9))\b[\s-]*)?\b(latency|response time)\b", re.I)
_PCT = re.compile(r"\bp\s?(50|75|90|95|99|99\.9)\b", re.I)
_TIME_UNIT = re.compile(r"^\W{0,6}[<>=≤≥~]*\s*\d[\d.,]*\s*(?:ms|msec|milliseconds?|s|sec|seconds?)\b", re.I)
METRIC_LEXICON = [
    ("TTFT", r"\bttft\b|time[- ]to[- ]first[- ]token"),
    ("TPOT", r"\btpot\b|time[- ]per[- ]output[- ]token|inter[- ]token latency"),
    ("Tokens per second", r"tokens?\s*(?:/|per)\s*(?:s|sec|second)\b|\btps\b"),
    ("FPS", r"\bfps\b|frames?\s*(?:/|per)\s*(?:s|sec|second)\b"),
    ("Requests per second", r"\bqps\b|\brps\b|(?:queries|requests)\s*(?:/|per)\s*(?:s|sec|second)\b"),
    ("Throughput", r"\bthroughput\b"),
    ("Accuracy", r"\baccuracy\b"),
    ("Recall", r"\brecall\b"),
    ("F1 score", r"\bf1(?:[- ]score)?\b"),
    ("mAP", r"\bmap(?:@[\d.:]+)?\b"),
    ("AUC", r"\bauc\b"),
    ("Perplexity", r"\bperplexity\b"),
    ("Memory", r"\bmemory\b|\bvram\b|\bmemory footprint\b"),
    ("Power", r"\bpower (?:consumption|usage|draw)\b|\bwatts?\b|\benergy\b"),
    ("Cost", r"\bcost\b|\btco\b"),
    ("Utilization", r"\b(?:cpu|gpu|npu|hardware)?\s*utili[sz]ation\b"),
    ("Load time", r"(?:startup|start-up|load(?:ing)?|cold[- ]start)\s+time"),
    ("Speedup", r"\bspeed[- ]?up\b|\b\d+(?:\.\d+)?\s?x\s+(?:faster|speed)"),
    ("Concurrency", r"(?:support|handle|serve|sustain|scale to|up to)\s+(?:at least\s+)?\d[\d,]*\s+(?:concurrent|simultaneous)|\bconcurrency\s*(?:of|>=|<=|target)"),
]


def metrics_from_text(text: str):
    """Ordered, de-duplicated metric NAMES found in a text (targets, numbers and conditions are not returned)."""
    t = str(text or "")
    hits = []  # (position, name)
    covered = []
    for m in _LAT.finditer(t):
        pct = re.sub(r"\s+", "", m.group(1) or "").lower()
        word = m.group(2).casefold()
        name = (f"{pct} " if pct else "") + ("latency" if word == "latency" else "response time")
        hits.append((m.start(), name if pct else name.capitalize()))
        covered.append((m.start(), m.end()))
    for m in _PCT.finditer(t):  # percentile without the word latency, followed by a time value (e.g. "p95 < 80 ms")
        if any(a <= m.start() < b for a, b in covered):
            continue
        if _TIME_UNIT.match(t[m.end():m.end() + 30]):
            # "Latency at p95 < 100 ms" is ONE metric (p95 latency): drop the plain "Latency" hit just before it
            hits = [h for h in hits if not (h[1] == "Latency" and 0 <= m.start() - h[0] <= 20)]
            hits.append((m.start(), re.sub(r"\s+", "", m.group(0)).lower() + " latency"))
    for name, pat in METRIC_LEXICON:
        for m in re.finditer(pat, t, re.I):
            hits.append((m.start(), name))
            break
    if re.search(r"\brecall\b", t, re.I) and re.search(r"\bprecision\b", t, re.I) and not re.search(r"\b(?:int|fp|bf)\s?\d", t, re.I):
        hits.append((t.casefold().find("precision"), "Precision"))
    out, seen = [], set()
    for _, name in sorted(hits, key=lambda x: x[0]):
        if name.casefold() not in seen:
            seen.add(name.casefold())
            out.append(name)
    return out


def metrics_from_success_criteria(success_criteria: str):
    return metrics_from_text(success_criteria)


def _fmt_list(items):
    items = list(items)
    return "\n".join(f"- {x}" for x in items) if len(items) > 1 else (items[0] if items else "")


def _clean_metric_names(v):
    """Names only: a line that contains a target (digits / comparison operators) is reduced to its metric name(s)."""
    names = []
    for ln in _lines(v):
        item = _bullet(ln)
        if re.search(r"[<>=≤≥]|\d", item):
            derived = metrics_from_text(item)
            if derived:
                names.extend(derived)
                continue
            item = re.split(r"\s*(?:[<>=≤≥:]|\bat\b|\bof\b|\d)", item, 1)[0].strip()
        if item:
            names.extend(metrics_from_text(item) or [item])
    return _fmt_list(_dedupe(names))


def align_metrics(success_criteria: str, metrics_value: str):
    """Make Performance Metrics = the metric names that appear in Success Criteria. Returns (value, actions).

    With no Success Criteria the model's metric names are kept (names only).
    """
    sc = str(success_criteria or "").strip()
    current = _lines(metrics_value)
    current = [_bullet(x) for x in current]
    if not sc:
        return _fmt_list(current), []
    actions = []
    derived = metrics_from_success_criteria(sc)
    sc_norm = " ".join(_tokens(sc))
    final = list(derived)
    for item in current:
        canon = metrics_from_text(item) or [item]
        for c in canon:
            if c.casefold() in {d.casefold() for d in final}:
                continue
            if c.casefold() in ("latency", "response time") and any(d.casefold().endswith(("latency", "response time")) for d in final):
                continue   # generic latency is covered by a percentile latency from Success Criteria
            if " ".join(_tokens(c)) and " ".join(_tokens(c)) in sc_norm:
                final.append(c)
            else:
                actions.append(f"Removed metric '{c}': it does not appear in Success Criteria")
    added = [d for d in derived if d.casefold() not in {c.casefold() for it in current for c in (metrics_from_text(it) or [it])}]
    if added:
        actions.append("Added from Success Criteria: " + ", ".join(added))
    return _fmt_list(_dedupe(final)), actions


def metrics_consistency(success_criteria: str, metrics_value: str):
    """(ok, expected_names, missing, extra) for the review screen."""
    expected = metrics_from_success_criteria(success_criteria)
    have = [_bullet(x) for x in _lines(metrics_value)]
    ek = {e.casefold() for e in expected}
    hk = {h.casefold() for h in have}
    missing = [e for e in expected if e.casefold() not in hk]
    extra = [h for h in have if h.casefold() not in ek and " ".join(_tokens(h)) not in " ".join(_tokens(success_criteria))]
    return (not missing and not extra if str(success_criteria or "").strip() else True), expected, missing, extra


CLEANERS["performance_metrics"] = _clean_metric_names
LIST_FIELDS.discard("performance_metrics")

# ------------------------------------------------------------------ approved defaults (recommendations, never source facts)
CLIENT_HW = re.compile(r"ai\s*pc|core\s*ultra|client|laptop|local\s*pc|\bpc\b|edge\s*device|npu|igpu|panther|lunar\s*lake|meteor\s*lake|arrow\s*lake", re.I)
DISCRETE_HW = re.compile(r"\barc\b|battlemage|\bb(?:50|60|70|580|570)\b|gaudi|discrete|dedicated.{0,30}(?:accelerator|gpu)|(?:accelerator|gpu).{0,30}dedicated|data\s*center\s*gpu|\bmax\s*series", re.I)
XEON_HW = re.compile(r"xeon|granite|sapphire|emerald|\bgnr\b|\bspr\b|\bemr\b", re.I)
NON_INTEL_HW = re.compile(r"nvidia|\bamd\b|\b[ahb][1-9]00\b|\bl40s?\b|\bmi\d{2,3}", re.I)


def _default(value, reason):
    return {"value": value, "reason": reason, "origin": "python_default", "source_confirmed": False,
            "label": "Python recommendation (not stated in any source)"}


def derive_defaults(ctx: dict) -> dict:
    """Approved conditional defaults for Model Optimizations and Intel Software Stack only.

    Uses the selected/validated field values (ai_workload, intel_target_hardware, models) only.
    BU and Dependencies never get defaults.
    """
    out = {}
    wl = ctx.get("ai_workload", "") or ""
    hw = NON_INTEL_HW.sub(" ", ctx.get("intel_target_hardware", "") or "")
    models = ctx.get("models", "") or ""
    xeon = bool(XEON_HW.search(hw))
    if not (ctx.get("model_optimizations") or "").strip():
        is_cv = bool(re.search(r"\bCV\b|computer vision", wl, re.I))
        big = bool(re.search(r"very\s+large\s+model", models, re.I))
        if is_cv:
            out["model_optimizations"] = _default("INT4, INT8, FP16, FP32", "Default rule: CV workload")
        elif big or xeon:
            out["model_optimizations"] = _default("INT4, INT8", "Default rule: " + ("very large model" if big else "Intel Xeon target hardware"))
        elif re.search(r"\bLLM\b", wl, re.I):
            out["model_optimizations"] = _default("INT8, FP16, FP32", "Default rule: standard LLM workload")
    if not (ctx.get("intel_software_stack") or "").strip() and hw.strip():
        if xeon and DISCRETE_HW.search(hw):
            out["intel_software_stack"] = _default("LLM-Scaler", "Default rule: Xeon target + dedicated/discrete accelerator in the target hardware")
        elif CLIENT_HW.search(hw):
            out["intel_software_stack"] = _default("OpenVINO", "Default rule: AI PC / client / local edge target hardware")
    return out


# ------------------------------------------------------------------ CRM scan, AI workload normaliser, BU fallback
_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])"
    r"([A-Za-z0-9]{15}(?:[A-Za-z0-9]{3})?)(?![A-Za-z0-9])"
)
_SFDC_URL_RE = re.compile(
    r"https?://(?:[A-Za-z0-9-]+\.)*(?:salesforce\.com|force\.com)(?::\d+)?"
    r"(?:/[^\s\"'<>]*)?(?:\?[^\s\"'<>]*)?",
    re.I,
)
_SFDC_URL_ID_RE = re.compile(
    r"(?:^|/)([A-Za-z0-9]{18}|[A-Za-z0-9]{15})(?=$|[/?#&])"
    r"|[?&](?:id|recordId|record_id)=([A-Za-z0-9]{18}|[A-Za-z0-9]{15})(?=$|[&#])",
    re.I,
)
_CRM_LABEL_RE = re.compile(
    r"(?ix)(?:"
    r"\b(?:crm|salesforce|sfdc)\b"
    r"(?:\s+(?:contact|account|opportunity|record))?"
    r"(?:\s+(?:record\s+)?id)?"
    r"|"
    r"\b(?:contact|account|opportunity|record)\s+id"
    r"(?:\s*\(\s*(?:crm|salesforce|sfdc)\s*\))?"
    r"|"
    r"\b(?:contact|account|opportunity)\b"
    r")"
)
_NON_CRM_CONTEXT_RE = re.compile(
    r"(?i)\b(?:meeting|calendar|ticket|incident|case\s+number|phone|telephone|"
    r"tracking|support\s+request|jira|task)\b"
)


def _trim_salesforce_url(value: str) -> str:
    return str(value or "").rstrip(".,;:!?)]}>")


def _salesforce_urls(text: str):
    """Exact salesforce.com / force.com URLs containing a complete record ID."""
    found = []
    for match in _SFDC_URL_RE.finditer(str(text or "")):
        url = _trim_salesforce_url(match.group(0))
        if _SFDC_URL_ID_RE.search(url) and url not in found:
            found.append(url)
    return found


def _ids_from_salesforce_urls(text: str):
    found = []
    for url in _salesforce_urls(text):
        match = _SFDC_URL_ID_RE.search(url)
        if match:
            token = match.group(1) or match.group(2)
            if token and token not in found:
                found.append(token)
    return found


def _labelled_crm_ids(text: str):
    """Find exact complete IDs tied to a Salesforce/CRM or Salesforce object label."""
    lines = str(text or "").splitlines()
    found = []
    for index, line in enumerate(lines):
        for label in _CRM_LABEL_RE.finditer(line):
            # Object names inside arbitrary URLs (for example /Contact/<id>)
            # are not independent Salesforce record labels.
            if re.search(r"https?://\S*$", line[:label.start()], re.I):
                continue
            segment = line[label.end():]
            if not segment.strip(" :\t=-#"):
                if index + 1 < len(lines):
                    segment += " " + lines[index + 1]
            # Do not let a sentence after the labelled value contribute unrelated IDs.
            segment = re.split(r"[;.!?](?:\s|$)", segment, maxsplit=1)[0]
            # IDs inside arbitrary URLs are not Salesforce IDs; valid Salesforce
            # URLs are added separately by _ids_from_salesforce_urls().
            segment = re.sub(r"https?://[^\s]+", " ", segment, flags=re.I)
            for match in _ID_RE.finditer(segment):
                # "CRM discussion about meeting ID ..." is not evidence that the
                # meeting identifier belongs to Salesforce.
                prefix = segment[:match.start()]
                if _NON_CRM_CONTEXT_RE.search(prefix):
                    continue
                token = match.group(1)
                if token not in found:
                    found.append(token)
    for token in _ids_from_salesforce_urls(text):
        if token not in found:
            found.append(token)
    return found


def _bare_user_prompt_ids(text: str):
    """Unlabelled complete IDs are allowed in the User Prompt only."""
    found = []
    for line in str(text or "").splitlines():
        if _NON_CRM_CONTEXT_RE.search(line):
            continue
        for match in _ID_RE.finditer(line):
            token = match.group(1)
            if token not in found:
                found.append(token)
    return found


# CRM fallback scanner runs after model extraction and validation.
def scan_crm(text: str, allow_bare: bool = False) -> str:
    """Python fallback for exact Salesforce URLs and labelled 15/18-character IDs.

    Accepts all Salesforce object types. When multiple labelled IDs exist, Contact
    remains the preferred fallback candidate. Bare IDs are accepted only for the
    User Prompt exception.
    """
    source = str(text or "")
    urls = _salesforce_urls(source)
    if urls:
        for url in urls:
            match = _SFDC_URL_ID_RE.search(url)
            token = (match.group(1) or match.group(2)) if match else ""
            if token and token.startswith("003"):
                return url
        return urls[0]
    found = _labelled_crm_ids(source)
    if found:
        return next((token for token in found if token.startswith("003")), found[0])
    if allow_bare:
        bare = _bare_user_prompt_ids(source)
        if bare:
            return bare[0]
    return ""


_WORKLOAD_PATTERNS = [  # order matters; VLM suppresses CV/NLP/LLM for the same phrase
    ("VLM", r"\bVLMs?\b|vision[- ]language|visual[- ]language|multi-?modal|image[- ]text|vision llm"),
    ("GNN", r"\bGNNs?\b|graph neural|graph network|\bTGN\b|temporal graph"),
    ("GenAI", r"generative\s*ai|\bgen\s?ai\b|\bgenai\b|image generation|text[- ]to[- ]image|diffusion|speech synthesis|content generation"),
    ("CV", r"^\s*vision\s*$|computer[- ]?vision|\bCV\b|image (?:classification|recognition|processing|segmentation|analysis)|object detection|video (?:analytics|analysis|understanding)|\bOCR\b|face recognition|visual inspection"),
    ("LLM", r"\bLLMs?\b|large language model|text generation|chat ?bot|conversational|question answering|\bRAG\b|retrieval[- ]augmented"),
    ("NLP", r"natural language|\bNLP\b|text (?:classification|understanding|analysis|mining|embeddings?)|sentiment|named entity|semantic search|document classification"),
]


def _clean_ai_workload(v):
    """Map natural phrasings to the six allowed workload categories; anything else (model names etc.) is dropped."""
    items = []
    flat = v if isinstance(v, (list, tuple)) else [v]
    for chunk in flat:
        for part in re.split(r"[,;\n/&]|\band\b|\+", str(chunk or "")):
            part = _bullet(part)
            if not part:
                continue
            cats = [c for c, pat in _WORKLOAD_PATTERNS if re.search(pat, part, re.I)]
            if "VLM" in cats:
                cats = [c for c in cats if c not in ("CV", "NLP", "LLM")]
            items.extend(cats)
    return ", ".join(_dedupe(items))   # keep the order in which the model listed them


CLEANERS["ai_workload"] = _clean_ai_workload

_CLOUD_SIG = re.compile(r"\b(?:aws|amazon web services|azure|gcp|google cloud|oci|oracle cloud|ibm cloud|alibaba cloud|cloud(?:[- ]based)?|saas|csp)\b", re.I)
_EDGE_SIG = re.compile(r"\b(?:edge|on[- ]?prem(?:ise|ises)?|on[- ]site|mobile|laptops?|pcs?|devices?|embedded|gateway|factory|industrial)\b", re.I)
_DEPLOY_LINE = re.compile(r"deploy|host|on[- ]?prem|premise|\bcsp\b|cloud|edge|infrastructure|runs? on", re.I)


_OPTIONAL_CLAUSE = re.compile(r"\boption(?:al|s)?\b|\balternative\b|\bcan be\b|\bcould\b|\bpossible\b|\bsupported\b|\bplanned\b|\bfuture\b|\broadmap\b", re.I)


def infer_bu_from_deployment(text: str):
    """Fallback for FORM answers only: read where the solution runs. Returns (value, note); '' when unsure.

    Looks at the answer part of deployment-related lines. A negative answer ("No ...") is skipped, and clauses that
    describe an optional / alternative / supported-but-not-primary deployment are ignored.
    """
    cloud = edge = False
    for line in str(text or "").splitlines():
        if not _DEPLOY_LINE.search(line):
            continue
        ans = line.rsplit("?", 1)[1] if "?" in line else (line.split(":", 1)[1] if ":" in line else line)
        ans = ans.strip()
        if re.match(r"(?i)^(no|n/?a|none|not)\b", ans):
            continue
        for clause in re.split(r"(?<=[.;])\s+", ans):
            clause = clause.strip()
            if not clause or _OPTIONAL_CLAUSE.search(clause):
                continue
            # Negative statements describe what is NOT deployed; do not infer a BU
            # from "no cloud", "not on-prem", etc.
            if re.match(r"(?i)^(?:no|not|never|without|none|n/?a)\b", clause):
                continue
            cloud_hit = bool(_CLOUD_SIG.search(clause))
            edge_hit = bool(_EDGE_SIG.search(clause))
            if re.search(r"(?i)\b(?:no|not|never|without)\b.{0,35}\b(?:cloud|aws|azure|gcp|oci|saas)\b", clause):
                cloud_hit = False
            if re.search(r"(?i)\b(?:no|not|never|without)\b.{0,35}\b(?:edge|on[- ]?prem|on[- ]?site|factory|industrial)\b", clause):
                edge_hit = False
            cloud = cloud or cloud_hit
            edge = edge or edge_hit
    if cloud and edge:
        return "Cloud, Edge", "Python deployment inference from the form answers (primary cloud and edge/on-prem signals)"
    if cloud:
        return "Cloud", "Python deployment inference from the form answers (primary cloud signals)"
    if edge:
        return "Edge", "Python deployment inference from the form answers (primary edge/on-prem signals)"
    return "", ""


# ------------------------------------------------------------------ deterministic handling of explicitly labelled statements
_CONTACT_LABEL = re.compile(r"(?:^|[.;\n])\s*[-*\u2022]?\s*(intel|isv|client|customer|partner)\s*(?:side\s*)?(?:contacts?|pocs?|people|representatives?)\s*[:\-\u2013\u2014=]\s*([^.\n;]+)", re.I)


def labelled_contacts(text: str):
    """People named on an explicit 'Intel contact(s): ...' / 'ISV|client|customer contact(s): ...' statement.

    Returns {"intel_contact": [(name, quoted_statement)], "isv_contact": [...]}. Names are kept exactly as typed.
    A statement that does not look like a short name list (more than 4 words per name) is ignored.
    """
    out = {"intel_contact": [], "isv_contact": []}
    # protect the full stop of titles/initials so "Dr. Priya Sharma" is not cut at "Dr"
    protected = re.sub(r"\b(Dr|Mr|Mrs|Ms|Prof|Sr|Jr|[A-Z])\.(?=\s*[A-Z])", "\\1\u2024", str(text or ""))
    for m in _CONTACT_LABEL.finditer(protected):
        key = "intel_contact" if m.group(1).casefold() == "intel" else "isv_contact"
        statement = m.group(0).replace("\u2024", ".")
        for part in re.split(r"\band\b|&|/", ", ".join(split_people(m.group(2)))):
            for name in split_people(part):
                name = name.strip(" -\u2022*\t").replace("\u2024", ".")
                words = re.sub(r"\s*\(.*?\)", "", name).split()
                if name and 1 <= len(words) <= 4 and not re.search(r"\d", name):
                    out[key].append((name, statement.strip(" .;\n-")))
    return out


def remove_person(value: str, other_names):
    """Remove from a contact list any person who is explicitly labelled as belonging to the other side."""
    drop = [set(_tokens(re.sub(r"\s*\(.*$", "", n))) for n in other_names]
    kept = [p for p in split_people(value) if not any(set(_tokens(re.sub(r"\s*\(.*$", "", p))) <= d or d <= set(_tokens(re.sub(r"\s*\(.*$", "", p))) for d in drop)]
    return ", ".join(kept)


_WORKLOAD_LABEL = re.compile(r"(?:^|[.;\n])\s*[-*\u2022]?\s*(?:ai\s+)?workloads?(?:\s+(?:types?|categor(?:y|ies)))?\s*(?:is|are|[:\-\u2013\u2014=])\s*([^.\n;]+)", re.I)
_WORKLOAD_TERMS = re.compile(r"computer vision|\bCV\b|natural language processing|\bNLP\b|\bLLMs?\b|large language models?|generative ai|\bGenAI\b|\bGNNs?\b|graph neural network|\bVLMs?\b|vision[- ]language")


def labelled_workloads(text: str, allow_unlabelled_terms: bool = False):
    """Workload categories stated explicitly: 'AI workload: ...' or (User Prompt only) the category names themselves."""
    text = str(text or "")
    found = []
    for m in _WORKLOAD_LABEL.finditer(text):
        v = _clean_ai_workload([m.group(1)])
        if v:
            found.append((v, m.group(0).strip(" .;\n-")))
    if found:
        return ", ".join(_dedupe(", ".join(v for v, _ in found).split(", "))), found[0][1]
    if allow_unlabelled_terms:
        terms = [m.group(0) for m in _WORKLOAD_TERMS.finditer(text)]
        v = _clean_ai_workload([", ".join(terms)]) if terms else ""
        if v:
            return v, terms[0]
    return "", ""


def crm_value_supported(value: str, source_text: str, allow_bare: bool = False) -> bool:
    """Accept only an exact source-supported Salesforce ID or Salesforce record URL.

    A 15-character ID is valid in its own right; a 15-character prefix of an
    18-character source ID is not accepted because it is not a complete source token.
    """
    candidate = str(value or "").strip().strip("\"'`()[]<>.,;")
    if not candidate:
        return False
    urls = _salesforce_urls(source_text)
    if candidate in urls:
        return True
    if re.match(r"(?i)^https?://", candidate):
        return False
    if not _ID_RE.fullmatch(candidate):
        return False
    accepted = _labelled_crm_ids(source_text)
    if allow_bare:
        accepted.extend(x for x in _bare_user_prompt_ids(source_text) if x not in accepted)
    return candidate in accepted

