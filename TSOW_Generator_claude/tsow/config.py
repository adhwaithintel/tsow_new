"""Central application configuration.

Runtime settings live in the project-root .env file. Stable TSOW business rules
(field labels, source precedence, and template character limits) stay in code so
that operational tuning cannot silently change the meaning of the deliverable.
"""
from pathlib import Path
import os
import re

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"


def _load_env(path: Path = ENV_FILE) -> None:
    """Load simple KEY=VALUE settings; existing OS environment wins over .env."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        else:
            value = re.split(r"\s+#", value, 1)[0].strip()
        os.environ.setdefault(key, value)


def env_str(key: str, default: str) -> str:
    return os.getenv(key, str(default)).strip()


def env_bool(key: str, default: bool) -> bool:
    value = env_str(key, "1" if default else "0").casefold()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return bool(default)


def env_int(key: str, default: int, minimum=None, maximum=None) -> int:
    try:
        value = int(env_str(key, default))
    except (TypeError, ValueError):
        value = int(default)
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def env_float(key: str, default: float, minimum=None, maximum=None) -> float:
    try:
        value = float(env_str(key, default))
    except (TypeError, ValueError):
        value = float(default)
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def env_path(key: str, default) -> Path:
    """Resolve relative paths against the project root, not the shell's cwd."""
    value = Path(env_str(key, str(default))).expanduser()
    return value if value.is_absolute() else ROOT / value


_load_env()

# Application identity, logging, and local run-artifact locations.
LOG_LEVEL = env_str("LOG_LEVEL", "INFO").upper()
LOG_DIR = env_path("LOG_DIR", "logs")
RUNS_DIR = env_path("RUNS_DIR", "runs")

# OpenAI-compatible inference endpoint and request parameters.
LLM_BASE_URL = env_str("LLM_BASE_URL", "http://127.0.0.1:8100/v1").rstrip("/")
LLM_API_KEY = env_str("LLM_API_KEY", "not-needed")
LLM_MODEL = env_str("LLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
LLM_TEMPERATURE = env_float("LLM_TEMPERATURE", 0.1, 0.0, 2.0)
LLM_MAX_OUTPUT_TOKENS = env_int("LLM_MAX_OUTPUT_TOKENS", 4096, 1)
LLM_CONTEXT_LENGTH = env_int("LLM_CONTEXT_LENGTH", 16384, 1)
LLM_TIMEOUT = env_int("LLM_TIMEOUT", 300, 1)
LLM_CONNECT_TIMEOUT = env_int("LLM_CONNECT_TIMEOUT", 12, 1)
LLM_PARALLEL_CALLS = env_int("LLM_PARALLEL_CALLS", 1, 1, 3)
LLM_JSON_SCHEMA_FALLBACK = env_bool("LLM_JSON_SCHEMA_FALLBACK", True)

# Extraction profile and behaviour switches; these do not alter field definitions.
EXTRACTION_PROFILE = env_str("EXTRACTION_PROFILE", "7B_14B").upper()
METRICS_FOLLOW_SUCCESS_CRITERIA = env_bool("METRICS_FOLLOW_SUCCESS_CRITERIA", True)
DEFAULTS_PREFILL = env_bool("DEFAULTS_PREFILL", True)
BU_PYTHON_FALLBACK = env_bool("BU_PYTHON_FALLBACK", True)

# Client-side context estimate. The inference server remains authoritative.
CONTEXT_GUARD = env_str("CONTEXT_GUARD", "reject").casefold()
if CONTEXT_GUARD not in {"reject", "warn"}:
    CONTEXT_GUARD = "reject"
CONTEXT_CHARS_PER_TOKEN = env_float("CONTEXT_CHARS_PER_TOKEN", 3.3, 0.1)
CONTEXT_EXPECTED_OUTPUT_TOKENS = env_int("CONTEXT_EXPECTED_OUTPUT_TOKENS", 3000, 1)

# Template assets can be relocated without editing Python source.
ASSETS = env_path("ASSETS_DIR", "tsow/assets")
PPTX_TEMPLATE = env_path("PPTX_TEMPLATE", ASSETS / "tsow_template.pptx")
PDF_TEMPLATE = env_path("PDF_TEMPLATE", ASSETS / "tsow_template.pdf")

# Stable business rules: intentionally code-owned, not duplicated in .env.
SOURCE_PRIORITY = ["user_prompt", "questionnaire", "transcript"]
SOURCE_LABELS = {
    "user_prompt": "User Prompt",
    "questionnaire": "Questionnaire",
    "transcript": "Meeting Transcript",
}
FIELD_CHAR_LIMITS = {
    "use_case": 189,
    "value_proposition": 1014,
    "performance_metrics": 160,
    "success_criteria": 276,
    "dependencies": 140,
}
