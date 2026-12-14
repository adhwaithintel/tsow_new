"""Orchestration: load each source -> one model call per source -> Python comparison -> saved JSON files."""
import json
import re
import logging
import queue
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime
from .config import RUNS_DIR, SOURCE_PRIORITY, EXTRACTION_PROFILE, LLM_PARALLEL_CALLS
from .extractor import SOURCES, extract_source
from .loaders import read_any
from .compare import build_review, initial_values

LOGGER = logging.getLogger("tsow")


def _failed(name, error):
    return {"source": name, "label": SOURCES[name]["label"], "ok": False, "error": error, "fields": {}, "meta": {}}


# Orchestrate independent source calls, then perform Python-side comparison.
def run_extraction(inputs: dict, llm, profile=None, progress=None, save=True, max_workers=None) -> dict:
    """inputs: {source_name: (data, filename)} where data is str or bytes. Missing sources are skipped
    (no wasted model call). `progress(message)` is always called from the calling thread, also when sources run in parallel."""
    # Use the .env concurrency setting unless a caller explicitly overrides it.
    profile = profile or EXTRACTION_PROFILE
    max_workers = LLM_PARALLEL_CALLS if max_workers is None else max_workers
    progress = progress or (lambda m: None)
    texts, results = {}, {}
    for name in SOURCE_PRIORITY:                      # read every source first
        if inputs.get(name) is None:
            continue
        data, filename = inputs[name]
        if data is None or (isinstance(data, str) and not data.strip()):
            continue
        try:
            text = data.strip() if isinstance(data, str) else read_any(data, filename).strip()
        except Exception as exc:
            results[name] = _failed(name, str(exc))
            continue
        if not text:
            results[name] = _failed(name, f"No readable text in {filename or name} (scanned PDF? OCR is not included).")
            continue
        texts[name] = text
        progress(f"{SOURCES[name]['label']}: loaded {len(text):,} characters")

    events = queue.Queue()                            # worker threads never touch the UI; they post messages here

    def run_one(name):
        label = SOURCES[name]["label"]
        say = lambda message: events.put(message)
        say(f"{label}: extraction started ({len(texts[name]):,} characters)")
        try:
            res = extract_source(name, texts[name], llm, profile, say)
        except Exception as exc:                      # one failing source must not stop the others
            LOGGER.exception("Extraction failed for %s", name)
            res = _failed(name, f"{type(exc).__name__}: {exc}")
        say(f"{label}: extraction finished · success={res.get('ok')}")
        return name, res

    def drain():
        while True:
            try:
                message = events.get_nowait()
            except queue.Empty:
                return
            progress(message)

    workers = max(1, min(3, int(max_workers), len(texts))) if texts else 1
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tsow-source") as pool:
        futures = [pool.submit(run_one, name) for name in texts]
        pending = set(futures)
        while pending:
            _, pending = wait(pending, timeout=0.2)
            drain()
        for f in futures:
            name, results[name] = f.result()
    ok = {k: v for k, v in results.items() if v.get("fields")}
    review = build_review(ok)
    run = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
           "model": llm.model, "profile": profile,
           "sources": results, "review": review, "initial_values": initial_values(review)}
    if save:
        run["run_dir"] = str(save_run(run, texts))
    return run


def save_run(run: dict, texts: dict):
    """Writes runs/<time>_<company>/{user_prompt,questionnaire,transcript,merged}.json + input texts."""
    company = run["initial_values"].get("company_name", "") or "run"
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", company).strip("_")[:40] or "run"
    d = RUNS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{safe}"
    d.mkdir(parents=True, exist_ok=True)
    for name, res in run["sources"].items():
        (d / f"{name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, t in texts.items():
        (d / f"{name}_input.txt").write_text(t, encoding="utf-8")
    merged = {k: {"status": v["status"], "preselect": v["preselect"],
                  "candidates": {s: c["value"] for s, c in v["candidates"].items()},
                  "rule_default": v["rule"]} for k, v in run["review"].items()}
    (d / "merged.json").write_text(json.dumps({"initial_values": run["initial_values"], "fields": merged},
                                              indent=2, ensure_ascii=False), encoding="utf-8")
    return d
