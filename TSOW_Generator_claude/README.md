# Intel TSOW Generator

A Streamlit application that independently extracts the 17 TSOW fields from a User Prompt, Technical Questionnaire, and Meeting Transcript; compares the source candidates; supports human review; and generates editable PowerPoint and PDF outputs using the supplied templates.

## Run on Windows

1. Extract the ZIP into a writable folder.
2. Edit the project-root `.env` file. Set the endpoint, exact model ID, prompt profile, context size, and parallel-call limit for your model server.
3. Double-click `run_app.bat`. The first launch creates `.venv` and installs `requirements.txt`.
4. Open the local URL printed in the terminal (normally `http://localhost:8501`).

Manual setup: `python -m pip install -r requirements.txt`, then `python -m streamlit run app.py`.

**Restart Streamlit after changing `.env`.** Environment settings are loaded when Python imports the configuration module. Existing operating-system environment variables take precedence over values in `.env`.

## Runtime configuration (`.env`)

| Setting | Purpose |
|---|---|
| `LLM_BASE_URL` | OpenAI-compatible API base URL, normally ending in `/v1` |
| `LLM_API_KEY` | API bearer key; use the value expected by your server (`not-needed` for servers that do not require a key) |
| `LLM_MODEL` | Exact model ID exposed by the server's `/v1/models` endpoint |
| `LLM_TEMPERATURE` | Generation temperature (0–2) |
| `LLM_MAX_OUTPUT_TOKENS` | Maximum generated tokens per source request |
| `LLM_CONTEXT_LENGTH` | Context window configured when the model was loaded on the server; used for a client-side estimate only |
| `LLM_TIMEOUT` | Read/request timeout in seconds |
| `LLM_CONNECT_TIMEOUT` | Timeout in seconds for the model-server connection check |
| `LLM_PARALLEL_CALLS` | Number of independent source requests in parallel (1–3); use `1` on a shared server |
| `LLM_JSON_SCHEMA_FALLBACK` | Retry in JSON mode if the endpoint rejects JSON Schema mode (`1`/`0`) |
| `EXTRACTION_PROFILE` | `4B` compact guide or `7B_14B` fuller guide; this does not load or select the model itself |
| `CONTEXT_GUARD` | `reject` blocks estimated over-context requests; `warn` sends them with a warning |
| `CONTEXT_CHARS_PER_TOKEN` | Approximation used by the context guard; not a tokenizer measurement |
| `CONTEXT_EXPECTED_OUTPUT_TOKENS` | Expected output allowance used by the context guard |
| `METRICS_FOLLOW_SUCCESS_CRITERIA` | Derive Performance Metrics from Success Criteria (`1`/`0`) |
| `DEFAULTS_PREFILL` | Pre-fill approved Python defaults where source evidence is absent (`1`/`0`) |
| `BU_PYTHON_FALLBACK` | Allow questionnaire deployment answers as BU fallback (`1`/`0`) |
| `LOG_LEVEL`, `LOG_DIR` | Logging verbosity and log directory |
| `RUNS_DIR` | Directory for saved extraction JSON and source text |
| `ASSETS_DIR` | Directory containing the supplied templates |
| `PPTX_TEMPLATE`, `PDF_TEMPLATE` | Explicit template paths; relative paths resolve from the project root |

The shipped `.env` is a working example, not a guarantee that its model ID matches your server. Confirm the exact ID in the server's model list. The prompt profile should be appropriate for the model you actually run.

## Extraction and review behaviour

- Each supplied source is sent independently as one complete document. Missing sources are skipped; documents are not automatically chunked.
- Python checks evidence quotes against the corresponding source, normalizes values, applies field-specific guards, and validates CRM candidates.
- CRM is model-first, then Python validation and fallback scanning. Salesforce IDs and Salesforce record URLs are supported according to the CRM validation rules. Bare-ID handling remains restricted to the User Prompt path.
- An explicit Intel BU assignment takes precedence over deployment-based inference.
- Review priority is User Prompt → Questionnaire → Meeting Transcript. Candidates and provenance from other sources remain available for review.
- Approved Python defaults are applied only where configured and where source evidence is absent; reviewers can edit the final values.

## Templates and fixed business rules

The bundled templates are `tsow/assets/tsow_template.pptx` and `tsow/assets/tsow_template.pdf`. If replacing them, preserve the labels used by the exporters.

The following character limits are code-owned template constraints. Values are flagged when they exceed the limit; they are not silently truncated: Use Case 189, Value Proposition 1,014, Performance Metrics 160, Success Criteria 276, Dependencies 140 characters.

Source priority, field definitions, field labels, CRM validation policy, BU precedence, and field character limits intentionally remain in Python code. They are not duplicated in `.env`, which is reserved for deployment/runtime configuration.

## Operational notes

- Selectable-text PDFs, PPTX, TXT, and MD inputs are supported. Scanned PDFs require OCR before upload.
- A context-guard rejection means the source was not sent to the model. Increase the server's actual context and update `LLM_CONTEXT_LENGTH`, or shorten the source.
- Each run is saved under `RUNS_DIR`; logs are written under `LOG_DIR`.
- The application package does not need to ship its development regression-test suite. The code was validated before packaging; the test scripts used during development are intentionally not part of the end-user release.
