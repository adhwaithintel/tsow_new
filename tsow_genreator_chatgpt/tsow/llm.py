"""OpenAI-compatible chat client for vLLM and Ollama's /v1 endpoint."""
import json, re, time
import requests
from .config import LLM_CONNECT_TIMEOUT, LLM_JSON_SCHEMA_FALLBACK
try:
    from json_repair import repair_json
except Exception:
    repair_json = None

# Model response parsing and transport are kept together so endpoint-specific
# compatibility handling does not leak into extraction/business-rule code.
class LLMError(RuntimeError):
    pass

def _close_root_only(t):
    """Repair ONE safe case: every field object is complete and only the final closing brace of the root is missing.

    Anything else (text cut inside a string, inside a list, or after a key) is genuinely incomplete and returns None.
    """
    in_str = esc = False
    stack = []
    for ch in t:
        if in_str:
            if esc: esc = False
            elif ch == '\\': esc = True
            elif ch == '"': in_str = False
        elif ch == '"': in_str = True
        elif ch in '{[': stack.append(ch)
        elif ch in '}]' and stack: stack.pop()
    body = re.sub(r',\s*$', '', t.rstrip())
    if in_str or stack != ['{'] or not body.endswith('}'):
        return None
    return body + '}'

def parse_json(text):
    t = re.sub(r'<think>.*?</think>', '', (text or '').strip(), flags=re.S).strip()
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', t, flags=re.I).strip()
    if not t: raise LLMError('The model returned an empty response.')
    s0 = t.find('{')
    if s0 < 0: raise LLMError('Model output was not valid JSON.')
    full = t[s0:]
    e = full.rfind('}')
    candidates = [full[:e+1] if e > 0 else full]
    candidates.append(re.sub(r',\s*([}\]])', r'\1', candidates[0]))
    obj = None
    for c in candidates:
        try: obj = json.loads(c); break
        except Exception: continue
    if obj is None:
        closed = _close_root_only(full)
        if closed:
            try: obj = json.loads(re.sub(r',\s*([}\]])', r'\1', closed))
            except Exception: obj = None
    if obj is None and repair_json is not None:
        try: obj = repair_json(full, return_objects=True)
        except Exception: obj = None
    if obj is None: raise LLMError('Model output was truncated or not valid JSON (it was not repaired because that could lose information).')
    if not isinstance(obj, dict): raise LLMError('Model output was JSON but not an object.')
    return obj

class LocalLLM:
    def __init__(self, base_url, model, api_key='not-needed', temperature=0.1, max_tokens=4096, context_length=16384, timeout=300, connect_timeout=LLM_CONNECT_TIMEOUT, json_schema_fallback=LLM_JSON_SCHEMA_FALLBACK):
        self.base_url = base_url.rstrip('/')
        self.model, self.api_key = model, api_key or 'not-needed'
        self.temperature, self.max_tokens = float(temperature), int(max_tokens)
        self.num_ctx, self.timeout = int(context_length), int(timeout)
        self.connect_timeout = int(connect_timeout)
        self.json_schema_fallback = bool(json_schema_fallback)

    def _headers(self):
        return {'Authorization': f'Bearer {self.api_key}', 'Content-Type': 'application/json'}

    # Connection check used by the Streamlit sidebar.
    def list_models(self):
        try:
            r = requests.get(f'{self.base_url}/models', headers=self._headers(), timeout=self.connect_timeout)
            r.raise_for_status()
            return [m.get('id', '') for m in r.json().get('data', []) if m.get('id')]
        except Exception as exc:
            raise LLMError(f'Cannot reach model endpoint {self.base_url}: {exc}')

    # Send one structured extraction request; fall back only when schema mode is rejected.
    def chat_json(self, messages, schema, schema_name='tsow_extraction'):
        started = time.perf_counter()
        body = {'model': self.model, 'messages': messages, 'temperature': self.temperature,
                'max_tokens': self.max_tokens, 'stream': False,
                'response_format': {'type': 'json_schema', 'json_schema': {'name': schema_name, 'strict': True, 'schema': schema}}}
        try:
            response = requests.post(f'{self.base_url}/chat/completions', json=body, headers=self._headers(), timeout=self.timeout)
            # Some OpenAI-compatible servers/models do not support strict JSON schema. Retry once with JSON mode.
            if self.json_schema_fallback and response.status_code in (400, 404, 422) and any(x in response.text.lower() for x in ('response_format', 'json_schema', 'schema')):
                body['response_format'] = {'type': 'json_object'}   # server cannot enforce a schema: ask for plain JSON mode
                response = requests.post(f'{self.base_url}/chat/completions', json=body, headers=self._headers(), timeout=self.timeout)
            if response.status_code >= 400:
                raise LLMError(f'HTTP {response.status_code}: {response.text[:700]}')
            payload = response.json(); choice = payload['choices'][0]
            raw = choice.get('message', {}).get('content') or ''
            finish = choice.get('finish_reason')
            if finish == 'length': raise LLMError(f'Output reached max_tokens={self.max_tokens}; increase LLM_MAX_OUTPUT_TOKENS or reduce source length.')
            return parse_json(raw), {'latency_seconds': round(time.perf_counter()-started, 2), 'finish_reason': finish,
                                     'schema_enforced': body['response_format']['type'], 'model': self.model,
                                     'usage': payload.get('usage', {})}
        except requests.RequestException as exc:
            raise LLMError(f'Model server request failed ({self.base_url}): {exc}')
