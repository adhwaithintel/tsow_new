"""Intel TSOW Generator - Streamlit UI."""
import json, logging, re, uuid
from datetime import datetime
import streamlit as st
from tsow.config import (SOURCE_LABELS, SOURCE_PRIORITY, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL,
                         LLM_TEMPERATURE, LLM_MAX_OUTPUT_TOKENS, LLM_CONTEXT_LENGTH,
                         LLM_TIMEOUT, LLM_CONNECT_TIMEOUT, LLM_PARALLEL_CALLS, LLM_JSON_SCHEMA_FALLBACK,
                         FIELD_CHAR_LIMITS, PPTX_TEMPLATE, PDF_TEMPLATE, EXTRACTION_PROFILE,
                         METRICS_FOLLOW_SUCCESS_CRITERIA, LOG_DIR, LOG_LEVEL)
from tsow.extractor import BY_KEY, SECTIONS, FIELD_ORDER
from tsow.llm import LocalLLM, LLMError
from tsow.pipeline import run_extraction
from tsow import rules
from tsow.compare import build_provenance
from tsow.export.pptx_output import build_tsow_pptx
from tsow.export.pdf_output import create_tsow_pdf, get_export_diagnostics
from tsow.loaders import read_any

# Configure file and console logging from .env before initializing application services.
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO), format='%(asctime)s | %(levelname)s | %(message)s',
 handlers=[logging.FileHandler(LOG_DIR/'tsow_generator.log',encoding='utf-8'),logging.StreamHandler()],force=True)
LOGGER=logging.getLogger('tsow')
# Initialize the Streamlit page and per-session review state.
st.set_page_config(page_title='Intel TSOW Generator',page_icon='📄',layout='wide')
for k,v in {'run':None,'activity':[],'last_error':None}.items(): st.session_state.setdefault(k,v)

def log_event(message):
    stamp=datetime.now().strftime('%H:%M:%S')
    st.session_state.activity.append(f'{stamp} | {message}')
    LOGGER.info(message)

llm=LocalLLM(LLM_BASE_URL, LLM_MODEL, LLM_API_KEY, LLM_TEMPERATURE,
             LLM_MAX_OUTPUT_TOKENS, LLM_CONTEXT_LENGTH, LLM_TIMEOUT,
             LLM_CONNECT_TIMEOUT, LLM_JSON_SCHEMA_FALLBACK)
with st.sidebar:
    st.title('TSOW Generator')
    st.caption('Intel AI ISV Partnerships')
    st.markdown('**Model endpoint**')
    st.code(LLM_BASE_URL,language=None)
    st.caption(f'Model: {LLM_MODEL}')
    st.caption(f'Prompt profile: {EXTRACTION_PROFILE}')
    if '4b' in LLM_MODEL.casefold() and EXTRACTION_PROFILE=='7B_14B':
        st.warning('A 4B model is running with the 7B_14B prompt profile; extraction quality may drop. Set EXTRACTION_PROFILE=4B in .env if results are poor.')
    if st.button('Test model connection',use_container_width=True):
        log_event('Testing model endpoint connection')
        try:
            models=llm.list_models()
            log_event(f'Connection successful · {len(models)} model(s) visible')
            if models: log_event('Server models: '+', '.join(models[:8]))
            st.success('Model server reachable')
        except LLMError as exc:
            log_event(f'Connection failed · {exc}')
            st.error(str(exc))
    st.divider()
    st.caption('Model, prompt profile and limits are set in the project-root .env file.')
    st.caption(f'Temperature {LLM_TEMPERATURE} · Output {LLM_MAX_OUTPUT_TOKENS} · Context guardrail {LLM_CONTEXT_LENGTH}')
    st.caption(f'Parallel source calls: {LLM_PARALLEL_CALLS} (configured in .env)')

# Collect source material. Each source is extracted independently by the pipeline.
st.title('Technical Statement of Work')
st.caption('Extract · Review · Generate editable PowerPoint')
col_a,col_b=st.columns(2)
with col_a:
    prompt_text=st.text_area('User Prompt / Latest Instructions',height=140,placeholder='Latest engagement instructions, corrections or decisions...')
    prompt_file=st.file_uploader('Optional prompt document',type=['txt','md','pdf'],key='prompt_file')
    questionnaire=st.file_uploader('Technical Questionnaire',type=['pdf','pptx'],key='questionnaire')
with col_b:
    transcript=st.file_uploader('Meeting Transcript',type=['pdf','txt'],key='transcript')
    st.caption('PDFs must contain selectable text. Scanned PDFs require OCR before upload.')

# Run extraction, compare source candidates, and initialize the reviewer selections.
if st.button('Extract TSOW',type='primary',use_container_width=True):
    sources={}; user=prompt_text.strip()
    if prompt_file:
        try: user=(user+'\n\n'+read_any(prompt_file.getvalue(),prompt_file.name)).strip()
        except Exception as exc: st.error(f'Unable to read prompt file: {exc}'); st.stop()
    if user: sources['user_prompt']=(user,'user_prompt.txt')
    if questionnaire: sources['questionnaire']=(questionnaire.getvalue(),questionnaire.name)
    if transcript: sources['transcript']=(transcript.getvalue(),transcript.name)
    if not sources: st.error('Enter a User Prompt or upload at least one source document.'); st.stop()
    if not PPTX_TEMPLATE.exists(): st.error(f'PowerPoint template is missing: {PPTX_TEMPLATE}'); st.stop()
    st.session_state.activity=[]; st.session_state.last_error=None
    progress=st.progress(0); status=st.empty(); logbox=st.empty()
    def report(message):
        log_event(message); status.info(message); logbox.code('\n'.join(st.session_state.activity[-50:]))
        progress.progress(min(95,10+len(st.session_state.activity)*10))
    report(f'Connecting to {LLM_BASE_URL} · model {LLM_MODEL}')
    try:
        try:
            models=llm.list_models()
            if models and LLM_MODEL not in models:
                report('Warning: configured model ID not an exact match in /models response; request will still be attempted.')
            else: report('Model endpoint reachable')
        except LLMError as exc:
            report(f'Could not list models ({exc}); trying the extraction anyway')
        report(f'Starting source extraction · {len(sources)} source(s) · parallel calls {LLM_PARALLEL_CALLS}')
        run=run_extraction(sources,llm,profile=EXTRACTION_PROFILE,progress=report,save=True,max_workers=LLM_PARALLEL_CALLS)
        run['ui_run_id']=uuid.uuid4().hex[:8]
        st.session_state.run=run
        for key in FIELD_ORDER:
            st.session_state[f'final_{key}']=run['initial_values'].get(key,'')
            selected=run['review'].get(key,{}).get('preselect')
            for src in SOURCE_PRIORITY: st.session_state[f'choose_{key}_{src}']=(src==selected)
        report('Extraction and source comparison completed')
        progress.progress(100); st.rerun()
    except Exception as exc:
        LOGGER.exception('Extraction failed')
        st.session_state.last_error=f'{type(exc).__name__}: {exc}'
        log_event('ERROR · '+st.session_state.last_error)
        st.error(st.session_state.last_error)

if st.session_state.last_error: st.error(st.session_state.last_error)
if st.session_state.activity:
    with st.expander('Application log',expanded=bool(st.session_state.last_error)):
        st.code('\n'.join(st.session_state.activity[-100:]))

# Render the review interface and final export actions for the active extraction.
run=st.session_state.run
if run:
    st.divider(); st.subheader('Review extracted fields')
    st.caption('Initial source priority: User Prompt → Questionnaire → Transcript. Select a source to copy its value, or edit the final value directly.')
    def choose_value(field,source,value):
        if not st.session_state.get(f'choose_{field}_{source}'): return  # unticked: keep the current final text
        st.session_state[f'final_{field}']=value or ''
        for src in SOURCE_PRIORITY: st.session_state[f'choose_{field}_{src}']=(src==source)
    def sync_metrics():
        _ok,expected,_m,_e=rules.metrics_consistency(st.session_state.get('final_success_criteria',''),st.session_state.get('final_performance_metrics',''))
        st.session_state['final_performance_metrics']=rules._fmt_list(expected)
        for src in SOURCE_PRIORITY: st.session_state[f'choose_performance_metrics_{src}']=False
    def choose_combined(field,value):
        st.session_state[f'final_{field}']=value or ''
        for src in SOURCE_PRIORITY: st.session_state[f'choose_{field}_{src}']=False
    for source,result in run.get('sources',{}).items():
        if result.get('error'): st.warning(f'{SOURCE_LABELS.get(source,source)}: {result["error"]}')
        for warning in result.get('meta',{}).get('warnings',[]): st.warning(f'{SOURCE_LABELS.get(source,source)}: {warning}')
    for section,keys in SECTIONS.items():
        st.markdown(f'### {section}')
        for key in keys:
            info=BY_KEY[key]; review=run['review'].get(key,{})
            with st.expander(info['label'],expanded=bool(st.session_state.get(f'final_{key}'))):
                candidates=review.get('candidates',{})
                cols=st.columns(3)
                for col,source in zip(cols,SOURCE_PRIORITY):
                    candidate=candidates.get(source,{}) or {}; value=candidate.get('value','') or ''
                    with col:
                        flag=' ⚠ quote not found in source' if value and candidate.get('evidence_status')=='unverified' else ''
                        st.checkbox(SOURCE_LABELS[source]+flag,key=f'choose_{key}_{source}',disabled=not bool(value),
                                    on_change=choose_value,args=(key,source,value))
                        st.text_area(f'{SOURCE_LABELS[source]} value',value=value,height=95,disabled=True,
                                     key=f'candidate_{run.get("ui_run_id")}_{key}_{source}',label_visibility='collapsed',placeholder='No value extracted')
                if review.get('combined'):
                    st.button('Combine available answers',key=f'combine_{key}',on_click=choose_combined,args=(key,review['combined']))
                final=st.text_area('Final value — editable',key=f'final_{key}',height=130 if key in ('value_proposition','use_case') else 95)
                if review.get('hint'):
                    st.info(review['hint'])
                rule=review.get('rule')
                if rule:
                    if (final or '').strip()==(rule.get('value') or '').strip():
                        st.info('Python recommendation, not stated in any source: '+rule.get('reason',''))
                        st.button('Reject recommendation (clear value)',key=f'reject_{key}',on_click=choose_combined,args=(key,''))
                    else:
                        st.caption('A Python recommendation is available: '+str(rule.get('value',''))+' ('+rule.get('reason','')+')')
                        st.button('Use Python recommendation',key=f'use_rule_{key}',on_click=choose_combined,args=(key,rule.get('value','')))
                if key=='performance_metrics' and METRICS_FOLLOW_SUCCESS_CRITERIA:
                    ok_m,expected,missing,extra=rules.metrics_consistency(st.session_state.get('final_success_criteria',''),final)
                    if not ok_m:
                        st.warning('Performance Metrics should list the same measures as Success Criteria (names only). '
                                   +('Missing: '+', '.join(missing)+'. ' if missing else '')+('Not in Success Criteria: '+', '.join(extra)+'.' if extra else ''))
                        st.button('Sync names from Success Criteria',key='sync_metrics',on_click=sync_metrics)
                if key in FIELD_CHAR_LIMITS:
                    limit=FIELD_CHAR_LIMITS[key]; count=len(final or '')
                    if count>limit: st.error(f'Character limit exceeded: {count}/{limit}. Please edit manually; it will not be truncated or shortened automatically.')
                    else: st.caption(f'{count}/{limit} characters')
                with st.expander('Evidence and extraction trace'):
                    for source,candidate in candidates.items():
                        st.markdown(f'**{SOURCE_LABELS[source]}** · Evidence: {candidate.get("evidence_status","none")}')
                        st.write(candidate.get('evidence') or 'No supporting quotation returned.')
                        trace=candidate.get('python_processing',{})
                        st.caption('Raw LLM value'); st.code(trace.get('raw_llm_value') or '(empty)')
                        st.caption('Python-cleaned value'); st.code(trace.get('cleaned_value') or '(empty)')
                        for action in trace.get('actions',[]): st.write('• '+action)
                    if review.get('rule'):
                        st.caption('Python recommendation (origin: python_default, source_confirmed: false)'); st.write(review['rule'].get('reason','')); st.code(review['rule'].get('value',''))
    st.divider(); st.subheader('Download final TSOW')
    values={key:(st.session_state.get(f'final_{key}') or '').strip() for key in FIELD_ORDER}
    over=[(k,len(v),lim) for k,lim in FIELD_CHAR_LIMITS.items() if len(v:=values.get(k,''))>lim]
    if over:
        st.error('One or more fields exceed their character limits. Review them before exporting: '+', '.join(f'{BY_KEY[k]["label"]} ({n}/{lim})' for k,n,lim in over))
    else: st.success('All configured character limits are satisfied.')
    company=re.sub(r'[^A-Za-z0-9_-]+','_',values.get('company_name') or 'Client').strip('_') or 'Client'
    try:
        pptx,diagnostics=build_tsow_pptx(values,title=f'{company} - Intel Technical Statement of Work')
        st.download_button('Download editable PowerPoint',pptx,f'{company}_TSOW.pptx',
            'application/vnd.openxmlformats-officedocument.presentationml.presentation',use_container_width=True)
        st.caption(f'PowerPoint template fields mapped: {len(diagnostics.get("cells_found", []))} · Font-fit overflow: {len(diagnostics.get("overflow", []))}')
        if diagnostics.get("overflow"):
            st.warning("Some PowerPoint cells may need shorter text: "+", ".join(x.get("field", x.get("table","")) for x in diagnostics["overflow"]))
    except Exception as exc:
        LOGGER.exception('PPTX export failed'); st.error(f'PowerPoint export failed: {exc}')
    try:
        pdf_fields={key:{"final_value":value} for key,value in values.items()}
        pdf=create_tsow_pdf(pdf_fields,template_path=PDF_TEMPLATE,title=f'{company} - Intel Technical Statement of Work')
        st.download_button('Download PDF',pdf,f'{company}_TSOW.pdf','application/pdf',use_container_width=True)
        pdf_diag=get_export_diagnostics(pdf_fields)
        if pdf_diag.get("overflow"):
            st.warning("Some PDF cells may need shorter text: "+", ".join(x["field"] for x in pdf_diag["overflow"]))
    except Exception as exc:
        LOGGER.exception('PDF export failed'); st.error(f'PDF export failed: {exc}')
    if METRICS_FOLLOW_SUCCESS_CRITERIA and not rules.metrics_consistency(values.get('success_criteria',''),values.get('performance_metrics',''))[0]:
        st.warning('Performance Metrics and Success Criteria do not list the same measures. Review before exporting.')
    final_json={'profile':EXTRACTION_PROFILE,'generated_at':datetime.now().astimezone().isoformat(timespec='seconds'),'model':run.get('model'),
      'values':values,'provenance':build_provenance(run,values),'character_limit_violations':[{'field':k,'characters':n,'limit':lim} for k,n,lim in over],
      'source_extractions':{src:{key:data.get('fields',{}).get(key,{}) for key in FIELD_ORDER} for src,data in run.get('sources',{}).items()}}
    st.download_button('Download final JSON',json.dumps(final_json,indent=2,ensure_ascii=False).encode(),f'{company}_TSOW.json','application/json',use_container_width=True)
    with st.expander('Run details'):
        st.write(f'Model: {run.get("model")} · Profile: {run.get("profile")} · One model call per source')
        st.caption(f'Run folder: {run.get("run_dir","not saved")}')
