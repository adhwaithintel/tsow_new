"""Fill the real TSOW PowerPoint template (tsow/assets/tsow_template.pptx) - tables stay real, editable tables.

Cells are found by their LABEL text, not by position, so a replacement template works as long as the labels
(Company Name, Product Name, BU, Intel, ISV, CRM, Value Proposition, Use Case, ...) are unchanged.
Font size is chosen per cell so that text fits the cell height; the right-hand table rebalances row heights.
"""
from io import BytesIO
from pptx import Presentation
from pptx.util import Pt, Emu
from reportlab.lib.utils import simpleSplit
from ..config import PPTX_TEMPLATE

LEFT_RIGHT_MARGIN_IN, TOP_BOTTOM_MARGIN_IN = 0.1, 0.05
MAX_PT, MIN_PT = 11.0, 6.0
JOIN_WITH_SEMICOLON = {"intel_contact", "isv_contact"}
BULLETED = {"use_case", "performance_metrics", "success_criteria", "dependencies"}
SAFETY = 0.93           # LibreOffice/PowerPoint font substitutes are slightly wider than Helvetica
FONT = "Helvetica"  # metric-compatible with Arial, used only for fit estimation

# label in template -> field key
HEADER_PAIRS = {"Company Name": "company_name", "Product Name": "product_name", "BU": "bu",
                "Performance Metrics": "performance_metrics", "Success Criteria": "success_criteria",
                "Dependencies": "dependencies"}
ROW_LABELS = {"Intel": "intel_contact", "ISV": "isv_contact", "CRM": "crm_contact", "Use Case": "use_case",
              "AI Workload": "ai_workload", "Intel Software Stack": "intel_software_stack", "Model/s": "models",
              "Model Optimizations": "model_optimizations", "OS": "os", "Intel Target Hardware": "intel_target_hardware"}


def _display(value: str, key: str = "") -> list:
    raw = [ln.strip() for ln in str(value or "").replace("\r", "").split("\n") if ln.strip()]
    items = [ln[1:].strip() if ln[:1] in "-*\u2022" and ln[1:2] in (" ", "") else ln for ln in raw]
    if key in JOIN_WITH_SEMICOLON and len(items) > 1:      # contacts: one line, like the human TSOWs
        return ["; ".join(items)]
    if len(items) > 1 or (raw and raw[0][:1] in "-*\u2022" and key in BULLETED):
        return ["\u2022 " + i for i in items]
    return items


def _wrap_count(ln, size, width_in):
    from reportlab.pdfbase.pdfmetrics import stringWidth
    w = width_in * 72 * SAFETY
    if " " not in ln:                                   # long URL etc.: break by characters
        return max(1, int(stringWidth(ln, FONT, size) // w) + 1)
    return max(1, len(simpleSplit(ln, FONT, size, w)))


def _height_in(lines, size, width_in) -> float:
    n = sum(_wrap_count(ln, size, width_in) for ln in lines)
    return n * size * 1.25 / 72 + 2 * TOP_BOTTOM_MARGIN_IN


def _fit(lines, width_in, height_in, max_pt=MAX_PT, min_pt=MIN_PT):
    s = max_pt
    while s > min_pt and _height_in(lines, s, width_in - 2 * LEFT_RIGHT_MARGIN_IN) > height_in:
        s -= 0.5
    return s


def _set_cell(cell, lines, size):
    from pptx.enum.text import PP_ALIGN
    from pptx.oxml.ns import qn
    from lxml import etree
    tf = cell.text_frame
    for p in tf.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    p0 = tf.paragraphs[0]
    for r in p0.runs[1:]:
        r._r.getparent().remove(r._r)
    template_align = p0.alignment
    align = template_align if len(lines) <= 1 else PP_ALIGN.LEFT
    for i, ln in enumerate(lines or [""]):
        para = p0 if i == 0 else tf.add_paragraph()
        pPr = para._p.get_or_add_pPr()
        for child in list(pPr):
            if child.tag in (qn("a:buChar"), qn("a:buAutoNum"), qn("a:buNone"), qn("a:buFont")):
                pPr.remove(child)
        pPr.set("marL", "0")
        pPr.set("indent", "0")
        etree.SubElement(pPr, qn("a:buNone"))
        para.alignment = align
        run = para.runs[0] if (i == 0 and para.runs) else para.add_run()
        run.text = ln
        run.font.size = Pt(size)
        run.font.bold = False


def _find_cells(prs_slide):
    """Return {field_key: (table, row_idx, col_idx)}"""
    found = {}
    for shape in prs_slide.shapes:
        if not getattr(shape, "has_table", False) or not shape.has_table:
            continue
        t = shape.table
        nrows = len(t.rows)
        for ri in range(nrows):
            for ci in range(len(t.columns)):
                c = t.cell(ri, ci)
                if c.is_spanned:
                    continue
                txt = c.text.strip()
                if txt in HEADER_PAIRS and ri + 1 < nrows and txt not in ("Intel",):
                    found[HEADER_PAIRS[txt]] = (shape, ri + 1, ci)
                elif txt in ROW_LABELS and ci + 1 < len(t.columns):
                    found[ROW_LABELS[txt]] = (shape, ri, ci + 1)
                elif txt == "Value Proposition" and ri + 1 < nrows:
                    found["value_proposition"] = (shape, ri + 1, ci)
    return found


# Populate the supplied editable PowerPoint template; keep template labels stable.
def build_tsow_pptx(values: dict, title="Intel TSOW", template_path=None):
    """Fill the template. Returns (pptx_bytes, diagnostics)."""
    prs = Presentation(str(template_path or PPTX_TEMPLATE))
    slide = prs.slides[0]
    cells = _find_cells(slide)
    sizes, overflow = {}, []

    by_table = {}
    for key, (shape, ri, ci) in cells.items():
        by_table.setdefault(shape.shape_id, []).append((key, shape, ri, ci))

    for entries in by_table.values():
        shape = entries[0][1]
        t = shape.table
        is_row_table = all(k in ROW_LABELS.values() and k not in ("intel_contact", "isv_contact", "crm_contact")
                           for k, *_ in entries) and len(entries) >= 5
        if is_row_table:  # right-hand table: rebalance row heights inside the fixed total height
            total_in = sum(r.height for r in t.rows) / 914400
            rows = {ri: (k, ci) for k, _, ri, ci in entries}
            width_in = t.columns[1].width / 914400
            lines = {ri: _display(values.get(k, ""), k) for ri, (k, _) in rows.items()}
            label_len = {ri: len(t.cell(ri, 0).text.strip()) for ri in rows}
            min_rows = {ri: (0.52 if label_len[ri] > 14 else 0.32) for ri in rows}
            s = MAX_PT
            while s > MIN_PT:
                need = {ri: max(min_rows[ri], _height_in(l, s, width_in - 2 * LEFT_RIGHT_MARGIN_IN)) if l else min_rows[ri]
                        for ri, l in lines.items()}
                if sum(need.values()) + (t.rows[0].height / 914400) <= total_in:
                    break
                s -= 0.5
            need = {ri: max(min_rows[ri], _height_in(l, s, width_in - 2 * LEFT_RIGHT_MARGIN_IN)) if l else min_rows[ri]
                    for ri, l in lines.items()}
            slack = total_in - t.rows[0].height / 914400 - sum(need.values())
            if slack < -0.01:
                overflow.append({"table": "Targeted AI Approach", "needed_in": round(-slack, 2)})
            for ri, (k, ci) in rows.items():
                h = need[ri] + max(0, slack) * need[ri] / max(sum(need.values()), 0.01)
                t.rows[ri].height = Emu(int(h * 914400))
                if lines[ri]:
                    _set_cell(t.cell(ri, ci), lines[ri], s)
                    sizes[k] = s
            continue
        for k, _, ri, ci in entries:
            lines = _display(values.get(k, ""), k)
            if not lines:
                continue
            width_in = t.columns[ci].width / 914400
            if len(t.rows) > ri and shape.shape_id:
                avail = max(t.rows[ri].height / 914400, 0.3)
                if k == "value_proposition":
                    avail = max(avail, 2.1)
                if k in ("performance_metrics", "success_criteria", "dependencies"):
                    avail = max(avail, 1.45)
            s = _fit(lines, width_in, avail)
            if _height_in(lines, s, width_in - 2 * LEFT_RIGHT_MARGIN_IN) > avail + 0.05:
                overflow.append({"field": k, "min_font_pt": s})
            _set_cell(t.cell(ri, ci), lines, s)
            if k == "value_proposition":
                from pptx.enum.text import MSO_ANCHOR
                t.cell(ri, ci).vertical_anchor = MSO_ANCHOR.TOP
            sizes[k] = s
    prs.core_properties.title = title
    out = BytesIO()
    prs.save(out)
    return out.getvalue(), {"font_sizes_pt": sizes, "overflow": overflow, "cells_found": sorted(cells)}

