from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from ..config import PDF_TEMPLATE as TEMPLATE_PATH

# Coordinates are measured against the supplied one-page Intel TSOW PDF.
# Values are positioned inside existing blank cells; the source page artwork
# (branding, labels, borders, proportions and footer) is retained unchanged.
PAGE_W, PAGE_H = 960.0, 540.0
PX_TO_PT_X = 1.0
PX_TO_PT_Y = 1.0

CELLS = {
    "company_name": (30, 61, 331, 81),
    "product_name": (331, 61, 632, 81),
    "bu": (632, 61, 930, 81),
    "intel_contact": (79, 112, 468, 136),
    "isv_contact": (79, 136, 468, 161),
    "crm_contact": (79, 161, 468, 185),
    "value_proposition": (30, 213, 468, 389),
    "use_case": (576, 109, 930, 162),
    "ai_workload": (576, 162, 930, 210),
    "intel_software_stack": (576, 210, 930, 256),
    "models": (576, 256, 930, 285),
    "model_optimizations": (576, 285, 930, 333),
    "os": (576, 333, 930, 354),
    "intel_target_hardware": (576, 354, 930, 389),
    "performance_metrics": (30, 429, 281, 495),
    "success_criteria": (281, 429, 706, 495),
    "dependencies": (706, 429, 932, 495),
}

# The built-in Helvetica cannot draw symbols such as <= >= -> (they come out as black boxes). Use a Unicode TrueType
# font when one is installed; otherwise fall back to Helvetica and write the symbols as plain ASCII.
_FONT_FILES = [
    "C:/Windows/Fonts/arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_ASCII_FALLBACK = {"\u2264": "<=", "\u2265": ">=", "\u2192": "->", "\u2190": "<-", "\u2248": "~", "\u00d7": "x",
                   "\u2013": "-", "\u2014": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                   "\u2022": "\u2022", "\u00b1": "+/-", "\u2212": "-"}


def _pick_font():
    for path in _FONT_FILES:
        if Path(path).exists():
            try:
                pdfmetrics.registerFont(TTFont("TSOWFont", path))
                return "TSOWFont", True
            except Exception:
                continue
    return "Helvetica", False


FONT, UNICODE_FONT = _pick_font()


def _field_value(fields, key):
    item = fields.get(key, {}) if isinstance(fields, dict) else {}
    value = item.get("final_value") if isinstance(item, dict) else None
    if value is None:
        return ""
    value = str(value).strip()
    if key in ("intel_contact", "isv_contact"):   # one line "A; B", like the human-made TSOWs
        parts = [ln.strip().lstrip("-*\u2022 ").strip() for ln in value.splitlines() if ln.strip()]
        value = "; ".join(parts)
    return value

def cell_geometry(key):
    """Return PDF-point geometry and safe padding for a template cell."""
    x0, y0, x1, y1 = CELLS[key]
    left = x0 * PX_TO_PT_X + 5
    right = x1 * PX_TO_PT_X - 5
    top = PAGE_H - y0 * PX_TO_PT_Y - 2
    bottom = PAGE_H - y1 * PX_TO_PT_Y + 2
    return left, top, right-left, top-bottom


def _paragraph_markup(value):
    """Convert plain field text to safe ReportLab markup; preserve bullets/lines."""
    lines = str(value or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    rendered = []
    for line in lines:
        line = line.strip()
        if not line:
            rendered.append("<br/>")
            continue
        bullet = line.startswith(("•", "- ", "* "))
        if bullet:
            line = line[1:].strip() if line.startswith("•") else line[2:].strip()
            rendered.append("&bull; " + escape(line))
        else:
            rendered.append(escape(line))
    markup = "<br/>".join(rendered)
    if not UNICODE_FONT:
        markup = "".join(_ASCII_FALLBACK.get(ch, ch) for ch in markup)
    return markup


def _fit_details(key, value, preferred=10.0, minimum=5.0, step=0.5):
    """Return largest font that fits, plus overflow metadata if minimum is insufficient."""
    if not value:
        return preferred, True, 0.0, 0.0
    _, _, width, height = cell_geometry(key)
    markup = _paragraph_markup(value)
    last_h = 0.0
    size = preferred
    while size >= minimum - 1e-9:
        style = ParagraphStyle(name=f"fit_{key}_{size}", fontName=FONT, fontSize=size,
                               leading=size * 1.16, splitLongWords=1,
                               spaceAfter=0, spaceBefore=0, allowWidows=0, allowOrphans=0)
        para = Paragraph(markup, style)
        _, used_h = para.wrap(width, height)
        last_h = used_h
        if used_h <= height + 0.1:
            return round(size, 2), True, used_h, height
        size -= step
    return round(minimum, 2), False, last_h, height


def get_export_diagnostics(fields):
    """Report field font sizes and any cells that still need shortening at min size."""
    report = {"font_sizes_pt": {}, "overflow": []}
    for key in CELLS:
        value = _field_value(fields, key)
        if not value:
            continue
        size, fits, used, available = _fit_details(key, value)
        report["font_sizes_pt"][key] = size
        if not fits:
            report["overflow"].append({"field": key, "minimum_font_pt": size,
                                       "estimated_height_pt": round(used, 1),
                                       "available_height_pt": round(available, 1),
                                       "message": "Text remains longer than the cell at minimum font size; shorten this field for a clean fit."})
    return report


def _draw_cell_text(c, key, value):
    if not value:
        return
    left, top, width, height = cell_geometry(key)
    size, fits, _used, _available = _fit_details(key, value)
    markup = _paragraph_markup(value)
    style = ParagraphStyle(name=f"cell_{key}", fontName=FONT, fontSize=size,
                           leading=size * 1.16, textColor=HexColor("#172033"),
                           splitLongWords=1, spaceAfter=0, spaceBefore=0)
    para = Paragraph(markup, style)
    _, used_h = para.wrap(width, height)
    # Clip within the target cell. A long field cannot spill over and corrupt neighbours.
    c.saveState()
    path = c.beginPath()
    x0, y0, x1, y1 = CELLS[key]
    clip_left = x0 * PX_TO_PT_X
    clip_right = x1 * PX_TO_PT_X
    clip_top = PAGE_H - y0 * PX_TO_PT_Y
    clip_bottom = PAGE_H - y1 * PX_TO_PT_Y
    path.rect(clip_left, clip_bottom, clip_right - clip_left, clip_top - clip_bottom)
    c.clipPath(path, stroke=0, fill=0)
    para.drawOn(c, left, top - min(used_h, height))
    c.restoreState()

# Overlay reviewed field values onto the supplied PDF template.
def create_tsow_pdf(fields, template_path=None, title="Intel AI ISV Partnerships - TSOW"):
    """Populate the supplied Intel TSOW PDF template without redesigning it."""
    source = Path(template_path) if template_path else TEMPLATE_PATH
    if not source.exists():
        raise FileNotFoundError(f"Intel TSOW template PDF not found: {source}")

    # Clone the source PDF into the writer first. This is compatible with
    # pypdf 7+, where merging/replacing content on a page owned only by a
    # PdfReader is no longer supported.
    writer = PdfWriter(clone_from=str(source))
    if len(writer.pages) != 1:
        raise ValueError("The supplied Intel TSOW template is expected to contain exactly one page.")
    page = writer.pages[0]
    width, height = float(page.mediabox.width), float(page.mediabox.height)
    if abs(width - PAGE_W) > 2 or abs(height - PAGE_H) > 2:
        raise ValueError("The supplied TSOW template page size differs from the configured Intel template.")

    if not any(_field_value(fields, key) for key in CELLS):
        out = BytesIO()
        writer.write(out)
        return out.getvalue()

    overlay_buffer = BytesIO()
    c = canvas.Canvas(overlay_buffer, pagesize=(width, height))
    for key in CELLS:
        _draw_cell_text(c, key, _field_value(fields, key))
    c.save()
    overlay_buffer.seek(0)
    overlay = PdfReader(overlay_buffer).pages[0]
    page.merge_page(overlay)

    writer.add_metadata({
        "/Title": title,
        "/Subject": "Populated using the supplied Intel TSOW template",
    })
    out = BytesIO()
    writer.write(out)
    return out.getvalue()
