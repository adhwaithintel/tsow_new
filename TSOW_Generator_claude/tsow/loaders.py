"""Turn uploaded files into plain text. Shared by the three source modules."""
import io
import re


def _clean_lines(text: str) -> str:
    """Collapse repeated spaces and remove blank lines from extracted document text."""
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def read_text_bytes(data: bytes) -> str:
    """Decode uploaded text bytes using common encodings."""
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except Exception:
            continue
    return data.decode("utf-8", errors="replace")


def read_pdf(data: bytes) -> str:
    """Extract selectable text from each PDF page."""
    pages = []
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for i, page in enumerate(pdf.pages, 1):
                txt = page.extract_text() or ""
                if txt.strip():
                    pages.append(f"[PAGE {i}]\n{_clean_lines(txt)}")
    except Exception:
        pages = []
    if not pages:  # fallback
        from pypdf import PdfReader
        for i, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1):
            txt = page.extract_text() or ""
            if txt.strip():
                pages.append(f"[PAGE {i}]\n{_clean_lines(txt)}")
    return "\n\n".join(pages)


def _cell_text(cell) -> str:
    """Flatten a PowerPoint table cell into a single readable line."""
    return re.sub(r"\s*\n\s*", " / ", cell.text.strip())


def read_pptx(data: bytes) -> str:
    """Flatten slides to 'Label: value' lines. Tables become label/value pairs; merged cells are not repeated."""
    from pptx import Presentation
    prs = Presentation(io.BytesIO(data))
    out = []
    for n, slide in enumerate(prs.slides, 1):
        out.append(f"[SLIDE {n}]")
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                out.append(_clean_lines(shape.text_frame.text))
            if getattr(shape, "has_table", False) and shape.has_table:
                header = None  # e.g. ["Training", "Inference"]
                for row in shape.table.rows:
                    cells = [_cell_text(c) for c in row.cells if not c.is_spanned]
                    cells = [c for c in cells if c]
                    if not cells:
                        continue
                    if len(cells) == 2 and not cells[0].endswith(":") and not cells[1].endswith(":") \
                            and len(cells[0]) < 20 and len(cells[1]) < 20 and header is None and out[-1:] != [""]:
                        # two short cells with no colon: likely a column header row (Training | Inference)
                        header = cells
                        out.append(" | ".join(cells))
                        continue
                    if header and len(cells) == 3:
                        out.append(f"{cells[0]} [{header[0]}] {cells[1]}; [{header[1]}] {cells[2]}")
                    elif len(cells) % 2 == 0 and all(cells[i].endswith(":") for i in range(0, len(cells), 2)):
                        for i in range(0, len(cells), 2):
                            out.append(f"{cells[i]} {cells[i + 1]}")
                    else:
                        out.append(" | ".join(cells))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            out.append("[NOTES] " + _clean_lines(slide.notes_slide.notes_text_frame.text))
    return "\n".join(out)


# Input adapters normalize supported uploads into plain text before extraction.
def read_any(data: bytes, filename: str) -> str:
    """Choose the correct text reader based on the uploaded file extension."""
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        return read_pdf(data)
    if name.endswith((".pptx", ".pptm")):
        return read_pptx(data)
    return read_text_bytes(data)
