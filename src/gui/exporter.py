"""
Paper building and file export. No Qt imports, so it can be tested on its own.

Rules implemented here:
  * Flagged questions are never included.
  * Each paper takes `per_paper` questions from the unflagged pool. With several sets, every
    set is an independent random sample with its own question order and option order.
  * Options such as "All of the above" or "A and B" keep their position (shuffling them
    would break the question).
  * The answer key is generated from the exact arrangement of each paper, so it always matches.

Formats: PDF (needs reportlab, only imported when exporting) and JSON (standard library).
"""
import os
import random
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import services
from src.doc_processing.shuffle_utils import POSITION_DEPENDENT

_LOCKED = POSITION_DEPENDENT
# Exporter-local regex; replaced by shared superset in shuffle_utils.
# _LOCKED = re.compile(
#     r"\b(all|none|both|neither)\s+of\s+(the\s+)?(above|these|following)\b"
#     r"|\bboth\s+[a-e]\s+and\s+[a-e]\b"
#     r"|^\s*[a-e](\s*(,|and|&)\s*[a-e])+\s*$",
#     re.I,
# )


@dataclass
class PaperQuestion:
    mcq: services.MCQ
    options: list
    answer_index: int


@dataclass
class Paper:
    label: str            # "" for a single paper, else "A", "B", ...
    items: list           # list[PaperQuestion]


def available(questions):
    return [q for q in questions if not q.flagged]


def _arrange(mcq, rng, shuffle):
    opts = list(mcq.options)
    if len(opts) > 4:
        raise ValueError(f"Question has more than 4 options: {mcq.question[:60]}")
    if not 0 <= mcq.answer_index < len(opts):
        raise ValueError(f"Question has an invalid answer index: {mcq.question[:60]}")
    order = list(range(len(opts)))
    if shuffle and not any(_LOCKED.search(o) for o in opts):
        rng.shuffle(order)
    return PaperQuestion(mcq, [opts[i] for i in order], order.index(mcq.answer_index))


def build_papers(questions, per_paper, n_sets=1, shuffle=True, seed=None):
    pool = available(questions)
    if not pool:
        raise ValueError("There are no unflagged questions to export.")
    per_paper = max(1, min(int(per_paper), len(pool)))
    n_sets = max(1, min(int(n_sets), 26))
    if n_sets > 1:
        shuffle = True
    if seed is None:
        seed = random.SystemRandom().randrange(1 << 30)

    papers, seen = [], set()
    for k in range(n_sets):
        rng = random.Random(seed * 131 + k)
        items = []
        for _ in range(25):  # retry a few times so two sets are not identical
            idxs = rng.sample(range(len(pool)), per_paper)
            if not shuffle:
                idxs.sort()
            items = [_arrange(pool[i], rng, shuffle) for i in idxs]
            sig = tuple((id(it.mcq), tuple(it.options)) for it in items)
            if sig not in seen:
                break
        seen.add(sig)
        papers.append(Paper(chr(65 + k) if n_sets > 1 else "", items))
    return papers



def _safe(text):
    s = re.sub(r"[^\w\- ]", "", text, flags=re.UNICODE).strip().replace(" ", "_")
    return s[:60] or "mcq_paper"


def _names(base, paper, ext):
    tag = f"_Set{paper.label}" if paper.label else ""
    if ext == "json":
        return f"{base}{tag}.json", None
    return f"{base}{tag}_paper.{ext}", f"{base}{tag}_key.{ext}"


# Refuse existing files and symlink targets before export.
def _assert_safe_new_path(path):
    """Raise if an export target already exists or is a symlink."""
    if path.is_symlink():
        raise FileExistsError(
            f"Refusing to write through a symlink: {path}. Choose another folder or title."
        )
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing file: {path}. Choose another folder or title."
        )


# Write to a temp file in target folder, then hard-link to final so existing files/symlinks fail.
def _write_new_file(final_path, writer):
    final = Path(final_path)
    suffix = f".tmp{final.suffix}" if final.suffix else ".tmp"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{final.name}.", suffix=suffix, dir=str(final.parent)
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        writer(tmp)
        try:
            os.link(str(tmp), str(final))
        except FileExistsError:
            raise FileExistsError(
                f"Refusing to overwrite existing file or symlink: {final}."
            ) from None
        except OSError:
            # Hard links unsupported: fall back to exclusive-create.
            try:
                with open(tmp, "rb") as src, open(final, "xb") as dst:
                    shutil.copyfileobj(src, dst)
            except FileExistsError:
                raise FileExistsError(
                    f"Refusing to overwrite existing file or symlink: {final}."
                ) from None
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


# ------------------------------------------------------------------ JSON

def _json_paper(paper, path, title, instructions, include_key, explanations):
    import json
    items = []
    for n, it in enumerate(paper.items, 1):
        d = {
            "number": n,
            "question": it.mcq.question,
            "options": [{"letter": chr(65 + j), "text": o} for j, o in enumerate(it.options)],
        }
        if include_key:
            d["answer"] = chr(65 + it.answer_index)
            d["answer_index"] = it.answer_index
            d["difficulty"] = it.mcq.difficulty
            d["source"] = services.format_pages(it.mcq.page_start, it.mcq.page_end)
            if explanations:
                d["explanation"] = it.mcq.explanation
        items.append(d)
    data = {"title": title, "set": paper.label or None, "instructions": instructions,
            "question_count": len(items), "questions": items}
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------ PDF

def _pdf_fonts():
    """Register a Unicode-capable system font when one is found; else Helvetica."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    pairs = [
        ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
        ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
        ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf"),
        ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for reg, bold in pairs:
        if os.path.exists(reg) and os.path.exists(bold):
            try:
                pdfmetrics.registerFont(TTFont("McqReg", reg))
                pdfmetrics.registerFont(TTFont("McqBold", bold))
                return "McqReg", "McqBold"
            except Exception:
                continue
    return "Helvetica", "Helvetica-Bold"


def _pdf_styles():
    from reportlab.lib.styles import ParagraphStyle
    reg, bold = _pdf_fonts()
    return {
        "reg": reg, "bold": bold,
        "title": ParagraphStyle("t", fontName=bold, fontSize=16, leading=20, alignment=1, spaceAfter=4),
        "sub": ParagraphStyle("s", fontName=bold, fontSize=12, leading=15, alignment=1, spaceAfter=6),
        "body": ParagraphStyle("b", fontName=reg, fontSize=10.5, leading=14, spaceAfter=6),
        "q": ParagraphStyle("q", fontName=reg, fontSize=10.5, leading=14, spaceBefore=8, spaceAfter=3),
        "opt": ParagraphStyle("o", fontName=reg, fontSize=10.5, leading=14, leftIndent=22, firstLineIndent=0, spaceAfter=1),
        "cell": ParagraphStyle("c", fontName=reg, fontSize=9.5, leading=12),
    }


def _pdf_paper(paper, path, title, instructions):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate

    st = _pdf_styles()
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=22 * mm, rightMargin=22 * mm,
                            topMargin=20 * mm, bottomMargin=20 * mm, title=title)
    flow = [Paragraph(escape(title), st["title"])]
    if paper.label:
        flow.append(Paragraph(f"Set {paper.label}", st["sub"]))
    flow.append(Paragraph("Name: ______________________________ &nbsp;&nbsp;&nbsp; Date: ________________", st["body"]))
    if instructions:
        flow.append(Paragraph(f"<i>{escape(instructions)}</i>", st["body"]))
    for n, it in enumerate(paper.items, 1):
        block = [Paragraph(f"<b>{n}.</b>&nbsp;&nbsp;{escape(it.mcq.question)}", st["q"])]
        for j, opt in enumerate(it.options):
            block.append(Paragraph(f"{chr(65 + j)}.&nbsp;&nbsp;&nbsp;{escape(opt)}", st["opt"]))
        flow.append(KeepTogether(block))
    doc.build(flow)


def _pdf_key(paper, path, title, explanations):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle

    st = _pdf_styles()
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=20 * mm, bottomMargin=20 * mm, title=f"{title} key")
    head = f"{title}: answer key" + (f", Set {paper.label}" if paper.label else "")
    flow = [Paragraph(escape(head), st["sub"])]
    headers = ["No.", "Answer", "Difficulty", "Source"] + (["Explanation"] if explanations else [])
    data = [[Paragraph(f"<b>{h}</b>", st["cell"]) for h in headers]]
    for n, it in enumerate(paper.items, 1):
        row = [str(n), chr(65 + it.answer_index), it.mcq.difficulty,
               services.format_pages(it.mcq.page_start, it.mcq.page_end)]
        if explanations:
            row.append(it.mcq.explanation)
        data.append([Paragraph(escape(v), st["cell"]) for v in row])
    widths = [14 * mm, 20 * mm, 22 * mm, 26 * mm] + ([88 * mm] if explanations else [])
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    flow.append(t)
    doc.build(flow)


# ------------------------------------------------------------------ entry point

def export_papers(questions, out_dir, title, instructions, per_paper, n_sets=1, shuffle=True,
                  fmt="pdf", include_key=True, key_explanations=True, seed=None, progress=None):
    """Builds the papers and writes them. Returns the list of written file paths.

    fmt: "pdf" (paper + optional key per set) or "json" (one file per set; answers,
    difficulty, source and explanation are included only when include_key is True).
    progress(pct, msg) is optional and may raise InterruptedError to cancel.
    """
    if fmt == "pdf":
        import reportlab  # noqa: F401  (fail early with a clear ImportError)
    elif fmt != "json":
        raise ValueError(f"Unknown format: {fmt}")
    report = progress or (lambda pct, msg: None)

    report(5, "Building papers")
    papers = build_papers(questions, per_paper, n_sets, shuffle, seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = _safe(title)
    # Preflight all output paths so a collision cannot leave partial exports.
    preflight_paths = []
    for paper in papers:
        p_name, k_name = _names(base, paper, fmt)
        preflight_paths.append(out / p_name)
        if fmt == "pdf" and include_key and k_name:
            preflight_paths.append(out / k_name)
    for target in preflight_paths:
        _assert_safe_new_path(target)
    written = []
    for k, paper in enumerate(papers):
        p_name, k_name = _names(base, paper, fmt)
        label = f"Set {paper.label}" if paper.label else "paper"
        report(10 + int(85 * k / len(papers)), f"Writing {label}")
        if fmt == "json":
            # Re-check immediately before writing.
            _assert_safe_new_path(out / p_name)
            # _json_paper(paper, out / p_name, title, instructions, include_key, key_explanations)
            _write_new_file(
                out / p_name,
                lambda tmp, p=paper: _json_paper(
                    p, tmp, title, instructions, include_key, key_explanations
                ),
            )
            written.append(out / p_name)
            continue
        # Re-check immediately before writing paper/key.
        _assert_safe_new_path(out / p_name)
        if include_key:
            _assert_safe_new_path(out / k_name)
        # _pdf_paper(paper, out / p_name, title, instructions)
        _write_new_file(
            out / p_name,
            lambda tmp, p=paper: _pdf_paper(p, tmp, title, instructions),
        )
        written.append(out / p_name)
        if include_key:
            # _pdf_key(paper, out / k_name, title, key_explanations)
            _write_new_file(
                out / k_name,
                lambda tmp, p=paper: _pdf_key(p, tmp, title, key_explanations),
            )
            written.append(out / k_name)
    report(100, "Done")
    return written
