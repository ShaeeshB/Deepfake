"""docs/Research_Paper_Draft.pdf: typesets docs/paper.md (the single source of the paper's text and numbers) with numbered references
resolved from docs/references.bib. Supports the Markdown the paper uses: headings, paragraphs, pipe tables, bullet lists, **bold**,
*italic*, `code`, [text](link), [@key; @key] citations, and figure lines of the form *Figure N: `docs/figures/x.png`. Caption.*"""
import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.bibtools import bib_entries, esc, fmt_ref

FD = Path("/usr/share/fonts/noto")
for n, f in (("SR", "NotoSerif-Regular"), ("SR-B", "NotoSerif-Bold"), ("SR-I", "NotoSerif-Italic"), ("SR-BI", "NotoSerif-BoldItalic"), ("NM", "NotoSansMono-Regular")):
    pdfmetrics.registerFont(TTFont(n, str(FD / f"{f}.ttf")))
pdfmetrics.registerFontFamily("SR", normal="SR", bold="SR-B", italic="SR-I", boldItalic="SR-BI")

BK, GR = colors.HexColor("#111111"), colors.HexColor("#555555")
st = dict(
    title=ParagraphStyle("t", fontName="SR-B", fontSize=16, leading=20, alignment=TA_CENTER, spaceAfter=7),
    auth=ParagraphStyle("a", fontName="SR-I", fontSize=9.5, leading=12.5, alignment=TA_CENTER, textColor=GR, spaceAfter=10),
    h1=ParagraphStyle("h1", fontName="SR-B", fontSize=11.5, leading=15, spaceBefore=11, spaceAfter=4, keepWithNext=1),
    h2=ParagraphStyle("h2", fontName="SR-BI", fontSize=10, leading=13, spaceBefore=6, spaceAfter=2, keepWithNext=1),
    body=ParagraphStyle("b", fontName="SR", fontSize=9.6, leading=13.2, alignment=TA_JUSTIFY, spaceAfter=5),
    abs=ParagraphStyle("ab", fontName="SR", fontSize=9.2, leading=12.4, alignment=TA_JUSTIFY, leftIndent=10, rightIndent=10, spaceAfter=6),
    cap=ParagraphStyle("c", fontName="SR-I", fontSize=8.6, leading=11.2, alignment=TA_JUSTIFY, spaceBefore=3, spaceAfter=8),
    cell=ParagraphStyle("ce", fontName="SR", fontSize=8.1, leading=10.2), cellb=ParagraphStyle("cb", fontName="SR-B", fontSize=8.1, leading=10.2),
    bul=ParagraphStyle("bu", fontName="SR", fontSize=9.6, leading=13, leftIndent=14, bulletIndent=3, alignment=TA_JUSTIFY, spaceAfter=3),
    ref=ParagraphStyle("r", fontName="SR", fontSize=8.6, leading=11.2, leftIndent=18, firstLineIndent=-18, spaceAfter=3))
WIDTH = 170  # mm of text width


# ---------------------------------------------------------------- inline markdown
BIB, ORDER = bib_entries(), []


def cite(m):
    nums = []
    for k in (x.strip().lstrip("@") for x in m.group(1).split(";")):
        if k not in BIB: raise SystemExit(f"citation {k} missing from docs/references.bib")
        if k not in ORDER: ORDER.append(k)
        nums.append(str(ORDER.index(k) + 1))
    return "[" + ", ".join(nums) + "]"


def inline(s):
    codes = []
    s = re.sub(r"`([^`]+)`", lambda m: codes.append(m.group(1)) or f"\x00{len(codes) - 1}\x00", s)
    s = esc(s)
    s = re.sub(r"\[(@[^\]]+)\]", cite, s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    return re.sub("\x00(\\d+)\x00", lambda m: f"<font name='NM' size='8'>{esc(codes[int(m.group(1))])}</font>", s)


# ---------------------------------------------------------------- blocks
def table(lines):
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines if not re.match(r"^\|[\s:|-]+\|$", l.strip())]
    n = max(len(r) for r in rows); rows = [r + [""] * (n - len(r)) for r in rows]
    lens = [max(len(re.sub(r"[*`]", "", r[j])) for r in rows) for j in range(n)]
    head = [max([len(x) for x in re.sub(r"[*`]", "", c).split()] + [1]) for c in rows[0]]   # longest word of each header must fit
    w = [max(10, 1.3 * h + 3, min(70, L)) for h, L in zip(head, lens)]; w = [WIDTH * x / sum(w) for x in w]
    data = [[Paragraph(inline(c), st["cellb"] if i == 0 else st["cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[x * mm for x in w], hAlign="CENTER", repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 1, BK), ("LINEBELOW", (0, 0), (-1, 0), .5, BK), ("LINEBELOW", (0, -1), (-1, -1), 1, BK),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    return [t, Spacer(1, 8)]


def figure(path, caption, w=150):
    from PIL import Image as PI
    iw, ih = PI.open(path).size
    return [KeepTogether([Image(path, width=w * mm, height=w * mm * ih / iw, hAlign="CENTER"), Paragraph(caption, st["cap"])])]


def render(md):
    out, para, lines, i, section = [], [], md.splitlines(), 0, ""
    def flush():
        if para:
            text = " ".join(x.strip() for x in para)
            out.append(Paragraph(inline(text), st["abs" if section == "Abstract" else "body"])); para.clear()
    while i < len(lines):
        l = lines[i]
        if l.startswith("|"):
            flush(); block = []
            while i < len(lines) and lines[i].startswith("|"): block.append(lines[i]); i += 1
            out += table(block); continue
        m = re.match(r"^\*Figure (\d+): `([^`]+)`\.\s*(.*)\*$", l.strip())
        if m:
            flush(); out += figure(m.group(2), inline(f"**Figure {m.group(1)}.** {m.group(3)}")); i += 1; continue
        if l.startswith("# "):
            flush(); out.append(Paragraph(inline(l[2:]), st["title"]))
        elif l.startswith("## "):
            flush(); section = l[3:].strip()
            if section == "References": break
            out.append(Paragraph(inline(section), st["h1"]))
        elif l.startswith("### "):
            flush(); out.append(Paragraph(inline(l[4:]), st["h2"]))
        elif re.match(r"^\s*[-*] ", l) and not l.strip().startswith("**"):
            flush(); item = [re.sub(r"^\s*[-*] ", "", l)]; i += 1
            while i < len(lines) and lines[i].startswith("  ") and lines[i].strip(): item.append(lines[i].strip()); i += 1
            out.append(Paragraph(inline(" ".join(item)), st["bul"], bulletText="•")); continue
        elif not l.strip():
            flush()
        elif l.startswith("*Draft") and not out[1:]:
            flush(); out.append(Paragraph(inline(l.strip()), st["auth"]))
        else:
            para.append(l)
        i += 1
    flush(); return out


S = render(Path("docs/paper.md").read_text())
S += [Paragraph("References", st["h1"])] + [Paragraph(f"[{i}] {fmt_ref(BIB[k])}", st["ref"]) for i, k in enumerate(ORDER, 1)]


def foot(c, d):
    c.saveState(); c.setFont("SR", 8); c.setFillColor(GR); c.drawCentredString(105 * mm, 10 * mm, f"{d.page}"); c.drawString(20 * mm, 10 * mm, "DRAFT"); c.restoreState()


SimpleDocTemplate("docs/Research_Paper_Draft.pdf", pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=20 * mm,
                  title="Detecting fully AI-generated video under generator and real-source shift: draft manuscript", author="TBD").build(S, onFirstPage=foot, onLaterPages=foot)
print("wrote docs/Research_Paper_Draft.pdf", len(ORDER), "references")
