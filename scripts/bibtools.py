"""Bibliography helpers for the PDF scripts: parse docs/references.bib and format entries as reportlab-safe text."""
import re
from pathlib import Path

esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def bib_entries(path="docs/references.bib"):
    text = Path(path).read_text(); out = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\}\s*(?=@|\Z)", text, re.S):
        fields = dict((k.lower(), re.sub(r"\s+", " ", v).strip()) for k, v in re.findall(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", m.group(3)))
        out[m.group(2).strip()] = fields
    return out


def fmt_authors(a):
    names = [n.strip() for n in a.split(" and ")]
    def one(n):
        if "," in n:
            last, first = [x.strip() for x in n.split(",", 1)]
            return " ".join(p[0] + "." for p in first.replace("-", " ").split() if p) + " " + last
        return n
    others = names[-1].lower() == "others"; names = [one(n) for n in names if n.lower() != "others"]
    return ", ".join(names[:6]) + (", et al." if len(names) > 6 or others else "")


def detex(s):
    s = s.replace("{\\ss}", "ß").replace('{\\"o}', "ö").replace('{\\"u}', "ü").replace('{\\"a}', "ä").replace("{\\'e}", "é").replace("--", "–")
    return esc(re.sub(r"[{}]", "", s))


def fmt_ref(e):
    venue = e.get("booktitle") or e.get("journal") or e.get("publisher") or e.get("howpublished") or ""
    parts = [detex(fmt_authors(e.get("author", ""))) + ".", detex(e.get("title", "")) + ".", f"<i>{detex(venue)}</i>," if venue else "", e.get("year", "") + "."]
    if e.get("doi"): parts.append(f"doi:{esc(e['doi'])}.")
    return " ".join(p for p in parts if p)
