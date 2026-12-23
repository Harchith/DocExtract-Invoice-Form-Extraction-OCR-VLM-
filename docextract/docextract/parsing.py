"""Number, date and currency parsing that tolerates OCR damage (dropped spaces, mixed locales)."""
import re
from datetime import date

MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_NUM = re.compile(r"\d[\d.,]*\d|\d")


def strip_percent(s):
    return re.sub(r"\(\s*\d+(?:[.,]\d+)?\s*%\s*\)|\d+(?:[.,]\d+)?\s*%", " ", s)


def parse_amount(s):
    m = _NUM.search(strip_percent(s))
    if not m: return None
    t = m.group(0)
    if "," in t and "." in t: dec = "," if t.rfind(",") > t.rfind(".") else "."
    elif "," in t: dec = "," if t.count(",") == 1 and re.fullmatch(r".*,\d{1,2}", t) else None
    elif "." in t: dec = "." if t.count(".") == 1 and len(t.split(".")[1]) != 3 else None
    else: dec = None
    digits = re.sub(r"[.,]", "", t if dec is None else t[:t.rfind(dec)]) + ("." + re.sub(r"[.,]", "", t[t.rfind(dec) + 1:]) if dec else "")
    try: return float(digits)
    except ValueError: return None


def _mk(y, m, d):
    try: return date(int(y), int(m), int(d)).isoformat()
    except ValueError: return None


def parse_date(s):
    """Day-first for numeric dates (DD/MM/YYYY). Returns ISO string or None."""
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m: return _mk(*m.groups())
    m = re.search(r"(\d{1,2})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{4})", s)
    if m: return _mk(m.group(3), m.group(2), m.group(1))
    m = re.search(r"(\d{1,2})\s*([A-Za-z]{3,9})\.?,?\s*(\d{4})", s)
    if m and m.group(2)[:3].lower() in MONTHS: return _mk(m.group(3), MONTHS[m.group(2)[:3].lower()], m.group(1))
    m = re.search(r"([A-Za-z]{3,9})\.?\s*(\d{1,2})\s*,?\s*(\d{4})", s)
    if m and m.group(1)[:3].lower() in MONTHS: return _mk(m.group(3), MONTHS[m.group(1)[:3].lower()], m.group(2))
    return None


def detect_currency(text):
    t = text
    if "€" in t or re.search(r"\bEUR\b|MwSt", t, re.I): return "EUR"
    if "£" in t: return "GBP"
    if "$" in t: return "USD"
    if "₹" in t or re.search(r"\bINR\b|\bRs\b|\bGST", t, re.I): return "INR"
    if re.search(r"\bVAT\b", t, re.I): return "EUR" if re.search(r"\d,\d{2}\b(?!\d)", t) and not re.search(r"\d\.\d{2}\b", t) else "GBP"
    if re.search(r"\d,\d{2}\b(?!\d)", t) and not re.search(r"\d\.\d{2}\b", t): return "EUR"
    return "USD"
