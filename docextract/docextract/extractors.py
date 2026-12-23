"""Two non-LLM extractors.
RegexBaseline: first-attempt regular expressions over the OCR text.
LayoutExtractor: uses OCR box positions (label -> value to the right or below), skips distractor labels,
and resolves candidates with the arithmetic check subtotal + tax = total."""
import itertools, re
from .ocr import ocr_text
from .parsing import parse_amount, parse_date, detect_currency, strip_percent

LBL = dict(
    invoice_number=r"(?i)^\s*(?:invoice|inv|bill)\s*\.?\s*(?:no\b|number\b|#)\s*\.?\s*[:#]?",
    invoice_date=r"(?i)^\s*(?:invoice\s*date|dated?|issued)\b\s*[:.]?",
    subtotal=r"(?i)^\s*(?:sub\s*total|net\s*amount)\b\s*[:.]?",
    tax=r"(?i)^\s*(?:sales\s*tax|tax|vat|mwst|gst)\b\s*(?:\(\s*\d+\s*%\s*\))?\s*[:.]?",
    total=r"(?i)^\s*(?:grand\s*total|total\s*payable|amount\s*due|balance\s*due|total)\b(?!\s*items)\s*[:.]?",
)
VENDOR_SKIP = re.compile(r"(?i)invoice|bill\s*to|receipt|^ph\b|cust|date|total")


class RegexBaseline:
    name = "regex"

    def extract(self, boxes, image_path=None):
        text = ocr_text(boxes); ls = [l for l in text.split("\n") if l.strip()]
        out = dict(vendor=ls[0].strip() if ls else None, invoice_number=None, invoice_date=parse_date(text), subtotal=None, tax=None, total=None, currency=detect_currency(text))
        m = re.search(r"(?i)\b(?:invoice|inv|bill)\.?\s*(?:no|number|#)\.?\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-/]{2,24})", text)
        out["invoice_number"] = m.group(1) if m else None
        m = re.search(r"(?i)(?:sub\s*total|net\s*amount)[^\d\n]{0,40}?(\d[\d.,]*)", strip_percent(text)); out["subtotal"] = parse_amount(m.group(1)) if m else None
        m = re.search(r"(?i)(?:tax|vat|mwst|gst)[^\d\n]{0,40}(\d[\d.,]*)", strip_percent(text)); out["tax"] = parse_amount(m.group(1)) if m else None
        ms = re.findall(r"(?i)(?:grand\s*total|total\s*payable|amount\s*due|balance\s*due|total)(?!\s*items)[^\d\n]{0,40}?(\d[\d.,]*)", strip_percent(text))
        out["total"] = parse_amount(ms[-1]) if ms else None
        return out


class LayoutExtractor:
    name = "layout"

    @staticmethod
    def _neighbours(lab, boxes):
        right = sorted([b for b in boxes if b is not lab and b.x0 >= lab.x1 - 6 and abs(b.cy - lab.cy) <= 0.6 * max(b.h, lab.h)], key=lambda b: b.x0)
        below = sorted([b for b in boxes if b is not lab and 0 <= b.y0 - lab.y1 <= 2.5 * lab.h + 14 and abs(b.cx - lab.cx) <= 0.6 * max(b.x1 - b.x0, lab.x1 - lab.x0) + 20], key=lambda b: b.y0)
        return [b.text for b in right[:2]] + [b.text for b in below[:1]]

    def _candidates(self, field, boxes, parse):
        out = []
        for lab in boxes:
            m = re.search(LBL[field], lab.text)
            if not m: continue
            for s in [lab.text[m.end():]] + self._neighbours(lab, boxes):
                v = parse(s)
                if v is not None: out.append(v); break
        return out

    def extract(self, boxes, image_path=None):
        text = " ".join(b.text for b in boxes)
        top = sorted({round(b.cy / 8) for b in boxes})[:6]
        cand = [b for b in boxes if round(b.cy / 8) in top and not VENDOR_SKIP.search(b.text) and len(b.text) > 2]
        vendor = max(cand, key=lambda b: (round(b.h), -b.cy)).text.strip() if cand else None
        num = None
        for lab in boxes:
            m = re.search(LBL["invoice_number"], lab.text)
            if not m: continue
            for s in [lab.text[m.end():]] + self._neighbours(lab, boxes):
                t = re.search(r"[A-Za-z0-9][A-Za-z0-9\-/]{2,24}", s.strip(" :#"))
                if t and re.search(r"\d", t.group(0)): num = t.group(0); break
            if num: break
        dates = self._candidates("invoice_date", boxes, parse_date); date_ = dates[0] if dates else None
        sub, tax, tot = (self._candidates(f, boxes, parse_amount) for f in ("subtotal", "tax", "total"))
        def _dp(vals):   # OCR sometimes drops the decimal point: 388239 for 3882.39. Offer v/100 as a fallback candidate.
            return list(vals) + [round(v / 100, 2) for v in vals if float(v).is_integer() and v >= 1000]
        pick = None
        for s, t, T in itertools.product(_dp(sub) or [None], _dp(tax) or [None], _dp(tot) or [None]):
            if None not in (s, t, T) and abs(s + t - T) <= 0.02: pick = (s, t, T); break
        if pick is None:                                         # arithmetic repair when one value is missing or unreadable
            s, t, T = (sub or [None])[0], (tax or [None])[0], (tot or [None])[0]
            if T is not None and s is not None and t is None: t = round(T - s, 2)
            elif T is not None and t is not None and s is None: s = round(T - t, 2)
            elif s is not None and t is not None and T is None: T = round(s + t, 2)
            pick = (s, t, T)
        return dict(vendor=vendor, invoice_number=num, invoice_date=date_, subtotal=pick[0], tax=pick[1], total=pick[2], currency=detect_currency(text))
