"""LLM / vision-language extraction with schema validation and a repair loop:
ask for JSON -> validate with Pydantic -> if invalid, send the model its own answer plus the validation errors and ask again."""
import json, re
from .ocr import ocr_text
from .parsing import parse_amount, parse_date
from .schema import validate, FIELDS

SYSTEM = "You extract structured data from invoices. Reply with one JSON object and nothing else."
PROMPT = """Extract these fields from the invoice below and return ONLY a JSON object with exactly these keys:
vendor (the company that issued the invoice, not the customer), invoice_number, invoice_date (YYYY-MM-DD; numeric dates are day-first),
subtotal, tax, total (plain numbers: no currency symbols, no thousands separators, '.' as the decimal mark), currency (one of USD, EUR, GBP, INR).

{body}"""


def parse_reply(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    if not m: return None
    try: d = json.loads(m.group(0))
    except json.JSONDecodeError: return None
    if not isinstance(d, dict): return None
    for k in ("subtotal", "tax", "total"):
        if isinstance(d.get(k), str): d[k] = parse_amount(d[k])
    if isinstance(d.get("invoice_date"), str) and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d["invoice_date"].strip()):
        d["invoice_date"] = parse_date(d["invoice_date"]) or d["invoice_date"]
    return d


def extract_with_repair(ask, retries=2):
    """ask(extra_text) -> raw model reply. Returns (fields, meta)."""
    extra, last, meta = "", {}, dict(attempts=0, valid=False, errors=[])
    for attempt in range(retries + 1):
        raw = ask(extra); meta["attempts"] = attempt + 1; d = parse_reply(raw)
        if d is None:
            meta["errors"] = ["reply was not a JSON object"]; extra = f"\n\nYour previous reply was not valid JSON:\n{raw[:400]}\nReply with the JSON object only."; continue
        last = {k: d.get(k) for k in FIELDS}; inv, errs = validate(last); meta["errors"] = errs
        if inv is not None: meta["valid"] = True; break
        extra = f"\n\nYour previous answer was:\n{json.dumps(last)}\nIt failed validation: {'; '.join(errs)}.\nLook at the invoice again and return the corrected JSON only."
    out = {k: last.get(k) for k in FIELDS}; out["_meta"] = meta; return out


class LLMExtractor:
    """Text LLM over the OCR text. `gen(system, prompt) -> str`."""
    def __init__(self, gen, retries=2, name="llm"): self.gen, self.retries, self.name = gen, retries, name

    def extract(self, boxes, image_path=None):
        body = f"OCR text of the invoice:\n{ocr_text(boxes)}"
        return extract_with_repair(lambda extra: self.gen(SYSTEM, PROMPT.format(body=body) + extra), self.retries)


class FallbackExtractor:
    """Use the primary extractor when its answer passes validation, otherwise the secondary one (production-style routing)."""
    def __init__(self, primary, secondary, name="llm+layout"): self.p, self.s, self.name = primary, secondary, name

    def extract(self, boxes, image_path=None):
        a = self.p.extract(boxes, image_path)
        if a["_meta"]["valid"]: return a
        b = self.s.extract(boxes, image_path); b["_meta"] = dict(attempts=a["_meta"]["attempts"], valid=validate(b)[0] is not None, errors=a["_meta"]["errors"], fallback=True); return b


class HFTextGenerator:
    def __init__(self, model="Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens=300):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model); dt = torch.float16 if torch.cuda.is_available() else torch.float32
        try: self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dt, device_map="auto")      # transformers >= 4.56 / 5.x
        except TypeError: self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dt, device_map="auto")
        self.max_new = max_new_tokens

    def __call__(self, system, prompt):
        import torch
        text = self.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=False, pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
