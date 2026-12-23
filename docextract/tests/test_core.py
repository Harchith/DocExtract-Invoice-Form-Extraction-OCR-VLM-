import json, random
import pytest
from docextract import synth
from docextract.extractors import LayoutExtractor, RegexBaseline
from docextract.llm_extract import FallbackExtractor, LLMExtractor, extract_with_repair, parse_reply
from docextract.ocr import Box
from docextract.parsing import detect_currency, parse_amount, parse_date
from docextract.schema import validate

GOOD = dict(vendor="Acme Ltd", invoice_number="INV-1", invoice_date="2024-05-01", subtotal=100.0, tax=18.0, total=118.0, currency="USD")


def test_schema_accepts_good():
    inv, errs = validate(GOOD); assert inv is not None and errs == []


def test_schema_rejects_inconsistent_total():
    inv, errs = validate({**GOOD, "total": 150.0}); assert inv is None and errs


def test_schema_rejects_bad_currency_and_date():
    assert validate({**GOOD, "currency": "XYZ"})[0] is None
    assert validate({**GOOD, "invoice_date": "31/02/2024"})[0] is None


def test_schema_rejects_missing():
    assert validate({**GOOD, "vendor": None})[0] is None


@pytest.mark.parametrize("s,v", [("$1,234.50", 1234.5), ("1.234,50 EUR", 1234.5), ("Rs. 1,23,456.00", 123456.0), ("GST 18%  ₹ 90.00", 90.0), ("abc", None)])
def test_parse_amount(s, v): assert parse_amount(s) == v


@pytest.mark.parametrize("s,v", [("2024-03-05", "2024-03-05"), ("05/03/2024", "2024-03-05"), ("5 Mar 2024", "2024-03-05"), ("March 5, 2024", "2024-03-05"), ("32/13/2024", None)])
def test_parse_date(s, v): assert parse_date(s) == v


def test_detect_currency(): assert detect_currency("Total EUR 10") == "EUR" and detect_currency("Total £ 10") == "GBP"


def test_synth_truth_is_consistent_and_deterministic(tmp_path):
    a = synth.generate(str(tmp_path / "a"), 24, seed=3); b = synth.generate(str(tmp_path / "b"), 24, seed=3)
    assert [d["truth"] for d in a] == [d["truth"] for d in b]
    assert all(validate(d["truth"])[0] is not None for d in a)
    assert {d["layout"] for d in a} == {"classic", "label_above", "two_column", "receipt"}


def test_layout_extractor_perfect_on_oracle_boxes(tmp_path):
    docs = synth.generate(str(tmp_path), 40, seed=4); ex = LayoutExtractor(); bad = 0
    for d in docs:
        p = ex.extract([Box(**b) for b in d["oracle_boxes"]]); p.pop("_meta", None)
        bad += validate(p)[0] is None or any(abs(p[k] - d["truth"][k]) > 0.01 for k in ("subtotal", "tax", "total")) or p["vendor"] != d["truth"]["vendor"]
    assert bad == 0


def test_regex_baseline_is_weaker_than_layout_on_oracle(tmp_path):
    docs = synth.generate(str(tmp_path), 40, seed=4)
    def ok(ex): return sum(validate({k: v for k, v in ex.extract([Box(**b) for b in d["oracle_boxes"]]).items() if k != "_meta"})[0] is not None for d in docs)
    assert ok(LayoutExtractor()) > ok(RegexBaseline())


def test_repair_loop_fixes_invalid_first_answer():
    replies = iter([json.dumps({**GOOD, "total": 999}), json.dumps(GOOD)]); seen = []
    def ask(extra): seen.append(extra); return next(replies)
    out = extract_with_repair(ask, retries=2)
    assert out["_meta"]["valid"] and out["_meta"]["attempts"] == 2 and out["total"] == 118.0
    assert "failed validation" in seen[1]


def test_repair_loop_gives_up_and_flags_invalid():
    out = extract_with_repair(lambda e: "not json at all", retries=1)
    assert not out["_meta"]["valid"] and out["_meta"]["attempts"] == 2


def test_parse_reply_handles_prose_and_string_numbers():
    d = parse_reply('Sure! {"vendor":"A","subtotal":"1,000.00","tax":"0","total":"1,000.00"} done'); assert d["subtotal"] == 1000.0


def test_fallback_uses_layout_when_llm_invalid(tmp_path):
    doc = synth.generate(str(tmp_path), 4, seed=2)[0]; boxes = [Box(**b) for b in doc["oracle_boxes"]]
    llm = LLMExtractor(lambda s, p: "garbage", retries=0); fb = FallbackExtractor(llm, LayoutExtractor())
    out = fb.extract(boxes); assert out["_meta"]["fallback"] and out["_meta"]["valid"]
