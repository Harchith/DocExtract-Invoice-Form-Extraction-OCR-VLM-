import pytest
pytest.importorskip("rapidocr_onnxruntime"); pytest.importorskip("fastapi"); pytest.importorskip("multipart")
from fastapi.testclient import TestClient
from docextract import synth
from docextract.api import app
from docextract.ocr import OCR


def test_ocr_reads_text(tmp_path):
    d = synth.generate(str(tmp_path), 4, seed=1)[0]; boxes = OCR().read(d["image"])
    assert len(boxes) > 5 and any(c.isdigit() for b in boxes for c in b.text)


def test_api_roundtrip(tmp_path):
    d = synth.generate(str(tmp_path), 4, seed=1)[0]; c = TestClient(app)
    assert c.get("/health").json() == {"status": "ok"}
    r = c.post("/extract", files={"file": ("inv.png", open(d["image"], "rb"), "image/png")}); assert r.status_code == 200
    j = r.json(); assert set(j) >= {"fields", "valid", "needs_review", "errors", "extractor"} and j["needs_review"] == (not j["valid"])
    assert c.post("/extract", files={"file": ("x.png", b"", "image/png")}).status_code == 400
