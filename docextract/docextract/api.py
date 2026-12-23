"""POST /extract with an invoice image -> validated JSON plus a needs_review flag. GET /health.
  uvicorn docextract.api:app --port 8000
Extractor is chosen by DOCEXTRACT_MODE: layout (default) | regex. Set DOCEXTRACT_LLM=<hf model id> to try the LLM first and fall back to layout."""
import os, tempfile
from fastapi import FastAPI, File, HTTPException, UploadFile
from .extractors import LayoutExtractor, RegexBaseline
from .schema import validate

app = FastAPI(title="DocExtract")
_state = {}


def _get():
    if "ocr" not in _state:
        from .ocr import OCR
        _state["ocr"] = OCR()
        ex = RegexBaseline() if os.environ.get("DOCEXTRACT_MODE") == "regex" else LayoutExtractor()
        if os.environ.get("DOCEXTRACT_LLM"):
            from .llm_extract import FallbackExtractor, HFTextGenerator, LLMExtractor
            ex = FallbackExtractor(LLMExtractor(HFTextGenerator(os.environ["DOCEXTRACT_LLM"])), ex)
        _state["ex"] = ex
    return _state["ocr"], _state["ex"]


@app.get("/health")
def health(): return {"status": "ok"}


@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    data = await file.read()
    if not data: raise HTTPException(400, "empty file")
    suffix = os.path.splitext(file.filename or "")[1] or ".png"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f: f.write(data); path = f.name
    try:
        ocr, ex = _get()
        try: boxes = ocr.read(path)
        except Exception as e: raise HTTPException(422, f"could not read image: {e}")
        pred = ex.extract(boxes, path); meta = pred.pop("_meta", {}) or {}
        inv, errors = validate(pred)
        return {"fields": inv.model_dump(mode="json") if inv else pred, "valid": inv is not None, "needs_review": inv is None, "errors": errors,
                "extractor": ex.name, "ocr_boxes": len(boxes), "attempts": meta.get("attempts", 1)}
    finally:
        os.unlink(path)
