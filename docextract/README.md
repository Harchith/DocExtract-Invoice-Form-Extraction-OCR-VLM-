# DocExtract: invoice OCR + validated structured extraction

Turns an invoice image into validated JSON (vendor, invoice number, date, subtotal, tax, total, currency) and flags documents that need human review instead of guessing.

**Pipeline:** image → OCR (RapidOCR, which runs PaddleOCR PP-OCR models on ONNX) → extractor → Pydantic validation (including `subtotal + tax = total`) → `needs_review` flag.

**Extractors compared**
| Name | What it is |
|---|---|
| `regex` | Baseline: regular expressions over flattened OCR text |
| `layout` | Uses box positions: label → value to the right or below, vendor = largest top text, picks the candidate set where the arithmetic adds up, repairs a missing value |
| `llm` | Qwen2.5-1.5B-Instruct on the OCR text, with a validate-and-repair loop (the model is shown its own invalid answer and the validation errors) |
| `llm+layout` | LLM first; falls back to `layout` if validation still fails |
| `vlm` | Qwen2-VL-2B reading the image directly (needs a GPU) |

## Data (read this first)
All data is **synthetic**: invoices rendered by `docextract/synth.py` in 4 layouts (classic, label-above, two-column, receipt), with label synonyms, distractor numbers (item counts, tax percentages, phone numbers), USD/EUR/GBP/INR and US/EU/Indian number formats; half are clean, half noisy scans (rotation, blur, low contrast, JPEG). No real customer documents were used. Numbers below are not a claim about real-world invoices.

**Caveat:** the layout extractor was written by looking at this generator, so its 100% on perfect OCR is an upper bound on the generator, not evidence it generalises. The honest comparison is under real OCR.

## Results measured so far (CPU, 100 documents, seed 5)
Real OCR costs about 0.65 s per document on CPU.

### Real OCR (the full pipeline)
| Extractor | Doc accuracy (all 7 fields) | Field accuracy | Passes validation | Accuracy when auto-accepted | Needs review |
|---|---|---|---|---|---|
| regex | 27% | 73% | 53% | 51% | 47% |
| layout | 46% | 89% | 70% | 66% | 30% |

### Perfect OCR (isolates extractor errors)
| Extractor | Doc accuracy | Field accuracy | Passes validation | Accuracy when auto-accepted | Needs review |
|---|---|---|---|---|---|
| regex | 50% | 82% | 75% | 67% | 25% |
| layout | 100% | 100% | 100% | 100% | 0% |

Document accuracy by layout (real OCR): regex 60% classic, 0% label-above, 48% receipt, 0% two-column; layout 64% classic, 56% label-above, 0% receipt, 64% two-column. Clean 50% vs noisy 42% for layout.

**Findings**
- The regex baseline fails structurally (0%) on label-above and two-column layouts, even with perfect OCR, because the value is not on the same line as its label.
- Most of the real-OCR loss is OCR, not extraction: the layout extractor goes from 100% to 46%. Observed OCR errors: dropped decimal points on receipt-style fonts (3882.39 read as 388239; partly repaired by an arithmetic check, receipts still fail), misread currency symbols (€ read as £ or $), dropped spaces, and missed dates.
- Validation helps: auto-accepted documents are more accurate than the full set (66% vs 46% for layout), and 30% are routed to review instead of being silently wrong. Even so, a third of auto-accepted documents still have an error that arithmetic cannot catch (for example a wrong currency).

## Still to run (needs a GPU; use `notebooks/docextract_colab.ipynb`)
LLM, LLM+layout fallback and Qwen2-VL numbers are not measured yet. The code is covered by tests with a fake model (repair loop, fallback) but has not been run against a real model here. Add your results to this README after you run them.

## Run
```bash
pip install -r requirements-ci.txt
python -m pytest -q tests
python -m docextract.evaluate --n 100                      # regex + layout, real and perfect OCR
python -m docextract.evaluate --n 100 --llm-model Qwen/Qwen2.5-1.5B-Instruct [--vlm-model Qwen/Qwen2-VL-2B-Instruct]
uvicorn docextract.api:app --port 8000
curl -F file=@invoice.png localhost:8000/extract
```
Response: `{"fields": {...}, "valid": true, "needs_review": false, "errors": [], "extractor": "layout", ...}`.
Docker: `docker build -t docextract . && docker run -p 8000:8000 docextract`.

## Limits
Synthetic data only; English labels; one currency per document; no tables or line items; the OCR drops decimal points and currency symbols on some fonts.
