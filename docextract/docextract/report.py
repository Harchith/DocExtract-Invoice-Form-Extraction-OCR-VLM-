"""Markdown tables for the README: python -m docextract.report results/results.json"""
import json, sys
d = json.load(open(sys.argv[1])); c = d["config"]
print(f"{c['n']} synthetic invoices (4 layouts, half clean / half noisy scans). OCR: RapidOCR (PaddleOCR models, ONNX), {d['ocr_seconds_per_doc']:.2f} s per document.\n")
for mode, title in (("real_ocr", "Real OCR (the full pipeline)"), ("oracle_ocr", "Perfect OCR (isolates extractor errors)")):
    if mode not in d["results"]: continue
    print(f"### {title}\n\n| Extractor | Doc accuracy (all 7 fields) | Field accuracy | Passes validation | Accuracy when auto-accepted | Needs review |\n|---|---|---|---|---|---|")
    for n, s in d["results"][mode].items():
        aa = "n/a" if s["auto_accepted_doc_accuracy"] is None else f"{s['auto_accepted_doc_accuracy']:.0%}"
        print(f"| {n} | {s['doc_accuracy']:.0%} | {s['field_accuracy']:.0%} | {s['validation_pass_rate']:.0%} | {aa} | {s['needs_review_rate']:.0%} |")
    print()
r = d["results"]["real_ocr"]; print("Document accuracy by layout (real OCR):\n\n| Extractor | " + " | ".join(next(iter(r.values()))["by_layout"]) + " | clean | noisy |\n|---|" + "---|" * (len(next(iter(r.values()))["by_layout"]) + 2))
for n, s in r.items(): print(f"| {n} | " + " | ".join(f"{v:.0%}" for v in s["by_layout"].values()) + f" | {s['by_noise'].get('clean', 0):.0%} | {s['by_noise'].get('noisy', 0):.0%} |")
