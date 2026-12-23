"""Field-level and document-level accuracy of each extractor, with real OCR and with perfect ("oracle") OCR so OCR errors
and extractor errors can be told apart.
  python -m docextract.evaluate --n 100                                   # OCR + regex + layout (CPU)
  python -m docextract.evaluate --n 100 --llm-model Qwen/Qwen2.5-1.5B-Instruct [--vlm-model Qwen/Qwen2-VL-2B-Instruct]   # GPU"""
import argparse, collections, json, os, re
from . import synth
from .extractors import LayoutExtractor, RegexBaseline
from .ocr import OCR, Box
from .schema import FIELDS, validate


def field_ok(k, pred, truth):
    if pred is None: return False
    try:
        if k in ("subtotal", "tax", "total"): return abs(float(pred) - truth) <= 0.01
        if k in ("invoice_date", "currency"): return str(pred).strip().upper() == str(truth).upper()
        norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower()); return norm(pred) == norm(truth)
    except (TypeError, ValueError):
        return False


def summarize(rows):
    n = len(rows); per = {k: sum(r["fields"][k] for r in rows) / n for k in FIELDS}; doc = [all(r["fields"].values()) for r in rows]
    acc = [r for r in rows if r["valid"]]; by = lambda key: {v: sum(d for d, r in zip(doc, rows) if r[key] == v) / sum(r[key] == v for r in rows) for v in sorted({r[key] for r in rows})}
    return dict(n=n, field_accuracy=sum(per.values()) / len(FIELDS), per_field=per, doc_accuracy=sum(doc) / n, by_layout=by("layout"), by_noise=by("noise"),
                validation_pass_rate=len(acc) / n, auto_accepted_doc_accuracy=(sum(all(r["fields"].values()) for r in acc) / len(acc)) if acc else None,
                needs_review_rate=1 - len(acc) / n, mean_attempts=sum(r.get("attempts", 1) for r in rows) / n)


def run(docs, extractors, ocr, oracle_for=("regex", "layout")):
    rows = collections.defaultdict(list)
    for d in docs:
        real = ocr.read(d["image"]); oracle = [Box(**b) for b in d["oracle_boxes"]]
        for ex in extractors:
            for mode, boxes in (("real_ocr", real), ("oracle_ocr", oracle)):
                if mode == "oracle_ocr" and ex.name not in oracle_for: continue
                pred = ex.extract(boxes, d["image"]); meta = pred.pop("_meta", None); inv, errs = validate(pred)
                rows[(mode, ex.name)].append(dict(id=d["id"], layout=d["layout"], noise=d["noise"], pred=pred, truth=d["truth"], valid=inv is not None, errors=errs,
                                                  attempts=(meta or {}).get("attempts", 1), fallback=bool((meta or {}).get("fallback")),
                                                  fields={k: field_ok(k, pred.get(k), d["truth"][k]) for k in FIELDS}))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--seed", type=int, default=5); ap.add_argument("--data-dir", default="data"); ap.add_argument("--out", default="results")
    ap.add_argument("--llm-model", default=""); ap.add_argument("--vlm-model", default=""); ap.add_argument("--retries", type=int, default=2)
    a = ap.parse_args(argv); os.makedirs(a.out, exist_ok=True)
    docs = synth.load(a.data_dir) if os.path.exists(os.path.join(a.data_dir, "labels.json")) else synth.generate(a.data_dir, a.n, a.seed)
    docs = docs[:a.n]; ocr = OCR(os.path.join(a.data_dir, "ocr_cache")); ex = [RegexBaseline(), LayoutExtractor()]
    if a.llm_model:
        from .llm_extract import LLMExtractor, FallbackExtractor, HFTextGenerator
        llm = LLMExtractor(HFTextGenerator(a.llm_model), a.retries); ex += [llm, FallbackExtractor(llm, LayoutExtractor())]
    if a.vlm_model:
        from .vlm_extract import VLMExtractor; ex.append(VLMExtractor(a.vlm_model, a.retries))
    rows = run(docs, ex, ocr, oracle_for=("regex", "layout")); res = dict(config=vars(a), ocr_seconds_per_doc=ocr.seconds / max(len(docs), 1), results={})
    for (mode, name), r in rows.items(): res["results"].setdefault(mode, {})[name] = summarize(r)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=2)
    with open(os.path.join(a.out, "predictions.jsonl"), "w") as f:
        for (mode, name), r in rows.items():
            for x in r: f.write(json.dumps(dict(mode=mode, extractor=name, **x), default=str) + "\n")
    for mode, d in res["results"].items():
        for name, s in d.items(): print(f"{mode:10s} {name:12s} doc acc {s['doc_accuracy']:.0%} | field acc {s['field_accuracy']:.0%} | valid {s['validation_pass_rate']:.0%} | auto-accepted acc {s['auto_accepted_doc_accuracy'] if s['auto_accepted_doc_accuracy'] is None else format(s['auto_accepted_doc_accuracy'], '.0%')}")
    return res


if __name__ == "__main__":
    main()
