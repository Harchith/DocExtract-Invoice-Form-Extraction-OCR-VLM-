"""OCR wrapper. Uses RapidOCR (PaddleOCR PP-OCR models converted to ONNX, bundled in the pip package) and caches results."""
import hashlib, json, os, time
from dataclasses import dataclass, asdict


@dataclass
class Box:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float = 1.0

    @property
    def h(self): return self.y1 - self.y0
    @property
    def cy(self): return (self.y0 + self.y1) / 2
    @property
    def cx(self): return (self.x0 + self.x1) / 2


def lines(boxes, tol=0.6):
    """Group boxes into reading-order text lines (top to bottom, left to right)."""
    out = []
    for b in sorted(boxes, key=lambda b: (b.cy, b.x0)):
        for ln in out:
            if abs(ln[0].cy - b.cy) < tol * max(ln[0].h, b.h): ln.append(b); break
        else: out.append([b])
    return [sorted(ln, key=lambda b: b.x0) for ln in out]


def ocr_text(boxes):
    return "\n".join(" ".join(b.text for b in ln) for ln in lines(boxes))


class OCR:
    def __init__(self, cache_dir=None):
        from rapidocr_onnxruntime import RapidOCR
        self.engine, self.cache_dir, self.seconds = RapidOCR(), cache_dir, 0.0
        if cache_dir: os.makedirs(cache_dir, exist_ok=True)

    def read(self, image_path):
        key = hashlib.sha1(open(image_path, "rb").read()).hexdigest()[:20]; cp = os.path.join(self.cache_dir, key + ".json") if self.cache_dir else None
        if cp and os.path.exists(cp): return [Box(**b) for b in json.load(open(cp))]
        import numpy as np
        from PIL import Image
        arr = np.asarray(Image.open(image_path).convert("RGB"))[:, :, ::-1].copy(); t0 = time.perf_counter()
        res, _ = self.engine(arr); self.seconds += time.perf_counter() - t0
        boxes = [Box(t, float(min(p[0] for p in bx)), float(min(p[1] for p in bx)), float(max(p[0] for p in bx)), float(max(p[1] for p in bx)), float(c)) for bx, t, c in (res or [])]
        if cp: json.dump([asdict(b) for b in boxes], open(cp, "w"))
        return boxes
