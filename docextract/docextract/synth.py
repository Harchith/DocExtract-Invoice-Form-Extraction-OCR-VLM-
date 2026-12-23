"""Synthetic invoices with exact ground truth. 4 layouts, label synonyms, distractor numbers/dates, mixed currencies and
number formats, and optional scan noise. render() also returns the exact text boxes ("oracle OCR") so extractor logic
can be tested separately from OCR errors."""
import io, json, os, random
from datetime import date, timedelta
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from .ocr import Box

FD = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
VENDORS = ["Zenwave Technologies", "Orbitek Supplies", "Lumina Foods Pvt Ltd", "Cobaltix Systems", "Nimbus Labs", "Quantro Logistics", "Veridian Health Care",
           "Altaris Textiles", "Pinnacle Dynamics", "Brightforge Tools", "Helixa Pharma", "Stratus Cloud Services", "Kestrel Print House", "Tessera Interiors",
           "Aurora Grid Energy", "Palisade Security", "Ironleaf Hardware", "Skyharbor Travel", "Driftwood Studio", "Granite Peak Builders"]
CUSTOMERS = ["Meera Joshi", "Rohan Gupta", "Blue Orchid Hotels", "Sana Verma", "Kabir Textiles", "Isha Menon", "Northwind Traders", "Dev Patil"]
ITEMS = ["Consulting hours", "Office chairs", "Printer cartridges", "Cloud hosting", "Safety gloves", "Laptop stand", "Steel brackets", "Packaging boxes", "Training session", "Cleaning service"]
L_INV = ["Invoice No", "Invoice #", "Inv. No.", "Bill No", "Invoice Number"]
L_DATE = ["Date", "Invoice Date", "Dated", "Issued"]
L_SUB = ["Subtotal", "Sub Total", "Net Amount"]
L_TAX = {"USD": ["Sales Tax", "Tax"], "GBP": ["VAT", "Tax"], "EUR": ["VAT", "MwSt", "Tax"], "INR": ["GST (18%)", "GST", "Tax"]}
L_TOT = ["Total", "Grand Total", "Amount Due", "Total Payable", "Balance Due"]
DATE_FMTS = ["%d %b %Y", "%d/%m/%Y", "%Y-%m-%d", "%B %d, %Y", "%d-%m-%Y"]
LAYOUTS = ["classic", "label_above", "two_column", "receipt"]


def font(size, bold=False):
    return ImageFont.truetype(os.path.join(FD, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


def fmt_num(v, cur, style):
    s = f"{v:,.2f}"
    if cur == "EUR": s = s.replace(",", "X").replace(".", ",").replace("X", ".")
    elif cur == "INR" and style == "indian" and v >= 1000:
        whole, dec = f"{v:.2f}".split("."); head, tail = whole[:-3], whole[-3:]
        s = (",".join([head[max(i - 2, 0):i] for i in range(len(head), 0, -2)][::-1]) + "," if head else "") + tail + "." + dec
    return s


def fmt_money(v, cur, style):
    n = fmt_num(v, cur, style)
    return {"USD": f"${n}", "GBP": f"£{n}", "EUR": rng_choice(style, [f"{n} €", f"EUR {n}"]), "INR": rng_choice(style, [f"Rs. {n}", f"INR {n}", f"₹{n}"])}[cur]


def rng_choice(style, opts):
    return opts[sum(map(ord, style)) % len(opts)]


def make_truth(rng):
    cur = rng.choice(["USD", "USD", "EUR", "GBP", "INR", "INR"]); n = rng.randint(2, 4)
    items = [(rng.choice(ITEMS), rng.randint(1, 5), round(rng.uniform(10, 800), 2)) for _ in range(n)]
    sub = round(sum(q * p for _, q, p in items), 2); rate = {"USD": .08, "GBP": .20, "EUR": .19, "INR": .18}[cur]; tax = round(sub * rate, 2)
    d = date(2024, 1, 1) + timedelta(days=rng.randint(0, 900))
    num = rng.choice([f"INV-{d.year}-{rng.randint(1000, 99999):05d}", f"A-{rng.randint(10000, 99999)}", f"BL/{d.year % 100}/{rng.randint(100, 9999):04d}", f"{rng.randint(100000, 999999)}"])
    return dict(vendor=rng.choice(VENDORS), invoice_number=num, invoice_date=d.isoformat(), subtotal=sub, tax=tax, total=round(sub + tax, 2), currency=cur,
                _items=items, _customer=rng.choice(CUSTOMERS), _due=(d + timedelta(days=rng.choice([15, 30, 45]))).isoformat(), _po=f"PO-{rng.randint(1000, 9999)}",
                _phone=f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}")


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h; self.img = Image.new("RGB", (w, h), "white"); self.d = ImageDraw.Draw(self.img); self.boxes = []

    def text(self, x, y, s, f, anchor="la", fill=(25, 25, 25)):
        self.d.text((x, y), s, font=f, fill=fill, anchor=anchor); self.boxes.append(Box(s, *self.d.textbbox((x, y), s, font=f, anchor=anchor)))


def render(t, layout, rng):
    cur = t["currency"]; style = rng.choice(["a", "b", "c"]) if cur != "INR" else rng.choice(["indian", "western"]) + rng.choice(["", "x", "xx"])
    money = lambda v: fmt_money(v, cur, style); D = lambda iso, fmt: date.fromisoformat(iso).strftime(fmt)
    dfmt = "%d.%m.%Y" if cur == "EUR" else rng.choice(DATE_FMTS)
    li, ld, ls, lt, lto = rng.choice(L_INV), rng.choice(L_DATE), rng.choice(L_SUB), rng.choice(L_TAX[cur]), rng.choice(L_TOT)
    inv, dat, due = t["invoice_number"], D(t["invoice_date"], dfmt), D(t["_due"], dfmt)
    F, B, S = font(19), font(30, True), font(14)
    rows = [(n, str(q), fmt_num(p, cur, "western"), fmt_num(q * p, cur, "western")) for n, q, p in t["_items"]]
    if layout == "classic":
        c = Canvas(760, 900); c.text(40, 40, t["vendor"], B); c.text(40, 85, f"Ph: {t['_phone']}", S)
        c.text(40, 140, f"{li}: {inv}", F); c.text(40, 175, f"{ld}: {dat}", F); c.text(40, 210, f"Due Date: {due}", F); c.text(420, 140, f"PO No: {t['_po']}", F)
        c.text(40, 265, f"Bill To: {t['_customer']}", F); y = 330
        for x, h in [(40, "Description"), (360, "Qty"), (470, "Rate"), (640, "Amount")]: c.text(x, y, h, font(17, True))
        for i, r in enumerate(rows):
            y = 372 + 36 * i; c.text(40, y, r[0], F); c.text(375, y, r[1], F); c.text(470, y, r[2], F); c.text(720, y, r[3], F, "ra")
        y = 372 + 36 * len(rows) + 40; c.text(40, y + 80, f"Total Items: {len(rows)}", F)
        for k, (lab, val, bold) in enumerate([(ls, t["subtotal"], False), (lt, t["tax"], False), (lto, t["total"], True)]):
            c.text(430, y + 40 * k, lab, font(20, bold)); c.text(720, y + 40 * k, money(val), font(20, bold), "ra")
    elif layout == "label_above":
        c = Canvas(760, 900); c.text(380, 40, t["vendor"], B, "ma"); c.text(380, 85, f"Ph: {t['_phone']}", S, "ma")
        for x, lab, val in [(40, li.upper(), inv), (300, ld.upper(), dat), (540, "DUE DATE", due)]: c.text(x, 150, lab, S, fill=(110, 110, 110)); c.text(x, 175, val, F)
        c.text(40, 240, f"Bill To: {t['_customer']}", F); y = 300
        for x, h in [(40, "Description"), (360, "Qty"), (470, "Rate"), (640, "Amount")]: c.text(x, y, h, font(17, True))
        for i, r in enumerate(rows):
            y = 342 + 36 * i; c.text(40, y, r[0], F); c.text(375, y, r[1], F); c.text(470, y, r[2], F); c.text(720, y, r[3], F, "ra")
        y = 342 + 36 * len(rows) + 50
        for x, lab, val in [(150, ls.upper(), t["subtotal"]), (380, lt.upper(), t["tax"]), (610, lto.upper(), t["total"])]:
            c.text(x, y, lab, S, "ma", (110, 110, 110)); c.text(x, y + 26, money(val), font(21, True), "ma")
    elif layout == "two_column":
        c = Canvas(760, 900); c.text(40, 40, t["_customer"], font(22)); c.text(40, 75, "Bill To", S, fill=(110, 110, 110)); c.text(720, 40, t["vendor"], B, "ra")
        c.text(40, 160, "INVOICE", font(34, True), fill=(90, 90, 90))
        for k, (lab, val) in enumerate([(li, inv), (ld, dat), ("Due Date", due), ("PO No", t["_po"])]):
            c.text(420, 160 + 34 * k, lab, F); c.text(720, 160 + 34 * k, val, F, "ra")
        y = 340
        for x, h in [(40, "Description"), (360, "Qty"), (470, "Rate"), (640, "Amount")]: c.text(x, y, h, font(17, True))
        for i, r in enumerate(rows):
            y = 380 + 36 * i; c.text(40, y, r[0], F); c.text(375, y, r[1], F); c.text(470, y, r[2], F); c.text(720, y, r[3], F, "ra")
        y = 380 + 36 * len(rows) + 40
        for k, (lab, val, bold) in enumerate([(ls, t["subtotal"], False), (lt, t["tax"], False), (lto, t["total"], True)]):
            c.text(420, y + 40 * k, lab, font(20, bold)); c.text(720, y + 40 * k, money(val), font(20, bold), "ra")
    else:  # receipt
        c = Canvas(520, 900); c.text(260, 40, t["vendor"], font(26, True), "ma"); c.text(260, 80, f"Ph: {t['_phone']}", S, "ma")
        c.text(40, 130, f"{li} {inv}", F); c.text(40, 165, f"{ld} {dat}", F); c.text(40, 200, f"Cust: {t['_customer']}", F); y = 260
        for r in rows: c.text(40, y, f"{r[0][:18]}  {r[1]} x {r[2]}", S); c.text(480, y, r[3], S, "ra"); y += 30
        c.text(40, y + 10, "-" * 44, S); y += 40; c.text(40, y + 130, f"Total Items: {len(rows)}", S)
        for k, (lab, val, bold) in enumerate([(ls, t["subtotal"], False), (lt, t["tax"], False), (lto, t["total"], True)]):
            if rng.random() < 0.5: c.text(40, y + 38 * k, f"{lab} {'.' * (24 - len(lab))} {money(val)}", font(18, bold))      # label and value in one OCR line
            else: c.text(40, y + 38 * k, lab, font(18, bold)); c.text(480, y + 38 * k, money(val), font(18, bold), "ra")
    return c.img, c.boxes


def add_noise(img, rng, level):
    if level == "clean": return img
    im = img.rotate(rng.uniform(-1.5, 1.5), expand=False, fillcolor="white", resample=Image.BICUBIC).filter(ImageFilter.GaussianBlur(rng.uniform(0.7, 1.1)))
    a = np.asarray(im).astype(np.float32); a = 255 - (255 - a) * 0.8 + np.random.default_rng(rng.randint(0, 10**6)).normal(0, 10, a.shape)
    buf = io.BytesIO(); Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=rng.randint(30, 45)); return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def generate(out_dir, n=100, seed=5):
    """n documents, half clean and half noisy, layouts evenly mixed. Writes images + labels.json."""
    rng = random.Random(seed); os.makedirs(out_dir, exist_ok=True); docs = []
    for i in range(n):
        layout, level = LAYOUTS[i % 4], "clean" if (i // 4) % 2 == 0 else "noisy"
        t = make_truth(rng); img, boxes = render(t, layout, rng); img = add_noise(img, rng, level)
        path = os.path.join(out_dir, f"doc_{i:03d}.{'png' if level == 'clean' else 'jpg'}"); img.save(path)
        docs.append(dict(id=f"doc_{i:03d}", image=os.path.abspath(path), layout=layout, noise=level, truth={k: v for k, v in t.items() if not k.startswith("_")},
                         oracle_boxes=[b.__dict__ for b in boxes]))
    json.dump(docs, open(os.path.join(out_dir, "labels.json"), "w"), indent=1); return docs


def load(out_dir):
    return json.load(open(os.path.join(out_dir, "labels.json")))


if __name__ == "__main__":
    import sys
    d = generate(sys.argv[1] if len(sys.argv) > 1 else "data"); print(len(d), "documents written")
