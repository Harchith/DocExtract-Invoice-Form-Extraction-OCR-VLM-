"""Target schema. A document is auto-accepted only if its extraction passes these checks; otherwise it goes to human review."""
import re
from datetime import date
from typing import Literal
from pydantic import BaseModel, field_validator, model_validator

FIELDS = ["vendor", "invoice_number", "invoice_date", "subtotal", "tax", "total", "currency"]


class Invoice(BaseModel):
    vendor: str
    invoice_number: str
    invoice_date: date
    subtotal: float
    tax: float
    total: float
    currency: Literal["USD", "EUR", "GBP", "INR"]

    @field_validator("vendor")
    @classmethod
    def vendor_ok(cls, v):
        if len(v.strip()) < 2: raise ValueError("vendor is empty")
        return v.strip()

    @field_validator("invoice_number")
    @classmethod
    def number_ok(cls, v):
        v = v.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\-/]{2,24}", v) or not re.search(r"\d", v):
            raise ValueError("invoice_number must be 3-25 characters of letters, digits, '-' or '/' and contain a digit")
        return v

    @field_validator("invoice_date")
    @classmethod
    def date_ok(cls, v):
        if not (date(2000, 1, 1) <= v <= date(2100, 1, 1)): raise ValueError("invoice_date outside 2000-2100")
        return v

    @field_validator("subtotal", "tax", "total")
    @classmethod
    def money_ok(cls, v):
        if v < 0: raise ValueError("amounts must not be negative")
        return v

    @model_validator(mode="after")
    def totals_consistent(self):
        if abs(self.subtotal + self.tax - self.total) > 0.02:
            raise ValueError(f"totals inconsistent: subtotal {self.subtotal} + tax {self.tax} != total {self.total}")
        return self


def validate(d):
    """Returns (Invoice | None, [error strings])."""
    try:
        return Invoice(**{k: d.get(k) for k in FIELDS}), []
    except Exception as e:
        errs = e.errors() if hasattr(e, "errors") else [{"loc": ("?",), "msg": str(e)}]
        return None, [f"{'.'.join(str(x) for x in er['loc']) or 'document'}: {er['msg']}" for er in errs]
