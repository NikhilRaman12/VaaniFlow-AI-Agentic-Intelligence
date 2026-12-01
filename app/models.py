"""Pydantic data contracts for AI extraction and deterministic order validation."""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal
from typing import Literal, Optional

from pydantic import BaseModel, Field


class ExtractedOrderItem(BaseModel):
    """Single item extracted from voice or text before catalogue validation."""

    product_query: str = Field(..., min_length=1, description="Spoken or written product name or phrase.")
    sku_hint: Optional[str] = Field(default=None, description="Explicit SKU if mentioned by the customer.")
    quantity: Optional[float] = Field(default=None, description="Numeric quantity requested.")
    unit: Optional[str] = Field(default=None, description="Unit of measure mentioned, if any.")
    notes: Optional[str] = Field(default=None, description="Line-level notes or variant details.")


class ExtractedOrderPayload(BaseModel):
    """Structured JSON schema returned by Gemini or deterministic demo parser."""

    customer_name: Optional[str] = Field(default=None, description="Customer or shop name mentioned in the order.")
    items: list[ExtractedOrderItem] = Field(default_factory=list, description="Extracted product line items.")
    delivery_date_text: Optional[str] = Field(
        default=None, description="Original delivery timing phrase, e.g. 'tomorrow morning'."
    )
    delivery_date_iso: Optional[str] = Field(
        default=None, description="Resolved YYYY-MM-DD delivery date if unambiguous."
    )
    delivery_instructions: Optional[str] = Field(
        default=None, description="Time window, drop-off, gate, or billing notes."
    )
    additional_notes: Optional[str] = Field(default=None, description="Any extra remarks from the customer.")
    detected_language: Optional[str] = Field(
        default=None, description="Primary language or mixed language detected (e.g. English, Telugu, Hindi)."
    )
    transcript: Optional[str] = Field(
        default=None, description="Transcript of spoken audio or normalized text summary."
    )


class AIExtractionResult(BaseModel):
    """Wrapper around extraction outcome with honest mode & safe error metadata."""

    success: bool
    mode: Literal["gemini_audio", "gemini_text", "deterministic_demo"]
    payload: Optional[ExtractedOrderPayload] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    model_used: Optional[str] = None


LineIssueCode = Literal[
    "ambiguous_product",
    "unknown_product",
    "missing_quantity",
    "invalid_quantity",
    "unit_mismatch",
    "insufficient_stock",
    "out_of_stock",
]


class DraftLineItem(BaseModel):
    """Validated draft line item bound strictly to Python catalogue records."""

    line_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    raw_product_text: str = ""
    raw_sku_hint: Optional[str] = None
    matched_sku: Optional[str] = None
    product_name: Optional[str] = None
    category: Optional[str] = None
    catalogue_unit: Optional[str] = None
    requested_unit: Optional[str] = None
    quantity: Optional[int] = None
    raw_quantity: Optional[float] = None
    unit_price: Decimal = Decimal("0.00")
    available_qty: int = 0
    line_total: Decimal = Decimal("0.00")
    candidate_skus: list[str] = Field(default_factory=list)
    issues: list[LineIssueCode] = Field(default_factory=list)
    issue_messages: list[str] = Field(default_factory=list)
    notes: Optional[str] = None


CustomerResolutionStatus = Literal["matched", "ambiguous", "unmatched", "missing"]


class DraftOrder(BaseModel):
    """Complete reviewable order draft prior to explicit SQLite confirmation."""

    draft_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    industry_id: str
    source: Literal["voice", "text", "sample", "manual"] = "text"
    extraction_mode: Literal["gemini_audio", "gemini_text", "deterministic_demo", "manual"] = "deterministic_demo"
    raw_input_text: str = ""
    transcript: Optional[str] = None
    detected_language: Optional[str] = None
    raw_customer_name: Optional[str] = None
    matched_customer_id: Optional[str] = None
    matched_customer_name: Optional[str] = None
    customer_resolution_status: CustomerResolutionStatus = "missing"
    customer_candidates: list[str] = Field(default_factory=list)
    delivery_date: dt.date = Field(default_factory=lambda: dt.date.today() + dt.timedelta(days=1))
    delivery_instructions: str = ""
    additional_notes: str = ""
    tax_rate: Decimal = Decimal("0.05")
    items: list[DraftLineItem] = Field(default_factory=list)
    subtotal: Decimal = Decimal("0.00")
    tax_amount: Decimal = Decimal("0.00")
    grand_total: Decimal = Decimal("0.00")
    blocking_errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    is_confirmable: bool = False
