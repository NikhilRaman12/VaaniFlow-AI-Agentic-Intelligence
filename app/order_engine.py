"""Deterministic demo parser, catalogue/customer matcher, and Decimal validator."""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Optional

from app.config import MAX_LINE_ITEMS, get_default_tax_rate
from app.models import (
    AIExtractionResult,
    DraftLineItem,
    DraftOrder,
    ExtractedOrderItem,
    ExtractedOrderPayload,
)

_UNIT_SYNONYMS: dict[str, str] = {
    "carton": "carton",
    "cartons": "carton",
    "ctn": "carton",
    "ctns": "carton",
    "box": "box",
    "boxes": "box",
    "pack": "pack",
    "packs": "pack",
    "packet": "pack",
    "packets": "pack",
    "pkt": "pack",
    "pkts": "pack",
    "bag": "bag",
    "bags": "bag",
    "sack": "bag",
    "sacks": "bag",
    "bottle": "bottle",
    "bottles": "bottle",
    "btl": "bottle",
    "btls": "bottle",
    "meter": "meter",
    "meters": "meter",
    "metre": "meter",
    "metres": "meter",
    "mtr": "meter",
    "mtrs": "meter",
    "m": "meter",
    "piece": "piece",
    "pieces": "piece",
    "pcs": "piece",
    "pc": "piece",
    "nos": "piece",
    "no": "piece",
    "roll": "roll",
    "rolls": "roll",
    "tin": "tin",
    "tins": "tin",
    "can": "can",
    "cans": "can",
    "bundle": "bundle",
    "bundles": "bundle",
    "bucket": "bucket",
    "buckets": "bucket",
    "kg": "kg",
    "kgs": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "litre": "litre",
    "litres": "litre",
    "liter": "litre",
    "liters": "litre",
    "ltr": "litre",
    "l": "litre",
    "unit": "unit",
    "units": "unit",
}

_NUMBER_WORDS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "dozen": 12,
    "fifteen": 15,
    "twenty": 20,
    "twenty five": 25,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "hundred": 100,
}

_STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "for",
    "to",
    "with",
    "in",
    "on",
    "and",
    "or",
    "please",
    "order",
    "create",
    "send",
    "add",
    "also",
    "bhejo",
    "pampandi",
    "karo",
    "need",
    "want",
    "product",
    "items",
    "item",
}

_HINGLISH_MARKERS = ("ke liye", "bhejo", "kal", "subah", "karo", "chawal", "sabzi", "tel")
_TENGLISH_MARKERS = ("pampandi", "repu", "noone", "biyyam", "kooragayalu", "mandhu", "eruvu")


def normalize_text(text: str) -> str:
    """Normalize text for deterministic token/phrase comparison."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s\-:]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_unit(unit: Optional[str]) -> Optional[str]:
    """Normalize singular/plural unit strings."""
    if not unit:
        return None
    cleaned = normalize_text(unit)
    return _UNIT_SYNONYMS.get(cleaned, cleaned or None)


def _singularize_token(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("es"):
        if tok.endswith(("xes", "ches", "shes", "sses")):
            return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _tokenize(text: str) -> set[str]:
    tokens = []
    for raw in normalize_text(text).split():
        if raw in _STOPWORDS:
            continue
        tokens.append(_singularize_token(raw))
    return {t for t in tokens if len(t) > 1 or t.isdigit()}


def _quantize_money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


# -----------------------------------------------------------------------------
# Deterministic Demo Parser (No LLM claims — pure rule-based extraction)
# -----------------------------------------------------------------------------
def _detect_demo_language(text: str) -> str:
    lowered = f" {normalize_text(text)} "
    if any(f" {m} " in lowered for m in _TENGLISH_MARKERS):
        return "Telugu/English (mixed)"
    if any(f" {m} " in lowered for m in _HINGLISH_MARKERS):
        return "Hindi/English (mixed)"
    return "English"


def _extract_delivery_info(
    text: str, today: Optional[dt.date] = None
) -> tuple[Optional[str], Optional[str], Optional[str], str]:
    """Extract delivery date phrase, ISO date, instructions, and remaining text."""
    ref_today = today or dt.date.today()
    working = text.strip()

    date_text: Optional[str] = None
    date_iso: Optional[str] = None
    instructions_parts: list[str] = []

    iso_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", working)
    if iso_match:
        try:
            parsed = dt.date.fromisoformat(iso_match.group(1))
            date_text = iso_match.group(1)
            date_iso = parsed.isoformat()
        except ValueError:
            pass

    lowered = working.lower()
    if date_iso is None:
        if re.search(r"\b(tomorrow|kal|repu)\b", lowered):
            date_text = "tomorrow"
            date_iso = (ref_today + dt.timedelta(days=1)).isoformat()
        elif re.search(r"\b(today|aaj|eroju)\b", lowered):
            date_text = "today"
            date_iso = ref_today.isoformat()

    delivery_sentence_patterns = [
        r"(?:deliver|delivery|dispatch|send with|site delivery|kal subah|morning dispatch|urgent dispatch)[^.;\n]*",
        r"\bcheck stock availability\b[^.;\n]*",
        r"\burgent[^.;\n]*",
    ]
    for pat in delivery_sentence_patterns:
        for match in list(re.finditer(pat, working, flags=re.IGNORECASE)):
            phrase = match.group(0).strip(" .,-—")
            # Guard against stripping sentences that actually contain item quantities
            if re.search(r"\b\d+\s+(?:carton|box|pack|bag|bottle|meter|piece|unit|kg|tin|roll|can)\b", phrase, re.I):
                continue
            if phrase and phrase not in instructions_parts:
                instructions_parts.append(phrase)
            working = working.replace(match.group(0), " ")

    delivery_instructions = "; ".join(instructions_parts) if instructions_parts else None
    return date_text, date_iso, delivery_instructions, working


def _extract_customer_phrase(
    text: str, customers: list[dict[str, Any]]
) -> tuple[Optional[str], str]:
    """Extract customer phrase cleanly without swallowing order line items."""
    working = text

    # Pattern 1: explicit "Customer: <Name>"
    m_explicit = re.search(r"\bcustomer\s*:\s*([^.;\n]+)", working, flags=re.IGNORECASE)
    if m_explicit:
        cust = m_explicit.group(1).strip(" ,.")
        working = working.replace(m_explicit.group(0), " ")
        return cust, working

    # Pattern 2: Hinglish/Tenglish "<Name> ke liye" or "<Name> ki"
    m_indic = re.match(r"^\s*(?:order\s+)?([A-Za-z0-9&\-\s]{2,45}?)\s+(?:ke liye|ki)\b", working, flags=re.I)
    if m_indic:
        cust = m_indic.group(1).strip(" ,.")
        working = working.replace(m_indic.group(0), " ", 1)
        return cust, working

    # Pattern 3: "... for <Customer> ..."
    m_for = re.search(
        r"\bfor\s+([A-Za-z0-9&\-\s]{2,45}?)(?=(?:\s*(?:,|\.|;|\n|$|—|\bplease\b|\bsend\b|\bdeliver\b|\burgent\b|\band\s+\d|\band\s+also\b|\balso\b)))",
        working,
        flags=re.IGNORECASE,
    )
    if m_for:
        cust = m_for.group(1).strip(" ,.")
        working = working.replace(m_for.group(0), " ", 1)
        return cust, working

    # Pattern 4: Direct known customer business name or alias inside text
    norm_text = f" {normalize_text(working)} "
    for cust in sorted(customers, key=lambda c: len(c["business_name"]), reverse=True):
        cand_names = [cust["business_name"], *cust.get("aliases", [])]
        for cname in cand_names:
            norm_cname = normalize_text(cname)
            if norm_cname and f" {norm_cname} " in norm_text:
                return cust["business_name"], re.sub(re.escape(cname), " ", working, flags=re.IGNORECASE)

    return None, working


def _replace_number_words(segment: str) -> str:
    out = segment
    for word, num in sorted(_NUMBER_WORDS.items(), key=lambda kv: len(kv[0]), reverse=True):
        out = re.sub(rf"\b{re.escape(word)}\b", str(num), out, flags=re.IGNORECASE)
    return out


def parse_text_deterministically(
    *,
    order_text: str,
    customers: list[dict[str, Any]],
    products: list[dict[str, Any]],
    today: Optional[dt.date] = None,
) -> AIExtractionResult:
    """Rule-based deterministic order parser that works offline without Gemini credentials."""
    cleaned_raw = (order_text or "").strip()
    if not cleaned_raw:
        return AIExtractionResult(
            success=False,
            mode="deterministic_demo",
            error_code="empty_input",
            error_message="Please enter an order message or select a demo scenario.",
        )

    detected_lang = _detect_demo_language(cleaned_raw)
    date_text, date_iso, delivery_instructions, remaining = _extract_delivery_info(cleaned_raw, today=today)
    customer_phrase, remaining = _extract_customer_phrase(remaining, customers)

    # Split remaining body into candidate line segments
    remaining = re.sub(
        r"^(?:please\s+)?(?:create\s+an\s+order|create\s+order|order|send|dispatch|make\s+an\s+order)\b\s*",
        "",
        remaining.strip(),
        flags=re.IGNORECASE,
    )
    remaining = re.sub(r"\b(?:also\s+add|please\s+send|please\s+add|aur|and|plus)\b", "|", remaining, flags=re.I)
    remaining = re.sub(r"[,;\n.&—]+", "|", remaining)
    raw_segments = [s.strip() for s in remaining.split("|") if s.strip()]

    items: list[ExtractedOrderItem] = []
    unit_pattern = "|".join(sorted(_UNIT_SYNONYMS.keys(), key=len, reverse=True))
    qty_item_re = re.compile(
        rf"^(?:add|send|need|order|get|give)?\s*(-?\d+(?:\.\d+)?)\s*(?:({unit_pattern})\b)?\s*(?:of\b)?\s*(.+)$",
        flags=re.IGNORECASE,
    )
    trailing_verb_re = re.compile(r"\s+\b(?:bhejo|pampandi|karo|please|chahiye)\b$", flags=re.IGNORECASE)

    for seg in raw_segments[:MAX_LINE_ITEMS]:
        seg_num = _replace_number_words(seg)
        seg_num = trailing_verb_re.sub("", seg_num).strip()
        if not seg_num:
            continue
        # Skip leftover polite filler phrases
        if normalize_text(seg_num) in {"please", "send", "order", "thanks", "thank you"}:
            continue

        match = qty_item_re.match(seg_num)
        if match:
            qty_val = float(match.group(1))
            raw_unit = match.group(2)
            prod_phrase = trailing_verb_re.sub("", match.group(3)).strip(" .,-")
            if prod_phrase:
                items.append(
                    ExtractedOrderItem(
                        product_query=prod_phrase,
                        sku_hint=prod_phrase.upper() if re.match(r"^[A-Za-z]{3,5}-\d{3}$", prod_phrase) else None,
                        quantity=qty_val,
                        unit=normalize_unit(raw_unit) if raw_unit else None,
                    )
                )
        else:
            # Handle item without numeric quantity so validator flags missing_quantity cleanly
            cleaned_phrase = re.sub(
                r"^(?:add|send|need|order|also)\s+", "", seg_num, flags=re.IGNORECASE
            ).strip(" .,-")
            if cleaned_phrase and len(_tokenize(cleaned_phrase)) >= 1:
                items.append(
                    ExtractedOrderItem(
                        product_query=cleaned_phrase,
                        quantity=None,
                        unit=None,
                    )
                )

    payload = ExtractedOrderPayload(
        customer_name=customer_phrase,
        items=items,
        delivery_date_text=date_text,
        delivery_date_iso=date_iso,
        delivery_instructions=delivery_instructions,
        additional_notes="Parsed with Deterministic Demo Parser (rule-based, non-LLM).",
        detected_language=detected_lang,
        transcript=cleaned_raw,
    )
    return AIExtractionResult(
        success=True,
        mode="deterministic_demo",
        payload=payload,
        model_used="deterministic-rule-parser-v1",
    )


# -----------------------------------------------------------------------------
# Catalogue & Customer Resolution
# -----------------------------------------------------------------------------
def resolve_customer(
    customer_query: Optional[str], customers: list[dict[str, Any]]
) -> tuple[Optional[dict[str, Any]], str, list[str]]:
    """Resolve extracted customer phrase against industry customer catalogue.

    Returns `(matched_customer, status, candidate_ids)`.
    """
    if not customer_query or not customer_query.strip():
        return None, "missing", []

    norm_q = normalize_text(customer_query)
    if not norm_q:
        return None, "missing", []

    # 1. Exact ID or exact business name match
    for cust in customers:
        if norm_q == normalize_text(cust["customer_id"]) or norm_q == normalize_text(cust["business_name"]):
            return cust, "matched", [cust["customer_id"]]

    # 2. Exact alias match (check uniqueness)
    alias_hits = [
        cust
        for cust in customers
        if any(norm_q == normalize_text(a) for a in cust.get("aliases", []))
    ]
    if len(alias_hits) == 1:
        return alias_hits[0], "matched", [alias_hits[0]["customer_id"]]
    if len(alias_hits) > 1:
        return None, "ambiguous", [c["customer_id"] for c in alias_hits]

    # 3. Substring / token overlap scoring
    q_tokens = _tokenize(norm_q)
    scored: list[tuple[int, dict[str, Any]]] = []
    for cust in customers:
        fields = [cust["business_name"], *cust.get("aliases", [])]
        best_score = 0
        for field in fields:
            norm_f = normalize_text(field)
            if not norm_f:
                continue
            if norm_q in norm_f or norm_f in norm_q:
                # Strong substring hit; prefix match gets bonus
                bonus = 10 if norm_f.startswith(norm_q) else 5
                best_score = max(best_score, 80 + bonus)
            else:
                f_tokens = _tokenize(norm_f)
                overlap = q_tokens & f_tokens
                if overlap:
                    score = int((len(overlap) / max(len(q_tokens), 1)) * 70)
                    best_score = max(best_score, score)
        if best_score >= 55:
            scored.append((best_score, cust))

    if not scored:
        return None, "unmatched", []

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_score = scored[0][0]
    near_top = [c for s, c in scored if s >= top_score - 5]

    if len(near_top) == 1:
        return near_top[0], "matched", [near_top[0]["customer_id"]]

    return None, "ambiguous", [c["customer_id"] for c in near_top]


def resolve_product(
    product_query: str,
    sku_hint: Optional[str],
    products: list[dict[str, Any]],
) -> tuple[Optional[dict[str, Any]], list[str]]:
    """Resolve a spoken/written product phrase against industry catalogue.

    Returns `(matched_product_if_unique, candidate_skus)`.
    """
    if sku_hint:
        norm_hint = normalize_text(sku_hint)
        for prod in products:
            if normalize_text(prod["sku"]) == norm_hint:
                return prod, [prod["sku"]]

    norm_q = normalize_text(product_query)
    if not norm_q:
        return None, []

    # 1. Exact SKU / exact name match
    for prod in products:
        if norm_q == normalize_text(prod["sku"]) or norm_q == normalize_text(prod["name"]):
            return prod, [prod["sku"]]

    # 2. Exact alias match (ensure uniqueness across catalogue)
    exact_alias_hits = [
        prod
        for prod in products
        if any(norm_q == normalize_text(a) for a in prod.get("aliases", []))
    ]
    if len(exact_alias_hits) == 1:
        return exact_alias_hits[0], [exact_alias_hits[0]["sku"]]
    if len(exact_alias_hits) > 1:
        return None, [p["sku"] for p in exact_alias_hits]

    # 3. Token & phrase similarity scoring across name + aliases + category
    q_tokens = _tokenize(norm_q)
    if not q_tokens:
        return None, []

    scored: list[tuple[int, dict[str, Any]]] = []
    for prod in products:
        best_score = 0
        candidates = [prod["name"], *prod.get("aliases", []), prod["category"]]
        for text_field in candidates:
            norm_f = normalize_text(text_field)
            if norm_q in norm_f or norm_f in norm_q:
                best_score = max(best_score, 85)
                continue
            f_tokens = _tokenize(norm_f)
            if not f_tokens:
                continue
            overlap = q_tokens & f_tokens
            if overlap:
                recall = len(overlap) / len(q_tokens)
                precision = len(overlap) / len(f_tokens)
                score = int(recall * 65 + precision * 25)
                best_score = max(best_score, score)
        if best_score >= 55:
            scored.append((best_score, prod))

    if not scored:
        return None, []

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_score = scored[0][0]
    close_matches = [p for s, p in scored if s >= max(top_score - 8, 55)]

    # If exact strong winner clearly beats runner-up, pick uniquely; otherwise flag ambiguity
    if len(close_matches) == 1:
        return close_matches[0], [close_matches[0]["sku"]]

    return None, [p["sku"] for p in close_matches[:5]]


# -----------------------------------------------------------------------------
# Order Draft Builder & Validator
# -----------------------------------------------------------------------------
def _resolve_delivery_date(payload: ExtractedOrderPayload, today: Optional[dt.date] = None) -> dt.date:
    ref_today = today or dt.date.today()
    if payload.delivery_date_iso:
        try:
            parsed = dt.date.fromisoformat(payload.delivery_date_iso)
            if parsed >= ref_today:
                return parsed
        except ValueError:
            pass
    phrase = (payload.delivery_date_text or "").lower()
    if any(tok in phrase for tok in ("today", "aaj", "eroju", "same day")):
        return ref_today
    return ref_today + dt.timedelta(days=1)


def build_draft_from_extraction(
    *,
    result: AIExtractionResult,
    industry_id: str,
    source: str,
    raw_input_text: str,
    customers: list[dict[str, Any]],
    products: list[dict[str, Any]],
    tax_rate: Optional[Decimal] = None,
) -> DraftOrder:
    """Convert an extraction result into a fully validated DraftOrder."""
    payload = result.payload or ExtractedOrderPayload()
    matched_cust, cust_status, cust_candidates = resolve_customer(payload.customer_name, customers)

    draft_items: list[DraftLineItem] = []
    for ext_item in payload.items:
        matched_prod, cand_skus = resolve_product(ext_item.product_query, ext_item.sku_hint, products)
        req_unit = normalize_unit(ext_item.unit)
        raw_qty = ext_item.quantity
        clean_qty: Optional[int] = None
        if raw_qty is not None and float(raw_qty).is_integer() and int(raw_qty) > 0:
            clean_qty = int(raw_qty)

        line = DraftLineItem(
            raw_product_text=ext_item.product_query,
            raw_sku_hint=ext_item.sku_hint,
            matched_sku=matched_prod["sku"] if matched_prod else None,
            product_name=matched_prod["name"] if matched_prod else None,
            category=matched_prod["category"] if matched_prod else None,
            catalogue_unit=matched_prod["unit"] if matched_prod else None,
            requested_unit=req_unit,
            quantity=clean_qty,
            raw_quantity=raw_qty,
            unit_price=Decimal(str(matched_prod["unit_price"])) if matched_prod else Decimal("0.00"),
            available_qty=int(matched_prod["available_qty"]) if matched_prod else 0,
            candidate_skus=cand_skus,
            notes=ext_item.notes,
        )
        draft_items.append(line)

    draft = DraftOrder(
        industry_id=industry_id,
        source=source if source in ("voice", "text", "sample", "manual") else "text",
        extraction_mode=result.mode,
        raw_input_text=raw_input_text,
        transcript=payload.transcript,
        detected_language=payload.detected_language,
        raw_customer_name=payload.customer_name,
        matched_customer_id=matched_cust["customer_id"] if matched_cust else None,
        matched_customer_name=matched_cust["business_name"] if matched_cust else None,
        customer_resolution_status=cust_status,  # type: ignore[arg-type]
        customer_candidates=cust_candidates,
        delivery_date=_resolve_delivery_date(payload),
        delivery_instructions=(payload.delivery_instructions or "").strip(),
        additional_notes=(payload.additional_notes or "").strip(),
        tax_rate=tax_rate if tax_rate is not None else get_default_tax_rate(),
        items=draft_items,
    )
    return validate_draft_order(draft, customers, products)


def validate_draft_order(
    draft: DraftOrder,
    customers: list[dict[str, Any]],
    products: list[dict[str, Any]],
) -> DraftOrder:
    """Re-validate every customer, SKU, quantity, unit, inventory level, and Decimal total."""
    cust_by_id = {c["customer_id"]: c for c in customers}
    prod_by_sku = {p["sku"]: p for p in products}

    blocking_errors: list[str] = []
    warnings: list[str] = []

    # 1. Customer validation
    if draft.matched_customer_id and draft.matched_customer_id in cust_by_id:
        cust = cust_by_id[draft.matched_customer_id]
        draft.matched_customer_name = cust["business_name"]
        draft.customer_resolution_status = "matched"
    else:
        draft.matched_customer_id = None
        draft.matched_customer_name = None
        if draft.customer_resolution_status == "ambiguous" and draft.customer_candidates:
            blocking_errors.append(
                f"Ambiguous customer '{draft.raw_customer_name}'. Please choose the exact customer."
            )
        elif draft.raw_customer_name:
            draft.customer_resolution_status = "unmatched"
            blocking_errors.append(
                f"Customer '{draft.raw_customer_name}' was not found in the selected industry directory. Please select a customer."
            )
        else:
            draft.customer_resolution_status = "missing"
            blocking_errors.append("No customer selected. Please choose a customer from the directory.")

    # 2. Aggregate requested quantity per SKU across all draft lines
    sku_requested_totals: dict[str, int] = {}
    for line in draft.items:
        if line.matched_sku and line.quantity is not None and line.quantity > 0:
            sku_requested_totals[line.matched_sku] = sku_requested_totals.get(line.matched_sku, 0) + line.quantity

    # 3. Validate each line item and calculate Decimal line totals
    subtotal_dec = Decimal("0.00")
    if not draft.items:
        blocking_errors.append("No order items found. Add at least one product line item.")

    for idx, line in enumerate(draft.items, start=1):
        line.issues = []
        line.issue_messages = []

        if line.matched_sku and line.matched_sku in prod_by_sku:
            prod = prod_by_sku[line.matched_sku]
            line.product_name = prod["name"]
            line.category = prod["category"]
            line.catalogue_unit = prod["unit"]
            line.unit_price = _quantize_money(Decimal(str(prod["unit_price"])))
            line.available_qty = int(prod["available_qty"])
        else:
            line.matched_sku = None
            line.unit_price = Decimal("0.00")
            line.available_qty = 0
            line.line_total = Decimal("0.00")
            if line.candidate_skus:
                line.issues.append("ambiguous_product")
                line.issue_messages.append(
                    f"Ambiguous product '{line.raw_product_text}'. Select the intended SKU."
                )
                blocking_errors.append(f"Line {idx}: Ambiguous product '{line.raw_product_text}'.")
            else:
                line.issues.append("unknown_product")
                line.issue_messages.append(
                    f"Unknown product '{line.raw_product_text}'. Select a catalogue SKU or remove this line."
                )
                blocking_errors.append(f"Line {idx}: Unknown product '{line.raw_product_text}'.")

        # Quantity validation
        if line.quantity is None:
            if line.raw_quantity is not None and (line.raw_quantity <= 0 or not float(line.raw_quantity).is_integer()):
                line.issues.append("invalid_quantity")
                line.issue_messages.append(
                    f"Invalid quantity '{line.raw_quantity}'. Enter a positive whole number."
                )
                blocking_errors.append(f"Line {idx}: Invalid quantity ({line.raw_quantity}).")
            else:
                line.issues.append("missing_quantity")
                line.issue_messages.append("Quantity is missing. Enter a positive quantity.")
                blocking_errors.append(f"Line {idx}: Missing quantity.")
            line.line_total = Decimal("0.00")
            continue
        elif line.quantity <= 0:
            line.issues.append("invalid_quantity")
            line.issue_messages.append("Quantity must be greater than zero.")
            blocking_errors.append(f"Line {idx}: Quantity must be greater than zero.")
            line.line_total = Decimal("0.00")
            continue

        # Unit check (only when SKU matched & customer explicitly named a unit other than generic 'unit')
        if line.matched_sku and line.catalogue_unit and line.requested_unit:
            norm_cat = normalize_unit(line.catalogue_unit)
            norm_req = normalize_unit(line.requested_unit)
            if norm_req and norm_req != "unit" and norm_req != norm_cat:
                line.issues.append("unit_mismatch")
                line.issue_messages.append(
                    f"Unit mismatch: requested '{line.requested_unit}', catalogue sells in '{line.catalogue_unit}'. "
                    f"Confirm quantity in {line.catalogue_unit}s."
                )
                blocking_errors.append(
                    f"Line {idx}: Requested unit '{line.requested_unit}' differs from SKU unit '{line.catalogue_unit}'."
                )

        # Inventory check (never silently modify quantities)
        if line.matched_sku:
            total_needed = sku_requested_totals.get(line.matched_sku, line.quantity)
            if line.available_qty <= 0:
                line.issues.append("out_of_stock")
                line.issues.append("insufficient_stock")
                line.issue_messages.append(
                    f"Out of stock (0 {line.catalogue_unit} available). Remove this item or choose an alternative."
                )
                blocking_errors.append(
                    f"Line {idx}: '{line.product_name}' is out of stock (0 available)."
                )
            elif total_needed > line.available_qty:
                line.issues.append("insufficient_stock")
                line.issue_messages.append(
                    f"Insufficient inventory: requested {total_needed}, only {line.available_qty} {line.catalogue_unit} available."
                )
                blocking_errors.append(
                    f"Line {idx}: Insufficient stock for '{line.product_name}' "
                    f"(requested {total_needed}, available {line.available_qty})."
                )

            line.line_total = _quantize_money(line.unit_price * line.quantity)
            subtotal_dec += line.line_total

    if draft.delivery_date < dt.date.today():
        warnings.append("Delivery date is in the past; verify with customer before dispatch.")

    draft.subtotal = _quantize_money(subtotal_dec)
    draft.tax_amount = _quantize_money(draft.subtotal * Decimal(str(draft.tax_rate)))
    draft.grand_total = _quantize_money(draft.subtotal + draft.tax_amount)
    draft.blocking_errors = blocking_errors
    draft.warnings = warnings
    draft.is_confirmable = len(blocking_errors) == 0 and len(draft.items) > 0
    return draft


def suggest_alternative_skus(
    line: DraftLineItem,
    products: list[dict[str, Any]],
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Suggest in-stock same-category alternatives when a SKU is short or out of stock."""
    if not line.matched_sku:
        return []
    needed = line.quantity or 1
    same_cat = [
        p
        for p in products
        if p["sku"] != line.matched_sku
        and p.get("category") == line.category
        and int(p.get("available_qty", 0)) >= needed
    ]
    if not same_cat:
        same_cat = [
            p
            for p in products
            if p["sku"] != line.matched_sku
            and p.get("category") == line.category
            and int(p.get("available_qty", 0)) > 0
        ]
    same_cat.sort(key=lambda p: int(p.get("available_qty", 0)), reverse=True)
    return same_cat[:limit]

