"""Google Gemini AI extraction & agentic operations brief service.

The AI layer is strictly responsible for multilingual speech understanding,
structured JSON extraction into ExtractedOrderPayload, and grounded
executive operations summaries from live SQLite snapshots. All SKU lookups,
validation, pricing, inventory checks, and SQLite writes run in Python.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

from pydantic import ValidationError

from app.config import (
    ALLOWED_AUDIO_MIME_TYPES,
    CURRENCY_SYMBOL,
    MAX_AUDIO_BYTES,
    MAX_TEXT_INPUT_CHARS,
    SUPPORTED_DEMO_LANGUAGES,
    get_gemini_api_key,
    get_gemini_model,
)
from app.models import AIExtractionResult, ExtractedOrderPayload

_MAX_CONTEXT_PRODUCTS = 50
_MAX_CONTEXT_CUSTOMERS = 30
_REQUEST_TIMEOUT_MS = 35_000
_FALLBACK_MODELS = ("gemini-3-flash-preview", "gemini-flash-latest", "gemini-2.5-flash")


def normalize_audio_mime_type(mime_type: Optional[str]) -> str:
    """Normalize browser MIME strings like 'audio/webm;codecs=opus'."""
    if not mime_type:
        return "audio/wav"
    base = mime_type.split(";", 1)[0].strip().lower()
    if base in ("audio/x-wav", "audio/wave"):
        return "audio/wav"
    if base == "audio/x-m4a":
        return "audio/m4a"
    return base


def validate_audio_upload(
    audio_bytes: Optional[bytes], mime_type: Optional[str] = None
) -> tuple[bool, Optional[str], Optional[str], str]:
    """Validate audio payload size and MIME type before calling Gemini."""
    normalized_mime = normalize_audio_mime_type(mime_type)
    if not audio_bytes:
        return False, "empty_audio", "No audio data was recorded or uploaded.", normalized_mime
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        max_mb = MAX_AUDIO_BYTES // (1024 * 1024)
        return (
            False,
            "audio_too_large",
            f"Audio recording exceeds the {max_mb} MB safety limit. Please record a shorter order.",
            normalized_mime,
        )
    if normalized_mime not in ALLOWED_AUDIO_MIME_TYPES:
        return (
            False,
            "unsupported_audio",
            f"Unsupported audio format '{normalized_mime}'. Supported formats include WAV, WebM, MP3, OGG, M4A, and FLAC.",
            normalized_mime,
        )
    return True, None, None, normalized_mime


def _build_catalogue_context(
    industry_name: str,
    customers: list[dict[str, Any]],
    products: list[dict[str, Any]],
) -> str:
    """Build compact prompt grounding context without inventing data."""
    cust_lines = [
        f"- {c['business_name']} ({c['city']})"
        for c in customers[:_MAX_CONTEXT_CUSTOMERS]
    ]
    prod_lines = [
        f"- {p['sku']} | {p['name']} | unit: {p['unit']}"
        for p in products[:_MAX_CONTEXT_PRODUCTS]
    ]
    langs = ", ".join(SUPPORTED_DEMO_LANGUAGES)
    return (
        f"Selected distributor industry: {industry_name}.\n"
        f"Primary supported demo languages: {langs} (also handle code-mixed or other languages accurately).\n\n"
        f"Reference customer directory (extract customer_name verbatim or normalized to closest directory name only if clearly referenced):\n"
        + "\n".join(cust_lines)
        + "\n\nReference product catalogue (use sku_hint only if matched confidently, otherwise return the spoken/written product_query):\n"
        + "\n".join(prod_lines)
    )


_SYSTEM_INSTRUCTION = """You are an order-extraction parser for VaaniFlow AI, a B2B distributor order automation assistant.
Your ONLY job is to listen to or read an informal order (in English, Telugu, Hindi, mixed Hinglish/Tenglish, or other spoken languages) and extract structured JSON matching the schema.

Strict rules:
1. Never invent products, SKUs, quantities, customer names, prices, or inventory availability.
2. If a product name is unknown or not in the reference catalogue, still include it in `items` with `product_query` set to what the customer asked for and `sku_hint` = null.
3. If a quantity is missing or unclear, set `quantity` = null rather than guessing.
4. Translate product names cleanly or preserve recognizable terms so downstream Python validation can match them. Put spoken transcription in `transcript` (romanized or native script) and identify `detected_language`.
5. Keep `delivery_date_iso` as YYYY-MM-DD only if clearly resolvable; otherwise put the phrase in `delivery_date_text` and leave `delivery_date_iso` null.
6. Output valid JSON strictly conforming to ExtractedOrderPayload."""


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_gemini_payload(response: Any) -> ExtractedOrderPayload:
    """Validate Gemini response via Pydantic schema."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, ExtractedOrderPayload):
        return parsed
    if isinstance(parsed, dict):
        return ExtractedOrderPayload.model_validate(parsed)

    raw_text = getattr(response, "text", None)
    if not raw_text or not str(raw_text).strip():
        raise ValueError("Empty response received from Gemini.")
    cleaned = _strip_json_fences(str(raw_text))
    data = json.loads(cleaned)
    return ExtractedOrderPayload.model_validate(data)


def _classify_gemini_error(exc: Exception, is_audio: bool = False) -> tuple[str, str]:
    """Map SDK/network/validation exceptions to safe user-facing messages."""
    msg = str(exc).lower()
    if isinstance(exc, (ValidationError, json.JSONDecodeError, ValueError)):
        return (
            "malformed_output",
            "The AI returned an unexpected response format. Please retry or edit the order text directly.",
        )
    if "api_key" in msg or "api key" in msg or "401" in msg or "403" in msg or "permission" in msg or "unauthorized" in msg:
        return (
            "invalid_api_key",
            "Gemini API credentials appear invalid or unauthorized. Please verify GEMINI_API_KEY in secrets or sidebar settings.",
        )
    if "429" in msg or "quota" in msg or "rate" in msg or "resource_exhausted" in msg:
        return (
            "rate_limited",
            "Gemini API rate limit or quota reached. Please wait a moment and try again, or use the offline rule-based fallback.",
        )
    if "503" in msg or "unavailable" in msg or "high demand" in msg:
        return (
            "model_unavailable",
            "Gemini model is temporarily busy (503). Please retry in a few seconds.",
        )
    if "timeout" in msg or "timed out" in msg or "deadline" in msg:
        return (
            "timeout",
            "The AI request timed out. Please try again with a shorter audio clip or text entry.",
        )
    if "404" in msg or "not found" in msg or "unsupported model" in msg:
        return (
            "model_unavailable",
            "The configured Gemini model is unavailable. Check GEMINI_MODEL in configuration.",
        )
    if "connection" in msg or "network" in msg or "dns" in msg or "ssl" in msg:
        return (
            "network_error",
            "Unable to reach Gemini API due to a network issue. Check connectivity or use offline fallback.",
        )
    if is_audio:
        return (
            "audio_processing_failed",
            "Could not process the audio recording with Gemini. Please try recording clearly again or type the order.",
        )
    return (
        "ai_processing_failed",
        "Gemini could not extract the order right now. You can retry or switch to offline rule-based parsing.",
    )


def _create_genai_client(api_key: str) -> Any:
    """Create google-genai Client while preventing stale GOOGLE_API_KEY env overrides."""
    from google import genai
    from google.genai import types

    prev_google_key = os.environ.pop("GOOGLE_API_KEY", None)
    try:
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=_REQUEST_TIMEOUT_MS),
        )
    finally:
        if prev_google_key is not None:
            os.environ["GOOGLE_API_KEY"] = prev_google_key


def _candidate_models(primary: str) -> list[str]:
    ordered = [primary]
    for m in _FALLBACK_MODELS:
        if m not in ordered:
            ordered.append(m)
    return ordered[:2]


def _generate_with_model_fallback(
    client: Any,
    primary_model: str,
    contents: Any,
    config: Any,
) -> tuple[Any, str]:
    last_exc: Optional[Exception] = None
    for model_name in _candidate_models(primary_model):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            return resp, model_name
        except Exception as exc:
            last_exc = exc
            low = str(exc).lower()
            # Retry once with fallback model only on transient 503 or deprecated/missing 404 model
            if any(tok in low for tok in ("503", "unavailable", "404", "not found", "no longer available")):
                continue
            raise
    assert last_exc is not None
    raise last_exc


def extract_order_from_audio(
    *,
    audio_bytes: bytes,
    mime_type: Optional[str],
    industry_name: str,
    customers: list[dict[str, Any]],
    products: list[dict[str, Any]],
    model_name: Optional[str] = None,
) -> AIExtractionResult:
    """Transcribe and extract structured order data from recorded audio using Gemini."""
    api_key = get_gemini_api_key()
    if not api_key:
        return AIExtractionResult(
            success=False,
            mode="gemini_audio",
            error_code="missing_api_key",
            error_message="Voice AI is unavailable until an API key is configured.",
        )

    ok, err_code, err_msg, clean_mime = validate_audio_upload(audio_bytes, mime_type)
    if not ok:
        return AIExtractionResult(
            success=False,
            mode="gemini_audio",
            error_code=err_code,
            error_message=err_msg,
        )

    chosen_model = model_name or get_gemini_model()
    context_text = _build_catalogue_context(industry_name, customers, products)

    try:
        from google.genai import types

        client = _create_genai_client(api_key)
        audio_part = types.Part.from_bytes(data=audio_bytes, mime_type=clean_mime)
        prompt_text = (
            f"{context_text}\n\n"
            "Listen carefully to the attached voice order audio. "
            "Transcribe what was spoken in `transcript`, identify `detected_language`, "
            "and extract customer_name, line items (product_query, sku_hint, quantity, unit), "
            "delivery_date_text, delivery_date_iso, delivery_instructions, and additional_notes."
        )
        response, used_model = _generate_with_model_fallback(
            client=client,
            primary_model=chosen_model,
            contents=[prompt_text, audio_part],
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM_INSTRUCTION,
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=ExtractedOrderPayload,
            ),
        )
        payload = _parse_gemini_payload(response)
        return AIExtractionResult(
            success=True,
            mode="gemini_audio",
            payload=payload,
            model_used=used_model,
        )
    except Exception as exc:
        code, safe_msg = _classify_gemini_error(exc, is_audio=True)
        return AIExtractionResult(
            success=False,
            mode="gemini_audio",
            error_code=code,
            error_message=safe_msg,
            model_used=chosen_model,
        )


def extract_order_from_text_with_gemini(
    *,
    order_text: str,
    industry_name: str,
    customers: list[dict[str, Any]],
    products: list[dict[str, Any]],
    model_name: Optional[str] = None,
) -> AIExtractionResult:
    """Extract structured order JSON from natural-language text via Gemini."""
    cleaned_text = (order_text or "").strip()
    if not cleaned_text:
        return AIExtractionResult(
            success=False,
            mode="gemini_text",
            error_code="empty_input",
            error_message="Please enter an order message before extracting.",
        )
    if len(cleaned_text) > MAX_TEXT_INPUT_CHARS:
        return AIExtractionResult(
            success=False,
            mode="gemini_text",
            error_code="input_too_long",
            error_message=f"Order text exceeds the {MAX_TEXT_INPUT_CHARS} character limit.",
        )

    api_key = get_gemini_api_key()
    if not api_key:
        return AIExtractionResult(
            success=False,
            mode="gemini_text",
            error_code="missing_api_key",
            error_message="Gemini API key is not configured.",
        )

    chosen_model = model_name or get_gemini_model()
    context_text = _build_catalogue_context(industry_name, customers, products)

    try:
        from google.genai import types

        client = _create_genai_client(api_key)
        prompt_text = (
            f"{context_text}\n\n"
            f"Customer order message:\n\"\"\"\n{cleaned_text}\n\"\"\"\n\n"
            "Extract the structured order payload accurately."
        )
        response, used_model = _generate_with_model_fallback(
            client=client,
            primary_model=chosen_model,
            contents=prompt_text,
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM_INSTRUCTION,
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=ExtractedOrderPayload,
            ),
        )
        payload = _parse_gemini_payload(response)
        if not payload.transcript:
            payload.transcript = cleaned_text
        return AIExtractionResult(
            success=True,
            mode="gemini_text",
            payload=payload,
            model_used=used_model,
        )
    except Exception as exc:
        code, safe_msg = _classify_gemini_error(exc, is_audio=False)
        return AIExtractionResult(
            success=False,
            mode="gemini_text",
            error_code=code,
            error_message=safe_msg,
            model_used=chosen_model,
        )


def generate_operations_brief(
    *,
    snapshot: dict[str, Any],
    scope_label: str,
    question: Optional[str] = None,
    model_name: Optional[str] = None,
) -> tuple[bool, str, Optional[str]]:
    """Generate a concise executive brief grounded strictly in SQLite dashboard data.

    Returns `(success, markdown_text, model_used)`.
    """
    api_key = get_gemini_api_key()
    if not api_key:
        return False, "Configure GEMINI_API_KEY to enable the AI Operations Brief.", None

    chosen_model = model_name or get_gemini_model()
    grounded_facts = {
        "scope": scope_label,
        "orders_created": snapshot.get("orders_created", 0),
        "todays_orders": snapshot.get("todays_orders", 0),
        "total_order_value": f"{CURRENCY_SYMBOL}{float(snapshot.get('total_order_value', 0.0)):,.2f}",
        "pending_orders": snapshot.get("pending_orders", 0),
        "products_in_catalogue": snapshot.get("products_in_catalogue", 0),
        "status_summary": snapshot.get("status_summary", []),
        "top_products": snapshot.get("top_products", [])[:5],
        "inventory_alerts": snapshot.get("inventory_alerts", [])[:8],
    }

    user_ask = (question or "").strip() or (
        "Provide 3 ultra-concise actionable bullets: "
        "(1) Fulfillment Priority, (2) Stockout / Reorder Risk, (3) Revenue & SKU Velocity."
    )
    prompt = (
        "You are VaaniFlow AI's Operations Copilot for a distributor manager.\n"
        "Answer ONLY using the exact verified metrics JSON below. Never invent any SKU, customer, or number.\n"
        "Keep the answer crisp, scannable, and under 80 words using bullet points.\n\n"
        f"Verified SQLite Snapshot:\n{json.dumps(grounded_facts, default=str)}\n\n"
        f"Request: {user_ask}"
    )

    try:
        from google.genai import types

        client = _create_genai_client(api_key)
        response, used_model = _generate_with_model_fallback(
            client=client,
            primary_model=chosen_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=260),
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            return False, "AI returned an empty brief. Please retry.", used_model
        return True, text, used_model
    except Exception as exc:
        _, safe_msg = _classify_gemini_error(exc, is_audio=False)
        return False, safe_msg, chosen_model
