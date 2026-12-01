"""AI service validation, missing-credential honesty, and mocked Gemini SDK tests."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from app import ai_service
from app.config import MAX_AUDIO_BYTES
from app.database import DatabaseManager


def test_missing_api_key_reports_unavailable_without_fake_transcription(
    temp_db: DatabaseManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    customers = temp_db.list_customers(industry_id="fmcg")
    products = temp_db.list_products(industry_id="fmcg")

    res = ai_service.extract_order_from_audio(
        audio_bytes=b"RIFFdemo-wav-bytes",
        mime_type="audio/wav",
        industry_name="FMCG & Grocery",
        customers=customers,
        products=products,
    )
    assert res.success is False
    assert res.error_code == "missing_api_key"
    assert res.payload is None
    assert "unavailable until an API key is configured" in (res.error_message or "")


def test_placeholder_api_key_rejected_honestly(
    temp_db: DatabaseManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "replace-with-your-own-key")
    customers = temp_db.list_customers(industry_id="fmcg")
    products = temp_db.list_products(industry_id="fmcg")

    res = ai_service.extract_order_from_audio(
        audio_bytes=b"RIFFdemo-wav-bytes",
        mime_type="audio/wav",
        industry_name="FMCG & Grocery",
        customers=customers,
        products=products,
    )
    assert res.success is False
    assert res.error_code == "missing_api_key"


def test_audio_security_limits_reject_oversize_and_invalid_mime(
    temp_db: DatabaseManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeButValidLengthKey123456")
    customers = temp_db.list_customers(industry_id="fmcg")
    products = temp_db.list_products(industry_id="fmcg")

    res_mime = ai_service.extract_order_from_audio(
        audio_bytes=b"abc",
        mime_type="application/x-msdownload",
        industry_name="FMCG & Grocery",
        customers=customers,
        products=products,
    )
    assert res_mime.success is False
    assert res_mime.error_code == "unsupported_audio"

    res_big = ai_service.extract_order_from_audio(
        audio_bytes=b"x" * (MAX_AUDIO_BYTES + 1),
        mime_type="audio/wav",
        industry_name="FMCG & Grocery",
        customers=customers,
        products=products,
    )
    assert res_big.success is False
    assert res_big.error_code == "audio_too_large"


def test_mocked_gemini_audio_structured_json_extraction(
    temp_db: DatabaseManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeButValidLengthKey123456")
    customers = temp_db.list_customers(industry_id="fmcg")
    products = temp_db.list_products(industry_id="fmcg")

    fake_json = json.dumps(
        {
            "customer_name": "Lakshmi Stores",
            "items": [
                {"product_query": "cooking oil", "sku_hint": "FMCG-001", "quantity": 3, "unit": "carton"}
            ],
            "delivery_date_text": "tomorrow morning",
            "delivery_instructions": "Gate 1 delivery",
            "detected_language": "Telugu",
            "transcript": "Lakshmi Stores ki 3 cartons cooking oil repu morning pampandi.",
        }
    )

    class _FakeModels:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text=fake_json, parsed=None)

    class _FakeClient:
        models = _FakeModels()

    monkeypatch.setattr(ai_service, "_create_genai_client", lambda api_key: _FakeClient())

    res = ai_service.extract_order_from_audio(
        audio_bytes=b"RIFFvalid-audio-data",
        mime_type="audio/webm;codecs=opus",
        industry_name="FMCG & Grocery",
        customers=customers,
        products=products,
    )
    assert res.success is True
    assert res.mode == "gemini_audio"
    assert res.payload is not None
    assert res.payload.detected_language == "Telugu"
    assert res.payload.items[0].sku_hint == "FMCG-001"
    assert res.payload.items[0].quantity == 3


def test_mocked_gemini_handles_malformed_and_rate_limit_safely(
    temp_db: DatabaseManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeButValidLengthKey123456")
    customers = temp_db.list_customers(industry_id="fmcg")
    products = temp_db.list_products(industry_id="fmcg")

    class _MalformedModels:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text="not-valid-json{{{", parsed=None)

    monkeypatch.setattr(ai_service, "_create_genai_client", lambda api_key: SimpleNamespace(models=_MalformedModels()))
    res_bad = ai_service.extract_order_from_text_with_gemini(
        order_text="Order 5 boxes biscuits for Lakshmi Stores",
        industry_name="FMCG & Grocery",
        customers=customers,
        products=products,
    )
    assert res_bad.success is False
    assert res_bad.error_code == "malformed_output"

    class _RateLimitModels:
        def generate_content(self, **kwargs):
            raise RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")

    monkeypatch.setattr(ai_service, "_create_genai_client", lambda api_key: SimpleNamespace(models=_RateLimitModels()))
    res_429 = ai_service.extract_order_from_text_with_gemini(
        order_text="Order 5 boxes biscuits for Lakshmi Stores",
        industry_name="FMCG & Grocery",
        customers=customers,
        products=products,
    )
    assert res_429.success is False
    assert res_429.error_code == "rate_limited"


def test_generate_operations_brief_grounded_and_missing_key(
    temp_db: DatabaseManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    snap = temp_db.get_dashboard_snapshot()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    ok_off, msg_off, _ = ai_service.generate_operations_brief(snapshot=snap, scope_label="All Industries")
    assert ok_off is False
    assert "GEMINI_API_KEY" in msg_off

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeButValidLengthKey123456")

    class _BriefModels:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text="- Priority: 3 pending orders.\n- Risk: Restock FMCG-008.")

    monkeypatch.setattr(ai_service, "_create_genai_client", lambda api_key: SimpleNamespace(models=_BriefModels()))
    ok_on, brief, used_model = ai_service.generate_operations_brief(snapshot=snap, scope_label="All Industries")
    assert ok_on is True
    assert "Priority" in brief
    assert used_model is not None
