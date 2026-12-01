"""Deterministic parser, catalogue matching, validation, and Decimal tests."""

from __future__ import annotations

from decimal import Decimal

from app.database import DatabaseManager
from app.models import AIExtractionResult, ExtractedOrderItem, ExtractedOrderPayload
from app.order_engine import (
    build_draft_from_extraction,
    parse_text_deterministically,
    suggest_alternative_skus,
    validate_draft_order,
)
from app.seed_data import SAMPLE_SCENARIOS


def test_all_five_core_sample_scenarios_parse_without_api_key(temp_db: DatabaseManager) -> None:
    expected_confirmable = {
        "sample_fmcg": True,
        "sample_agri": True,
        "sample_hardware": True,
        "sample_food": True,
        "sample_inventory_exception": False,  # Must flag insufficient inventory
        "sample_multilingual_hinglish": True,
        "sample_ambiguous_unknown": False,  # Ambiguous customer + unknown SKU
    }

    for sc in SAMPLE_SCENARIOS:
        ind_id = sc["industry_id"]
        customers = temp_db.list_customers(industry_id=ind_id)
        products = temp_db.list_products(industry_id=ind_id)
        result = parse_text_deterministically(
            order_text=sc["text"],
            customers=customers,
            products=products,
        )
        assert result.success is True
        assert result.mode == "deterministic_demo"
        draft = build_draft_from_extraction(
            result=result,
            industry_id=ind_id,
            source="sample",
            raw_input_text=sc["text"],
            customers=customers,
            products=products,
            tax_rate=Decimal("0.05"),
        )
        assert draft.is_confirmable is expected_confirmable[sc["id"]], (
            f"Scenario {sc['id']} errors={draft.blocking_errors}"
        )


def test_insufficient_inventory_flagged_without_silent_mutation(temp_db: DatabaseManager) -> None:
    customers = temp_db.list_customers(industry_id="fmcg")
    products = temp_db.list_products(industry_id="fmcg")
    text = "Order 100 cartons of cooking oil for Lakshmi Stores."
    res = parse_text_deterministically(order_text=text, customers=customers, products=products)
    draft = build_draft_from_extraction(
        result=res,
        industry_id="fmcg",
        source="text",
        raw_input_text=text,
        customers=customers,
        products=products,
    )
    assert draft.is_confirmable is False
    assert len(draft.items) == 1
    assert draft.items[0].quantity == 100  # Never silently reduced!
    assert "insufficient_stock" in draft.items[0].issues

    # Verify in-stock same-category alternative suggestion
    alts = suggest_alternative_skus(draft.items[0], products)
    assert any(a["sku"] == "FMCG-017" for a in alts)


def test_ambiguous_customer_and_ambiguous_unknown_invalid_unit_edge_cases(temp_db: DatabaseManager) -> None:
    customers = temp_db.list_customers(industry_id="fmcg")
    products = temp_db.list_products(industry_id="fmcg")

    # 'Lakshmi' matches both Lakshmi Stores and Lakshmi Super Bazaar
    # 'oil' matches both Sunflower Cooking Oil and Mustard Cooking Oil
    # 'unknown flux gadget' is unknown
    # 'biscuits' with unit 'kg' triggers unit_mismatch
    # negative qty triggers invalid_quantity
    payload = ExtractedOrderPayload(
        customer_name="Lakshmi",
        items=[
            ExtractedOrderItem(product_query="oil", quantity=2, unit="carton"),
            ExtractedOrderItem(product_query="unknown flux gadget", quantity=3, unit="box"),
            ExtractedOrderItem(product_query="biscuits", quantity=4, unit="kg"),
            ExtractedOrderItem(product_query="detergent", quantity=-5, unit="pack"),
        ],
    )
    draft = build_draft_from_extraction(
        result=AIExtractionResult(success=True, mode="gemini_text", payload=payload),
        industry_id="fmcg",
        source="text",
        raw_input_text="synthetic edge payload",
        customers=customers,
        products=products,
    )

    assert draft.customer_resolution_status == "ambiguous"
    assert len(draft.customer_candidates) >= 2
    assert "ambiguous_product" in draft.items[0].issues
    assert "unknown_product" in draft.items[1].issues
    assert "unit_mismatch" in draft.items[2].issues
    assert "invalid_quantity" in draft.items[3].issues
    assert draft.is_confirmable is False

    # Now fix all errors and verify Decimal math & confirmability
    draft.matched_customer_id = "CUST-FMCG-001"
    draft.items[0].matched_sku = "FMCG-001"
    draft.items.pop(1)  # remove unknown item
    draft.items[1].requested_unit = "box"  # align biscuits unit
    draft.items[2].quantity = 5  # fix negative qty

    revalidated = validate_draft_order(draft, customers, products)
    assert revalidated.is_confirmable is True
    # 2 * 1740 + 4 * 540 + 5 * 128 = 3480 + 2160 + 640 = 6280.00
    assert revalidated.subtotal == Decimal("6280.00")
    assert revalidated.tax_amount == Decimal("314.00")
    assert revalidated.grand_total == Decimal("6594.00")
