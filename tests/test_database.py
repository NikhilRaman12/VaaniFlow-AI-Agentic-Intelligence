"""Database initialization, seed idempotency, transaction, and inventory tests."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from app.database import DatabaseError, DatabaseManager, InsufficientInventoryError


def test_schema_and_idempotent_seeding(temp_db: DatabaseManager) -> None:
    industries = temp_db.list_industries()
    assert len(industries) == 5

    for ind in industries:
        customers = temp_db.list_customers(industry_id=ind["industry_id"])
        products = temp_db.list_products(industry_id=ind["industry_id"])
        assert len(customers) >= 10
        assert len(products) >= 20

    initial_orders = temp_db.list_orders()
    assert len(initial_orders) == 8

    # Calling initialize again must never duplicate seed records
    temp_db.initialize(seed_if_empty=True)
    assert len(temp_db.list_industries()) == 5
    assert len(temp_db.list_customers()) == 50
    assert len(temp_db.list_products()) == 100
    assert len(temp_db.list_orders()) == 8


def test_atomic_order_creation_decrements_inventory_and_prevents_duplicates(temp_db: DatabaseManager) -> None:
    prod_before = temp_db.get_product_by_sku("FMCG-001")
    assert prod_before is not None
    start_stock = prod_before["available_qty"]
    assert start_stock >= 10

    draft_id = "unique-draft-001"
    order, created_new = temp_db.create_order(
        draft_id=draft_id,
        industry_id="fmcg",
        customer_id="CUST-FMCG-001",
        delivery_date=(dt.date.today() + dt.timedelta(days=1)).isoformat(),
        delivery_instructions="Morning slot",
        additional_notes="",
        source="sample",
        items=[
            {"sku": "FMCG-001", "quantity": 10},
            {"sku": "FMCG-002", "quantity": 5},
        ],
        tax_rate=Decimal("0.05"),
    )
    assert created_new is True
    assert order["order_number"].startswith("VF-")
    assert order["status"] == "Confirmed"
    # 10 * 1740 + 5 * 540 = 17400 + 2700 = 20100; 5% tax = 1005; grand = 21105
    assert float(order["subtotal"]) == pytest.approx(20100.00)
    assert float(order["tax_amount"]) == pytest.approx(1005.00)
    assert float(order["grand_total"]) == pytest.approx(21105.00)

    prod_after = temp_db.get_product_by_sku("FMCG-001")
    assert prod_after is not None
    assert prod_after["available_qty"] == start_stock - 10

    # Re-submitting exact same draft_id must return existing order without double decrement
    dup_order, created_again = temp_db.create_order(
        draft_id=draft_id,
        industry_id="fmcg",
        customer_id="CUST-FMCG-001",
        delivery_date=(dt.date.today() + dt.timedelta(days=1)).isoformat(),
        delivery_instructions="Morning slot",
        additional_notes="",
        source="sample",
        items=[
            {"sku": "FMCG-001", "quantity": 10},
            {"sku": "FMCG-002", "quantity": 5},
        ],
        tax_rate=Decimal("0.05"),
    )
    assert created_again is False
    assert dup_order["order_number"] == order["order_number"]
    prod_after_dup = temp_db.get_product_by_sku("FMCG-001")
    assert prod_after_dup is not None
    assert prod_after_dup["available_qty"] == start_stock - 10


def test_insufficient_inventory_rolls_back_transaction(temp_db: DatabaseManager) -> None:
    biscuit_before = temp_db.get_product_by_sku("FMCG-002")
    assert biscuit_before is not None

    with pytest.raises(InsufficientInventoryError):
        temp_db.create_order(
            draft_id="draft-overstock",
            industry_id="fmcg",
            customer_id="CUST-FMCG-001",
            delivery_date=dt.date.today().isoformat(),
            delivery_instructions="",
            additional_notes="",
            source="text",
            items=[
                {"sku": "FMCG-002", "quantity": 2},
                {"sku": "FMCG-001", "quantity": 999},  # Exceeds 45
            ],
        )

    # Ensure FMCG-002 was NOT decremented because transaction rolled back
    biscuit_after = temp_db.get_product_by_sku("FMCG-002")
    assert biscuit_after is not None
    assert biscuit_after["available_qty"] == biscuit_before["available_qty"]


def test_status_update_and_explicit_reset(temp_db: DatabaseManager) -> None:
    updated = temp_db.update_order_status("VF-SEED-0006", "Delivered")
    assert updated["status"] == "Delivered"

    with pytest.raises(DatabaseError):
        temp_db.update_order_status("VF-SEED-0006", "NonExistentStatus")

    temp_db.create_order(
        draft_id="draft-temp-reset",
        industry_id="fmcg",
        customer_id="CUST-FMCG-001",
        delivery_date=dt.date.today().isoformat(),
        delivery_instructions="",
        additional_notes="",
        source="text",
        items=[{"sku": "FMCG-003", "quantity": 5}],
    )
    assert len(temp_db.list_orders()) == 9

    temp_db.reset_demo_data()
    assert len(temp_db.list_orders()) == 8
