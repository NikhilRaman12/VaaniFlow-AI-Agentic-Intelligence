"""End-to-end order workflow, dashboard reflection, CSV export, and Streamlit AppTest suite."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.database import DatabaseManager
from app.order_engine import build_draft_from_extraction, parse_text_deterministically
from app.ui_components import order_receipt_to_csv, orders_list_to_csv


def test_full_e2e_order_pipeline_updates_dashboard_and_csv(temp_db: DatabaseManager) -> None:
    before_snap = temp_db.get_dashboard_snapshot()
    customers = temp_db.list_customers(industry_id="agriculture")
    products = temp_db.list_products(industry_id="agriculture")

    text = "Order 20 bags of fertilizer and 10 bottles of crop protection product for Rythu Agro."
    parsed = parse_text_deterministically(order_text=text, customers=customers, products=products)
    draft = build_draft_from_extraction(
        result=parsed,
        industry_id="agriculture",
        source="sample",
        raw_input_text=text,
        customers=customers,
        products=products,
    )
    assert draft.is_confirmable is True

    saved, created = temp_db.create_order(
        draft_id=draft.draft_id,
        industry_id=draft.industry_id,
        customer_id=draft.matched_customer_id or "",
        delivery_date=draft.delivery_date.isoformat(),
        delivery_instructions=draft.delivery_instructions,
        additional_notes=draft.additional_notes,
        source=draft.source,
        items=[{"sku": it.matched_sku, "quantity": it.quantity} for it in draft.items],
        tax_rate=draft.tax_rate,
    )
    assert created is True

    after_snap = temp_db.get_dashboard_snapshot()
    assert after_snap["orders_created"] == before_snap["orders_created"] + 1
    assert after_snap["todays_orders"] == before_snap["todays_orders"] + 1
    assert after_snap["total_order_value"] > before_snap["total_order_value"]

    receipt_csv = order_receipt_to_csv(saved)
    assert saved["order_number"] in receipt_csv
    assert "AGRI-001" in receipt_csv
    assert "AGRI-002" in receipt_csv

    list_csv = orders_list_to_csv(temp_db.list_orders())
    assert saved["order_number"] in list_csv


def test_streamlit_apptest_all_pages_and_create_order_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "apptest_vaaniflow.db"
    monkeypatch.setenv("VAANIFLOW_DB_PATH", str(db_file))
    monkeypatch.setenv("VAANIFLOW_IGNORE_LOCAL_SECRETS", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    at = AppTest.from_file("streamlit_app.py", default_timeout=20)
    at.run()
    assert not at.exception
    assert not any("No secrets found" in e.value for e in at.error)

    # Verify Dashboard loads without exception
    assert at.session_state["nav_page"] == "Dashboard"

    # Navigate through every page in the sidebar radio
    for page_name in ["Create Order", "Orders", "Product Catalogue", "Customers", "Demo & Help"]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception
        assert at.session_state["nav_page"] == page_name

    # Test Create Order flow via Text Input without Gemini credentials
    at.sidebar.radio[0].set_value("Create Order").run()
    assert not at.exception

    # Confirm Voice AI unavailability notice is displayed honestly
    warning_texts = [w.value for w in at.warning]
    assert any("Voice AI is unavailable until an API key is configured." in t for t in warning_texts)

    # Enter text order, extract deterministically, confirm checkbox, and save order
    order_msg = "Order 10 cartons of cooking oil and 5 boxes of biscuits for Lakshmi Stores."
    at.text_area(key="order_text_input").set_value(order_msg).run()
    at.button(key="extract_text_btn").click().run()
    assert not at.exception

    draft = at.session_state["current_draft"]
    assert draft is not None
    assert draft.is_confirmable is True

    at.checkbox(key=f"confirm_chk_{draft.draft_id}").check().run()
    at.button(key=f"confirm_save_{draft.draft_id}").click().run()
    assert not at.exception

    receipt = at.session_state["saved_receipt"]
    assert receipt is not None
    assert receipt["order_number"].startswith("VF-")

    # Verify saved order appears in SQLite Orders page
    at.sidebar.radio[0].set_value("Orders").run()
    assert not at.exception
    db = DatabaseManager(db_path=db_file)
    all_orders = db.list_orders()
    assert any(o["order_number"] == receipt["order_number"] for o in all_orders)


def test_streamlit_apptest_industry_switch_and_inventory_exception_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "apptest_vaaniflow_ind.db"
    monkeypatch.setenv("VAANIFLOW_DB_PATH", str(db_file))
    monkeypatch.setenv("VAANIFLOW_IGNORE_LOCAL_SECRETS", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    at = AppTest.from_file("streamlit_app.py", default_timeout=20)
    at.run()
    assert not at.exception

    # Switch industry via sidebar selector and verify Catalogue loads matching industry SKUs
    at.sidebar.selectbox(key="selected_industry_id").set_value("electrical").run()
    assert not at.exception
    at.sidebar.radio[0].set_value("Create Order").run()
    assert not at.exception

    # Trigger Sample 5 (Inventory Exception: 100 cartons of cooking oil vs 45 in stock)
    at.button(key="run_sc_sample_inventory_exception").click().run()
    assert not at.exception

    draft = at.session_state["current_draft"]
    assert draft is not None
    assert draft.industry_id == "fmcg"
    assert draft.is_confirmable is False
    assert "insufficient_stock" in draft.items[0].issues

    # Click explicit "Use Available" quick-fix button
    line_id = draft.items[0].line_id
    at.button(key=f"fix_stock_{draft.draft_id}_{line_id}").click().run()
    assert not at.exception

    updated_draft = at.session_state["current_draft"]
    assert updated_draft is not None
    assert updated_draft.is_confirmable is True
    assert updated_draft.items[0].quantity == 45

