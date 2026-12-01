"""VaaniFlow AI — Multilingual Voice & Text Order Automation for Distributors.

Streamlit Community Cloud entry point: `streamlit run streamlit_app.py`
"""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from app.ai_service import (
    extract_order_from_audio,
    extract_order_from_text_with_gemini,
    validate_audio_upload,
)
from app.config import (
    APP_NAME,
    APP_TAGLINE,
    DEMO_DISCLAIMER,
    ORDER_STATUSES,
    SUPPORTED_DEMO_LANGUAGES,
    get_default_tax_rate,
    get_gemini_model,
    is_gemini_configured,
)
from app.database import DatabaseError, DatabaseManager, InsufficientInventoryError
from app.models import DraftLineItem, DraftOrder
from app.order_engine import (
    build_draft_from_extraction,
    parse_text_deterministically,
    validate_draft_order,
)
from app.seed_data import SAMPLE_SCENARIOS
from app.ui_components import (
    format_currency,
    format_printable_receipt_text,
    inject_custom_css,
    order_receipt_to_csv,
    orders_list_to_csv,
    render_demo_banner,
    render_kpi_row,
    render_workflow_stepper,
)

PAGES = [
    "Dashboard",
    "Create Order",
    "Orders",
    "Product Catalogue",
    "Customers",
    "Demo & Help",
]

st.set_page_config(
    page_title="VaaniFlow AI | Distributor Order Automation",
    page_icon="VF",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_db() -> DatabaseManager:
    db = DatabaseManager()
    db_path_str = str(db.db_path)
    if st.session_state.get("_initialized_db_path") != db_path_str:
        db.initialize(seed_if_empty=True)
        st.session_state["_initialized_db_path"] = db_path_str
    return db


def _init_session_state(industries: list[dict[str, Any]]) -> None:
    default_ind = industries[0]["industry_id"] if industries else "fmcg"
    defaults: dict[str, Any] = {
        "nav_page": "Dashboard",
        "selected_industry_id": default_ind,
        "order_text_input": "",
        "current_draft": None,
        "saved_receipt": None,
        "last_extraction_notice": None,
        "last_extraction_error": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Apply deferred updates cleanly before widgets render
    if "pending_nav_page" in st.session_state:
        st.session_state["nav_page"] = st.session_state.pop("pending_nav_page")
    if "pending_industry_id" in st.session_state:
        st.session_state["selected_industry_id"] = st.session_state.pop("pending_industry_id")
    if "pending_order_text" in st.session_state:
        st.session_state["order_text_input"] = st.session_state.pop("pending_order_text")


def _queue_sample_scenario(scenario: dict[str, str], auto_parse: bool, db: DatabaseManager) -> None:
    """Load sample scenario safely across industry and navigate to Create Order."""
    st.session_state["pending_industry_id"] = scenario["industry_id"]
    st.session_state["pending_nav_page"] = "Create Order"
    st.session_state["pending_order_text"] = scenario["text"]
    st.session_state["saved_receipt"] = None
    st.session_state["last_extraction_error"] = None

    if auto_parse:
        customers = db.list_customers(industry_id=scenario["industry_id"])
        products = db.list_products(industry_id=scenario["industry_id"])
        result = parse_text_deterministically(
            order_text=scenario["text"],
            customers=customers,
            products=products,
        )
        if result.success and result.payload is not None:
            draft = build_draft_from_extraction(
                result=result,
                industry_id=scenario["industry_id"],
                source="sample",
                raw_input_text=scenario["text"],
                customers=customers,
                products=products,
                tax_rate=get_default_tax_rate(),
            )
            st.session_state["current_draft"] = draft
            st.session_state["last_extraction_notice"] = (
                f"Loaded sample '{scenario['title']}' and extracted with Deterministic Demo Parser (rule-based, non-LLM)."
            )
        else:
            st.session_state["current_draft"] = None
    else:
        st.session_state["current_draft"] = None
        st.session_state["last_extraction_notice"] = f"Loaded sample prompt: {scenario['title']}"


def _render_sidebar(industries: list[dict[str, Any]]) -> dict[str, Any]:
    ind_map = {ind["industry_id"]: ind for ind in industries}
    ind_ids = list(ind_map.keys())

    with st.sidebar:
        st.markdown(f"### {APP_NAME}")
        st.caption(APP_TAGLINE)
        st.divider()

        st.radio(
            "Navigation",
            options=PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**Distributor Vertical**")
        selected_ind = st.selectbox(
            "Select Industry",
            options=ind_ids,
            format_func=lambda x: ind_map[x]["name"],
            key="selected_industry_id",
        )
        st.caption(ind_map[selected_ind]["description"])

        st.divider()
        gemini_ready = is_gemini_configured()
        if gemini_ready:
            st.success(f"Voice AI Ready (`{get_gemini_model()}`)")
        else:
            st.warning("Voice AI Offline — GEMINI_API_KEY not set")
            st.caption("Text Order & 7 Demo Scenarios work offline with the Deterministic Demo Parser.")

        st.divider()
        st.info(DEMO_DISCLAIMER)

    return ind_map[selected_ind]


def _render_header(title: str, subtitle: str, industry_name: str) -> None:
    render_demo_banner(context_label=industry_name)
    st.markdown(
        f"""
        <div class="vf-header-card">
            <h1 class="vf-brand-title">{title}</h1>
            <p class="vf-brand-tagline">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# PAGE A: DASHBOARD
# =============================================================================
def _page_dashboard(db: DatabaseManager, current_ind: dict[str, Any]) -> None:
    _render_header(
        "Operations Dashboard",
        "Live distributor order metrics, inventory alerts, and product velocity backed by SQLite.",
        current_ind["name"],
    )

    scope_col, action_col = st.columns([3, 1])
    with scope_col:
        scope_choice = st.radio(
            "Dashboard Scope",
            options=["All Industries", f"Current Industry ({current_ind['name']})"],
            horizontal=True,
        )
    with action_col:
        if st.button("Create New Order", type="primary", use_container_width=True):
            st.session_state["pending_nav_page"] = "Create Order"
            st.rerun()

    filter_ind = "all" if scope_choice == "All Industries" else current_ind["industry_id"]
    snap = db.get_dashboard_snapshot(industry_id=filter_ind)

    render_kpi_row(
        [
            ("Orders Created", str(snap["orders_created"]), "Saved in SQLite"),
            ("Today's Orders", str(snap["todays_orders"]), dt.date.today().isoformat()),
            ("Total Order Value", format_currency(snap["total_order_value"]), "Excl. cancelled"),
            ("Products in Catalogue", str(snap["products_in_catalogue"]), "Active SKUs"),
            ("Pending Orders", str(snap["pending_orders"]), "Draft / Confirmed / Processing"),
        ]
    )

    st.write("")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Daily Order Activity")
        daily_df = pd.DataFrame(snap["daily_activity"])
        if daily_df.empty:
            st.info("No saved orders yet for this scope.")
        else:
            fig_daily = px.bar(
                daily_df,
                x="order_date",
                y="order_value",
                text="order_count",
                labels={"order_date": "Date", "order_value": "Order Value (INR)", "order_count": "Orders"},
                color_discrete_sequence=["#0D9488"],
            )
            fig_daily.update_traces(texttemplate="%{text} orders", textposition="outside")
            fig_daily.update_layout(
                margin=dict(l=10, r=10, t=25, b=10),
                height=310,
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_daily, use_container_width=True)

    with c2:
        st.subheader("Order Status Summary")
        status_df = pd.DataFrame(snap["status_summary"])
        if status_df.empty:
            st.info("No order status data available.")
        else:
            color_map = {
                "Delivered": "#0D9488",
                "Confirmed": "#0284C7",
                "Processing": "#F59E0B",
                "Draft": "#64748B",
                "Cancelled": "#EF4444",
            }
            fig_status = px.pie(
                status_df,
                names="status",
                values="order_count",
                hole=0.48,
                color="status",
                color_discrete_map=color_map,
            )
            fig_status.update_layout(
                margin=dict(l=10, r=10, t=20, b=10),
                height=310,
                paper_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_status, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Top Ordered Products")
        top_df = pd.DataFrame(snap["top_products"])
        if top_df.empty:
            st.info("No line items ordered yet.")
        else:
            top_df["short_name"] = top_df["product_name"].str.slice(0, 34)
            fig_top = px.bar(
                top_df.sort_values("total_qty", ascending=True),
                x="total_qty",
                y="short_name",
                orientation="h",
                labels={"total_qty": "Units Ordered", "short_name": "Product"},
                color_discrete_sequence=["#0284C7"],
            )
            fig_top.update_layout(
                margin=dict(l=10, r=10, t=20, b=10),
                height=300,
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_top, use_container_width=True)

    with c4:
        st.subheader("Inventory Alerts")
        alerts_df = pd.DataFrame(snap["inventory_alerts"])
        if alerts_df.empty:
            st.success("All products are above reorder thresholds.")
        else:
            display_alerts = alerts_df[
                ["sku", "name", "industry_name", "available_qty", "reorder_threshold", "alert_level"]
            ].rename(
                columns={
                    "sku": "SKU",
                    "name": "Product",
                    "industry_name": "Industry",
                    "available_qty": "Available",
                    "reorder_threshold": "Reorder At",
                    "alert_level": "Alert",
                }
            )
            st.dataframe(display_alerts, use_container_width=True, hide_index=True, height=300)

    st.subheader("Recent Orders")
    recent_df = pd.DataFrame(snap["recent_orders"])
    if recent_df.empty:
        st.info("No orders saved yet. Use Create Order to record or type a new order.")
    else:
        recent_df["grand_total_fmt"] = recent_df["grand_total"].apply(format_currency)
        display_recent = recent_df[
            ["order_number", "created_at", "customer_name", "industry_name", "item_count", "grand_total_fmt", "source", "status"]
        ].rename(
            columns={
                "order_number": "Order ID",
                "created_at": "Created At",
                "customer_name": "Customer",
                "industry_name": "Industry",
                "item_count": "Items",
                "grand_total_fmt": "Total",
                "source": "Source",
                "status": "Status",
            }
        )
        st.dataframe(display_recent, use_container_width=True, hide_index=True)


# =============================================================================
# PAGE B: CREATE ORDER (CORE WORKFLOW)
# =============================================================================
def _handle_draft_review_and_confirm(
    db: DatabaseManager,
    current_ind: dict[str, Any],
    customers: list[dict[str, Any]],
    products: list[dict[str, Any]],
) -> None:
    draft: DraftOrder = st.session_state["current_draft"]

    # Guard if user changed industry in sidebar while reviewing a different industry's draft
    if draft.industry_id != current_ind["industry_id"]:
        st.warning(
            f"Current draft belongs to industry '{draft.industry_id}', while sidebar is set to '{current_ind['name']}'. "
            "Switch back or discard the draft to start in the new industry."
        )
        if st.button("Discard Draft for Previous Industry"):
            st.session_state["current_draft"] = None
            st.rerun()
        return

    draft = validate_draft_order(draft, customers, products)
    st.session_state["current_draft"] = draft

    # Metadata bar
    meta_cols = st.columns(4)
    meta_cols[0].info(f"Mode: **{draft.extraction_mode.replace('_', ' ').title()}**")
    meta_cols[1].info(f"Source: **{draft.source.upper()}**")
    meta_cols[2].info(f"Language: **{draft.detected_language or 'Not detected'}**")
    meta_cols[3].info(f"Draft Ref: **{draft.draft_id[:8]}**")

    if draft.transcript:
        with st.expander("Extracted Transcript / Original Input", expanded=draft.source == "voice"):
            st.write(draft.transcript)

    st.subheader("Step 4: Review & Correct Order Draft")

    # 1. Customer & Delivery Section
    cust_by_id = {c["customer_id"]: c for c in customers}
    cust_options: list[Optional[str]] = [None] + [c["customer_id"] for c in customers]

    if draft.customer_resolution_status == "ambiguous":
        cand_names = [cust_by_id[cid]["business_name"] for cid in draft.customer_candidates if cid in cust_by_id]
        st.warning(
            f"Ambiguous customer '{draft.raw_customer_name}' matched multiple accounts: {', '.join(cand_names)}. "
            "Select the exact customer below."
        )
        cand_cols = st.columns(min(len(draft.customer_candidates), 4))
        for col, cid in zip(cand_cols, draft.customer_candidates[:4]):
            if cid in cust_by_id and col.button(
                f"Use: {cust_by_id[cid]['business_name']}", key=f"pick_cust_{draft.draft_id}_{cid}"
            ):
                draft.matched_customer_id = cid
                st.session_state[f"cust_sel_{draft.draft_id}"] = cid
                st.session_state["current_draft"] = validate_draft_order(draft, customers, products)
                st.rerun()
    elif draft.customer_resolution_status in ("unmatched", "missing"):
        msg = (
            f"Customer '{draft.raw_customer_name}' was not found in {current_ind['name']}."
            if draft.raw_customer_name
            else "No customer detected in input."
        )
        st.error(f"{msg} Please select a customer from the catalogue.")

    c_col1, c_col2, c_col3 = st.columns([2, 1, 1])
    with c_col1:
        sel_index = 0
        if draft.matched_customer_id in cust_options:
            sel_index = cust_options.index(draft.matched_customer_id)
        chosen_cust_id = st.selectbox(
            "Customer *",
            options=cust_options,
            index=sel_index,
            format_func=lambda cid: "-- Select Customer --"
            if cid is None
            else f"{cust_by_id[cid]['business_name']} ({cust_by_id[cid]['city']} • {cust_by_id[cid]['customer_type']})",
            key=f"cust_sel_{draft.draft_id}",
        )
        draft.matched_customer_id = chosen_cust_id

    with c_col2:
        chosen_date = st.date_input(
            "Delivery Date",
            value=draft.delivery_date,
            key=f"deliv_date_{draft.draft_id}",
        )
        if isinstance(chosen_date, dt.date):
            draft.delivery_date = chosen_date

    with c_col3:
        tax_options = [Decimal("0.00"), Decimal("0.05"), Decimal("0.12"), Decimal("0.18")]
        tax_idx = 1
        for i, rate in enumerate(tax_options):
            if abs(rate - Decimal(str(draft.tax_rate))) < Decimal("0.001"):
                tax_idx = i
                break
        chosen_tax = st.selectbox(
            "Demo Tax Rate",
            options=tax_options,
            index=tax_idx,
            format_func=lambda r: f"{float(r) * 100:.0f}% Demo GST",
            key=f"tax_sel_{draft.draft_id}",
        )
        draft.tax_rate = chosen_tax

    d_col1, d_col2 = st.columns(2)
    with d_col1:
        draft.delivery_instructions = st.text_input(
            "Delivery Instructions",
            value=draft.delivery_instructions,
            key=f"deliv_instr_{draft.draft_id}",
        )
    with d_col2:
        draft.additional_notes = st.text_input(
            "Additional Notes",
            value=draft.additional_notes,
            key=f"add_notes_{draft.draft_id}",
        )

    # 2. Line Items Validation & Correction
    st.markdown("#### Order Line Items")
    prod_by_sku = {p["sku"]: p for p in products}
    all_skus = [p["sku"] for p in products]

    remove_line_id: Optional[str] = None
    for idx, line in enumerate(draft.items, start=1):
        with st.container(border=True):
            # Ordered dropdown options: put candidate SKUs first when ambiguous
            ordered_skus: list[Optional[str]] = [None]
            seen_skus: set[str] = set()
            for cand in line.candidate_skus:
                if cand in prod_by_sku and cand not in seen_skus:
                    ordered_skus.append(cand)
                    seen_skus.add(cand)
            for s in all_skus:
                if s not in seen_skus:
                    ordered_skus.append(s)
                    seen_skus.add(s)

            header_cols = st.columns([4, 2, 1])
            with header_cols[0]:
                st.markdown(
                    f"**Line {idx}** · Extracted phrase: `{line.raw_product_text or 'Manual entry'}`"
                    + (f" *(requested unit: {line.requested_unit})*" if line.requested_unit else "")
                )
            with header_cols[1]:
                if not line.issues:
                    st.markdown('<span class="vf-pill vf-pill-ok">Ready</span>', unsafe_allow_html=True)
                else:
                    st.markdown(
                        f'<span class="vf-pill vf-pill-err">Needs Review ({len(line.issues)})</span>',
                        unsafe_allow_html=True,
                    )
            with header_cols[2]:
                if st.button("Remove", key=f"rm_{draft.draft_id}_{line.line_id}", use_container_width=True):
                    remove_line_id = line.line_id

            sku_idx = 0
            if line.matched_sku in ordered_skus:
                sku_idx = ordered_skus.index(line.matched_sku)

            lcols = st.columns([3.5, 1.3, 1.2, 1.3, 1.4])
            with lcols[0]:
                def _fmt_sku(sku_val: Optional[str], cands: list[str] = line.candidate_skus) -> str:
                    if sku_val is None:
                        return "-- Select Product SKU --"
                    p = prod_by_sku[sku_val]
                    prefix = "[Suggested] " if sku_val in cands else ""
                    return f"{prefix}{p['sku']} — {p['name']} ({format_currency(p['unit_price'])}/{p['unit']}, Stock: {p['available_qty']})"

                new_sku = st.selectbox(
                    "Catalogue Product",
                    options=ordered_skus,
                    index=sku_idx,
                    format_func=_fmt_sku,
                    key=f"sku_{draft.draft_id}_{line.line_id}",
                )
                line.matched_sku = new_sku
                if new_sku and new_sku in prod_by_sku:
                    # Keep requested_unit synced if user manually picked a replacement SKU from unknown/ambiguous state
                    if line.requested_unit is None:
                        line.requested_unit = prod_by_sku[new_sku]["unit"]

            with lcols[1]:
                init_qty = int(line.quantity) if line.quantity is not None and line.quantity > 0 else 0
                new_qty = st.number_input(
                    "Quantity",
                    min_value=0,
                    max_value=100000,
                    value=init_qty,
                    step=1,
                    key=f"qty_{draft.draft_id}_{line.line_id}",
                )
                line.quantity = int(new_qty) if new_qty > 0 else None
                if new_qty == 0:
                    line.raw_quantity = 0

            with lcols[2]:
                st.text_input(
                    "Unit",
                    value=line.catalogue_unit or (line.requested_unit or "-"),
                    disabled=True,
                    key=f"unit_disp_{draft.draft_id}_{line.line_id}",
                )

            with lcols[3]:
                st.text_input(
                    "Unit Price",
                    value=format_currency(line.unit_price) if line.matched_sku else "-",
                    disabled=True,
                    key=f"price_disp_{draft.draft_id}_{line.line_id}",
                )

            with lcols[4]:
                st.text_input(
                    "Available Stock",
                    value=f"{line.available_qty} {line.catalogue_unit}" if line.matched_sku else "-",
                    disabled=True,
                    key=f"stock_disp_{draft.draft_id}_{line.line_id}",
                )

            # Re-validate after edits to compute fresh issues & totals
            line_validated = validate_draft_order(draft, customers, products).items[idx - 1]
            if line_validated.issue_messages:
                for msg in line_validated.issue_messages:
                    st.error(msg)

                fix_cols = st.columns(3)
                if "insufficient_stock" in line_validated.issues and line_validated.available_qty > 0:
                    if fix_cols[0].button(
                        f"Use Available ({line_validated.available_qty})",
                        key=f"fix_stock_{draft.draft_id}_{line.line_id}",
                    ):
                        line.quantity = line_validated.available_qty
                        st.session_state.pop(f"qty_{draft.draft_id}_{line.line_id}", None)
                        st.session_state["current_draft"] = validate_draft_order(draft, customers, products)
                        st.rerun()

                if "unit_mismatch" in line_validated.issues and line_validated.catalogue_unit:
                    if fix_cols[1].button(
                        f"Align Unit to {line_validated.catalogue_unit}",
                        key=f"fix_unit_{draft.draft_id}_{line.line_id}",
                    ):
                        line.requested_unit = line_validated.catalogue_unit
                        st.session_state["current_draft"] = validate_draft_order(draft, customers, products)
                        st.rerun()

    if remove_line_id is not None:
        draft.items = [it for it in draft.items if it.line_id != remove_line_id]
        st.session_state["current_draft"] = validate_draft_order(draft, customers, products)
        st.rerun()

    # Add manual line item
    with st.expander("Add Another Product from Catalogue"):
        add_c1, add_c2, add_c3 = st.columns([3, 1, 1])
        with add_c1:
            add_sku = st.selectbox(
                "Choose SKU to add",
                options=all_skus,
                format_func=lambda s: f"{s} — {prod_by_sku[s]['name']} ({format_currency(prod_by_sku[s]['unit_price'])}/{prod_by_sku[s]['unit']}, Stock: {prod_by_sku[s]['available_qty']})",
                key=f"add_sku_{draft.draft_id}",
            )
        with add_c2:
            add_qty = st.number_input("Qty", min_value=1, value=1, step=1, key=f"add_qty_{draft.draft_id}")
        with add_c3:
            st.write("")
            st.write("")
            if st.button("Add Line Item", key=f"add_btn_{draft.draft_id}", use_container_width=True):
                prod = prod_by_sku[add_sku]
                draft.items.append(
                    DraftLineItem(
                        raw_product_text=prod["name"],
                        matched_sku=add_sku,
                        requested_unit=prod["unit"],
                        quantity=int(add_qty),
                        raw_quantity=float(add_qty),
                    )
                )
                st.session_state["current_draft"] = validate_draft_order(draft, customers, products)
                st.rerun()

    # Recompute authoritative draft totals
    draft = validate_draft_order(draft, customers, products)
    st.session_state["current_draft"] = draft

    st.divider()
    st.subheader("Step 5: Order Summary & Confirmation")

    sum_col, act_col = st.columns([1.4, 1.6])
    with sum_col:
        st.markdown(
            f"""
            <div class="vf-kpi-card">
                <div class="vf-kpi-label">Financial Summary (Decimal-Safe INR)</div>
                <p style="margin:0.4rem 0;">Subtotal: <strong>{format_currency(draft.subtotal)}</strong></p>
                <p style="margin:0.4rem 0;">Demo Tax ({float(draft.tax_rate) * 100:.0f}%): <strong>{format_currency(draft.tax_amount)}</strong></p>
                <hr style="margin:0.5rem 0; border:none; border-top:1px solid #E2E8F0;" />
                <div class="vf-kpi-value">Grand Total: {format_currency(draft.grand_total)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with act_col:
        if draft.warnings:
            for w in draft.warnings:
                st.warning(w)
        if draft.blocking_errors:
            st.error("Resolve all validation issues above before confirming this order:")
            for err in draft.blocking_errors:
                st.markdown(f"- {err}")

        confirm_checked = st.checkbox(
            "Confirm order accuracy (customer, SKUs, quantities, and delivery details verified).",
            key=f"confirm_chk_{draft.draft_id}",
            disabled=not draft.is_confirmable,
        )

        def _confirm_save_callback(db_mgr: DatabaseManager, draft_obj: DraftOrder) -> None:
            try:
                saved_order, created_new = db_mgr.create_order(
                    draft_id=draft_obj.draft_id,
                    industry_id=draft_obj.industry_id,
                    customer_id=draft_obj.matched_customer_id or "",
                    delivery_date=draft_obj.delivery_date.isoformat(),
                    delivery_instructions=draft_obj.delivery_instructions,
                    additional_notes=draft_obj.additional_notes,
                    source=draft_obj.source,
                    items=[
                        {
                            "sku": it.matched_sku,
                            "quantity": it.quantity,
                            "notes": it.notes or "",
                        }
                        for it in draft_obj.items
                    ],
                    tax_rate=draft_obj.tax_rate,
                    status="Confirmed",
                )
                st.session_state["saved_receipt"] = saved_order
                st.session_state["current_draft"] = None
                st.session_state["last_extraction_error"] = None
                st.session_state["last_extraction_notice"] = (
                    "Order confirmed and saved to SQLite!"
                    if created_new
                    else "Order was already confirmed (duplicate submission prevented)."
                )
            except (InsufficientInventoryError, DatabaseError) as err:
                st.session_state["last_extraction_error"] = f"Could not save order: {err}"

        def _discard_draft_callback() -> None:
            st.session_state["current_draft"] = None
            st.session_state["last_extraction_notice"] = None
            st.session_state["last_extraction_error"] = None

        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            st.button(
                "Confirm & Save Order",
                type="primary",
                disabled=not (draft.is_confirmable and confirm_checked),
                use_container_width=True,
                key=f"confirm_save_{draft.draft_id}",
                on_click=_confirm_save_callback,
                args=(db, draft),
            )
        with btn_c2:
            st.button(
                "Discard Draft",
                use_container_width=True,
                key=f"discard_{draft.draft_id}",
                on_click=_discard_draft_callback,
            )


def _render_saved_receipt(order: dict[str, Any]) -> None:
    st.success(f"Order **{order['order_number']}** saved to SQLite and demo inventory updated.")
    with st.container(border=True):
        st.markdown(f"### Order Confirmation Receipt — `{order['order_number']}`")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Customer", order["customer_name"])
        r2.metric("Industry", order.get("industry_name", order["industry_id"]))
        r3.metric("Delivery Date", order["delivery_date"])
        r4.metric("Grand Total", format_currency(order["grand_total"]))

        items_df = pd.DataFrame(order["items"])
        if not items_df.empty:
            items_df["unit_price"] = items_df["unit_price"].apply(format_currency)
            items_df["line_total"] = items_df["line_total"].apply(format_currency)
            st.dataframe(
                items_df[["sku", "product_name", "unit", "quantity", "unit_price", "line_total"]].rename(
                    columns={
                        "sku": "SKU",
                        "product_name": "Product",
                        "unit": "Unit",
                        "quantity": "Qty",
                        "unit_price": "Unit Price",
                        "line_total": "Line Total",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        st.caption(
            f"Subtotal: {format_currency(order['subtotal'])} · "
            f"Demo Tax ({float(order['tax_rate']) * 100:.0f}%): {format_currency(order['tax_amount'])} · "
            f"Source: {order['source']} · Saved at {order['created_at']}"
        )
        if order.get("delivery_instructions"):
            st.info(f"Delivery Instructions: {order['delivery_instructions']}")

        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                "Download CSV Receipt",
                data=order_receipt_to_csv(order),
                file_name=f"{order['order_number']}.csv",
                mime="text/csv",
                use_container_width=True,
                type="primary",
            )
        with dl2:
            with st.expander("Printable Dispatch Slip"):
                st.code(format_printable_receipt_text(order), language="text")
        with dl3:
            if st.button("Create Another Order", use_container_width=True):
                st.session_state["saved_receipt"] = None
                st.session_state["pending_order_text"] = ""
                st.rerun()


def _page_create_order(db: DatabaseManager, current_ind: dict[str, Any]) -> None:
    _render_header(
        "Create Order",
        "Speak or type a distributor order in English, Telugu, or Hindi — extract, validate, review, and confirm.",
        current_ind["name"],
    )

    if st.session_state.get("saved_receipt") is not None:
        render_workflow_stepper(5)
        _render_saved_receipt(st.session_state["saved_receipt"])
        return

    draft = st.session_state.get("current_draft")
    if draft is None:
        active_step = 0
    elif not draft.is_confirmable:
        active_step = 3
    else:
        active_step = 4
    render_workflow_stepper(active_step)

    if st.session_state.get("last_extraction_notice"):
        st.info(st.session_state["last_extraction_notice"])
    if st.session_state.get("last_extraction_error"):
        st.error(st.session_state["last_extraction_error"])

    # Try a Demo Quick Bar
    with st.expander("Try a Demo — One-Click Sample Order Scenarios (No API Key Required)", expanded=draft is None):
        st.caption(
            "Select any scenario to automatically load its industry, populate the order prompt, and run deterministic extraction."
        )
        sc_cols = st.columns(2)
        for idx, sc in enumerate(SAMPLE_SCENARIOS):
            with sc_cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"**{sc['title']}** `{sc['badge']}`")
                    st.caption(sc["description"])
                    st.code(sc["text"], language=None)
                    b1, b2 = st.columns(2)
                    if b1.button("Load Text", key=f"load_sc_{sc['id']}", use_container_width=True):
                        _queue_sample_scenario(sc, auto_parse=False, db=db)
                        st.rerun()
                    if b2.button("Load & Extract", key=f"run_sc_{sc['id']}", type="primary", use_container_width=True):
                        _queue_sample_scenario(sc, auto_parse=True, db=db)
                        st.rerun()

    customers = db.list_customers(industry_id=current_ind["industry_id"])
    products = db.list_products(industry_id=current_ind["industry_id"])
    gemini_ready = is_gemini_configured()

    tab_voice, tab_text = st.tabs(["Mode A: Voice Order (Microphone)", "Mode B: Text Order"])

    with tab_voice:
        st.markdown(
            f"**Supported Demo Languages:** {', '.join(SUPPORTED_DEMO_LANGUAGES)} "
            "(also handles code-mixed Hinglish/Tenglish and other languages understood by Gemini)."
        )
        audio_file = st.audio_input(
            "Record customer voice order",
            key="voice_order_recorder",
            help="Grant browser microphone permission, speak the customer name, items, quantities, and delivery notes, then stop.",
        )

        if audio_file is not None:
            audio_bytes = audio_file.getvalue()
            audio_mime = getattr(audio_file, "type", "audio/wav") or "audio/wav"
            st.audio(audio_bytes, format=audio_mime)
            ok_audio, _, audio_err, clean_mime = validate_audio_upload(audio_bytes, audio_mime)
            if not ok_audio:
                st.error(audio_err)
            else:
                st.caption(f"Recorded audio ready: {len(audio_bytes) / 1024:.1f} KB ({clean_mime})")

        if not gemini_ready:
            st.warning("Voice AI is unavailable until an API key is configured.")
            with st.expander("How to enable Voice AI with Google Gemini"):
                st.markdown(
                    """
                    1. Create a Gemini API key in Google AI Studio.
                    2. Add it to `.streamlit/secrets.toml` (local) or Streamlit Community Cloud Secrets:
                       ```toml
                       GEMINI_API_KEY = "replace-with-your-own-key"
                       GEMINI_MODEL = "gemini-2.5-flash"
                       ```
                    3. Restart the app. Until then, use **Mode B: Text Order** or **Try a Demo** above.
                    """
                )
        else:
            if st.button(
                "Transcribe & Extract Voice Order (Gemini AI)",
                type="primary",
                disabled=audio_file is None,
                key="process_voice_btn",
            ):
                assert audio_file is not None
                with st.spinner("Processing multilingual audio order with Gemini AI..."):
                    res = extract_order_from_audio(
                        audio_bytes=audio_file.getvalue(),
                        mime_type=getattr(audio_file, "type", "audio/wav"),
                        industry_name=current_ind["name"],
                        customers=customers,
                        products=products,
                    )
                if res.success and res.payload is not None:
                    new_draft = build_draft_from_extraction(
                        result=res,
                        industry_id=current_ind["industry_id"],
                        source="voice",
                        raw_input_text=res.payload.transcript or "[Voice Order]",
                        customers=customers,
                        products=products,
                        tax_rate=get_default_tax_rate(),
                    )
                    st.session_state["current_draft"] = new_draft
                    st.session_state["last_extraction_error"] = None
                    st.session_state["last_extraction_notice"] = (
                        f"Voice order extracted via Gemini ({res.model_used}). Review items below before confirming."
                    )
                    st.rerun()
                else:
                    st.session_state["last_extraction_error"] = res.error_message
                    st.rerun()

    with tab_text:
        st.text_area(
            "Enter informal customer order (English, Hindi/Hinglish, or Telugu/Tenglish)",
            height=130,
            key="order_text_input",
            placeholder="Example: Create an order for Lakshmi Stores: 10 cartons of cooking oil, 5 boxes of biscuits and 12 detergent packs. Deliver tomorrow morning.",
        )

        if gemini_ready:
            parser_choice = st.radio(
                "Extraction Engine",
                options=["Gemini AI (LLM)", "Deterministic Demo Parser (Rule-based)"],
                horizontal=True,
                key="text_parser_mode",
            )
        else:
            parser_choice = "Deterministic Demo Parser (Rule-based)"
            st.caption(
                "Running **Deterministic Demo Parser** (rule-based NLP, non-LLM) because `GEMINI_API_KEY` is not set."
            )

        if st.button("Extract & Validate Order", type="primary", key="extract_text_btn"):
            raw_text = st.session_state.get("order_text_input", "")
            if parser_choice.startswith("Gemini AI") and gemini_ready:
                with st.spinner("Extracting structured order with Gemini AI..."):
                    res = extract_order_from_text_with_gemini(
                        order_text=raw_text,
                        industry_name=current_ind["name"],
                        customers=customers,
                        products=products,
                    )
            else:
                res = parse_text_deterministically(
                    order_text=raw_text,
                    customers=customers,
                    products=products,
                )

            if res.success and res.payload is not None:
                new_draft = build_draft_from_extraction(
                    result=res,
                    industry_id=current_ind["industry_id"],
                    source="text",
                    raw_input_text=raw_text,
                    customers=customers,
                    products=products,
                    tax_rate=get_default_tax_rate(),
                )
                st.session_state["current_draft"] = new_draft
                st.session_state["last_extraction_error"] = None
                mode_label = (
                    f"Gemini AI ({res.model_used})"
                    if res.mode == "gemini_text"
                    else "Deterministic Demo Parser (rule-based, non-LLM)"
                )
                st.session_state["last_extraction_notice"] = (
                    f"Order extracted using {mode_label}. Review & validate items below."
                )
                st.rerun()
            else:
                st.session_state["last_extraction_error"] = res.error_message
                st.rerun()

    if st.session_state.get("current_draft") is not None:
        st.divider()
        _handle_draft_review_and_confirm(db, current_ind, customers, products)


# =============================================================================
# PAGE C: ORDERS MANAGEMENT
# =============================================================================
def _page_orders(db: DatabaseManager, industries: list[dict[str, Any]], current_ind: dict[str, Any]) -> None:
    _render_header(
        "Orders",
        "Inspect saved orders, update fulfillment statuses, export CSV receipts, and manage demo data.",
        current_ind["name"],
    )

    ind_map = {ind["industry_id"]: ind["name"] for ind in industries}
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        ind_filter = st.selectbox(
            "Industry Filter",
            options=["all", *ind_map.keys()],
            format_func=lambda x: "All Industries" if x == "all" else ind_map[x],
        )
    with f2:
        status_filter = st.selectbox("Status Filter", options=["All", *ORDER_STATUSES])
    with f3:
        cust_list = db.list_customers(industry_id=ind_filter)
        cust_map = {c["customer_id"]: c["business_name"] for c in cust_list}
        cust_filter = st.selectbox(
            "Customer Filter",
            options=["All", *cust_map.keys()],
            format_func=lambda x: "All Customers" if x == "All" else cust_map[x],
        )
    with f4:
        search_q = st.text_input("Search Orders", placeholder="Order ID, customer, SKU...")

    d1, d2 = st.columns(2)
    with d1:
        date_from = st.date_input("Created From", value=dt.date.today() - dt.timedelta(days=30))
    with d2:
        date_to = st.date_input("Created To", value=dt.date.today() + dt.timedelta(days=1))

    orders = db.list_orders(
        industry_id=ind_filter,
        status=status_filter,
        customer_id=cust_filter,
        date_from=date_from if isinstance(date_from, dt.date) else None,
        date_to=date_to if isinstance(date_to, dt.date) else None,
        search=search_q,
    )

    top_c1, top_c2 = st.columns([3, 1])
    top_c1.markdown(f"**{len(orders)} orders matched**")
    with top_c2:
        st.download_button(
            "Download Orders CSV",
            data=orders_list_to_csv(orders),
            file_name="vaaniflow_orders.csv",
            mime="text/csv",
            disabled=len(orders) == 0,
            use_container_width=True,
        )

    if not orders:
        st.info("No orders match the selected filters.")
    else:
        df = pd.DataFrame(orders)
        df["grand_total_fmt"] = df["grand_total"].apply(format_currency)
        st.dataframe(
            df[
                [
                    "order_number",
                    "created_at",
                    "customer_name",
                    "industry_name",
                    "item_count",
                    "grand_total_fmt",
                    "source",
                    "status",
                ]
            ].rename(
                columns={
                    "order_number": "Order ID",
                    "created_at": "Date / Time",
                    "customer_name": "Customer",
                    "industry_name": "Industry",
                    "item_count": "Line Items",
                    "grand_total_fmt": "Total",
                    "source": "Source",
                    "status": "Status",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.subheader("Order Detail & Status Update")
        selected_order_no = st.selectbox(
            "Select Order to Inspect",
            options=[o["order_number"] for o in orders],
            format_func=lambda num: next(
                f"{o['order_number']} — {o['customer_name']} ({o['status']}, {format_currency(o['grand_total'])})"
                for o in orders
                if o["order_number"] == num
            ),
        )
        detail = db.get_order_detail(selected_order_no)
        if detail:
            det_c1, det_c2, det_c3, det_c4 = st.columns(4)
            det_c1.metric("Order ID", detail["order_number"])
            det_c2.metric("Customer", detail["customer_name"])
            det_c3.metric("Total", format_currency(detail["grand_total"]))
            det_c4.metric("Current Status", detail["status"])

            items_df = pd.DataFrame(detail["items"])
            if not items_df.empty:
                items_df["unit_price"] = items_df["unit_price"].apply(format_currency)
                items_df["line_total"] = items_df["line_total"].apply(format_currency)
                st.dataframe(
                    items_df[["sku", "product_name", "unit", "quantity", "unit_price", "line_total"]],
                    use_container_width=True,
                    hide_index=True,
                )

            st.caption(
                f"Delivery Date: {detail['delivery_date']} · Instructions: {detail.get('delivery_instructions') or 'None'} · "
                f"Notes: {detail.get('additional_notes') or 'None'}"
            )

            u1, u2, u3 = st.columns([2, 1, 1])
            with u1:
                new_status = st.selectbox(
                    "Update Order Status",
                    options=list(ORDER_STATUSES),
                    index=list(ORDER_STATUSES).index(detail["status"]),
                    key=f"status_sel_{detail['order_number']}",
                )
            with u2:
                st.write("")
                st.write("")
                if st.button("Save Status", key=f"save_status_{detail['order_number']}", type="primary", use_container_width=True):
                    db.update_order_status(detail["order_number"], new_status)
                    st.success(f"Updated {detail['order_number']} to {new_status}.")
                    st.rerun()
            with u3:
                st.write("")
                st.write("")
                st.download_button(
                    "Download Receipt CSV",
                    data=order_receipt_to_csv(detail),
                    file_name=f"{detail['order_number']}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    st.divider()
    with st.expander("Danger Zone — Reset Demo Data"):
        st.warning(
            "Resetting demo data restores default seed orders, customers, and catalogue stock levels. "
            "Any custom orders created in this session will be deleted."
        )
        confirm_reset = st.checkbox("I confirm I want to reset all SQLite data back to initial demo defaults.")
        if st.button("Reset Demo Data", disabled=not confirm_reset, type="secondary"):
            db.reset_demo_data()
            st.session_state["current_draft"] = None
            st.session_state["saved_receipt"] = None
            st.success("Demo database reset to default synthetic dataset.")
            st.rerun()


# =============================================================================
# PAGE D: PRODUCT CATALOGUE
# =============================================================================
def _page_catalogue(db: DatabaseManager, industries: list[dict[str, Any]], current_ind: dict[str, Any]) -> None:
    _render_header(
        "Product Catalogue",
        "Searchable multi-industry SKU master with real-time demo inventory and stock status.",
        current_ind["name"],
    )

    ind_map = {ind["industry_id"]: ind["name"] for ind in industries}
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ind_filter = st.selectbox(
            "Industry",
            options=["all", *ind_map.keys()],
            index=list(["all", *ind_map.keys()]).index(current_ind["industry_id"]),
            format_func=lambda x: "All Industries" if x == "all" else ind_map[x],
        )
    all_in_ind = db.list_products(industry_id=ind_filter)
    categories = sorted({p["category"] for p in all_in_ind})
    with c2:
        cat_filter = st.selectbox("Category", options=["All", *categories])
    with c3:
        stock_filter = st.selectbox("Stock Status", options=["All", "In stock", "Low stock", "Out of stock"])
    with c4:
        search_q = st.text_input("Search SKU / Product", placeholder="Search name, SKU, alias...")

    products = db.list_products(
        industry_id=ind_filter,
        category=cat_filter,
        stock_status=stock_filter,
        search=search_q,
    )

    in_cnt = sum(1 for p in products if p["stock_status"] == "In stock")
    low_cnt = sum(1 for p in products if p["stock_status"] == "Low stock")
    out_cnt = sum(1 for p in products if p["stock_status"] == "Out of stock")
    render_kpi_row(
        [
            ("Displayed SKUs", str(len(products)), "Matching filters"),
            ("In Stock", str(in_cnt), "Healthy inventory"),
            ("Low Stock", str(low_cnt), "At/below reorder point"),
            ("Out of Stock", str(out_cnt), "Zero available"),
        ]
    )

    st.write("")
    if not products:
        st.info("No catalogue products match the selected filters.")
        return

    df = pd.DataFrame(products)
    df["price_fmt"] = df["unit_price"].apply(format_currency)
    st.dataframe(
        df[
            [
                "sku",
                "name",
                "industry_name",
                "category",
                "unit",
                "price_fmt",
                "available_qty",
                "reorder_threshold",
                "stock_status",
            ]
        ].rename(
            columns={
                "sku": "SKU",
                "name": "Product Name",
                "industry_name": "Industry",
                "category": "Category",
                "unit": "Unit",
                "price_fmt": "Unit Price",
                "available_qty": "Available Stock",
                "reorder_threshold": "Reorder Threshold",
                "stock_status": "Stock Status",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Safe Demo Inventory & Price Editor"):
        st.caption("Adjust demo stock levels or unit price in SQLite for testing inventory exceptions or restocking.")
        sku_map = {p["sku"]: p for p in products}
        edit_sku = st.selectbox(
            "Select SKU to Update",
            options=list(sku_map.keys()),
            format_func=lambda s: f"{s} — {sku_map[s]['name']}",
        )
        chosen = sku_map[edit_sku]
        ec1, ec2, ec3 = st.columns([1, 1, 1])
        with ec1:
            new_qty = st.number_input("Available Stock", min_value=0, value=int(chosen["available_qty"]), step=1)
        with ec2:
            new_price = st.number_input("Unit Price (INR)", min_value=0.0, value=float(chosen["unit_price"]), step=10.0)
        with ec3:
            st.write("")
            st.write("")
            if st.button("Update Demo SKU", type="primary", use_container_width=True):
                db.update_product_stock_and_price(edit_sku, int(new_qty), float(new_price))
                st.success(f"Updated {edit_sku}: Stock={int(new_qty)}, Price={format_currency(new_price)}")
                st.rerun()


# =============================================================================
# PAGE E: CUSTOMERS
# =============================================================================
def _page_customers(db: DatabaseManager, industries: list[dict[str, Any]], current_ind: dict[str, Any]) -> None:
    _render_header(
        "Customers",
        "Synthetic retail, dealer, and HoReCa customer directory linked to saved SQLite orders.",
        current_ind["name"],
    )

    ind_map = {ind["industry_id"]: ind["name"] for ind in industries}
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ind_filter = st.selectbox(
            "Industry",
            options=["all", *ind_map.keys()],
            index=list(["all", *ind_map.keys()]).index(current_ind["industry_id"]),
            format_func=lambda x: "All Industries" if x == "all" else ind_map[x],
        )
    base_custs = db.list_customers(industry_id=ind_filter)
    cities = sorted({c["city"] for c in base_custs})
    ctypes = sorted({c["customer_type"] for c in base_custs})
    with c2:
        city_filter = st.selectbox("City", options=["All", *cities])
    with c3:
        type_filter = st.selectbox("Customer Type", options=["All", *ctypes])
    with c4:
        search_q = st.text_input("Search Customer", placeholder="Name, ID, contact, city...")

    customers = db.list_customers(
        industry_id=ind_filter,
        city=city_filter,
        customer_type=type_filter,
        search=search_q,
    )

    if not customers:
        st.info("No synthetic customers match the selected filters.")
        return

    df = pd.DataFrame(customers)
    df["total_spent_fmt"] = df["total_spent"].apply(format_currency)
    st.dataframe(
        df[
            [
                "customer_id",
                "business_name",
                "contact_person",
                "phone",
                "city",
                "industry_name",
                "customer_type",
                "order_count",
                "total_spent_fmt",
            ]
        ].rename(
            columns={
                "customer_id": "Customer ID",
                "business_name": "Business Name",
                "contact_person": "Contact Person",
                "phone": "Phone (Synthetic)",
                "city": "City",
                "industry_name": "Industry",
                "customer_type": "Customer Type",
                "order_count": "Orders",
                "total_spent_fmt": "Order Value",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


# =============================================================================
# PAGE F: DEMO & HELP
# =============================================================================
def _page_demo_help(db: DatabaseManager, current_ind: dict[str, Any]) -> None:
    _render_header(
        "Demo Guide & System Architecture",
        "Evaluator walkthrough, multilingual sample triggers, Gemini API setup, and scope limitations.",
        current_ind["name"],
    )

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("6-Step Evaluator Walkthrough")
        st.markdown(
            """
            1. **Select industry** in the sidebar (`FMCG & Grocery`, `Agriculture Inputs`, `Electrical & Hardware`, `Food & Restaurant Supply`, or `General Wholesale`).
            2. **Record voice or enter text** on the **Create Order** page (or click any **Try a Demo** scenario below).
            3. **Extract the order** using Gemini AI (when `GEMINI_API_KEY` is configured) or the offline **Deterministic Demo Parser**.
            4. **Review and correct** customer ambiguities, unknown products, unit mismatches, or insufficient inventory alerts.
            5. **Confirm** the decimal-calculated summary to save atomically to SQLite and update demo stock.
            6. **View the saved order** on the **Dashboard** and **Orders** pages, update status, or export CSV receipts.
            """
        )

    with g2:
        st.subheader("Voice AI & Gemini Setup Status")
        if is_gemini_configured():
            st.success(f"Gemini API key detected. Voice AI (`{get_gemini_model()}`) and LLM text extraction are enabled.")
        else:
            st.warning("Voice AI is unavailable until an API key is configured.")
        st.markdown(
            """
            - **Primary Demo Languages:** English, Telugu, and Hindi (including code-mixed Hinglish/Tenglish).
            - **Configuration:** Set `GEMINI_API_KEY` in `.streamlit/secrets.toml` or environment variables, and optionally `GEMINI_MODEL` (default `gemini-2.5-flash`).
            - **Security Boundary:** AI performs speech understanding and JSON extraction only. All SKU lookups, pricing, inventory checks, and SQLite transactions run deterministically in Python.
            """
        )

    st.subheader("Launch Sample Scenarios Immediately")
    for sc in SAMPLE_SCENARIOS:
        with st.container(border=True):
            sc_c1, sc_c2 = st.columns([4, 1])
            with sc_c1:
                st.markdown(f"**{sc['title']}** · `{sc['badge']}`")
                st.caption(sc["description"])
                st.code(sc["text"], language=None)
            with sc_c2:
                st.write("")
                if st.button("Run in Create Order", key=f"help_run_{sc['id']}", type="primary", use_container_width=True):
                    _queue_sample_scenario(sc, auto_parse=True, db=db)
                    st.rerun()

    st.divider()
    st.subheader("MVP Scope & Persistence Disclaimer")
    st.info(
        f"{DEMO_DISCLAIMER} This application uses local SQLite storage for demonstration. "
        "When hosted on Streamlit Community Cloud ephemeral containers, SQLite data persists during active sessions "
        "but may reset on container restarts or redeployments."
    )


def main() -> None:
    inject_custom_css()
    db = _get_db()
    industries = db.list_industries()
    _init_session_state(industries)
    current_ind = _render_sidebar(industries)

    page = st.session_state["nav_page"]
    if page == "Dashboard":
        _page_dashboard(db, current_ind)
    elif page == "Create Order":
        _page_create_order(db, current_ind)
    elif page == "Orders":
        _page_orders(db, industries, current_ind)
    elif page == "Product Catalogue":
        _page_catalogue(db, industries, current_ind)
    elif page == "Customers":
        _page_customers(db, industries, current_ind)
    else:
        _page_demo_help(db, current_ind)


if __name__ == "__main__":
    main()
