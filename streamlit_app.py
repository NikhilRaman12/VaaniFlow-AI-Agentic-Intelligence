"""VaaniFlow AI — Enterprise Multilingual Voice & Text Order Automation.

Streamlit Community Cloud entry point: `streamlit run streamlit_app.py`
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from app.ai_service import (
    extract_order_from_audio,
    extract_order_from_text_with_gemini,
    generate_operations_brief,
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
    is_valid_api_key_value,
)
from app.database import DatabaseError, DatabaseManager, InsufficientInventoryError
from app.models import DraftLineItem, DraftOrder
from app.order_engine import (
    build_draft_from_extraction,
    parse_text_deterministically,
    suggest_alternative_skus,
    validate_draft_order,
)
from app.seed_data import SAMPLE_SCENARIOS
from app.ui_components import (
    format_currency,
    format_printable_receipt_text,
    inject_custom_css,
    order_receipt_to_csv,
    orders_list_to_csv,
    render_agentic_pipeline,
    render_demo_footer,
    render_kpi_row,
    render_top_command_bar,
)

PAGES = [
    "Dashboard",
    "Create Order",
    "Orders",
    "Product Catalogue",
    "Customers",
    "Demo & Help",
]

_QUICK_CHIP_LABELS = {
    "sample_fmcg": "FMCG Order",
    "sample_agri": "Agri Inputs",
    "sample_hardware": "Hardware & Cable",
    "sample_food": "Restaurant Supply",
    "sample_inventory_exception": "Stock Alert (100u)",
}

st.set_page_config(
    page_title="VaaniFlow AI | Order Intelligence",
    page_icon="🎙️",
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
        "ai_ops_brief": None,
        "ai_ops_brief_model": None,
        "_session_gemini_api_key": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if "pending_nav_page" in st.session_state:
        st.session_state["nav_page"] = st.session_state.pop("pending_nav_page")
    if "pending_industry_id" in st.session_state:
        st.session_state["selected_industry_id"] = st.session_state.pop("pending_industry_id")
    if "pending_order_text" in st.session_state:
        st.session_state["order_text_input"] = st.session_state.pop("pending_order_text")


def _run_text_extraction(
    *,
    raw_text: str,
    industry_id: str,
    industry_name: str,
    customers: list[dict[str, Any]],
    products: list[dict[str, Any]],
    prefer_gemini: bool,
    source: str,
) -> None:
    """Execute text extraction via Gemini AI (when enabled) or Deterministic Demo Parser."""
    if prefer_gemini and is_gemini_configured():
        res = extract_order_from_text_with_gemini(
            order_text=raw_text,
            industry_name=industry_name,
            customers=customers,
            products=products,
        )
        if not res.success:
            # Graceful fallback note only for transient outage/rate-limit if user wants, or surface cleanly
            st.session_state["last_extraction_error"] = res.error_message
            return
        mode_msg = f"Gemini Agentic AI ({res.model_used})"
    else:
        res = parse_text_deterministically(
            order_text=raw_text,
            customers=customers,
            products=products,
        )
        if not res.success:
            st.session_state["last_extraction_error"] = res.error_message
            return
        mode_msg = "Deterministic Demo Parser (offline rule-based)"

    draft = build_draft_from_extraction(
        result=res,
        industry_id=industry_id,
        source=source,
        raw_input_text=raw_text,
        customers=customers,
        products=products,
        tax_rate=get_default_tax_rate(),
    )
    st.session_state["current_draft"] = draft
    st.session_state["last_extraction_error"] = None
    st.session_state["last_extraction_notice"] = f"Extracted via {mode_msg}."


def _queue_sample_scenario(
    scenario: dict[str, str],
    auto_parse: bool,
    db: DatabaseManager,
    industries_map: dict[str, dict[str, Any]],
    use_ai_if_ready: bool = True,
) -> None:
    ind_id = scenario["industry_id"]
    st.session_state["pending_industry_id"] = ind_id
    st.session_state["pending_nav_page"] = "Create Order"
    st.session_state["pending_order_text"] = scenario["text"]
    st.session_state["saved_receipt"] = None
    st.session_state["last_extraction_error"] = None

    if auto_parse:
        customers = db.list_customers(industry_id=ind_id)
        products = db.list_products(industry_id=ind_id)
        _run_text_extraction(
            raw_text=scenario["text"],
            industry_id=ind_id,
            industry_name=industries_map[ind_id]["name"],
            customers=customers,
            products=products,
            prefer_gemini=use_ai_if_ready and is_gemini_configured(),
            source="sample",
        )
    else:
        st.session_state["current_draft"] = None
        st.session_state["last_extraction_notice"] = f"Loaded prompt: {scenario['title']}"


def _render_sidebar(industries: list[dict[str, Any]]) -> dict[str, Any]:
    ind_map = {ind["industry_id"]: ind for ind in industries}
    ind_ids = list(ind_map.keys())

    with st.sidebar:
        st.markdown(f"## {APP_NAME}")
        st.caption(APP_TAGLINE)
        st.divider()

        st.radio(
            "Workspace",
            options=PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.divider()
        selected_ind = st.selectbox(
            "Industry Vertical",
            options=ind_ids,
            format_func=lambda x: ind_map[x]["name"],
            key="selected_industry_id",
        )

        st.divider()
        gemini_ready = is_gemini_configured()
        if gemini_ready:
            st.success(f"Agentic AI Ready · `{get_gemini_model()}`")
        else:
            st.warning("Voice AI Offline · API Key Missing")

        with st.expander("API Key Settings (Session)", expanded=False):
            key_input = st.text_input(
                "Gemini API Key",
                value=st.session_state.get("_session_gemini_api_key", ""),
                type="password",
                placeholder="Paste key for this session",
                help="Stored only in browser session memory; never written to disk or Git.",
                key="_sidebar_key_widget",
            )
            if key_input != st.session_state.get("_session_gemini_api_key", ""):
                if not key_input.strip():
                    st.session_state["_session_gemini_api_key"] = ""
                    st.rerun()
                elif is_valid_api_key_value(key_input):
                    st.session_state["_session_gemini_api_key"] = key_input.strip()
                    st.rerun()
                else:
                    st.caption("Key format looks invalid.")

        st.caption(DEMO_DISCLAIMER)

    return ind_map[selected_ind]


# =============================================================================
# PAGE A: DASHBOARD (VISUAL COMMAND CENTER)
# =============================================================================
def _page_dashboard(db: DatabaseManager, current_ind: dict[str, Any]) -> None:
    ai_online = is_gemini_configured()
    render_top_command_bar(
        title="Operations Command Center",
        subtitle="Real-time order automation telemetry and agentic fulfillment intelligence.",
        industry_name=current_ind["name"],
        ai_online=ai_online,
        model_name=get_gemini_model(),
    )

    top_l, top_r = st.columns([3, 1])
    with top_l:
        scope_choice = st.radio(
            "Scope",
            options=["All Industries", f"{current_ind['name']}"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with top_r:
        if st.button("New Voice / Text Order", type="primary", use_container_width=True):
            st.session_state["pending_nav_page"] = "Create Order"
            st.rerun()

    filter_ind = "all" if scope_choice == "All Industries" else current_ind["industry_id"]
    snap = db.get_dashboard_snapshot(industry_id=filter_ind)

    render_kpi_row(
        [
            ("Orders Created", str(snap["orders_created"]), "Persisted in SQLite"),
            ("Today's Orders", str(snap["todays_orders"]), dt.date.today().isoformat()),
            ("Total Order Value", format_currency(snap["total_order_value"]), "Excl. cancelled"),
            ("Active SKUs", str(snap["products_in_catalogue"]), "In catalogue"),
            ("Pending Orders", str(snap["pending_orders"]), "Awaiting delivery"),
        ]
    )

    # Interactive Agentic Operations Copilot
    st.write("")
    with st.container(border=True):
        cp_1, cp_2, cp_3 = st.columns([3.2, 1.1, 1.1])
        with cp_1:
            ask_q = st.text_input(
                "Ask VaaniFlow Copilot",
                placeholder="Ask about pending orders, stockout risks, or top SKUs...",
                label_visibility="collapsed",
                key="dashboard_copilot_q",
            )
        with cp_2:
            run_ask = st.button(
                "Ask AI Copilot",
                use_container_width=True,
                disabled=not ai_online,
                key="dashboard_ask_btn",
            )
        with cp_3:
            run_brief = st.button(
                "AI Ops Brief",
                type="primary" if ai_online else "secondary",
                use_container_width=True,
                disabled=not ai_online,
                key="dashboard_brief_btn",
            )

        if not ai_online:
            st.caption("Connect GEMINI_API_KEY in `.streamlit/secrets.toml` or Sidebar Settings to enable live AI Copilot briefs.")
        elif run_ask or run_brief:
            with st.spinner("Analyzing SQLite telemetry with Gemini..."):
                ok, brief_text, used_model = generate_operations_brief(
                    snapshot=snap,
                    scope_label=scope_choice,
                    question=ask_q if run_ask and ask_q.strip() else None,
                )
            if ok:
                st.session_state["ai_ops_brief"] = brief_text
                st.session_state["ai_ops_brief_model"] = used_model
            else:
                st.warning(brief_text)

        if st.session_state.get("ai_ops_brief"):
            st.markdown(
                f'<div class="vf-copilot-box"><strong>Agentic Operations Brief ({st.session_state.get("ai_ops_brief_model")})</strong><br/>{st.session_state["ai_ops_brief"]}</div>',
                unsafe_allow_html=True,
            )

    st.write("")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Daily Order Activity")
        daily_df = pd.DataFrame(snap["daily_activity"])
        if daily_df.empty:
            st.info("No saved orders yet.")
        else:
            fig_daily = px.bar(
                daily_df,
                x="order_date",
                y="order_value",
                text="order_count",
                labels={"order_date": "Date", "order_value": "Value (INR)", "order_count": "Orders"},
                color_discrete_sequence=["#0D9488"],
            )
            fig_daily.update_traces(texttemplate="%{text}", textposition="outside")
            fig_daily.update_layout(
                margin=dict(l=8, r=8, t=18, b=8),
                height=290,
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_daily, use_container_width=True)

    with c2:
        st.subheader("Order Status Mix")
        status_df = pd.DataFrame(snap["status_summary"])
        if status_df.empty:
            st.info("No order status data.")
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
                hole=0.52,
                color="status",
                color_discrete_map=color_map,
            )
            fig_status.update_layout(
                margin=dict(l=8, r=8, t=18, b=8),
                height=290,
                paper_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_status, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Top Ordered Products")
        top_df = pd.DataFrame(snap["top_products"])
        if top_df.empty:
            st.info("No ordered items yet.")
        else:
            top_df["short_name"] = top_df["product_name"].str.slice(0, 32)
            fig_top = px.bar(
                top_df.sort_values("total_qty", ascending=True),
                x="total_qty",
                y="short_name",
                orientation="h",
                labels={"total_qty": "Qty", "short_name": ""},
                color_discrete_sequence=["#0284C7"],
            )
            fig_top.update_layout(
                margin=dict(l=8, r=8, t=12, b=8),
                height=270,
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_top, use_container_width=True)

    with c4:
        st.subheader("Inventory Alerts")
        alerts_df = pd.DataFrame(snap["inventory_alerts"])
        if alerts_df.empty:
            st.success("All inventory healthy.")
        else:
            st.dataframe(
                alerts_df[["sku", "name", "available_qty", "reorder_threshold", "alert_level"]].rename(
                    columns={
                        "sku": "SKU",
                        "name": "Product",
                        "available_qty": "Stock",
                        "reorder_threshold": "Min",
                        "alert_level": "Alert",
                    }
                ),
                use_container_width=True,
                hide_index=True,
                height=270,
            )

    st.subheader("Recent Orders")
    recent_df = pd.DataFrame(snap["recent_orders"])
    if recent_df.empty:
        st.info("No saved orders yet.")
    else:
        recent_df["grand_total_fmt"] = recent_df["grand_total"].apply(format_currency)
        st.dataframe(
            recent_df[
                ["order_number", "created_at", "customer_name", "industry_name", "item_count", "grand_total_fmt", "source", "status"]
            ].rename(
                columns={
                    "order_number": "Order ID",
                    "created_at": "Timestamp",
                    "customer_name": "Customer",
                    "industry_name": "Industry",
                    "item_count": "Items",
                    "grand_total_fmt": "Total",
                    "source": "Source",
                    "status": "Status",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


# =============================================================================
# PAGE B: CREATE ORDER (CLEAN AGENTIC WORKFLOW)
# =============================================================================
def _handle_draft_review_and_confirm(
    db: DatabaseManager,
    current_ind: dict[str, Any],
    customers: list[dict[str, Any]],
    products: list[dict[str, Any]],
) -> None:
    draft: DraftOrder = st.session_state["current_draft"]

    if draft.industry_id != current_ind["industry_id"]:
        st.warning(
            f"Draft belongs to '{draft.industry_id}' while vertical is '{current_ind['name']}'."
        )
        if st.button("Clear Draft for Previous Vertical"):
            st.session_state["current_draft"] = None
            st.rerun()
        return

    draft = validate_draft_order(draft, customers, products)
    st.session_state["current_draft"] = draft

    # Concise extraction badge strip
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Extraction Engine", draft.extraction_mode.replace("_", " ").title())
    b2.metric("Channel", draft.source.upper())
    b3.metric("Language", draft.detected_language or "English")
    b4.metric("Guardrail Status", "Valid" if draft.is_confirmable else f"{len(draft.blocking_errors)} Check(s)")

    if draft.transcript and draft.source == "voice":
        st.info(f"**Spoken Transcript:** {draft.transcript}")

    # 1. Customer & Delivery Row
    cust_by_id = {c["customer_id"]: c for c in customers}
    cust_options: list[Optional[str]] = [None] + [c["customer_id"] for c in customers]

    if draft.customer_resolution_status == "ambiguous":
        cand_names = [cust_by_id[cid]["business_name"] for cid in draft.customer_candidates if cid in cust_by_id]
        st.warning(f"Ambiguous customer '{draft.raw_customer_name}' -> choose one: {', '.join(cand_names)}")
        cand_cols = st.columns(min(len(draft.customer_candidates), 4))
        for col, cid in zip(cand_cols, draft.customer_candidates[:4]):
            if cid in cust_by_id and col.button(
                f"Select {cust_by_id[cid]['business_name']}", key=f"pick_cust_{draft.draft_id}_{cid}"
            ):
                draft.matched_customer_id = cid
                st.session_state[f"cust_sel_{draft.draft_id}"] = cid
                st.session_state["current_draft"] = validate_draft_order(draft, customers, products)
                st.rerun()
    elif draft.customer_resolution_status in ("unmatched", "missing"):
        msg = (
            f"Customer '{draft.raw_customer_name}' not found in {current_ind['name']}."
            if draft.raw_customer_name
            else "No customer specified."
        )
        st.error(f"{msg} Pick a customer below.")

    c_col1, c_col2, c_col3 = st.columns([2, 1, 1])
    with c_col1:
        sel_index = cust_options.index(draft.matched_customer_id) if draft.matched_customer_id in cust_options else 0
        chosen_cust_id = st.selectbox(
            "Customer *",
            options=cust_options,
            index=sel_index,
            format_func=lambda cid: "-- Select Customer --"
            if cid is None
            else f"{cust_by_id[cid]['business_name']} ({cust_by_id[cid]['city']})",
            key=f"cust_sel_{draft.draft_id}",
        )
        draft.matched_customer_id = chosen_cust_id

    with c_col2:
        chosen_date = st.date_input("Delivery Date", value=draft.delivery_date, key=f"deliv_date_{draft.draft_id}")
        if isinstance(chosen_date, dt.date):
            draft.delivery_date = chosen_date

    with c_col3:
        tax_options = [Decimal("0.00"), Decimal("0.05"), Decimal("0.12"), Decimal("0.18")]
        tax_idx = next((i for i, r in enumerate(tax_options) if abs(r - Decimal(str(draft.tax_rate))) < Decimal("0.001")), 1)
        draft.tax_rate = st.selectbox(
            "Demo Tax",
            options=tax_options,
            index=tax_idx,
            format_func=lambda r: f"{float(r) * 100:.0f}% GST",
            key=f"tax_sel_{draft.draft_id}",
        )

    d_col1, d_col2 = st.columns(2)
    with d_col1:
        draft.delivery_instructions = st.text_input(
            "Delivery Instructions",
            value=draft.delivery_instructions,
            key=f"deliv_instr_{draft.draft_id}",
        )
    with d_col2:
        draft.additional_notes = st.text_input(
            "Notes",
            value=draft.additional_notes,
            key=f"add_notes_{draft.draft_id}",
        )

    # 2. Line Items Editor
    st.markdown("#### Validated Order Lines")
    prod_by_sku = {p["sku"]: p for p in products}
    all_skus = [p["sku"] for p in products]

    remove_line_id: Optional[str] = None
    for idx, line in enumerate(draft.items, start=1):
        with st.container(border=True):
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

            hdr1, hdr2, hdr3 = st.columns([4.5, 1.5, 1])
            with hdr1:
                st.markdown(f"**#{idx}** · `{line.raw_product_text or 'Manual'}`")
            with hdr2:
                pill = '<span class="vf-pill vf-pill-ok">Verified</span>' if not line.issues else '<span class="vf-pill vf-pill-err">Action Needed</span>'
                st.markdown(pill, unsafe_allow_html=True)
            with hdr3:
                if st.button("Remove", key=f"rm_{draft.draft_id}_{line.line_id}", use_container_width=True):
                    remove_line_id = line.line_id

            sku_idx = ordered_skus.index(line.matched_sku) if line.matched_sku in ordered_skus else 0
            lcols = st.columns([3.6, 1.2, 1.1, 1.2, 1.3])
            with lcols[0]:
                def _fmt_sku(sku_val: Optional[str], cands: list[str] = line.candidate_skus) -> str:
                    if sku_val is None:
                        return "-- Select SKU --"
                    p = prod_by_sku[sku_val]
                    prefix = "* " if sku_val in cands else ""
                    return f"{prefix}{p['sku']} — {p['name']} ({format_currency(p['unit_price'])}/{p['unit']}, Stock: {p['available_qty']})"

                new_sku = st.selectbox(
                    "SKU",
                    options=ordered_skus,
                    index=sku_idx,
                    format_func=_fmt_sku,
                    key=f"sku_{draft.draft_id}_{line.line_id}",
                )
                line.matched_sku = new_sku
                if new_sku and new_sku in prod_by_sku and line.requested_unit is None:
                    line.requested_unit = prod_by_sku[new_sku]["unit"]

            with lcols[1]:
                init_qty = int(line.quantity) if line.quantity is not None and line.quantity > 0 else 0
                new_qty = st.number_input(
                    "Qty",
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
                st.text_input("Unit", value=line.catalogue_unit or (line.requested_unit or "-"), disabled=True, key=f"unit_disp_{draft.draft_id}_{line.line_id}")
            with lcols[3]:
                st.text_input("Rate", value=format_currency(line.unit_price) if line.matched_sku else "-", disabled=True, key=f"price_disp_{draft.draft_id}_{line.line_id}")
            with lcols[4]:
                st.text_input("Stock", value=f"{line.available_qty}" if line.matched_sku else "-", disabled=True, key=f"stock_disp_{draft.draft_id}_{line.line_id}")

            line_validated = validate_draft_order(draft, customers, products).items[idx - 1]
            if line_validated.issue_messages:
                for msg in line_validated.issue_messages:
                    st.error(msg)

                fix_cols = st.columns(4)
                col_cursor = 0
                if "insufficient_stock" in line_validated.issues and line_validated.available_qty > 0:
                    if fix_cols[col_cursor].button(
                        f"Use Available ({line_validated.available_qty})",
                        key=f"fix_stock_{draft.draft_id}_{line.line_id}",
                        use_container_width=True,
                    ):
                        line.quantity = line_validated.available_qty
                        st.session_state.pop(f"qty_{draft.draft_id}_{line.line_id}", None)
                        st.session_state["current_draft"] = validate_draft_order(draft, customers, products)
                        st.rerun()
                    col_cursor += 1

                if "unit_mismatch" in line_validated.issues and line_validated.catalogue_unit:
                    if fix_cols[col_cursor].button(
                        f"Align Unit ({line_validated.catalogue_unit})",
                        key=f"fix_unit_{draft.draft_id}_{line.line_id}",
                        use_container_width=True,
                    ):
                        line.requested_unit = line_validated.catalogue_unit
                        st.session_state["current_draft"] = validate_draft_order(draft, customers, products)
                        st.rerun()
                    col_cursor += 1

                if "insufficient_stock" in line_validated.issues or "out_of_stock" in line_validated.issues:
                    alts = suggest_alternative_skus(line_validated, products, limit=2)
                    for alt in alts:
                        if col_cursor < 4:
                            if fix_cols[col_cursor].button(
                                f"Swap: {alt['sku']} ({alt['available_qty']} avail)",
                                key=f"alt_{draft.draft_id}_{line.line_id}_{alt['sku']}",
                                use_container_width=True,
                            ):
                                line.matched_sku = alt["sku"]
                                line.requested_unit = alt["unit"]
                                st.session_state.pop(f"sku_{draft.draft_id}_{line.line_id}", None)
                                st.session_state["current_draft"] = validate_draft_order(draft, customers, products)
                                st.rerun()
                            col_cursor += 1

    if remove_line_id is not None:
        draft.items = [it for it in draft.items if it.line_id != remove_line_id]
        st.session_state["current_draft"] = validate_draft_order(draft, customers, products)
        st.rerun()

    with st.expander("+ Add Catalogue SKU"):
        add_c1, add_c2, add_c3 = st.columns([3, 1, 1])
        with add_c1:
            add_sku = st.selectbox(
                "Choose SKU",
                options=all_skus,
                format_func=lambda s: f"{s} — {prod_by_sku[s]['name']} (Stock: {prod_by_sku[s]['available_qty']})",
                key=f"add_sku_{draft.draft_id}",
            )
        with add_c2:
            add_qty = st.number_input("Qty", min_value=1, value=1, step=1, key=f"add_qty_{draft.draft_id}")
        with add_c3:
            st.write("")
            st.write("")
            if st.button("Add Line", key=f"add_btn_{draft.draft_id}", use_container_width=True):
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

    draft = validate_draft_order(draft, customers, products)
    st.session_state["current_draft"] = draft

    st.divider()
    sum_col, act_col = st.columns([1.3, 1.7])
    with sum_col:
        st.markdown(
            f"""
            <div class="vf-kpi-card">
                <div class="vf-kpi-label">Order Summary</div>
                <p style="margin:0.35rem 0;">Subtotal: <strong>{format_currency(draft.subtotal)}</strong></p>
                <p style="margin:0.35rem 0;">Demo Tax ({float(draft.tax_rate) * 100:.0f}%): <strong>{format_currency(draft.tax_amount)}</strong></p>
                <hr style="margin:0.45rem 0; border:none; border-top:1px solid #E2E8F0;" />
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
            st.error("Resolve flagged checks before confirming:")
            for err in draft.blocking_errors:
                st.markdown(f"- {err}")

        confirm_checked = st.checkbox(
            "I confirm customer, SKUs, quantities, and delivery details are accurate.",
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
                        {"sku": it.matched_sku, "quantity": it.quantity, "notes": it.notes or ""}
                        for it in draft_obj.items
                    ],
                    tax_rate=draft_obj.tax_rate,
                    status="Confirmed",
                )
                st.session_state["saved_receipt"] = saved_order
                st.session_state["current_draft"] = None
                st.session_state["last_extraction_error"] = None
                st.session_state["last_extraction_notice"] = (
                    "Order confirmed and persisted to SQLite."
                    if created_new
                    else "Duplicate click prevented; showing saved order."
                )
            except (InsufficientInventoryError, DatabaseError) as err:
                st.session_state["last_extraction_error"] = f"Save error: {err}"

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
    st.success(f"Order **{order['order_number']}** saved to SQLite and stock updated.")
    with st.container(border=True):
        st.markdown(f"### Confirmed Order Receipt — `{order['order_number']}`")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Customer", order["customer_name"])
        r2.metric("Industry", order.get("industry_name", order["industry_id"]))
        r3.metric("Delivery", order["delivery_date"])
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
                        "unit_price": "Rate",
                        "line_total": "Total",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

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
            with st.expander("Dispatch Slip"):
                st.code(format_printable_receipt_text(order), language="text")
        with dl3:
            if st.button("New Order", use_container_width=True):
                st.session_state["saved_receipt"] = None
                st.session_state["pending_order_text"] = ""
                st.rerun()


def _page_create_order(
    db: DatabaseManager, current_ind: dict[str, Any], industries_map: dict[str, dict[str, Any]]
) -> None:
    ai_online = is_gemini_configured()
    render_top_command_bar(
        title="Agentic Order Intake",
        subtitle="Speak or type orders in English, Telugu, or Hindi — validate and confirm in seconds.",
        industry_name=current_ind["name"],
        ai_online=ai_online,
        model_name=get_gemini_model(),
    )

    if st.session_state.get("saved_receipt") is not None:
        render_agentic_pipeline(3, get_gemini_model() if ai_online else "Rule Parser")
        _render_saved_receipt(st.session_state["saved_receipt"])
        return

    draft = st.session_state.get("current_draft")
    active_stage = 0 if draft is None else (2 if not draft.is_confirmable else 3)
    render_agentic_pipeline(active_stage, get_gemini_model() if ai_online else "Rule Parser")

    if st.session_state.get("last_extraction_notice"):
        st.info(st.session_state["last_extraction_notice"])
    if st.session_state.get("last_extraction_error"):
        st.error(st.session_state["last_extraction_error"])

    # Clean 1-row quick-launch demo chips (compact, zero text wall!)
    st.caption("Quick Scenarios (1-click load & extract):")
    core_scenarios = [sc for sc in SAMPLE_SCENARIOS if sc["id"] in _QUICK_CHIP_LABELS]
    chip_cols = st.columns(len(core_scenarios))
    for col, sc in zip(chip_cols, core_scenarios):
        with col:
            if st.button(_QUICK_CHIP_LABELS[sc["id"]], key=f"run_sc_{sc['id']}", use_container_width=True):
                _queue_sample_scenario(sc, auto_parse=True, db=db, industries_map=industries_map)
                st.rerun()

    customers = db.list_customers(industry_id=current_ind["industry_id"])
    products = db.list_products(industry_id=current_ind["industry_id"])

    tab_voice, tab_text = st.tabs(["Voice Order (Microphone)", "Text Order"])

    with tab_voice:
        st.caption(f"Demo Languages: {', '.join(SUPPORTED_DEMO_LANGUAGES)} & code-mixed speech.")
        audio_file = st.audio_input(
            "Record customer voice order",
            key="voice_order_recorder",
            help="Grant mic permission, speak customer + items + delivery instructions, then stop.",
        )

        if audio_file is not None:
            audio_bytes = audio_file.getvalue()
            audio_mime = getattr(audio_file, "type", "audio/wav") or "audio/wav"
            st.audio(audio_bytes, format=audio_mime)
            ok_audio, _, audio_err, clean_mime = validate_audio_upload(audio_bytes, audio_mime)
            if not ok_audio:
                st.error(audio_err)
            else:
                st.caption(f"Clip ready: {len(audio_bytes) / 1024:.1f} KB ({clean_mime})")

        if not ai_online:
            st.warning("Voice AI is unavailable until an API key is configured.")
            st.caption("Configure `GEMINI_API_KEY` in `.streamlit/secrets.toml` or Sidebar Settings.")
        else:
            if st.button(
                "Transcribe & Extract Order (Gemini AI)",
                type="primary",
                disabled=audio_file is None,
                key="process_voice_btn",
            ):
                assert audio_file is not None
                with st.spinner("Processing voice order with Gemini AI..."):
                    res = extract_order_from_audio(
                        audio_bytes=audio_file.getvalue(),
                        mime_type=getattr(audio_file, "type", "audio/wav"),
                        industry_name=current_ind["name"],
                        customers=customers,
                        products=products,
                    )
                if res.success and res.payload is not None:
                    st.session_state["current_draft"] = build_draft_from_extraction(
                        result=res,
                        industry_id=current_ind["industry_id"],
                        source="voice",
                        raw_input_text=res.payload.transcript or "[Voice Order]",
                        customers=customers,
                        products=products,
                        tax_rate=get_default_tax_rate(),
                    )
                    st.session_state["last_extraction_error"] = None
                    st.session_state["last_extraction_notice"] = f"Voice order extracted via {res.model_used}."
                    st.rerun()
                else:
                    st.session_state["last_extraction_error"] = res.error_message
                    st.rerun()

    with tab_text:
        st.text_area(
            "Order Message",
            height=110,
            key="order_text_input",
            label_visibility="collapsed",
            placeholder="Example: Order 10 cartons of cooking oil and 5 boxes of biscuits for Lakshmi Stores. Deliver tomorrow morning.",
        )

        act_c1, act_c2 = st.columns([2, 1])
        with act_c2:
            if ai_online:
                parser_choice = st.selectbox(
                    "Engine",
                    options=["Gemini AI (LLM)", "Deterministic Fallback"],
                    label_visibility="collapsed",
                    key="text_parser_mode",
                )
            else:
                parser_choice = "Deterministic Fallback"
                st.caption("Mode: Offline Rule Parser")
        with act_c1:
            if st.button("Extract & Validate Order", type="primary", use_container_width=True, key="extract_text_btn"):
                raw_text = st.session_state.get("order_text_input", "")
                with st.spinner("Extracting structured order..."):
                    _run_text_extraction(
                        raw_text=raw_text,
                        industry_id=current_ind["industry_id"],
                        industry_name=current_ind["name"],
                        customers=customers,
                        products=products,
                        prefer_gemini=parser_choice.startswith("Gemini AI"),
                        source="text",
                    )
                st.rerun()

    if st.session_state.get("current_draft") is not None:
        st.divider()
        _handle_draft_review_and_confirm(db, current_ind, customers, products)


# =============================================================================
# PAGE C: ORDERS MANAGEMENT
# =============================================================================
def _page_orders(db: DatabaseManager, industries: list[dict[str, Any]], current_ind: dict[str, Any]) -> None:
    render_top_command_bar(
        title="Orders",
        subtitle="Filter orders, inspect line items, update fulfillment status, and export CSV receipts.",
        industry_name=current_ind["name"],
        ai_online=is_gemini_configured(),
        model_name=get_gemini_model(),
    )

    ind_map = {ind["industry_id"]: ind["name"] for ind in industries}
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        ind_filter = st.selectbox(
            "Industry",
            options=["all", *ind_map.keys()],
            format_func=lambda x: "All Industries" if x == "all" else ind_map[x],
        )
    with f2:
        status_filter = st.selectbox("Status", options=["All", *ORDER_STATUSES])
    with f3:
        cust_list = db.list_customers(industry_id=ind_filter)
        cust_map = {c["customer_id"]: c["business_name"] for c in cust_list}
        cust_filter = st.selectbox(
            "Customer",
            options=["All", *cust_map.keys()],
            format_func=lambda x: "All Customers" if x == "All" else cust_map[x],
        )
    with f4:
        search_q = st.text_input("Search", placeholder="Order ID, customer, SKU...")

    d1, d2, d3 = st.columns([1.2, 1.2, 1])
    with d1:
        date_from = st.date_input("From", value=dt.date.today() - dt.timedelta(days=30))
    with d2:
        date_to = st.date_input("To", value=dt.date.today() + dt.timedelta(days=1))

    orders = db.list_orders(
        industry_id=ind_filter,
        status=status_filter,
        customer_id=cust_filter,
        date_from=date_from if isinstance(date_from, dt.date) else None,
        date_to=date_to if isinstance(date_to, dt.date) else None,
        search=search_q,
    )

    with d3:
        st.write("")
        st.write("")
        st.download_button(
            f"Export CSV ({len(orders)})",
            data=orders_list_to_csv(orders),
            file_name="vaaniflow_orders.csv",
            mime="text/csv",
            disabled=len(orders) == 0,
            use_container_width=True,
        )

    if not orders:
        st.info("No orders match these filters.")
    else:
        df = pd.DataFrame(orders)
        df["grand_total_fmt"] = df["grand_total"].apply(format_currency)
        st.dataframe(
            df[
                ["order_number", "created_at", "customer_name", "industry_name", "item_count", "grand_total_fmt", "source", "status"]
            ].rename(
                columns={
                    "order_number": "Order ID",
                    "created_at": "Timestamp",
                    "customer_name": "Customer",
                    "industry_name": "Industry",
                    "item_count": "Items",
                    "grand_total_fmt": "Total",
                    "source": "Source",
                    "status": "Status",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Inspect & Update Order")
        selected_order_no = st.selectbox(
            "Select Order",
            options=[o["order_number"] for o in orders],
            format_func=lambda num: next(
                f"{o['order_number']} — {o['customer_name']} ({o['status']}, {format_currency(o['grand_total'])})"
                for o in orders
                if o["order_number"] == num
            ),
        )
        detail = db.get_order_detail(selected_order_no)
        if detail:
            items_df = pd.DataFrame(detail["items"])
            if not items_df.empty:
                items_df["unit_price"] = items_df["unit_price"].apply(format_currency)
                items_df["line_total"] = items_df["line_total"].apply(format_currency)
                st.dataframe(
                    items_df[["sku", "product_name", "unit", "quantity", "unit_price", "line_total"]],
                    use_container_width=True,
                    hide_index=True,
                )

            u1, u2, u3 = st.columns([2, 1, 1])
            with u1:
                new_status = st.selectbox(
                    "Status",
                    options=list(ORDER_STATUSES),
                    index=list(ORDER_STATUSES).index(detail["status"]),
                    key=f"status_sel_{detail['order_number']}",
                )
            with u2:
                st.write("")
                st.write("")
                if st.button("Update Status", key=f"save_status_{detail['order_number']}", type="primary", use_container_width=True):
                    db.update_order_status(detail["order_number"], new_status)
                    st.success(f"{detail['order_number']} -> {new_status}")
                    st.rerun()
            with u3:
                st.write("")
                st.write("")
                st.download_button(
                    "Receipt CSV",
                    data=order_receipt_to_csv(detail),
                    file_name=f"{detail['order_number']}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    with st.expander("Reset Demo Data"):
        confirm_reset = st.checkbox("Confirm resetting all custom orders and restoring default demo stock.")
        if st.button("Reset Demo Data", disabled=not confirm_reset):
            db.reset_demo_data()
            st.session_state["current_draft"] = None
            st.session_state["saved_receipt"] = None
            st.success("Demo dataset restored.")
            st.rerun()


# =============================================================================
# PAGE D: PRODUCT CATALOGUE
# =============================================================================
def _page_catalogue(db: DatabaseManager, industries: list[dict[str, Any]], current_ind: dict[str, Any]) -> None:
    render_top_command_bar(
        title="Product Catalogue",
        subtitle="Multi-industry SKU master with live inventory thresholds.",
        industry_name=current_ind["name"],
        ai_online=is_gemini_configured(),
        model_name=get_gemini_model(),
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
        search_q = st.text_input("Search", placeholder="SKU, product, alias...")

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
            ("SKUs Shown", str(len(products)), "Matching filters"),
            ("In Stock", str(in_cnt), "Healthy"),
            ("Low Stock", str(low_cnt), "Reorder alert"),
            ("Out of Stock", str(out_cnt), "Zero stock"),
        ]
    )

    st.write("")
    if not products:
        st.info("No products match.")
        return

    df = pd.DataFrame(products)
    df["price_fmt"] = df["unit_price"].apply(format_currency)
    st.dataframe(
        df[
            ["sku", "name", "industry_name", "category", "unit", "price_fmt", "available_qty", "reorder_threshold", "stock_status"]
        ].rename(
            columns={
                "sku": "SKU",
                "name": "Product Name",
                "industry_name": "Industry",
                "category": "Category",
                "unit": "Unit",
                "price_fmt": "Unit Price",
                "available_qty": "Stock",
                "reorder_threshold": "Min Stock",
                "stock_status": "Status",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Demo Stock & Price Editor"):
        sku_map = {p["sku"]: p for p in products}
        edit_sku = st.selectbox(
            "Select SKU",
            options=list(sku_map.keys()),
            format_func=lambda s: f"{s} — {sku_map[s]['name']}",
        )
        chosen = sku_map[edit_sku]
        ec1, ec2, ec3 = st.columns(3)
        with ec1:
            new_qty = st.number_input("Available Stock", min_value=0, value=int(chosen["available_qty"]), step=1)
        with ec2:
            new_price = st.number_input("Unit Price (INR)", min_value=0.0, value=float(chosen["unit_price"]), step=10.0)
        with ec3:
            st.write("")
            st.write("")
            if st.button("Save SKU Changes", type="primary", use_container_width=True):
                db.update_product_stock_and_price(edit_sku, int(new_qty), float(new_price))
                st.success(f"Updated {edit_sku}")
                st.rerun()


# =============================================================================
# PAGE E: CUSTOMERS
# =============================================================================
def _page_customers(db: DatabaseManager, industries: list[dict[str, Any]], current_ind: dict[str, Any]) -> None:
    render_top_command_bar(
        title="Customers",
        subtitle="Synthetic distributor accounts linked to live SQLite order history.",
        industry_name=current_ind["name"],
        ai_online=is_gemini_configured(),
        model_name=get_gemini_model(),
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
        type_filter = st.selectbox("Type", options=["All", *ctypes])
    with c4:
        search_q = st.text_input("Search", placeholder="Name, ID, city...")

    customers = db.list_customers(
        industry_id=ind_filter,
        city=city_filter,
        customer_type=type_filter,
        search=search_q,
    )

    if not customers:
        st.info("No customers match.")
        return

    df = pd.DataFrame(customers)
    df["total_spent_fmt"] = df["total_spent"].apply(format_currency)
    st.dataframe(
        df[
            ["customer_id", "business_name", "contact_person", "phone", "city", "industry_name", "customer_type", "order_count", "total_spent_fmt"]
        ].rename(
            columns={
                "customer_id": "Customer ID",
                "business_name": "Business Name",
                "contact_person": "Contact",
                "phone": "Phone (Demo)",
                "city": "City",
                "industry_name": "Industry",
                "customer_type": "Type",
                "order_count": "Orders",
                "total_spent_fmt": "Value",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


# =============================================================================
# PAGE F: DEMO & HELP
# =============================================================================
def _page_demo_help(
    db: DatabaseManager, current_ind: dict[str, Any], industries_map: dict[str, dict[str, Any]]
) -> None:
    render_top_command_bar(
        title="Demo & Edge-Case Scenarios",
        subtitle="Multilingual sample orders, ambiguity tests, and configuration guide.",
        industry_name=current_ind["name"],
        ai_online=is_gemini_configured(),
        model_name=get_gemini_model(),
    )

    for sc in SAMPLE_SCENARIOS:
        with st.container(border=True):
            sc_c1, sc_c2 = st.columns([4, 1])
            with sc_c1:
                st.markdown(f"**{sc['title']}** · `{sc['badge']}`")
                st.caption(sc["description"])
                st.code(sc["text"], language=None)
            with sc_c2:
                st.write("")
                if st.button("Launch", key=f"help_run_{sc['id']}", type="primary", use_container_width=True):
                    _queue_sample_scenario(sc, auto_parse=True, db=db, industries_map=industries_map)
                    st.rerun()

    st.info(
        f"{DEMO_DISCLAIMER} Uses local SQLite storage; on Streamlit Community Cloud ephemeral containers, "
        "newly saved orders may reset on container restarts."
    )


def main() -> None:
    inject_custom_css()
    db = _get_db()
    industries = db.list_industries()
    industries_map = {ind["industry_id"]: ind for ind in industries}
    _init_session_state(industries)
    current_ind = _render_sidebar(industries)

    page = st.session_state["nav_page"]
    if page == "Dashboard":
        _page_dashboard(db, current_ind)
    elif page == "Create Order":
        _page_create_order(db, current_ind, industries_map)
    elif page == "Orders":
        _page_orders(db, industries, current_ind)
    elif page == "Product Catalogue":
        _page_catalogue(db, industries, current_ind)
    elif page == "Customers":
        _page_customers(db, industries, current_ind)
    else:
        _page_demo_help(db, current_ind, industries_map)

    render_demo_footer()


if __name__ == "__main__":
    main()
