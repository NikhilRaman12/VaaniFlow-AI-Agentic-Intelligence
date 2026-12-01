"""Reusable SaaS styling, HTML cards, guided workflow stepper, and CSV builders."""

from __future__ import annotations

import csv
import io
from typing import Any, Iterable

import streamlit as st

from app.config import CURRENCY_SYMBOL, DEMO_DISCLAIMER


def inject_custom_css() -> None:
    """Apply clean enterprise SaaS styling over Streamlit light theme."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1260px;
        }
        /* Sidebar clean light surface */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        /* Top demo banner */
        .vf-demo-banner {
            background-color: #F0FDFA;
            border: 1px solid #99F6E4;
            border-left: 4px solid #0D9488;
            color: #134E4A;
            padding: 0.55rem 0.9rem;
            border-radius: 6px;
            font-size: 0.85rem;
            font-weight: 500;
            margin-bottom: 1rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        /* Brand header */
        .vf-header-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.1rem 1.35rem;
            margin-bottom: 1rem;
        }
        .vf-brand-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .vf-brand-tagline {
            font-size: 0.92rem;
            color: #475569;
            margin: 0.2rem 0 0 0;
        }
        /* KPI cards */
        .vf-kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .vf-kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.3rem;
        }
        .vf-kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .vf-kpi-sub {
            font-size: 0.78rem;
            color: #0D9488;
            margin-top: 0.25rem;
            font-weight: 500;
        }
        /* Stepper */
        .vf-stepper {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.5rem 0 1.1rem 0;
            padding: 0.65rem 0.85rem;
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
        }
        .vf-step {
            font-size: 0.8rem;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-weight: 600;
            border: 1px solid #E2E8F0;
            color: #64748B;
            background-color: #F8FAFC;
        }
        .vf-step-active {
            background-color: #0D9488;
            border-color: #0D9488;
            color: #FFFFFF;
        }
        .vf-step-done {
            background-color: #CCFBF1;
            border-color: #5EEAD4;
            color: #115E59;
        }
        /* Status pills */
        .vf-pill {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .vf-pill-ok { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
        .vf-pill-warn { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
        .vf-pill-err { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
        .vf-pill-info { background: #E0F2FE; color: #075985; border: 1px solid #BAE6FD; }

        /* Receipt box */
        .vf-receipt {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-top: 4px solid #0D9488;
            border-radius: 8px;
            padding: 1.2rem 1.4rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_currency(amount: float | int | Any) -> str:
    """Format numeric INR currency cleanly."""
    val = float(amount)
    return f"{CURRENCY_SYMBOL}{val:,.2f}"


def render_demo_banner(context_label: str = "") -> None:
    """Render persistent clear DEMO DATA disclaimer bar."""
    right_part = f"<span>Scope: <strong>{context_label}</strong></span>" if context_label else ""
    st.markdown(
        f"""
        <div class="vf-demo-banner">
            <span><strong>{DEMO_DISCLAIMER}</strong></span>
            {right_part}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(metrics: list[tuple[str, str, str]]) -> None:
    """Render responsive row of clean KPI cards (`(label, value, subtext)`)."""
    cols = st.columns(len(metrics))
    for col, (label, value, subtext) in zip(cols, metrics):
        with col:
            st.markdown(
                f"""
                <div class="vf-kpi-card">
                    <div class="vf-kpi-label">{label}</div>
                    <div class="vf-kpi-value">{value}</div>
                    <div class="vf-kpi-sub">{subtext}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_workflow_stepper(active_index: int) -> None:
    """Render horizontal order automation pipeline stepper (0..5)."""
    steps = [
        "1. Input",
        "2. AI Extraction",
        "3. Validation",
        "4. Review",
        "5. Confirmation",
        "6. Saved Order",
    ]
    chips = []
    for idx, label in enumerate(steps):
        if idx < active_index:
            cls = "vf-step vf-step-done"
        elif idx == active_index:
            cls = "vf-step vf-step-active"
        else:
            cls = "vf-step"
        chips.append(f'<span class="{cls}">{label}</span>')
    st.markdown(
        f'<div class="vf-stepper">{"".join(chips)}</div>',
        unsafe_allow_html=True,
    )


def order_receipt_to_csv(order: dict[str, Any]) -> str:
    """Serialize a confirmed order and its line items to downloadable CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["VaaniFlow AI Order Receipt", DEMO_DISCLAIMER])
    writer.writerow(["Order Number", order["order_number"]])
    writer.writerow(["Status", order["status"]])
    writer.writerow(["Industry", order.get("industry_name", order["industry_id"])])
    writer.writerow(["Customer ID", order["customer_id"]])
    writer.writerow(["Customer Name", order["customer_name"]])
    writer.writerow(["Created At", order["created_at"]])
    writer.writerow(["Delivery Date", order["delivery_date"]])
    writer.writerow(["Delivery Instructions", order.get("delivery_instructions", "")])
    writer.writerow(["Order Source", order["source"]])
    writer.writerow([])
    writer.writerow(["SKU", "Product Name", "Unit", "Quantity", "Unit Price", "Line Total", "Notes"])
    for item in order.get("items", []):
        writer.writerow(
            [
                item["sku"],
                item["product_name"],
                item["unit"],
                item["quantity"],
                f"{float(item['unit_price']):.2f}",
                f"{float(item['line_total']):.2f}",
                item.get("notes", ""),
            ]
        )
    writer.writerow([])
    writer.writerow(["Subtotal", f"{float(order['subtotal']):.2f}"])
    writer.writerow(["Demo Tax Rate", f"{float(order['tax_rate']) * 100:.1f}%"])
    writer.writerow(["Demo Tax Amount", f"{float(order['tax_amount']):.2f}"])
    writer.writerow(["Grand Total", f"{float(order['grand_total']):.2f}"])
    return buf.getvalue()


def orders_list_to_csv(orders: Iterable[dict[str, Any]]) -> str:
    """Serialize filtered orders list to CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Order Number",
            "Created At",
            "Industry",
            "Customer ID",
            "Customer Name",
            "Line Items",
            "Subtotal",
            "Tax Amount",
            "Grand Total",
            "Delivery Date",
            "Source",
            "Status",
            "Delivery Instructions",
        ]
    )
    for o in orders:
        writer.writerow(
            [
                o["order_number"],
                o["created_at"],
                o.get("industry_name", o["industry_id"]),
                o["customer_id"],
                o["customer_name"],
                o["item_count"],
                f"{float(o['subtotal']):.2f}",
                f"{float(o['tax_amount']):.2f}",
                f"{float(o['grand_total']):.2f}",
                o["delivery_date"],
                o["source"],
                o["status"],
                o.get("delivery_instructions", ""),
            ]
        )
    return buf.getvalue()


def format_printable_receipt_text(order: dict[str, Any]) -> str:
    """Generate clean plain-text printable receipt for distributor dispatch slip."""
    lines = [
        "================================================================",
        "                       VAANIFLOW AI RECEIPT                     ",
        f"        {DEMO_DISCLAIMER}        ",
        "================================================================",
        f"Order Number   : {order['order_number']}",
        f"Status         : {order['status']}",
        f"Industry       : {order.get('industry_name', order['industry_id'])}",
        f"Customer       : {order['customer_name']} ({order['customer_id']})",
        f"Created At     : {order['created_at']}",
        f"Delivery Date  : {order['delivery_date']}",
        f"Source         : {order['source']}",
        f"Instructions   : {order.get('delivery_instructions') or 'None'}",
        "----------------------------------------------------------------",
        f"{'SKU':<10} {'Item':<28} {'Qty':>5} {'Unit':<7} {'Total':>10}",
        "----------------------------------------------------------------",
    ]
    for item in order.get("items", []):
        name = str(item["product_name"])[:27]
        lines.append(
            f"{item['sku']:<10} {name:<28} {int(item['quantity']):>5} "
            f"{item['unit']:<7} {format_currency(item['line_total']):>10}"
        )
    lines.extend(
        [
            "----------------------------------------------------------------",
            f"Subtotal                                         {format_currency(order['subtotal']):>14}",
            f"Demo Tax ({float(order['tax_rate']) * 100:.1f}%)                                   {format_currency(order['tax_amount']):>14}",
            f"GRAND TOTAL                                      {format_currency(order['grand_total']):>14}",
            "================================================================",
        ]
    )
    return "\n".join(lines)
