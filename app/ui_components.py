"""Enterprise SaaS UI components, agentic pipeline badges, and CSV builders."""

from __future__ import annotations

import csv
import io
from typing import Any, Iterable, Optional

import streamlit as st

from app.config import CURRENCY_SYMBOL, DEMO_DISCLAIMER


def inject_custom_css() -> None:
    """Apply clean, compact enterprise SaaS styling over Streamlit light theme."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F6F8FB;
            color: #0F172A;
        }
        .block-container {
            padding-top: 1.05rem;
            padding-bottom: 2.2rem;
            max-width: 1280px;
        }
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        /* Top enterprise command header */
        .vf-topbar {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1.2rem;
            margin-bottom: 0.85rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .vf-topbar-title {
            font-size: 1.32rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .vf-topbar-sub {
            font-size: 0.85rem;
            color: #64748B;
            margin: 0.12rem 0 0 0;
        }
        .vf-badges-row {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .vf-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.24rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            border: 1px solid #E2E8F0;
            background: #F8FAFC;
            color: #334155;
        }
        .vf-badge-ai {
            background: #F0FDFA;
            border-color: #99F6E4;
            color: #0F766E;
        }
        .vf-badge-offline {
            background: #FFFBEB;
            border-color: #FDE68A;
            color: #92400E;
        }
        .vf-badge-scope {
            background: #EFF6FF;
            border-color: #BFDBFE;
            color: #1D4ED8;
        }
        .vf-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            display: inline-block;
        }
        .vf-dot-online { background-color: #10B981; }
        .vf-dot-offline { background-color: #F59E0B; }

        /* KPI cards */
        .vf-kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .vf-kpi-label {
            font-size: 0.73rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.22rem;
        }
        .vf-kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .vf-kpi-sub {
            font-size: 0.74rem;
            color: #0D9488;
            margin-top: 0.2rem;
            font-weight: 500;
        }

        /* Agentic pipeline bar */
        .vf-agent-bar {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
            gap: 0.45rem;
            margin-bottom: 0.9rem;
        }
        .vf-agent-node {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.48rem 0.7rem;
            font-size: 0.78rem;
            color: #64748B;
        }
        .vf-agent-node strong {
            display: block;
            font-size: 0.8rem;
            color: #0F172A;
        }
        .vf-agent-active {
            border-color: #0D9488;
            background: #F0FDFA;
            color: #115E59;
        }
        .vf-agent-active strong {
            color: #0F766E;
        }
        .vf-agent-done {
            border-color: #99F6E4;
            background: #FFFFFF;
            color: #0F766E;
        }

        /* Status pills */
        .vf-pill {
            display: inline-block;
            padding: 0.14rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
        }
        .vf-pill-ok { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
        .vf-pill-warn { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
        .vf-pill-err { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
        .vf-pill-info { background: #E0F2FE; color: #075985; border: 1px solid #BAE6FD; }

        /* Copilot card */
        .vf-copilot-box {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #0D9488;
            border-radius: 8px;
            padding: 0.85rem 1.05rem;
            margin-top: 0.5rem;
        }

        /* Compact demo footer */
        .vf-demo-footer {
            margin-top: 1.5rem;
            padding: 0.5rem 0.85rem;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            font-size: 0.76rem;
            color: #475569;
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_currency(amount: float | int | Any) -> str:
    """Format numeric INR currency cleanly."""
    val = float(amount)
    return f"{CURRENCY_SYMBOL}{val:,.2f}"


def render_top_command_bar(
    *,
    title: str,
    subtitle: str,
    industry_name: str,
    ai_online: bool,
    model_name: Optional[str] = None,
) -> None:
    """Render sleek single-block enterprise workspace header with live AI & sandbox pills."""
    if ai_online:
        ai_badge = (
            f'<span class="vf-badge vf-badge-ai">'
            f'<span class="vf-dot vf-dot-online"></span>Agentic AI: {model_name or "Gemini"}'
            f"</span>"
        )
    else:
        ai_badge = (
            '<span class="vf-badge vf-badge-offline">'
            '<span class="vf-dot vf-dot-offline"></span>AI Offline (Rule Fallback)'
            "</span>"
        )

    st.markdown(
        f"""
        <div class="vf-topbar">
            <div>
                <h1 class="vf-topbar-title">{title}</h1>
                <p class="vf-topbar-sub">{subtitle}</p>
            </div>
            <div class="vf-badges-row">
                {ai_badge}
                <span class="vf-badge vf-badge-scope">{industry_name}</span>
                <span class="vf-badge" title="{DEMO_DISCLAIMER}">Demo Sandbox</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_demo_footer() -> None:
    """Render concise bottom demo disclaimer line without cluttering workspace headers."""
    st.markdown(
        f"""
        <div class="vf-demo-footer">
            <span><strong>{DEMO_DISCLAIMER}</strong></span>
            <span>Multilingual Demo: English · Telugu · Hindi</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(metrics: list[tuple[str, str, str]]) -> None:
    """Render responsive row of crisp KPI cards."""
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


def render_agentic_pipeline(active_index: int, extraction_label: str = "AI Extraction") -> None:
    """Render sleek 4-node Agentic Execution Trace bar (0..3)."""
    nodes = [
        ("1. Intake Agent", "Voice Mic or Text"),
        ("2. Semantic Agent", extraction_label),
        ("3. Guardrail Agent", "SKU, Unit & Stock"),
        ("4. Dispatch Agent", "Atomic SQLite Save"),
    ]
    html_parts = []
    for idx, (head, desc) in enumerate(nodes):
        if idx < active_index:
            cls = "vf-agent-node vf-agent-done"
        elif idx == active_index:
            cls = "vf-agent-node vf-agent-active"
        else:
            cls = "vf-agent-node"
        html_parts.append(f'<div class="{cls}"><strong>{head}</strong>{desc}</div>')
    st.markdown(f'<div class="vf-agent-bar">{"".join(html_parts)}</div>', unsafe_allow_html=True)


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
