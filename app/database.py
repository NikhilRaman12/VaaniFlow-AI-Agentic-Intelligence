"""SQLite persistence layer for VaaniFlow AI.

All SQL statements are parameterized. No dynamic SQL concatenation from user
or LLM input is permitted anywhere in this module.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from contextlib import contextmanager
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterator, Optional

from app.config import ORDER_STATUSES, get_database_path
from app.seed_data import CUSTOMERS, INDUSTRIES, PRODUCTS, build_initial_seed_orders

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS app_meta (
    meta_key TEXT PRIMARY KEY,
    meta_value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS industries (
    industry_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    industry_id TEXT NOT NULL,
    business_name TEXT NOT NULL,
    contact_person TEXT NOT NULL,
    phone TEXT NOT NULL,
    city TEXT NOT NULL,
    customer_type TEXT NOT NULL,
    aliases_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY (industry_id) REFERENCES industries(industry_id)
);

CREATE TABLE IF NOT EXISTS products (
    sku TEXT PRIMARY KEY,
    industry_id TEXT NOT NULL,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit TEXT NOT NULL,
    unit_price REAL NOT NULL CHECK (unit_price >= 0),
    available_qty INTEGER NOT NULL CHECK (available_qty >= 0),
    reorder_threshold INTEGER NOT NULL CHECK (reorder_threshold >= 0),
    aliases_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL,
    FOREIGN KEY (industry_id) REFERENCES industries(industry_id)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_number TEXT NOT NULL UNIQUE,
    draft_id TEXT NOT NULL UNIQUE,
    industry_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    customer_name TEXT NOT NULL,
    delivery_date TEXT NOT NULL,
    delivery_instructions TEXT NOT NULL DEFAULT '',
    additional_notes TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL,
    status TEXT NOT NULL,
    subtotal REAL NOT NULL,
    tax_rate REAL NOT NULL,
    tax_amount REAL NOT NULL,
    grand_total REAL NOT NULL,
    item_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (industry_id) REFERENCES industries(industry_id),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE IF NOT EXISTS order_items (
    item_id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_number TEXT NOT NULL,
    sku TEXT NOT NULL,
    product_name TEXT NOT NULL,
    unit TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price REAL NOT NULL CHECK (unit_price >= 0),
    line_total REAL NOT NULL CHECK (line_total >= 0),
    notes TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (order_number) REFERENCES orders(order_number) ON DELETE CASCADE,
    FOREIGN KEY (sku) REFERENCES products(sku)
);

CREATE INDEX IF NOT EXISTS idx_customers_industry ON customers(industry_id);
CREATE INDEX IF NOT EXISTS idx_products_industry ON products(industry_id);
CREATE INDEX IF NOT EXISTS idx_orders_industry ON orders(industry_id);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
CREATE INDEX IF NOT EXISTS idx_orders_created_at ON orders(created_at);
CREATE INDEX IF NOT EXISTS idx_order_items_order_number ON order_items(order_number);
"""


def _quantize_money(amount: Decimal) -> Decimal:
    return amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


class DatabaseError(Exception):
    """Domain-level persistence error with safe user-facing message."""


class InsufficientInventoryError(DatabaseError):
    """Raised when live SQLite stock is lower than requested order quantity."""


class DatabaseManager:
    """Thread-safe / rerun-safe SQLite repository for VaaniFlow AI."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else get_database_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _connect(self, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=15.0,
            isolation_level=None if immediate else "",
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            if immediate:
                conn.execute("BEGIN IMMEDIATE;")
            yield conn
            if immediate and conn.in_transaction:
                conn.execute("COMMIT;")
        except Exception:
            if immediate and conn.in_transaction:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
            raise
        finally:
            conn.close()

    def initialize(self, seed_if_empty: bool = True) -> None:
        """Create schema and seed demo data once on initial database creation."""
        with self._connect(immediate=False) as conn:
            conn.executescript(_SCHEMA_SQL)
        if seed_if_empty:
            with self._connect(immediate=True) as conn:
                row = conn.execute(
                    "SELECT meta_value FROM app_meta WHERE meta_key = ?",
                    ("demo_seeded",),
                ).fetchone()
                if row is None:
                    self._seed_all(conn)

    def reset_demo_data(self) -> None:
        """Explicitly clear and re-seed demo records (called only after user confirmation)."""
        with self._connect(immediate=False) as conn:
            conn.executescript(_SCHEMA_SQL)
        with self._connect(immediate=True) as conn:
            conn.execute("DELETE FROM order_items;")
            conn.execute("DELETE FROM orders;")
            conn.execute("DELETE FROM products;")
            conn.execute("DELETE FROM customers;")
            conn.execute("DELETE FROM industries;")
            conn.execute("DELETE FROM app_meta WHERE meta_key = ?", ("demo_seeded",))
            self._seed_all(conn)

    def _seed_all(self, conn: sqlite3.Connection) -> None:
        now_iso = dt.datetime.now().isoformat(timespec="seconds")

        for ind in INDUSTRIES:
            conn.execute(
                """
                INSERT INTO industries (industry_id, name, description)
                VALUES (?, ?, ?)
                """,
                (ind["industry_id"], ind["name"], ind["description"]),
            )

        for cust in CUSTOMERS:
            conn.execute(
                """
                INSERT INTO customers (
                    customer_id, industry_id, business_name, contact_person,
                    phone, city, customer_type, aliases_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cust["customer_id"],
                    cust["industry_id"],
                    cust["business_name"],
                    cust["contact_person"],
                    cust["phone"],
                    cust["city"],
                    cust["customer_type"],
                    json.dumps(cust.get("aliases", [])),
                    now_iso,
                ),
            )

        for prod in PRODUCTS:
            conn.execute(
                """
                INSERT INTO products (
                    sku, industry_id, name, category, unit,
                    unit_price, available_qty, reorder_threshold,
                    aliases_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prod["sku"],
                    prod["industry_id"],
                    prod["name"],
                    prod["category"],
                    prod["unit"],
                    float(prod["unit_price"]),
                    int(prod["available_qty"]),
                    int(prod["reorder_threshold"]),
                    json.dumps(prod.get("aliases", [])),
                    now_iso,
                ),
            )

        for order in build_initial_seed_orders():
            subtotal_dec = Decimal("0.00")
            computed_items: list[dict[str, Any]] = []
            for item in order["items"]:
                price_dec = _quantize_money(Decimal(str(item["unit_price"])))
                qty_int = int(item["quantity"])
                line_dec = _quantize_money(price_dec * qty_int)
                subtotal_dec += line_dec
                computed_items.append(
                    {
                        "sku": item["sku"],
                        "product_name": item["product_name"],
                        "unit": item["unit"],
                        "quantity": qty_int,
                        "unit_price": float(price_dec),
                        "line_total": float(line_dec),
                    }
                )

            tax_rate_dec = Decimal(str(order.get("tax_rate", 0.05)))
            tax_amt_dec = _quantize_money(subtotal_dec * tax_rate_dec)
            grand_dec = _quantize_money(subtotal_dec + tax_amt_dec)

            conn.execute(
                """
                INSERT INTO orders (
                    order_number, draft_id, industry_id, customer_id, customer_name,
                    delivery_date, delivery_instructions, additional_notes,
                    source, status, subtotal, tax_rate, tax_amount, grand_total,
                    item_count, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order["order_number"],
                    order["draft_id"],
                    order["industry_id"],
                    order["customer_id"],
                    order["customer_name"],
                    order["delivery_date"],
                    order["delivery_instructions"],
                    order["additional_notes"],
                    order["source"],
                    order["status"],
                    float(subtotal_dec),
                    float(tax_rate_dec),
                    float(tax_amt_dec),
                    float(grand_dec),
                    len(computed_items),
                    order["created_at"],
                    order["created_at"],
                ),
            )

            for c_item in computed_items:
                conn.execute(
                    """
                    INSERT INTO order_items (
                        order_number, sku, product_name, unit, quantity,
                        unit_price, line_total, notes
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        order["order_number"],
                        c_item["sku"],
                        c_item["product_name"],
                        c_item["unit"],
                        c_item["quantity"],
                        c_item["unit_price"],
                        c_item["line_total"],
                        "",
                    ),
                )

        conn.execute(
            "INSERT INTO app_meta (meta_key, meta_value) VALUES (?, ?)",
            ("demo_seeded", now_iso),
        )

    # -------------------------------------------------------------------------
    # Read queries
    # -------------------------------------------------------------------------
    def list_industries(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT industry_id, name, description FROM industries ORDER BY rowid"
            ).fetchall()
            return [dict(r) for r in rows]

    def list_customers(
        self,
        industry_id: Optional[str] = None,
        search: Optional[str] = None,
        customer_type: Optional[str] = None,
        city: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        sql = """
            SELECT
                c.customer_id, c.industry_id, i.name AS industry_name,
                c.business_name, c.contact_person, c.phone, c.city,
                c.customer_type, c.aliases_json,
                COALESCE(COUNT(o.order_number), 0) AS order_count,
                COALESCE(SUM(CASE WHEN o.status != 'Cancelled' THEN o.grand_total ELSE 0 END), 0.0) AS total_spent
            FROM customers c
            JOIN industries i ON c.industry_id = i.industry_id
            LEFT JOIN orders o ON c.customer_id = o.customer_id
            WHERE 1=1
        """
        params: list[Any] = []
        if industry_id and industry_id != "all":
            sql += " AND c.industry_id = ?"
            params.append(industry_id)
        if customer_type and customer_type != "All":
            sql += " AND c.customer_type = ?"
            params.append(customer_type)
        if city and city != "All":
            sql += " AND c.city = ?"
            params.append(city)
        if search and search.strip():
            like = f"%{search.strip()}%"
            sql += " AND (c.business_name LIKE ? OR c.contact_person LIKE ? OR c.customer_id LIKE ? OR c.city LIKE ?)"
            params.extend([like, like, like, like])

        sql += " GROUP BY c.customer_id ORDER BY c.industry_id, c.business_name"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            result = []
            for r in rows:
                item = dict(r)
                item["aliases"] = json.loads(item.pop("aliases_json", "[]"))
                result.append(item)
            return result

    def list_products(
        self,
        industry_id: Optional[str] = None,
        category: Optional[str] = None,
        stock_status: Optional[str] = None,
        search: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        sql = """
            SELECT
                p.sku, p.industry_id, i.name AS industry_name,
                p.name, p.category, p.unit, p.unit_price,
                p.available_qty, p.reorder_threshold, p.aliases_json, p.updated_at
            FROM products p
            JOIN industries i ON p.industry_id = i.industry_id
            WHERE 1=1
        """
        params: list[Any] = []
        if industry_id and industry_id != "all":
            sql += " AND p.industry_id = ?"
            params.append(industry_id)
        if category and category != "All":
            sql += " AND p.category = ?"
            params.append(category)
        if search and search.strip():
            like = f"%{search.strip()}%"
            sql += " AND (p.sku LIKE ? OR p.name LIKE ? OR p.category LIKE ? OR p.aliases_json LIKE ?)"
            params.extend([like, like, like, like])

        sql += " ORDER BY p.industry_id, p.sku"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        products: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["aliases"] = json.loads(item.pop("aliases_json", "[]"))
            qty = int(item["available_qty"])
            thresh = int(item["reorder_threshold"])
            if qty <= 0:
                status = "Out of stock"
            elif qty <= thresh:
                status = "Low stock"
            else:
                status = "In stock"
            item["stock_status"] = status
            if stock_status and stock_status != "All" and status != stock_status:
                continue
            products.append(item)
        return products

    def get_product_by_sku(self, sku: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT sku, industry_id, name, category, unit, unit_price,
                       available_qty, reorder_threshold, aliases_json, updated_at
                FROM products WHERE sku = ?
                """,
                (sku,),
            ).fetchone()
            if not row:
                return None
            item = dict(row)
            item["aliases"] = json.loads(item.pop("aliases_json", "[]"))
            return item

    def update_product_stock_and_price(
        self, sku: str, available_qty: int, unit_price: float
    ) -> dict[str, Any]:
        """Safely update demo product inventory and price."""
        if available_qty < 0:
            raise DatabaseError("Available stock cannot be negative.")
        if unit_price < 0:
            raise DatabaseError("Unit price cannot be negative.")
        now_iso = dt.datetime.now().isoformat(timespec="seconds")
        clean_price = float(_quantize_money(Decimal(str(unit_price))))
        with self._connect(immediate=True) as conn:
            cur = conn.execute(
                """
                UPDATE products
                SET available_qty = ?, unit_price = ?, updated_at = ?
                WHERE sku = ?
                """,
                (int(available_qty), clean_price, now_iso, sku),
            )
            if cur.rowcount == 0:
                raise DatabaseError(f"Product SKU '{sku}' not found.")
        updated = self.get_product_by_sku(sku)
        assert updated is not None
        return updated

    # -------------------------------------------------------------------------
    # Order transactions & management
    # -------------------------------------------------------------------------
    def _generate_order_number(self, conn: sqlite3.Connection, today: dt.date) -> str:
        prefix = f"VF-{today.strftime('%Y%m%d')}-"
        row = conn.execute(
            "SELECT order_number FROM orders WHERE order_number LIKE ? ORDER BY order_number DESC LIMIT 1",
            (f"{prefix}%",),
        ).fetchone()
        next_seq = 1
        if row is not None:
            tail = str(row["order_number"]).rsplit("-", 1)[-1]
            if tail.isdigit():
                next_seq = int(tail) + 1
        return f"{prefix}{next_seq:04d}"

    def create_order(
        self,
        *,
        draft_id: str,
        industry_id: str,
        customer_id: str,
        delivery_date: str,
        delivery_instructions: str,
        additional_notes: str,
        source: str,
        items: list[dict[str, Any]],
        tax_rate: Decimal = Decimal("0.05"),
        status: str = "Confirmed",
    ) -> tuple[dict[str, Any], bool]:
        """Create an order atomically with idempotency protection and inventory decrement.

        Returns `(order_dict, created_new)` where `created_new` is False if an
        order with the same `draft_id` was already persisted (duplicate click guard).
        """
        if status not in ORDER_STATUSES:
            raise DatabaseError(f"Invalid order status: {status}")
        if not items:
            raise DatabaseError("Cannot save an order without at least one line item.")

        now_dt = dt.datetime.now()
        now_iso = now_dt.isoformat(timespec="seconds")

        with self._connect(immediate=True) as conn:
            # 1. Duplicate submission protection via draft_id
            existing = conn.execute(
                "SELECT order_number FROM orders WHERE draft_id = ?",
                (draft_id,),
            ).fetchone()
            if existing is not None:
                order_data = self._fetch_order_detail_conn(conn, existing["order_number"])
                assert order_data is not None
                return order_data, False

            # 2. Verify customer exists
            cust_row = conn.execute(
                "SELECT customer_id, business_name, industry_id FROM customers WHERE customer_id = ?",
                (customer_id,),
            ).fetchone()
            if cust_row is None:
                raise DatabaseError(f"Customer '{customer_id}' does not exist.")
            if cust_row["industry_id"] != industry_id:
                raise DatabaseError("Selected customer does not belong to the selected industry.")

            # 3. Aggregate quantities per SKU for atomic inventory validation
            sku_totals: dict[str, int] = {}
            for line in items:
                sku = str(line["sku"]).strip()
                qty = int(line["quantity"])
                if qty <= 0:
                    raise DatabaseError(f"Quantity for SKU {sku} must be greater than zero.")
                sku_totals[sku] = sku_totals.get(sku, 0) + qty

            product_cache: dict[str, sqlite3.Row] = {}
            for sku, needed_qty in sku_totals.items():
                prod_row = conn.execute(
                    "SELECT sku, industry_id, name, unit, unit_price, available_qty FROM products WHERE sku = ?",
                    (sku,),
                ).fetchone()
                if prod_row is None:
                    raise DatabaseError(f"Product SKU '{sku}' does not exist in catalogue.")
                if prod_row["industry_id"] != industry_id:
                    raise DatabaseError(f"Product '{sku}' belongs to a different industry.")
                avail = int(prod_row["available_qty"])
                if avail < needed_qty:
                    raise InsufficientInventoryError(
                        f"Insufficient inventory for '{prod_row['name']}' ({sku}): "
                        f"requested {needed_qty}, available {avail} {prod_row['unit']}."
                    )
                product_cache[sku] = prod_row

            # 4. Calculate Decimal totals from authoritative catalogue unit prices
            subtotal_dec = Decimal("0.00")
            persisted_lines: list[dict[str, Any]] = []
            for line in items:
                sku = str(line["sku"]).strip()
                qty = int(line["quantity"])
                prod_row = product_cache[sku]
                price_dec = _quantize_money(Decimal(str(prod_row["unit_price"])))
                line_dec = _quantize_money(price_dec * qty)
                subtotal_dec += line_dec
                persisted_lines.append(
                    {
                        "sku": sku,
                        "product_name": prod_row["name"],
                        "unit": prod_row["unit"],
                        "quantity": qty,
                        "unit_price": float(price_dec),
                        "line_total": float(line_dec),
                        "notes": str(line.get("notes") or "").strip(),
                    }
                )

            tax_rate_dec = Decimal(str(tax_rate))
            tax_amt_dec = _quantize_money(subtotal_dec * tax_rate_dec)
            grand_dec = _quantize_money(subtotal_dec + tax_amt_dec)

            order_number = self._generate_order_number(conn, now_dt.date())

            conn.execute(
                """
                INSERT INTO orders (
                    order_number, draft_id, industry_id, customer_id, customer_name,
                    delivery_date, delivery_instructions, additional_notes,
                    source, status, subtotal, tax_rate, tax_amount, grand_total,
                    item_count, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order_number,
                    draft_id,
                    industry_id,
                    cust_row["customer_id"],
                    cust_row["business_name"],
                    delivery_date,
                    delivery_instructions.strip(),
                    additional_notes.strip(),
                    source,
                    status,
                    float(subtotal_dec),
                    float(tax_rate_dec),
                    float(tax_amt_dec),
                    float(grand_dec),
                    len(persisted_lines),
                    now_iso,
                    now_iso,
                ),
            )

            for pl in persisted_lines:
                conn.execute(
                    """
                    INSERT INTO order_items (
                        order_number, sku, product_name, unit, quantity,
                        unit_price, line_total, notes
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        order_number,
                        pl["sku"],
                        pl["product_name"],
                        pl["unit"],
                        pl["quantity"],
                        pl["unit_price"],
                        pl["line_total"],
                        pl["notes"],
                    ),
                )

            # 5. Decrement inventory atomically
            for sku, deducted_qty in sku_totals.items():
                conn.execute(
                    """
                    UPDATE products
                    SET available_qty = available_qty - ?, updated_at = ?
                    WHERE sku = ? AND available_qty >= ?
                    """,
                    (deducted_qty, now_iso, sku, deducted_qty),
                )

            order_data = self._fetch_order_detail_conn(conn, order_number)
            assert order_data is not None
            return order_data, True

    def _fetch_order_detail_conn(
        self, conn: sqlite3.Connection, order_number: str
    ) -> Optional[dict[str, Any]]:
        order_row = conn.execute(
            """
            SELECT o.*, i.name AS industry_name
            FROM orders o
            JOIN industries i ON o.industry_id = i.industry_id
            WHERE o.order_number = ?
            """,
            (order_number,),
        ).fetchone()
        if order_row is None:
            return None
        item_rows = conn.execute(
            """
            SELECT sku, product_name, unit, quantity, unit_price, line_total, notes
            FROM order_items
            WHERE order_number = ?
            ORDER BY item_id
            """,
            (order_number,),
        ).fetchall()
        data = dict(order_row)
        data["items"] = [dict(ir) for ir in item_rows]
        return data

    def get_order_detail(self, order_number: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            return self._fetch_order_detail_conn(conn, order_number)

    def list_orders(
        self,
        industry_id: Optional[str] = None,
        status: Optional[str] = None,
        customer_id: Optional[str] = None,
        date_from: Optional[dt.date] = None,
        date_to: Optional[dt.date] = None,
        search: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        sql = """
            SELECT
                o.order_number, o.draft_id, o.industry_id, i.name AS industry_name,
                o.customer_id, o.customer_name, o.delivery_date,
                o.delivery_instructions, o.additional_notes,
                o.source, o.status, o.subtotal, o.tax_rate, o.tax_amount,
                o.grand_total, o.item_count, o.created_at, o.updated_at
            FROM orders o
            JOIN industries i ON o.industry_id = i.industry_id
            WHERE 1=1
        """
        params: list[Any] = []
        if industry_id and industry_id != "all":
            sql += " AND o.industry_id = ?"
            params.append(industry_id)
        if status and status != "All":
            sql += " AND o.status = ?"
            params.append(status)
        if customer_id and customer_id != "All":
            sql += " AND o.customer_id = ?"
            params.append(customer_id)
        if date_from is not None:
            sql += " AND substr(o.created_at, 1, 10) >= ?"
            params.append(date_from.isoformat())
        if date_to is not None:
            sql += " AND substr(o.created_at, 1, 10) <= ?"
            params.append(date_to.isoformat())
        if search and search.strip():
            like = f"%{search.strip()}%"
            sql += (
                " AND (o.order_number LIKE ? OR o.customer_name LIKE ? "
                "OR o.delivery_instructions LIKE ? OR EXISTS ("
                "SELECT 1 FROM order_items oi WHERE oi.order_number = o.order_number "
                "AND (oi.product_name LIKE ? OR oi.sku LIKE ?)))"
            )
            params.extend([like, like, like, like, like])

        sql += " ORDER BY o.created_at DESC, o.order_id DESC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def update_order_status(self, order_number: str, new_status: str) -> dict[str, Any]:
        """Update order status safely in SQLite."""
        if new_status not in ORDER_STATUSES:
            raise DatabaseError(f"Unsupported order status: '{new_status}'.")
        now_iso = dt.datetime.now().isoformat(timespec="seconds")
        with self._connect(immediate=True) as conn:
            cur = conn.execute(
                "UPDATE orders SET status = ?, updated_at = ? WHERE order_number = ?",
                (new_status, now_iso, order_number),
            )
            if cur.rowcount == 0:
                raise DatabaseError(f"Order '{order_number}' not found.")
            updated = self._fetch_order_detail_conn(conn, order_number)
            assert updated is not None
            return updated

    # -------------------------------------------------------------------------
    # Dashboard analytics strictly from SQLite data
    # -------------------------------------------------------------------------
    def get_dashboard_snapshot(self, industry_id: Optional[str] = None) -> dict[str, Any]:
        """Compute KPI metrics and breakdown datasets strictly from live SQLite records."""
        today_iso = dt.date.today().isoformat()
        ind_filter = ""
        params: list[Any] = []
        if industry_id and industry_id != "all":
            ind_filter = " AND industry_id = ?"
            params = [industry_id]

        with self._connect() as conn:
            kpi_row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS orders_created,
                    COALESCE(SUM(CASE WHEN substr(created_at, 1, 10) = ? THEN 1 ELSE 0 END), 0) AS todays_orders,
                    COALESCE(SUM(CASE WHEN status != 'Cancelled' THEN grand_total ELSE 0.0 END), 0.0) AS total_order_value,
                    COALESCE(SUM(CASE WHEN status IN ('Draft', 'Confirmed', 'Processing') THEN 1 ELSE 0 END), 0) AS pending_orders
                FROM orders
                WHERE 1=1 {ind_filter}
                """,
                [today_iso, *params],
            ).fetchone()

            prod_count_row = conn.execute(
                f"SELECT COUNT(*) AS product_count FROM products WHERE 1=1 {ind_filter}",
                params,
            ).fetchone()

            status_rows = conn.execute(
                f"""
                SELECT status, COUNT(*) AS order_count, COALESCE(SUM(grand_total), 0.0) AS total_value
                FROM orders
                WHERE 1=1 {ind_filter}
                GROUP BY status
                ORDER BY order_count DESC
                """,
                params,
            ).fetchall()

            daily_rows = conn.execute(
                f"""
                SELECT
                    substr(created_at, 1, 10) AS order_date,
                    COUNT(*) AS order_count,
                    COALESCE(SUM(CASE WHEN status != 'Cancelled' THEN grand_total ELSE 0.0 END), 0.0) AS order_value
                FROM orders
                WHERE 1=1 {ind_filter}
                GROUP BY substr(created_at, 1, 10)
                ORDER BY order_date ASC
                """,
                params,
            ).fetchall()

            top_prod_rows = conn.execute(
                f"""
                SELECT
                    oi.sku,
                    oi.product_name,
                    oi.unit,
                    SUM(oi.quantity) AS total_qty,
                    SUM(oi.line_total) AS total_revenue
                FROM order_items oi
                JOIN orders o ON oi.order_number = o.order_number
                WHERE o.status != 'Cancelled' {ind_filter.replace('industry_id', 'o.industry_id')}
                GROUP BY oi.sku, oi.product_name, oi.unit
                ORDER BY total_qty DESC, total_revenue DESC
                LIMIT 8
                """,
                params,
            ).fetchall()

            recent_rows = conn.execute(
                f"""
                SELECT
                    o.order_number, o.created_at, o.customer_name,
                    i.name AS industry_name, o.item_count,
                    o.grand_total, o.source, o.status
                FROM orders o
                JOIN industries i ON o.industry_id = i.industry_id
                WHERE 1=1 {ind_filter.replace('industry_id', 'o.industry_id')}
                ORDER BY o.created_at DESC, o.order_id DESC
                LIMIT 8
                """,
                params,
            ).fetchall()

            alert_rows = conn.execute(
                f"""
                SELECT
                    p.sku, p.name, i.name AS industry_name, p.category,
                    p.unit, p.available_qty, p.reorder_threshold
                FROM products p
                JOIN industries i ON p.industry_id = i.industry_id
                WHERE p.available_qty <= p.reorder_threshold
                {ind_filter.replace('industry_id', 'p.industry_id')}
                ORDER BY p.available_qty ASC, p.reorder_threshold DESC
                """,
                params,
            ).fetchall()

        alerts = []
        for ar in alert_rows:
            d = dict(ar)
            d["alert_level"] = "Out of stock" if d["available_qty"] <= 0 else "Low stock"
            alerts.append(d)

        return {
            "orders_created": int(kpi_row["orders_created"]),
            "todays_orders": int(kpi_row["todays_orders"]),
            "total_order_value": float(kpi_row["total_order_value"]),
            "products_in_catalogue": int(prod_count_row["product_count"]),
            "pending_orders": int(kpi_row["pending_orders"]),
            "status_summary": [dict(r) for r in status_rows],
            "daily_activity": [dict(r) for r in daily_rows],
            "top_products": [dict(r) for r in top_prod_rows],
            "recent_orders": [dict(r) for r in recent_rows],
            "inventory_alerts": alerts,
        }
