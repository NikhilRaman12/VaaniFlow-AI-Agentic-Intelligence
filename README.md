# VaaniFlow AI

> **Speak an order. We take it from conversation to confirmation.**

**DEMO DATA — Not connected to any real distributor or ERP.**

VaaniFlow AI is a multilingual Voice & Text Order Automation MVP built for small and medium-sized B2B distributors across FMCG, Agriculture Inputs, Electrical & Hardware, Food & Restaurant Supply, and General Wholesale.

---

## Problem Statement

Distributors across India receive daily customer orders via phone calls, WhatsApp voice notes, and informal text messages in English, Telugu, Hindi, and code-mixed phrases. Operations staff manually interpret messages and re-enter them into spreadsheets or billing systems—causing SKU mix-ups, missed quantities, inventory oversells, and slow order turnaround.

VaaniFlow AI turns spoken or informal written orders into validated, calculation-verified distributor orders ready for confirmation and dispatch.

---

## Key Features

- **Real Browser Microphone Recording + Multilingual Voice AI:** Native `st.audio_input` capture processed by the official `google-genai` SDK for English, Telugu, Hindi, and code-mixed speech understanding into a structured Pydantic JSON schema.
- **Honest Fallback & Offline Demo Parser:** When `GEMINI_API_KEY` is not configured, Voice AI clearly reports unavailability (no simulated transcription) while Text Order and 7 built-in **Try a Demo** scenarios run via a transparent, rule-based **Deterministic Demo Parser**.
- **Deterministic Validation & Guardrails:** Python validates every extracted draft against the selected industry's customer directory and SKU catalogue—detecting ambiguous customers, ambiguous products, unknown SKUs, missing/invalid quantities, unit mismatches, and insufficient stock without ever inventing prices, SKUs, or quantities.
- **Editable Review & Confirmation Workflow:** Interactive line-item editor, quick-fix buttons (e.g., *Use Available Stock*, *Align Unit*), `Decimal`-safe INR currency math, duplicate-submission protection (`draft_id` idempotency), atomic SQLite persistence, and downloadable CSV + printable receipts.
- **Horizontal Multi-Industry Platform:** Switch instantly across **5 verticals** (`FMCG & Grocery`, `Agriculture Inputs`, `Electrical & Hardware`, `Food & Restaurant Supply`, `General Wholesale`), each seeded with **10 synthetic customers** and **20 realistic SKUs**.
- **Operations Dashboard & Order Management:** Real SQLite-backed KPIs (`Orders Created`, `Today's Orders`, `Total Order Value`, `Products in Catalogue`, `Pending Orders`), Plotly activity/status/product charts, inventory reorder alerts, order filtering, status updates, CSV export, and explicit confirmed demo reset.

---

## Architecture

```
+-------------------------------------------------------------------+
|                     Streamlit UI (streamlit_app.py)               |
|  Dashboard | Create Order | Orders | Catalogue | Customers | Help |
+----------------------------+--------------------------------------+
                             |
         +-------------------+-------------------+
         v                                       v
+-----------------------+             +-----------------------------+
| app/ai_service.py     |             | app/order_engine.py         |
| (google-genai SDK)    |             | - Deterministic Demo Parser |
| - Audio & Text -> JSON|             | - Fuzzy/Alias Resolution    |
| - Safe error mapping  |             | - Inventory & Unit Checks   |
| - No DB / SQL access  |             | - Decimal Currency Totals   |
+-----------+-----------+             +--------------+--------------+
            |                                        |
            +-------------------+--------------------+
                                v
                  +---------------------------+
                  | app/database.py (SQLite)  |
                  | - Parameterized SQL       |
                  | - Atomic Stock Decrement  |
                  | - Idempotent draft_id     |
                  +---------------------------+
```

**Design Separation of Concerns:**
- **AI Layer (`app/ai_service.py`):** Performs speech understanding and structured JSON extraction only. Never executes SQL, sets prices, or modifies inventory.
- **Validation Layer (`app/order_engine.py`):** Deterministic Python validation ensures zero hallucinated SKUs, customers, prices, or stock levels.
- **Persistence Layer (`app/database.py`):** Parameterized SQLite abstraction using atomic transactions (`BEGIN IMMEDIATE`) and one-time demo seeding.

---

## Tech Stack

- **Python:** 3.11+
- **Frontend & Audio Capture:** Streamlit (`st.audio_input`)
- **AI / Multimodal SDK:** `google-genai` (official Google GenAI SDK)
- **Validation:** Pydantic v2 + Python `decimal.Decimal`
- **Analytics & Visuals:** Pandas + Plotly
- **Database:** SQLite (`sqlite3` standard library)
- **Testing:** `pytest` + Streamlit `AppTest`

---

## Local Installation & Running

1. **Clone the repository:**
   ```bash
   git clone https://github.com/NikhilRaman12/VaaniFlow-AI-Agentic-Intelligence.git
   cd VaaniFlow-AI-Agentic-Intelligence
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(For running tests locally, install dev dependencies: `pip install -r requirements-dev.txt`)*

3. **(Optional) Configure Gemini API key locally:**
   Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and set your key:
   ```toml
   GEMINI_API_KEY = "replace-with-your-own-key"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
   Or set environment variable `GEMINI_API_KEY`.

4. **Run the application:**
   ```bash
   streamlit run streamlit_app.py
   ```

---

## Gemini API Setup

VaaniFlow AI works immediately in Text/Sample mode without any API credentials. To unlock browser microphone voice order transcription and Gemini LLM text extraction:

1. Generate an API key at [Google AI Studio](https://aistudio.google.com/).
2. Set `GEMINI_API_KEY` via `.streamlit/secrets.toml` or environment variable.
3. Optional overrides:
   - `GEMINI_MODEL` (default: `gemini-2.5-flash`)
   - `VAANIFLOW_TAX_RATE` (default: `0.05` for 5% demo tax)
   - `VAANIFLOW_DB_PATH` (custom SQLite file path)

**Security Note:** Never commit `.streamlit/secrets.toml`, `.env`, or real API keys to Git.

---

## Streamlit Community Cloud Deployment

1. Push this repository to GitHub (`main` branch).
2. Open [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select repository `NikhilRaman12/VaaniFlow-AI-Agentic-Intelligence`, branch `main`, and main file path:
   ```
   streamlit_app.py
   ```
4. Open **Advanced settings -> Secrets** and paste:
   ```toml
   GEMINI_API_KEY = "replace-with-your-own-key"
   GEMINI_MODEL = "gemini-2.5-flash"
   VAANIFLOW_TAX_RATE = "0.05"
   ```
5. Click **Deploy**.

---

## Demo Instructions for Evaluators

1. Open **Create Order** in the sidebar.
2. Expand **Try a Demo** and try any of the built-in scenarios without needing an API key:
   - **FMCG:** *"Order 10 cartons of cooking oil and 5 boxes of biscuits for Lakshmi Stores. Also add 12 packs of detergent. Deliver tomorrow morning."*
   - **Agriculture:** *"Order 20 bags of fertilizer and 10 bottles of crop protection product for Rythu Agro."*
   - **Electrical & Hardware:** *"Order 50 meters of cable and 10 electrical switches for Sai Electricals."*
   - **Food Supply:** *"Order 5 boxes of vegetables and 10 bags of rice for Green Restaurant."*
   - **Inventory Exception:** *"Order 100 cartons of cooking oil and 5 boxes of biscuits for Lakshmi Stores."* (Demonstrates insufficient-stock safeguarding without silently modifying requested quantities.)
   - **Ambiguity & Unknown SKU:** *"For Sai please send 10 led bulb and 5 laser thermal scanner."*
3. Edit quantities/SKUs, confirm the order, download the CSV receipt, and inspect updated KPIs on **Dashboard** and saved records in **Orders**.
4. *(If `GEMINI_API_KEY` is configured)* Switch to **Mode A: Voice Order (Microphone)**, grant browser microphone access, speak an order in English, Telugu, or Hindi, preview playback, and click **Transcribe & Extract Voice Order**.

---

## Running Automated Tests

```bash
python -m pytest -v
```

---

## Limitations & Data Disclaimer

- **DEMO DATA — Not connected to any real distributor or ERP.** All customer businesses, contact names, phone numbers, SKUs, prices, and inventory counts are synthetic.
- **Cloud Persistence Limitation:** SQLite writes to `data/vaaniflow.db` (or a writable temp directory fallback). On Streamlit Community Cloud's ephemeral container filesystem, newly created orders persist during active sessions but **are not guaranteed to survive container restarts, sleeps, or redeployments**. Production deployments should use a managed PostgreSQL/cloud database.
- **No Production ERP / Auth / Payment Integration:** Built specifically as a working order-automation MVP pilot.
