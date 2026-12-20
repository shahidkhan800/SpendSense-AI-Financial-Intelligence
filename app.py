
import os
import re
import io
import json
import hashlib
import sqlite3
from pathlib import Path
from datetime import date, timedelta

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
import pytesseract

from rag import build_rag_context


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SpendSense | AI Financial Intelligence",
    page_icon="💚",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "spendsense.db"
TODAY = date.today()

CATEGORIES = [
    "Housing",
    "Groceries",
    "Transport",
    "Food & Dining",
    "Shopping",
    "Bills & Utilities",
    "Health",
    "Education",
    "Entertainment",
    "Travel",
    "Subscriptions",
    "Lifestyle",
    "Other"
]

INCOME_CATEGORIES = [
    "Salary",
    "Freelance",
    "Business",
    "Investment Income",
    "Other Income"
]

# ============================================================
# 2. DATABASE
# ============================================================

def get_connection():

    connection = sqlite3.connect(
        DB_PATH,
        check_same_thread=False
    )

    connection.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            txn_date TEXT NOT NULL,
            merchant TEXT,
            description TEXT,
            category TEXT,
            amount REAL NOT NULL,
            txn_type TEXT NOT NULL,
            account TEXT DEFAULT 'Everyday',
            payment_method TEXT DEFAULT 'Cash',
            source TEXT DEFAULT 'Manual',
            fingerprint TEXT UNIQUE
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS goals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            target REAL,
            saved REAL,
            due_date TEXT
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS bills (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            amount REAL,
            due_date TEXT,
            category TEXT,
            status TEXT DEFAULT 'Upcoming'
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS budgets (
            category TEXT PRIMARY KEY,
            amount REAL
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT
        )
    """)

    # Support databases created by the earlier version.
    columns = [
        row[1]
        for row in connection.execute(
            "PRAGMA table_info(transactions)"
        ).fetchall()
    ]

    if "fingerprint" not in columns:
        connection.execute(
            "ALTER TABLE transactions ADD COLUMN fingerprint TEXT"
        )

    connection.commit()

    return connection


conn = get_connection()


def money(value):
    return f"Rs. {float(value):,.0f}"


def get_setting(key, default):

    result = conn.execute(
        "SELECT value FROM settings WHERE key=?",
        (key,)
    ).fetchone()

    return result[0] if result else default


def save_setting(key, value):

    conn.execute("""
        INSERT OR REPLACE INTO settings(key,value)
        VALUES (?,?)
    """, (key, str(value)))

    conn.commit()


def fingerprint_transaction(
    txn_date,
    merchant,
    amount,
    txn_type
):
    raw = (
        f"{txn_date}|{merchant.strip().lower()}|"
        f"{round(float(amount), 2)}|{txn_type}"
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


def add_transaction(
    txn_date,
    merchant,
    description,
    category,
    amount,
    txn_type="Expense",
    account="Everyday",
    payment="Cash",
    source="Manual"
):

    amount = abs(float(amount))

    fingerprint = fingerprint_transaction(
        txn_date,
        merchant,
        amount,
        txn_type
    )

    try:

        conn.execute("""
            INSERT INTO transactions
            (
                txn_date, merchant, description, category,
                amount, txn_type, account, payment_method,
                source, fingerprint
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            str(txn_date),
            merchant,
            description,
            category,
            amount,
            txn_type,
            account,
            payment,
            source,
            fingerprint
        ))

        conn.commit()

        return True

    except sqlite3.IntegrityError:
        return False


def load_transactions():

    return pd.read_sql_query("""
        SELECT * FROM transactions
        ORDER BY txn_date DESC, id DESC
    """, conn)


def load_table(table):

    allowed = ["goals", "bills", "budgets"]

    if table not in allowed:
        raise ValueError("Invalid table")

    return pd.read_sql_query(
        f"SELECT * FROM {table}",
        conn
    )



# ============================================================
# 3. GROQ AI CONNECTION - OPENAI GPT-OSS
# ============================================================

def get_api_key():

    key = os.getenv("GROQ_API_KEY")

    try:
        key = st.secrets.get(
            "GROQ_API_KEY",
            key
        )
    except Exception:
        pass

    return key


def get_groq_model():

    model = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-120b"
    )

    try:
        model = st.secrets.get(
            "GROQ_MODEL",
            model
        )
    except Exception:
        pass

    return model


def groq_chat(
    prompt,
    system_prompt=None,
    json_mode=False
):

    api_key = get_api_key()

    if not api_key:
        return "AI_ERROR: Groq API key is missing."

    try:

        from groq import Groq

        client = Groq(api_key=api_key)

        model = get_groq_model()

        arguments = {
            "model": model,

            "messages": [
                {
                    "role": "system",
                    "content": (
                        system_prompt or
                        "You are SpendSense, an accurate "
                        "personal finance assistant. "
                        "Provide practical, clear and "
                        "responsible financial guidance."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            "temperature": 0.6,

            "max_completion_tokens": 3000,

            "reasoning_effort": "medium",

            "include_reasoning": False
        }

        # Enable JSON output when required
        if json_mode:

            arguments["response_format"] = {
                "type": "json_object"
            }

        response = client.chat.completions.create(
            **arguments
        )

        return response.choices[0].message.content

    except Exception as error:

        return f"AI_ERROR: {str(error)}"


# ============================================================
# JSON RESPONSE PARSER
# ============================================================

def parse_json_response(response):

    if not response:
        return None

    if response.startswith("AI_ERROR:"):
        return None

    try:

        return json.loads(response)

    except Exception:

        # Remove possible Markdown code fences
        cleaned = re.sub(
            r"```(?:json)?",
            "",
            response,
            flags=re.IGNORECASE
        ).replace("```", "").strip()

        try:
            return json.loads(cleaned)

        except Exception:

            match = re.search(
                r"\{.*\}",
                cleaned,
                re.DOTALL
            )

            if match:

                try:
                    return json.loads(match.group())
                except Exception:
                    return None

            return None



# ============================================================
# 4. EXPENSE CATEGORISATION
# ============================================================

def category_guess(text):

    text = str(text).lower()

    rules = {

        "Groceries": [
            "grocery", "mart", "milk", "vegetable",
            "supermarket", "fruit", "food store"
        ],

        "Transport": [
            "petrol", "fuel", "uber", "careem",
            "bus", "taxi", "transport", "diesel"
        ],

        "Food & Dining": [
            "restaurant", "cafe", "coffee",
            "biryani", "pizza", "burger", "food"
        ],

        "Shopping": [
            "shopping", "clothes", "shoes",
            "mall", "daraz", "fashion"
        ],

        "Bills & Utilities": [
            "electricity", "internet", "gas bill",
            "water bill", "utility"
        ],

        "Health": [
            "pharmacy", "hospital", "medicine",
            "doctor", "medical"
        ],

        "Education": [
            "book", "course", "school",
            "university", "tuition"
        ],

        "Entertainment": [
            "cinema", "movie", "game", "netflix"
        ],

        "Travel": [
            "hotel", "flight", "airline"
        ],

        "Subscriptions": [
            "subscription", "spotify"
        ]
    }

    for category, keywords in rules.items():

        if any(keyword in text for keyword in keywords):
            return category

    return "Other"


# ============================================================
# 5. DOCUMENT EXTRACTION
# ============================================================

def extract_image_text(image_bytes):

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    return pytesseract.image_to_string(image)


def extract_pdf_text(pdf_bytes):

    import fitz

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    extracted = []

    for page in document:

        text = page.get_text("text")

        # OCR scanned PDF pages.
        if len(text.strip()) < 20:

            pix = page.get_pixmap(
                matrix=fitz.Matrix(2, 2),
                alpha=False
            )

            image = Image.open(
                io.BytesIO(pix.tobytes("png"))
            )

            text = pytesseract.image_to_string(
                image
            )

        extracted.append(text)

    document.close()

    return "\n".join(extracted)


# ============================================================
# 6. AI DOCUMENT PARSING
# ============================================================

def ai_extract_transactions(text):

    prompt = f"""
    Extract financial transactions from the document below.

    Return valid JSON with this exact structure:

    {{
      "transactions": [
        {{
          "date": "YYYY-MM-DD",
          "merchant": "Merchant name",
          "description": "Purchase description",
          "amount": 1000,
          "type": "Expense",
          "category": "Groceries"
        }}
      ]
    }}

    Rules:

    1. Extract only actual transactions.
    2. Do not invent missing dates or amounts.
    3. If a date is unclear, use an empty string.
    4. Amount must be a positive number.
    5. Type must be Expense or Income.
    6. Use the most appropriate category.
    7. Do not treat account balances as transactions.
    8. Do not count a statement summary as an additional transaction.
    9. Exclude repeated headers and footers.
    10. Do not include card numbers, account numbers or credentials.
    11. Return an empty transactions array if no transactions exist.

    DOCUMENT:

    {text[:18000]}
    """

    response = groq_chat(
        prompt,
        system_prompt=(
            "You are a financial document extraction engine. "
            "Extract only information supported by the document. "
            "Never invent financial records."
        ),
        json_mode=True
    )

    data = parse_json_response(response)

    if not data:
        return []

    return data.get("transactions", [])


def validate_ai_transactions(records):

    valid = []

    for record in records:

        try:

            amount = float(record.get("amount", 0))

            if amount <= 0:
                continue

            txn_date = pd.to_datetime(
                record.get("date"),
                errors="coerce"
            )

            if pd.isna(txn_date):
                continue

            merchant = str(
                record.get("merchant", "Imported transaction")
            )

            txn_type = str(
                record.get("type", "Expense")
            ).title()

            if txn_type not in ["Income", "Expense"]:
                txn_type = "Expense"

            category = str(
                record.get("category", "Other")
            )

            allowed = (
                INCOME_CATEGORIES
                if txn_type == "Income"
                else CATEGORIES
            )

            if category not in allowed:
                category = category_guess(merchant)

            valid.append({

                "Date": txn_date.strftime("%Y-%m-%d"),

                "Merchant": merchant[:120],

                "Description": str(
                    record.get("description", "")
                )[:250],

                "Category": category,

                "Amount": amount,

                "Type": txn_type

            })

        except Exception:
            continue

    return valid


# ============================================================
# 7. DATA ANALYSIS
# ============================================================

df = load_transactions()

if not df.empty:

    df["txn_date"] = pd.to_datetime(
        df["txn_date"],
        errors="coerce"
    )

    df["amount"] = pd.to_numeric(
        df["amount"],
        errors="coerce"
    ).fillna(0)

    current_month = df[
        df["txn_date"].dt.strftime("%Y-%m")
        == TODAY.strftime("%Y-%m")
    ].copy()

else:

    current_month = df.copy()


expenses = (
    current_month[
        current_month["txn_type"] == "Expense"
    ]
    if not current_month.empty
    else current_month.copy()
)

incomes = (
    current_month[
        current_month["txn_type"] == "Income"
    ]
    if not current_month.empty
    else current_month.copy()
)

total_expenses = (
    float(expenses.amount.sum())
    if not expenses.empty else 0
)

total_income = (
    float(incomes.amount.sum())
    if not incomes.empty else 0
)

monthly_budget = float(
    get_setting("monthly_budget", 60000)
)

remaining_budget = monthly_budget - total_expenses

last_day = (
    TODAY.replace(day=28) + timedelta(days=4)
).replace(day=1) - timedelta(days=1)

days_in_month = last_day.day

daily_average = (
    total_expenses / max(TODAY.day, 1)
)

predicted_expenses = (
    daily_average * days_in_month
)

net_saved = total_income - total_expenses

budget_progress = (
    min(total_expenses / monthly_budget, 1)
    if monthly_budget > 0 else 0
)

goals = load_table("goals")

bills = load_table("bills")

unpaid_bills = (
    bills[bills.status != "Paid"]
    if not bills.empty
    else bills
)

total_due = (
    float(unpaid_bills.amount.sum())
    if not unpaid_bills.empty
    else 0
)


# ============================================================
# 8. THEME AND FRONTEND
# ============================================================

if "theme" not in st.session_state:
    st.session_state.theme = "Light"

dark = st.session_state.theme == "Dark"

if dark:

    BG = "#101B17"
    PANEL = "#1B2923"
    CARD = "#20332A"
    TEXT = "#EDF5EF"
    MUTED = "#A8B9AE"
    BORDER = "#34483C"

else:

    BG = "#F2F6F0"
    PANEL = "#FFFFFF"
    CARD = "#F8FAF6"
    TEXT = "#263A30"
    MUTED = "#7B8B80"
    BORDER = "#E3EAE1"

GREEN = "#21866F"
ORANGE = "#DC8068"
BLUE = "#7199AD"
YELLOW = "#D9BD72"

st.markdown(f"""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

.stApp {{
    background:{BG};
    color:{TEXT};
    font-family:'DM Sans',sans-serif;
}}

[data-testid="stSidebar"] {{
    background:{PANEL};
    border-right:1px solid {BORDER};
}}

[data-testid="stHeader"] {{
    background:transparent;
}}

.block-container {{
    padding-top:1.5rem;
    padding-bottom:2rem;
    max-width:1500px;
}}

h1,h2,h3,h4 {{
    color:{TEXT};
    font-family:'Manrope',sans-serif;
}}

.ss-title {{
    font-family:'Manrope',sans-serif;
    font-size:28px;
    font-weight:800;
    letter-spacing:-0.8px;
    color:{TEXT};
}}

.ss-sub {{
    color:{MUTED};
    font-size:12px;
}}

.ss-eyebrow {{
    color:{MUTED};
    font-size:10px;
    letter-spacing:1.2px;
    font-weight:700;
}}

.ss-section {{
    font-family:'Manrope',sans-serif;
    font-weight:800;
    font-size:16px;
    color:{TEXT};
}}

.ss-card {{
    background:{CARD};
    border:1px solid {BORDER};
    border-radius:14px;
    padding:15px;
}}

div[data-testid="stMetric"] {{
    background:{CARD};
    border:1px solid {BORDER};
    border-radius:14px;
    padding:16px;
    min-height:110px;
}}

div[data-testid="stMetricLabel"] {{
    color:{MUTED};
    font-size:12px;
}}

div[data-testid="stMetricValue"] {{
    color:{TEXT};
    font-family:'Manrope',sans-serif;
    font-size:25px;
}}

.stButton>button,
.stDownloadButton>button {{
    border-radius:9px;
    border:1px solid {BORDER};
    font-weight:600;
}}

.stButton>button[kind="primary"] {{
    background:{GREEN};
    color:white;
    border:none;
}}

[data-testid="stForm"],
[data-testid="stExpander"] {{
    background:{PANEL};
    border:1px solid {BORDER};
    border-radius:12px;
}}

div[data-baseweb="input"] input,
div[data-baseweb="select"]>div,
textarea {{
    background:{PANEL};
    color:{TEXT};
}}

hr {{
    border-color:{BORDER};
}}

</style>
""", unsafe_allow_html=True)


def heading(section, title, subtitle):

    st.markdown(f"""
    <div class="ss-eyebrow">{section}</div>
    <div class="ss-title">{title}</div>
    <div class="ss-sub" style="margin-bottom:20px">
    {subtitle}
    </div>
    """, unsafe_allow_html=True)


def style_chart(fig, height=300):

    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=25, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color=TEXT,
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor=BORDER),
        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    return fig


# ============================================================
# 9. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("""
    <div style="font-size:26px;font-weight:800;
    font-family:Manrope">
    🟩 SpendSense
    </div>
    <div class="ss-sub">
    PERSONAL FINANCE WORKSPACE
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown(
        '<div class="ss-eyebrow">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Accounts",
            "Transactions",
            "Import Expenses",
            "Budgets",
            "Savings Goals",
            "Bills & Payments",
            "Reports",
            "AI Money Coach",
            "Receipt Scanner",
            "Settings"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        '<div class="ss-eyebrow">ACCOUNTS</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    💳 **Everyday Account**

    <small>Manual tracking · PKR</small>

    🏦 **Savings Goals**

    <small>Personal savings tracker</small>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown(
        '<div class="ss-eyebrow">BUDGET CHECK</div>',
        unsafe_allow_html=True
    )

    st.progress(budget_progress)

    st.caption(
        f"{money(max(remaining_budget,0))} remaining"
    )

    st.divider()

    theme_choice = st.selectbox(
        "Appearance",
        ["Light", "Dark"],
        index=1 if dark else 0
    )

    if theme_choice != st.session_state.theme:

        st.session_state.theme = theme_choice
        st.rerun()

    st.caption("SpendSense · Financial Intelligence")


# ============================================================
# 10. OVERVIEW DASHBOARD
# ============================================================

if page == "Overview":

    heading(
        "PERSONAL FINANCE / OVERVIEW",
        "Your money, in focus.",
        "A clear view of your accounts, plans and next moves."
    )

    c1, c2, c3, c4 = st.columns([1.25, 1, 1, 1])

    with c1:

        st.markdown(f"""
        <div class="ss-card"
        style="background:linear-gradient(120deg,#145D50,#267D68);
        min-height:110px">

        <div style="font-size:11px;color:#D6EEE3">
        MONTHLY NET BALANCE
        </div>

        <div style="font-size:27px;font-weight:800;color:white">
        {money(net_saved)}
        </div>

        <div style="font-size:10px;color:#D6EEE3">
        Income minus expenditure
        </div>

        </div>
        """, unsafe_allow_html=True)

    c2.metric(
        "↗ Income",
        money(total_income),
        "This month"
    )

    c3.metric(
        "↘ Spending",
        money(total_expenses),
        f"{len(expenses)} transactions"
    )

    c4.metric(
        "◎ Net Saved",
        money(net_saved),
        "This month"
    )

    if predicted_expenses > monthly_budget:

        st.error(
            f"SpendSense Alert: Your projected monthly spending is "
            f"{money(predicted_expenses)}, which exceeds your "
            f"budget by {money(predicted_expenses-monthly_budget)}."
        )

    elif total_expenses >= monthly_budget * 0.8:

        st.warning(
            "You have used at least 80% of your monthly budget."
        )

    else:

        st.success(
            f"You are currently within budget. "
            f"Projected expenditure: {money(predicted_expenses)}."
        )

    # MAIN CHARTS

    left, middle, right = st.columns([1.55, 1, 1])

    with left:

        st.markdown("**Cash flow**")

        st.caption(
            "Monthly income, spending and financial movement"
        )

        if not df.empty:

            chart = df.copy()

            chart["month"] = (
                chart.txn_date.dt.to_period("M").astype(str)
            )

            monthly = chart.pivot_table(
                index="month",
                columns="txn_type",
                values="amount",
                aggfunc="sum",
                fill_value=0
            ).reset_index()

            for col in ["Income", "Expense"]:

                if col not in monthly.columns:
                    monthly[col] = 0

            monthly = monthly.tail(6)

            fig = go.Figure()

            fig.add_trace(go.Bar(
                x=monthly["month"],
                y=monthly["Income"],
                name="Income",
                marker_color=GREEN
            ))

            fig.add_trace(go.Bar(
                x=monthly["month"],
                y=monthly["Expense"],
                name="Spending",
                marker_color=ORANGE
            ))

            fig.update_layout(
                barmode="group",
                yaxis_title="PKR"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        else:

            st.info("Add transactions to display your cash flow.")

        a, b, c = st.columns(3)

        a.metric(
            "Daily average",
            money(daily_average)
        )

        b.metric(
            "Month-end forecast",
            money(predicted_expenses)
        )

        c.metric(
            "Budget used",
            f"{budget_progress:.1%}"
        )

    with middle:

        st.markdown("**Spending plan**")

        st.caption("Category-wise allocation")

        category_budgets = load_table("budgets")

        if not category_budgets.empty:

            for _, row in category_budgets.iterrows():

                actual = float(
                    expenses[
                        expenses.category == row.category
                    ].amount.sum()
                ) if not expenses.empty else 0

                st.caption(
                    f"{row.category} · "
                    f"{money(actual)} / {money(row.amount)}"
                )

                st.progress(
                    min(actual / row.amount, 1)
                    if row.amount > 0 else 0
                )

        elif not expenses.empty:

            top_categories = (
                expenses.groupby("category")
                .amount.sum()
                .sort_values(ascending=False)
                .head(5)
            )

            for category, amount in top_categories.items():

                st.caption(
                    f"{category} · {money(amount)}"
                )

                st.progress(
                    min(float(amount) / max(monthly_budget, 1), 1)
                )

        else:

            st.caption("Your spending plan will appear here.")

    with right:

        st.markdown("**Savings goals**")

        st.caption("Your financial targets")

        if not goals.empty:

            for _, goal in goals.head(4).iterrows():

                progress = min(
                    float(goal.saved) /
                    max(float(goal.target), 1),
                    1
                )

                st.markdown(
                    f"**🎯 {goal['name']} · {progress:.0%}**"
                )

                st.caption(
                    f"{money(goal.saved)} / {money(goal.target)}"
                )

                st.progress(progress)

        else:

            st.caption("Create your first savings goal.")

    st.divider()

    left, right = st.columns([1.5, 1])

    with left:

        st.markdown("**Recent transactions**")

        if not df.empty:

            recent = df.head(7).copy()

            recent["Date"] = (
                recent.txn_date.dt.strftime("%d %b")
            )

            recent["Amount"] = recent.apply(
                lambda row: (
                    "+" if row.txn_type == "Income" else "−"
                ) + money(row.amount),
                axis=1
            )

            st.dataframe(
                recent[
                    [
                        "Date",
                        "merchant",
                        "category",
                        "txn_type",
                        "Amount"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No transactions recorded.")

    with right:

        st.markdown("**Upcoming payments**")

        if not unpaid_bills.empty:

            for _, bill in unpaid_bills.head(3).iterrows():

                st.markdown(f"""
                <div class="ss-card" style="margin-bottom:9px">
                    <div class="ss-sub">
                    {bill['due_date']} · {bill['category']}
                    </div>
                    <b>{bill['name']}</b>
                    <div style="font-size:19px;font-weight:800">
                    {money(bill['amount'])}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.caption(f"Total due: {money(total_due)}")

        else:

            st.caption("No upcoming payments.")

    with st.expander("Load demonstration data"):

        st.caption(
            "Only use this on an empty demonstration database."
        )

        if st.button("Add sample transactions"):

            if df.empty:

                samples = [

                    (TODAY.replace(day=2), "Monthly Salary",
                     "Monthly salary", "Salary", 85000, "Income"),

                    (TODAY.replace(day=3), "Fresh Mart",
                     "Groceries", "Groceries", 5200, "Expense"),

                    (TODAY.replace(day=5), "Fuel Station",
                     "Petrol", "Transport", 4200, "Expense"),

                    (TODAY.replace(day=7), "Cafe Green",
                     "Lunch", "Food & Dining", 1850, "Expense"),

                    (TODAY.replace(day=10), "Electricity",
                     "Electricity bill", "Bills & Utilities", 6200, "Expense"),

                    (TODAY.replace(day=12), "Online Store",
                     "Shopping", "Shopping", 3400, "Expense"),

                    (TODAY.replace(day=15), "Bookshop",
                     "Books", "Education", 2200, "Expense"),

                    (TODAY.replace(day=18), "Freelance Project",
                     "Freelance income", "Freelance", 18000, "Income"),

                    (TODAY.replace(day=20), "Cinema",
                     "Movie tickets", "Entertainment", 1600, "Expense")
                ]

                for item in samples:

                    add_transaction(
                        item[0],
                        item[1],
                        item[2],
                        item[3],
                        item[4],
                        item[5]
                    )

                conn.execute("""
                    INSERT INTO goals(name,target,saved,due_date)
                    VALUES('Emergency Fund',100000,35000,?)
                """, (str(TODAY + timedelta(days=180)),))

                conn.execute("""
                    INSERT INTO goals(name,target,saved,due_date)
                    VALUES('Learning Fund',50000,18000,?)
                """, (str(TODAY + timedelta(days=120)),))

                conn.execute("""
                    INSERT INTO bills(name,amount,due_date,category)
                    VALUES('House Rent',18000,?,'Housing')
                """, (str(TODAY + timedelta(days=2)),))

                conn.commit()

                st.success("Demonstration data created.")
                st.rerun()

            else:

                st.warning("Your database is not empty.")


# ============================================================
# 11. ACCOUNTS
# ============================================================

elif page == "Accounts":

    heading(
        "WORKSPACE / ACCOUNTS",
        "Your accounts",
        "Monitor your manually recorded account balances."
    )

    if not df.empty:

        account_summary = df.pivot_table(
            index="account",
            columns="txn_type",
            values="amount",
            aggfunc="sum",
            fill_value=0
        )

        for col in ["Income", "Expense"]:

            if col not in account_summary.columns:
                account_summary[col] = 0

        account_summary["Estimated Balance"] = (
            account_summary["Income"] -
            account_summary["Expense"]
        )

        st.dataframe(
            account_summary,
            use_container_width=True
        )

    else:

        st.info("Add transactions to view your accounts.")

    st.warning(
        "Account balances are estimates based on manually recorded "
        "transactions. There is no live bank integration."
    )


# ============================================================
# 12. TRANSACTIONS
# ============================================================

elif page == "Transactions":

    heading(
        "WORKSPACE / ACTIVITY",
        "Transactions",
        "Manage your income and expenses."
    )

    search = st.text_input("Search transactions")

    if not df.empty:

        view = df.copy()

        if search:

            mask = view.astype(str).apply(
                lambda column: column.str.contains(
                    search,
                    case=False,
                    na=False
                )
            ).any(axis=1)

            view = view[mask]

        st.dataframe(
            view,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download transactions CSV",
            view.to_csv(index=False).encode("utf-8"),
            "spendsense_transactions.csv",
            "text/csv"
        )

        with st.expander("Edit or delete transaction"):

            selected_id = st.selectbox(
                "Transaction ID",
                view.id.tolist()
            )

            selected = view[
                view.id == selected_id
            ].iloc[0]

            with st.form("edit_transaction"):

                merchant = st.text_input(
                    "Merchant",
                    str(selected.merchant)
                )

                amount = st.number_input(
                    "Amount",
                    min_value=0.01,
                    value=float(selected.amount)
                )

                category_options = (
                    INCOME_CATEGORIES
                    if selected.txn_type == "Income"
                    else CATEGORIES
                )

                category = st.selectbox(
                    "Category",
                    category_options,
                    index=(
                        category_options.index(selected.category)
                        if selected.category in category_options
                        else 0
                    )
                )

                if st.form_submit_button("Update transaction"):

                    conn.execute("""
                        UPDATE transactions
                        SET merchant=?, amount=?, category=?,
                            fingerprint=NULL
                        WHERE id=?
                    """, (
                        merchant,
                        amount,
                        category,
                        int(selected_id)
                    ))

                    conn.commit()

                    st.rerun()

            if st.button("Delete selected transaction"):

                conn.execute(
                    "DELETE FROM transactions WHERE id=?",
                    (int(selected_id),)
                )

                conn.commit()
                st.rerun()

    with st.expander("Add a new transaction", expanded=df.empty):

        with st.form("new_transaction"):

            a, b = st.columns(2)

            txn_type = a.selectbox(
                "Type",
                ["Expense", "Income"]
            )

            amount = b.number_input(
                "Amount (PKR)",
                min_value=1.0,
                value=1000.0
            )

            txn_date = a.date_input("Date", TODAY)

            merchant = b.text_input("Merchant / payer")

            description = a.text_input("Description")

            category_options = (
                INCOME_CATEGORIES
                if txn_type == "Income"
                else CATEGORIES
            )

            category = b.selectbox(
                "Category",
                category_options
            )

            account = a.selectbox(
                "Account",
                ["Everyday", "Cash", "Savings"]
            )

            payment = b.selectbox(
                "Payment method",
                [
                    "Cash",
                    "Debit Card",
                    "Credit Card",
                    "Bank Transfer",
                    "Mobile Wallet",
                    "Other"
                ]
            )

            if st.form_submit_button("Save transaction"):

                success = add_transaction(
                    txn_date,
                    merchant or "Unspecified",
                    description,
                    category,
                    amount,
                    txn_type,
                    account,
                    payment
                )

                if success:
                    st.success("Transaction saved.")
                else:
                    st.warning("This transaction appears to be a duplicate.")

                st.rerun()


# ============================================================
# 13. IMPORT EXPENSES
# ============================================================

elif page == "Import Expenses":

    heading(
        "SMART IMPORT / FINANCIAL RECORDS",
        "Import your expenses",
        "Upload bank statements, receipts and expenditure files."
    )

    st.markdown("### Supported documents")

    st.caption(
        "CSV · Excel · PDF · JPG · JPEG · PNG"
    )

    uploaded = st.file_uploader(
        "Upload a financial document",
        type=["csv", "xlsx", "pdf", "jpg", "jpeg", "png"]
    )

    if uploaded:

        filename = uploaded.name.lower()

        extracted_records = []

        if filename.endswith(".csv"):

            try:

                imported = pd.read_csv(
                    io.BytesIO(uploaded.getvalue())
                )

                st.success("CSV file loaded.")

                st.dataframe(
                    imported.head(20),
                    use_container_width=True
                )

                columns = imported.columns.tolist()

                def guess_column(names):

                    for name in names:

                        for column in columns:

                            if column.strip().lower() == name:
                                return column

                    return columns[0]

                a, b = st.columns(2)

                date_col = a.selectbox(
                    "Date column",
                    columns,
                    index=columns.index(
                        guess_column(["date", "transaction date"])
                    )
                )

                merchant_col = a.selectbox(
                    "Description column",
                    columns,
                    index=columns.index(
                        guess_column([
                            "merchant",
                            "description",
                            "details"
                        ])
                    )
                )

                amount_col = b.selectbox(
                    "Amount column",
                    columns,
                    index=columns.index(
                        guess_column([
                            "amount",
                            "total",
                            "value"
                        ])
                    )
                )

                category_col = b.selectbox(
                    "Category column",
                    ["Automatic"] + columns
                )

                type_col = st.selectbox(
                    "Income / Expense column",
                    ["Default"] + columns
                )

                default_type = st.selectbox(
                    "Default transaction type",
                    ["Expense", "Income"]
                )

                if st.button("Process CSV", type="primary"):

                    for _, row in imported.iterrows():

                        try:

                            amount = float(
                                pd.to_numeric(
                                    row[amount_col],
                                    errors="coerce"
                                )
                            )

                            if not np.isfinite(amount) or amount == 0:
                                continue

                            txn_date = pd.to_datetime(
                                row[date_col],
                                errors="coerce"
                            )

                            if pd.isna(txn_date):
                                continue

                            merchant = str(row[merchant_col])

                            txn_type = default_type

                            if type_col != "Default":

                                raw = str(
                                    row[type_col]
                                ).lower()

                                if raw in ["income", "credit", "deposit"]:
                                    txn_type = "Income"

                                elif raw in ["expense", "debit", "withdrawal"]:
                                    txn_type = "Expense"

                            if amount < 0:
                                amount = abs(amount)
                                txn_type = "Expense"

                            if category_col == "Automatic":

                                category = category_guess(merchant)

                            else:

                                category = str(row[category_col])

                                allowed = (
                                    INCOME_CATEGORIES
                                    if txn_type == "Income"
                                    else CATEGORIES
                                )

                                if category not in allowed:
                                    category = category_guess(merchant)

                            extracted_records.append({
                                "Date": txn_date.strftime("%Y-%m-%d"),
                                "Merchant": merchant,
                                "Description": "Imported financial record",
                                "Category": category,
                                "Amount": amount,
                                "Type": txn_type
                            })

                        except Exception:
                            continue

                    st.session_state.import_preview = extracted_records

            except Exception as error:

                st.error(f"CSV error: {error}")

        elif filename.endswith(".xlsx"):

            try:

                imported = pd.read_excel(
                    io.BytesIO(uploaded.getvalue())
                )

                st.success("Excel file loaded.")

                st.dataframe(
                    imported.head(20),
                    use_container_width=True
                )

                st.caption(
                    "For Excel files, save as CSV if you need custom "
                    "column mapping. The default Excel format should "
                    "use Date, Merchant, Amount, Category and Type."
                )

                if st.button("Process Excel", type="primary"):

                    required = [
                        "Date",
                        "Merchant",
                        "Amount"
                    ]

                    if not all(
                        column in imported.columns
                        for column in required
                    ):

                        st.error(
                            "Excel must contain Date, Merchant and Amount columns. "
                            "Alternatively, save it as CSV to map columns."
                        )

                    else:

                        for _, row in imported.iterrows():

                            try:

                                txn_date = pd.to_datetime(
                                    row["Date"],
                                    errors="coerce"
                                )

                                amount = float(row["Amount"])

                                if pd.isna(txn_date) or amount <= 0:
                                    continue

                                txn_type = str(
                                    row.get("Type", "Expense")
                                ).title()

                                if txn_type not in ["Income", "Expense"]:
                                    txn_type = "Expense"

                                category = str(
                                    row.get(
                                        "Category",
                                        category_guess(row["Merchant"])
                                    )
                                )

                                allowed = (
                                    INCOME_CATEGORIES
                                    if txn_type == "Income"
                                    else CATEGORIES
                                )

                                if category not in allowed:
                                    category = category_guess(row["Merchant"])

                                extracted_records.append({
                                    "Date": txn_date.strftime("%Y-%m-%d"),
                                    "Merchant": str(row["Merchant"]),
                                    "Description": str(
                                        row.get("Description", "")
                                    ),
                                    "Category": category,
                                    "Amount": amount,
                                    "Type": txn_type
                                })

                            except Exception:
                                continue

                        st.session_state.import_preview = extracted_records

            except Exception as error:

                st.error(f"Excel error: {error}")

        else:

            try:

                with st.spinner("Extracting document information..."):

                    if filename.endswith(".pdf"):

                        document_text = extract_pdf_text(
                            uploaded.getvalue()
                        )

                    else:

                        document_text = extract_image_text(
                            uploaded.getvalue()
                        )

                st.subheader("Extracted document text")

                st.text_area(
                    "Review extracted information",
                    document_text[:12000],
                    height=200
                )

                if st.button(
                    "Use AI to identify transactions",
                    type="primary"
                ):

                    with st.spinner("Groq is analysing your document..."):

                        ai_records = ai_extract_transactions(
                            document_text
                        )

                        validated = validate_ai_transactions(
                            ai_records
                        )

                        st.session_state.import_preview = validated

            except Exception as error:

                st.error(
                    f"Document extraction failed: {error}"
                )

    # REVIEW AND APPROVE IMPORT

    if "import_preview" in st.session_state:

        records = st.session_state.import_preview

        st.divider()

        st.subheader("Review transactions before importing")

        st.caption(
            "You can correct dates, merchants, categories and amounts."
        )

        if records:

            preview = pd.DataFrame(records)

            edited = st.data_editor(
                preview,
                num_rows="dynamic",
                use_container_width=True,
                key="import_editor"
            )

            if st.button(
                "Confirm and import transactions",
                type="primary"
            ):

                imported_count = 0
                duplicate_count = 0
                skipped_count = 0

                for _, row in edited.iterrows():

                    try:

                        txn_date = pd.to_datetime(
                            row["Date"],
                            errors="coerce"
                        )

                        amount = float(row["Amount"])

                        if pd.isna(txn_date) or amount <= 0:
                            skipped_count += 1
                            continue

                        txn_type = str(row["Type"])

                        if txn_type not in ["Income", "Expense"]:
                            skipped_count += 1
                            continue

                        category = str(row["Category"])

                        allowed = (
                            INCOME_CATEGORIES
                            if txn_type == "Income"
                            else CATEGORIES
                        )

                        if category not in allowed:
                            category = "Other"

                        success = add_transaction(
                            txn_date.date(),
                            str(row["Merchant"]),
                            str(row["Description"]),
                            category,
                            amount,
                            txn_type,
                            "Everyday",
                            "File Import",
                            "File Import"
                        )

                        if success:
                            imported_count += 1
                        else:
                            duplicate_count += 1

                    except Exception:
                        skipped_count += 1

                st.session_state.pop(
                    "import_preview",
                    None
                )

                st.success(
                    f"Imported: {imported_count} transactions."
                )

                st.info(
                    f"Duplicates skipped: {duplicate_count}. "
                    f"Invalid records skipped: {skipped_count}."
                )

                st.rerun()

        else:

            st.warning(
                "No valid transactions were extracted."
            )


# ============================================================
# 14. RECEIPT SCANNER
# ============================================================

elif page == "Receipt Scanner":

    heading(
        "SMART INPUT / RECEIPT SCANNER",
        "Scan your receipts",
        "Upload shopping receipts, invoices and bills."
    )

    st.info(
        "Supported formats: JPG, JPEG, PNG and PDF. "
        "You must review all extracted figures before saving."
    )

    uploaded = st.file_uploader(
        "Upload receipt",
        type=["jpg", "jpeg", "png", "pdf"]
    )

    if uploaded:

        file_bytes = uploaded.getvalue()

        if uploaded.name.lower().endswith(".pdf"):

            try:

                extracted_text = extract_pdf_text(file_bytes)

            except Exception as error:

                st.error(str(error))
                extracted_text = ""

        else:

            try:

                image = Image.open(
                    io.BytesIO(file_bytes)
                )

                st.image(
                    image,
                    width=400
                )

                extracted_text = extract_image_text(file_bytes)

            except Exception as error:

                st.error(str(error))
                extracted_text = ""

        if extracted_text:

            st.subheader("Extracted text")

            with st.expander("View OCR results"):

                st.text(extracted_text[:10000])

            if st.button(
                "Analyse receipt using AI",
                type="primary"
            ):

                with st.spinner("Analysing receipt..."):

                    records = ai_extract_transactions(
                        extracted_text
                    )

                    validated = validate_ai_transactions(
                        records
                    )

                    st.session_state.receipt_preview = validated

        if "receipt_preview" in st.session_state:

            st.subheader("Verify receipt information")

            receipt_data = st.session_state.receipt_preview

            if receipt_data:

                edited = st.data_editor(
                    pd.DataFrame(receipt_data),
                    num_rows="dynamic",
                    use_container_width=True,
                    key="receipt_editor"
                )

                if st.button("Save receipt transactions"):

                    count = 0
                    duplicates = 0

                    for _, row in edited.iterrows():

                        try:

                            txn_date = pd.to_datetime(
                                row["Date"],
                                errors="coerce"
                            )

                            amount = float(row["Amount"])

                            if pd.isna(txn_date) or amount <= 0:
                                continue

                            category = str(row["Category"])

                            if category not in CATEGORIES:
                                category = "Other"

                            result = add_transaction(
                                txn_date.date(),
                                str(row["Merchant"]),
                                str(row["Description"]),
                                category,
                                amount,
                                "Expense",
                                "Everyday",
                                "Receipt",
                                "Receipt OCR"
                            )

                            if result:
                                count += 1
                            else:
                                duplicates += 1

                        except Exception:
                            continue

                    st.session_state.pop(
                        "receipt_preview",
                        None
                    )

                    st.success(
                        f"{count} receipt transactions saved. "
                        f"{duplicates} duplicates skipped."
                    )

                    st.rerun()

            else:

                st.warning(
                    "No transaction information was identified."
                )


# ============================================================
# 15. BUDGETS
# ============================================================

elif page == "Budgets":

    heading(
        "FINANCIAL PLANNING",
        "Budgets",
        "Set financial limits and monitor spending."
    )

    with st.form("monthly_budget_form"):

        new_budget = st.number_input(
            "Monthly budget (PKR)",
            min_value=1000.0,
            value=float(monthly_budget),
            step=1000.0
        )

        if st.form_submit_button(
            "Save monthly budget",
            type="primary"
        ):

            save_setting(
                "monthly_budget",
                new_budget
            )

            st.success("Monthly budget updated.")
            st.rerun()

    st.subheader("Monthly budget progress")

    a, b, c = st.columns(3)

    a.metric(
        "Budget",
        money(monthly_budget)
    )

    b.metric(
        "Spent",
        money(total_expenses)
    )

    c.metric(
        "Remaining",
        money(remaining_budget)
    )

    st.progress(budget_progress)

    if predicted_expenses > monthly_budget:

        st.error(
            f"Predicted overspending: "
            f"{money(predicted_expenses-monthly_budget)}."
        )

    st.divider()

    st.subheader("Category budgets")

    category_budgets = load_table("budgets")

    if not category_budgets.empty:

        for _, row in category_budgets.iterrows():

            actual = float(
                expenses[
                    expenses.category == row.category
                ].amount.sum()
            ) if not expenses.empty else 0

            progress = (
                min(actual / row.amount, 1)
                if row.amount > 0 else 0
            )

            st.write(
                f"**{row.category}** · "
                f"{money(actual)} / {money(row.amount)}"
            )

            st.progress(progress)

    with st.form("category_budget_form"):

        category = st.selectbox(
            "Select category",
            CATEGORIES
        )

        limit = st.number_input(
            "Category spending limit",
            min_value=100.0,
            value=5000.0
        )

        if st.form_submit_button("Save category budget"):

            conn.execute("""
                INSERT OR REPLACE INTO budgets(category,amount)
                VALUES(?,?)
            """, (category, limit))

            conn.commit()
            st.rerun()


# ============================================================
# 16. SAVINGS GOALS
# ============================================================

elif page == "Savings Goals":

    heading(
        "FINANCIAL PLANNING",
        "Savings goals",
        "Set targets and monitor your progress."
    )

    if not goals.empty:

        columns = st.columns(3)

        for index, (_, goal) in enumerate(goals.iterrows()):

            progress = min(
                float(goal.saved) /
                max(float(goal.target), 1),
                1
            )

            with columns[index % 3]:

                st.markdown(f"""
                <div class="ss-card">
                <div style="font-size:24px">🎯</div>
                <b>{goal['name']}</b>
                <div style="font-size:25px;font-weight:800">
                {progress:.0%}
                </div>
                <div class="ss-sub">
                {money(goal.saved)} of {money(goal.target)}
                </div>
                </div>
                """, unsafe_allow_html=True)

                st.progress(progress)

    with st.form("new_savings_goal"):

        st.subheader("Create a savings goal")

        name = st.text_input(
            "Goal name",
            placeholder="Emergency Fund"
        )

        a, b = st.columns(2)

        target = a.number_input(
            "Target amount (PKR)",
            min_value=100.0,
            value=50000.0
        )

        saved = b.number_input(
            "Already saved",
            min_value=0.0,
            value=0.0
        )

        due = st.date_input(
            "Target date",
            TODAY + timedelta(days=180)
        )

        if st.form_submit_button("Create goal"):

            conn.execute("""
                INSERT INTO goals(name,target,saved,due_date)
                VALUES(?,?,?,?)
            """, (
                name or "Savings goal",
                target,
                saved,
                str(due)
            ))

            conn.commit()
            st.rerun()

    if not goals.empty:

        with st.expander("Update or delete savings goal"):

            goal_id = st.selectbox(
                "Choose goal",
                goals.id.tolist(),
                format_func=lambda x:
                goals[goals.id == x].iloc[0]["name"]
            )

            selected = goals[
                goals.id == goal_id
            ].iloc[0]

            updated_saved = st.number_input(
                "Updated saved amount",
                min_value=0.0,
                value=float(selected.saved)
            )

            a, b = st.columns(2)

            if a.button("Update savings"):

                conn.execute(
                    "UPDATE goals SET saved=? WHERE id=?",
                    (updated_saved, int(goal_id))
                )

                conn.commit()
                st.rerun()

            if b.button("Delete goal"):

                conn.execute(
                    "DELETE FROM goals WHERE id=?",
                    (int(goal_id),)
                )

                conn.commit()
                st.rerun()


# ============================================================
# 17. BILLS AND PAYMENTS
# ============================================================

elif page == "Bills & Payments":

    heading(
        "FINANCIAL PLANNING",
        "Bills & payments",
        "Manage upcoming payments and financial commitments."
    )

    a, b = st.columns(2)

    a.metric(
        "Upcoming payments",
        len(unpaid_bills)
    )

    b.metric(
        "Total due",
        money(total_due)
    )

    if not bills.empty:

        st.dataframe(
            bills,
            use_container_width=True,
            hide_index=True
        )

        with st.expander("Manage payment"):

            bill_id = st.selectbox(
                "Select payment",
                bills.id.tolist(),
                format_func=lambda x:
                bills[bills.id == x].iloc[0]["name"]
            )

            a, b = st.columns(2)

            if a.button("Mark as paid"):

                conn.execute(
                    "UPDATE bills SET status='Paid' WHERE id=?",
                    (int(bill_id),)
                )

                conn.commit()
                st.rerun()

            if b.button("Delete payment"):

                conn.execute(
                    "DELETE FROM bills WHERE id=?",
                    (int(bill_id),)
                )

                conn.commit()
                st.rerun()

    with st.form("add_bill"):

        st.subheader("Add upcoming payment")

        name = st.text_input("Payment name")

        a, b = st.columns(2)

        amount = a.number_input(
            "Amount (PKR)",
            min_value=1.0,
            value=2000.0
        )

        due = b.date_input(
            "Due date",
            TODAY + timedelta(days=7)
        )

        category = st.selectbox(
            "Category",
            [
                "Housing",
                "Bills & Utilities",
                "Subscriptions",
                "Other"
            ]
        )

        if st.form_submit_button("Add payment"):

            conn.execute("""
                INSERT INTO bills(name,amount,due_date,category)
                VALUES(?,?,?,?)
            """, (
                name or "Payment",
                amount,
                str(due),
                category
            ))

            conn.commit()
            st.rerun()


# ============================================================
# 18. REPORTS AND ANALYTICS
# ============================================================

elif page == "Reports":

    heading(
        "ANALYTICS / REPORTS",
        "Financial reports",
        "Explore your spending habits through interactive charts."
    )

    if df.empty:

        st.info("Add financial transactions to generate reports.")

    else:

        exp = df[
            df.txn_type == "Expense"
        ].copy()

        if not exp.empty:

            left, right = st.columns(2)

            with left:

                st.subheader("Category distribution")

                category_data = (
                    exp.groupby("category", as_index=False)
                    .amount.sum()
                )

                fig = px.pie(
                    category_data,
                    names="category",
                    values="amount",
                    hole=0.55
                )

                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color=TEXT
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with right:

                st.subheader("Monthly expenditure")

                exp["month"] = (
                    exp.txn_date.dt.to_period("M").astype(str)
                )

                monthly = (
                    exp.groupby("month", as_index=False)
                    .amount.sum()
                )

                fig = px.line(
                    monthly,
                    x="month",
                    y="amount",
                    markers=True
                )

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True
                )

            st.subheader("Spending category analysis")

            st.dataframe(
                category_data.sort_values(
                    "amount",
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )

            flexible_categories = [
                "Shopping",
                "Food & Dining",
                "Entertainment",
                "Subscriptions",
                "Travel",
                "Lifestyle"
            ]

            flexible_total = float(
                exp[
                    exp.category.isin(flexible_categories)
                ].amount.sum()
            )

            st.metric(
                "Flexible category spending",
                money(flexible_total)
            )

            st.caption(
                "Flexible spending is not automatically unnecessary. "
                "Its importance depends on personal priorities."
            )

            st.download_button(
                "Download full financial report",
                df.to_csv(index=False).encode("utf-8"),
                "spendsense_financial_report.csv",
                "text/csv"
            )


# ============================================================
# 19. AI MONEY COACH + RAG
# ============================================================

elif page == "AI Money Coach":

    heading(
        "SPENDSENSE INTELLIGENCE",
        "Your AI Money Coach",
        "Ask questions about your finances and retrieve relevant financial knowledge."
    )

    st.markdown("### What would you like to know?")

    suggestions = [
        "How can I reduce my monthly spending?",
        "How should I build an emergency fund?",
        "Explain the 50/30/20 budgeting method.",
        "How can I save Rs. 5,000 every month?"
    ]

    for i in range(0, len(suggestions), 2):

        a, b = st.columns(2)

        if a.button(
            suggestions[i],
            use_container_width=True
        ):

            st.session_state.coach_question = suggestions[i]

        if b.button(
            suggestions[i+1],
            use_container_width=True
        ):

            st.session_state.coach_question = suggestions[i+1]

    question = st.text_area(
        "Ask SpendSense",
        value=st.session_state.get(
            "coach_question", ""
        ),
        placeholder="How can I improve my financial habits?"
    )

    if st.button(
        "Analyse my finances",
        type="primary"
    ):

        if not question.strip():

            st.warning("Enter a question first.")

        elif not get_api_key():

            st.error(
                "Groq API key is missing. Configure GROQ_API_KEY "
                "in Streamlit Secrets."
            )

        else:

            # Retrieve relevant knowledge.
            context, sources = build_rag_context(
                question,
                top_k=4
            )

            # Summarise actual financial records.
            category_summary = {}

            if not expenses.empty:

                category_summary = (
                    expenses.groupby("category")
                    .amount.sum()
                    .to_dict()
                )

            financial_data = f"""
            USER FINANCIAL INFORMATION

            Monthly income: PKR {total_income}
            Monthly expenses: PKR {total_expenses}
            Monthly budget: PKR {monthly_budget}
            Remaining budget: PKR {remaining_budget}
            Projected monthly expenditure: PKR {predicted_expenses}
            Net savings this month: PKR {net_saved}

            Category spending:
            {category_summary}
            """

            prompt = f"""
            USER QUESTION:

            {question}

            USER FINANCIAL DATA:

            {financial_data}

            RETRIEVED FINANCIAL KNOWLEDGE:

            {context}

            INSTRUCTIONS:

            1. Answer the user's question clearly.
            2. Use their actual financial data when relevant.
            3. Use retrieved knowledge to support general financial guidance.
            4. Do not invent financial information.
            5. Distinguish general educational advice from personal observations.
            6. Give three practical recommendations when appropriate.
            7. Explain uncertainty when data is insufficient.
            8. Do not treat all discretionary purchases as unnecessary.
            9. Do not provide guaranteed investment returns.
            """

            with st.spinner(
                "Retrieving financial knowledge and analysing your finances..."
            ):

                answer = groq_chat(
                    prompt,
                    system_prompt="""
                    You are SpendSense AI Financial Intelligence.

                    You have access to:
                    - User-provided financial transaction summaries.
                    - Retrieved financial educational documents.

                    Use retrieved documents as reference material.
                    Never invent facts, balances or sources.
                    Explain your reasoning in simple language.
                    Give responsible financial education.
                    """
                )

            if answer and not answer.startswith("AI_ERROR:"):

                st.markdown(
                    "### Your personalised financial analysis"
                )

                st.markdown(answer)

                st.divider()

                st.markdown("**Retrieved knowledge sources**")

                if sources:

                    for source in sources:

                        st.markdown(
                            f"- {source['source']} "
                            f"(relevance: {source['score']:.2f})"
                        )

                        with st.expander("View retrieved passage"):

                            st.write(source["text"])

                else:

                    st.caption(
                        "No matching knowledge passages were retrieved. "
                        "The assistant answered using the available financial data "
                        "and its general language-model knowledge."
                    )

            else:

                st.error(
                    answer or "The AI service did not return a response."
                )

    st.divider()

    st.caption(
        "RAG retrieves financial educational information from the "
        "knowledge_base directory. The AI also receives your current "
        "financial summary. Recommendations are educational, not "
        "professional financial advice."
    )


# ============================================================
# 20. SETTINGS
# ============================================================

elif page == "Settings":

    heading(
        "PREFERENCES / SETTINGS",
        "Settings",
        "Manage your financial workspace and preferences."
    )

    st.subheader("Monthly budget")

    with st.form("settings_budget"):

        value = st.number_input(
            "Monthly budget (PKR)",
            min_value=1000.0,
            value=float(monthly_budget)
        )

        if st.form_submit_button("Save budget"):

            save_setting(
                "monthly_budget",
                value
            )

            st.success("Budget updated.")
            st.rerun()

    st.divider()

    st.subheader("AI configuration")

    if get_api_key():

        st.success("Groq API key detected.")

    else:

        st.warning("Groq API key is not configured.")

    st.code(
        'GROQ_API_KEY = "your_groq_api_key"',
        language="toml"
    )

    st.caption(
        "Add this to Streamlit Community Cloud Secrets. "
        "Never upload your API key to GitHub."
    )

    st.divider()

    st.subheader("Financial database")

    st.write(f"Transactions: {len(df)}")
    st.write(f"Savings goals: {len(goals)}")
    st.write(f"Payments: {len(bills)}")

    st.warning(
        "This prototype uses local SQLite storage. "
        "Its data may not persist reliably across cloud redeployments."
    )

    if st.button("Delete all financial data"):

        st.session_state.confirm_delete = True

    if st.session_state.get("confirm_delete"):

        st.error(
            "This will permanently delete transactions, "
            "goals, bills and category budgets."
        )

        a, b = st.columns(2)

        if a.button("Confirm deletion"):

            for table in [
                "transactions",
                "goals",
                "bills",
                "budgets"
            ]:

                conn.execute(
                    f"DELETE FROM {table}"
                )

            conn.commit()

            st.session_state.confirm_delete = False

            st.rerun()

        if b.button("Cancel"):

            st.session_state.confirm_delete = False
            st.rerun()

    st.divider()

    st.subheader("Privacy and limitations")

    st.markdown("""
    - No live bank integration.
    - No multi-user authentication.
    - SQLite is used for prototype storage.
    - OCR may produce extraction mistakes.
    - AI document extraction must be verified.
    - Duplicate detection uses transaction date, merchant,
      amount and transaction type.
    - Financial forecasts are estimates.
    - Avoid uploading passwords, PINs or full card credentials.
    """)


# ============================================================
# 21. FOOTER
# ============================================================

st.divider()

st.markdown(f"""
<div style="text-align:center;color:{MUTED};font-size:11px">
    <b>SpendSense</b> · AI Financial Intelligence
    <br>
    Built for smarter financial decisions.
    <br>
    Hackathon Prototype · PKR
</div>
""", unsafe_allow_html=True)
