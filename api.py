import base64
import csv
import hashlib
import hmac
import io
import json
import os
import secrets
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, Optional
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

try:
    import psycopg
    from psycopg.rows import dict_row
    HAS_PSYCOPG = True
except Exception:
    psycopg = None
    dict_row = None
    HAS_PSYCOPG = False

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
USE_POSTGRES = bool(DATABASE_URL and HAS_PSYCOPG)

AUTH_SECRET = os.getenv("AUTH_SECRET", "change-this-secret-in-production-v13").strip()
ANDROID_PACKAGE_NAME = os.getenv("ANDROID_PACKAGE_NAME", "com.smartmeal.predictor").strip()
ANDROID_SHA256_FINGERPRINT = os.getenv(
    "ANDROID_SHA256_FINGERPRINT",
    "00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF",
).strip()

DEFAULT_SQLITE_PATH = Path(__file__).resolve().parent / "meals_predictor.db"
DB_PATH = Path(os.getenv("SQLITE_PATH", str(DEFAULT_SQLITE_PATH))).resolve()

DAYS = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
DAY_NAMES_AR = {
    "Saturday": "السبت",
    "Sunday": "الأحد",
    "Monday": "الاثنين",
    "Tuesday": "الثلاثاء",
    "Wednesday": "الأربعاء",
    "Thursday": "الخميس",
    "Friday": "الجمعة",
}
ROLE_LABELS_AR = {
    "owner": "مدير النظام / المالك",
    "operator": "مشرف المطعم",
    "coordinator": "منسق الفائض",
    "auditor": "محاسب / مدقق",
}
FEATURE_COLS = [
    "day_of_week",
    "is_holiday",
    "has_event",
    "prev_customers",
    "is_rainy",
    "temperature_c",
]

IRAQ_GOVERNORATES = [
    {"name": "كركوك", "lat": 35.4681, "lon": 44.3922},
    {"name": "بغداد", "lat": 33.3152, "lon": 44.3661},
    {"name": "أربيل", "lat": 36.1911, "lon": 44.0092},
    {"name": "البصرة", "lat": 30.5085, "lon": 47.7804},
    {"name": "نينوى (الموصل)", "lat": 36.3400, "lon": 43.1186},
    {"name": "النجف", "lat": 32.0000, "lon": 44.3358},
    {"name": "كربلاء", "lat": 32.6160, "lon": 44.0249},
    {"name": "السليمانية", "lat": 35.5558, "lon": 45.4357},
    {"name": "دهوك", "lat": 36.8671, "lon": 42.9489},
    {"name": "الأنبار (الرمادي)", "lat": 33.4262, "lon": 43.2957},
    {"name": "بابل (الحلة)", "lat": 32.4637, "lon": 44.4196},
    {"name": "ديالى (بعقوبة)", "lat": 33.7540, "lon": 44.6052},
    {"name": "ذي قار (الناصرية)", "lat": 31.0437, "lon": 46.2573},
    {"name": "صلاح الدين (تكريت)", "lat": 34.6125, "lon": 43.6793},
    {"name": "واسط (الكوت)", "lat": 32.5128, "lon": 45.8182},
    {"name": "المثنى (السماوة)", "lat": 31.3320, "lon": 45.2944},
    {"name": "القادسية (الديوانية)", "lat": 31.9922, "lon": 44.9255},
    {"name": "ميسان (العمارة)", "lat": 31.8356, "lon": 47.1448},
]

DEFAULT_DISHES = [
    {
        "name": "قوزي / وجبة رز ودجاج",
        "portions_per_customer": 0.75,
        "selling_price": 6000.0,
        "recipe": [
            {"ingredient": "رز", "qty_per_portion": 0.16, "unit": "كغم", "unit_cost": 1500.0, "stock_qty": 60.0, "min_stock_qty": 15.0},
            {"ingredient": "دجاج", "qty_per_portion": 0.15, "unit": "كغم", "unit_cost": 4500.0, "stock_qty": 45.0, "min_stock_qty": 12.0},
            {"ingredient": "زيت", "qty_per_portion": 0.02, "unit": "لتر", "unit_cost": 2200.0, "stock_qty": 20.0, "min_stock_qty": 5.0},
        ],
    },
    {
        "name": "وجبة لحم / تشريب",
        "portions_per_customer": 0.35,
        "selling_price": 10000.0,
        "recipe": [
            {"ingredient": "لحم", "qty_per_portion": 0.16, "unit": "كغم", "unit_cost": 14000.0, "stock_qty": 25.0, "min_stock_qty": 8.0},
            {"ingredient": "رز", "qty_per_portion": 0.12, "unit": "كغم", "unit_cost": 1500.0, "stock_qty": 60.0, "min_stock_qty": 15.0},
            {"ingredient": "خبز", "qty_per_portion": 1.0, "unit": "قطعة", "unit_cost": 250.0, "stock_qty": 150.0, "min_stock_qty": 30.0},
        ],
    },
]

PLAN_LIMITS = {
    "trial": {"label": "تجربة مجانية (14 يوماً)", "max_dishes": 10, "max_staff": 2, "monthly_price_iqd": 0, "monthly_price": 0},
    "basic_lite": {"label": "الباقة الأساسية", "max_dishes": 25, "max_staff": 5, "monthly_price_iqd": 25000, "monthly_price": 19},
    "branches_pack": {"label": "باقة الفروع (حتى 5 فروع)", "max_dishes": 80, "max_staff": 20, "monthly_price_iqd": 60000, "monthly_price": 45},
    "pro": {"label": "باقة المؤسسات الكبرى", "max_dishes": 300, "max_staff": 100, "monthly_price_iqd": 120000, "monthly_price": 90},
}

SETUP_PACKAGE_FEE_IQD = 50000

DEFAULT_INGREDIENT_PRICES = {
    "رز": 1500.0,
    "تمن": 1500.0,
    "rice": 1500.0,
    "دجاج": 4500.0,
    "chicken": 4500.0,
    "لحم": 14000.0,
    "meat": 14000.0,
    "beef": 14000.0,
    "خبز": 250.0,
    "صمون": 250.0,
    "خضار": 1200.0,
    "صلصة": 1800.0,
    "زيت": 2200.0,
}

app = FastAPI(title="Smart Meal Predictor — Production v13.4")


class DBAdapter:
    def __init__(self, conn, is_pg: bool):
        self.conn = conn
        self.is_pg = is_pg

    def _sql(self, query: str) -> str:
        return query.replace("?", "%s") if self.is_pg else query

    def execute(self, query: str, params: tuple = ()):
        sql = self._sql(query)
        if self.is_pg:
            cur = self.conn.cursor(row_factory=dict_row)
            cur.execute(sql, params)
            return cur
        self.conn.row_factory = sqlite3.Row
        return self.conn.execute(sql, params)

    def insert_returning_id(self, query: str, params: tuple = ()) -> int:
        if self.is_pg:
            sql = self._sql(query.rstrip().rstrip(";")) + " RETURNING id"
            cur = self.conn.cursor(row_factory=dict_row)
            cur.execute(sql, params)
            row = cur.fetchone()
            return int(row["id"])
        self.conn.row_factory = sqlite3.Row
        cur = self.conn.execute(self._sql(query), params)
        return int(cur.lastrowid or 0)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.conn.commit()
        else:
            self.conn.rollback()
        self.conn.close()


def get_db() -> DBAdapter:
    if USE_POSTGRES:
        conn = psycopg.connect(DATABASE_URL)
        return DBAdapter(conn, is_pg=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    return DBAdapter(conn, is_pg=False)


def hash_secret(raw_secret: Optional[str]) -> str:
    clean = str(raw_secret or "").strip()
    if not clean:
        return ""
    salt = secrets.token_hex(8)
    digest = hashlib.pbkdf2_hmac("sha256", clean.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return f"pbkdf2${salt}${digest}"


def verify_secret_against_stored(stored_val: Optional[str], provided_val: Optional[str]) -> bool:
    stored = str(stored_val or "").strip()
    if not stored:
        return True
    provided = str(provided_val or "").strip()
    if not provided:
        return False
    if stored.startswith("pbkdf2$"):
        parts = stored.split("$", 2)
        if len(parts) != 3:
            return False
        _, salt, expected_hex = parts
        calc_hex = hashlib.pbkdf2_hmac("sha256", provided.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
        return hmac.compare_digest(calc_hex, expected_hex)
    return hmac.compare_digest(stored, provided)


def issue_staff_token(user_id: int, role: str) -> str:
    exp_ts = int((datetime.now() + timedelta(hours=24)).timestamp())
    payload_bytes = json.dumps({"uid": user_id, "role": role, "exp": exp_ts}, separators=(",", ":")).encode("utf-8")
    payload_b64 = base64.urlsafe_b64encode(payload_bytes).decode("ascii")
    sig = hmac.new(AUTH_SECRET.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def parse_staff_token(token: Optional[str]) -> Optional[dict]:
    if not token or "." not in token:
        return None
    parts = token.strip().split(".", 1)
    if len(parts) != 2:
        return None
    payload_b64, sig = parts
    expected_sig = hmac.new(AUTH_SECRET.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return None
    try:
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if int(data.get("exp", 0)) < int(datetime.now().timestamp()):
            return None
        return data
    except Exception:
        return None


def get_current_staff(authorization: Optional[str]) -> Optional[dict]:
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    token = authorization.split(" ", 1)[1].strip()
    claims = parse_staff_token(token)
    if not claims:
        return None
    with get_db() as db:
        row = db.execute(
            "SELECT id, full_name, phone_or_email, role, allowed_restaurant_ids, is_active FROM staff_users WHERE id = ?",
            (int(claims["uid"]),),
        ).fetchone()
    if not row:
        return None
    d = dict(row)
    if not d.get("is_active"):
        return None
    try:
        allowed_ids = json.loads(d.get("allowed_restaurant_ids") or "[]")
    except Exception:
        allowed_ids = []
    d["allowed_restaurant_ids"] = [int(x) for x in allowed_ids]
    d["role_label"] = ROLE_LABELS_AR.get(d["role"], d["role"])
    return d


def require_role_and_restaurant(
    staff: Optional[dict],
    allowed_roles: set[str],
    restaurant_id: int,
    provided_pin: Optional[str] = None,
) -> Optional[dict]:
    if staff is not None:
        role = staff.get("role")
        if role not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail=f"الدور الوظيفي ({staff.get('role_label')}) لا يملك صلاحية تنفيذ هذا الإجراء.",
            )
        allowed_rests = staff.get("allowed_restaurant_ids") or []
        if role != "owner" and allowed_rests and int(restaurant_id) not in allowed_rests:
            raise HTTPException(
                status_code=403,
                detail="هذا الموظف غير مكلّف بإدارة هذا المطعم/الفرع.",
            )
        return staff

    raw_rest = resolve_restaurant_raw(restaurant_id)
    if str(raw_rest.get("pin_code") or "").strip():
        if not verify_secret_against_stored(raw_rest.get("pin_code"), provided_pin):
            raise HTTPException(
                status_code=403,
                detail="رمز الدخول (PIN) الخاص بهذا المطعم غير صحيح أو مطلوب.",
            )
    return None


def write_audit_log(
    restaurant_id: int,
    action: str,
    details: str,
    staff: Optional[dict] = None,
) -> None:
    actor_name = staff["full_name"] if staff else "مستخدم مباشر"
    actor_role = staff["role"] if staff else "guest"
    with get_db() as db:
        db.execute(
            """
            INSERT INTO audit_logs (restaurant_id, actor_name, actor_role, action, details, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                int(restaurant_id),
                actor_name,
                actor_role,
                action,
                details,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )


def infer_default_unit_cost(ingredient_name: str, provided_cost: float) -> float:
    if provided_cost > 0:
        return float(provided_cost)
    key = ingredient_name.strip().lower()
    for k, price in DEFAULT_INGREDIENT_PRICES.items():
        if k in key:
            return float(price)
    return 2500.0


def effective_selling_price(raw_price: float, portion_cost: float) -> float:
    if raw_price > 0:
        return round(float(raw_price), 2)
    return round(float(portion_cost) * 1.75, 2) if portion_cost > 0 else 0.0


def generate_base_dataset(seed: int = 42, n_rows: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    for i in range(n_rows):
        day = DAYS[i % 7]
        is_holiday = 1 if day in ["Friday", "Saturday"] else 0
        has_event = int(rng.choice([0, 1], p=[0.8, 0.2]))
        prev_customers = int(rng.integers(50, 350))
        is_rainy = int(rng.choice([0, 1], p=[0.78, 0.22]))
        temperature_c = round(float(rng.uniform(5.0, 44.0)), 1)

        base = 120
        if day == "Tuesday":
            base -= 16
        elif day == "Thursday":
            base += 10
        if is_holiday:
            base += 32
        if has_event:
            base += 28
        if is_rainy:
            base -= 22

        temp_effect = -0.5 * max(0.0, temperature_c - 28.0)
        trend = 0.65 * (prev_customers - 150)
        noise = float(rng.normal(0, 6))
        customers = int(max(20, round(base + temp_effect + trend + noise)))

        rows.append({
            "day_of_week": day,
            "is_holiday": is_holiday,
            "has_event": has_event,
            "prev_customers": prev_customers,
            "is_rainy": is_rainy,
            "temperature_c": temperature_c,
            "customers_count": customers,
        })

    return pd.DataFrame(rows)


BASE_DF = generate_base_dataset()
rf_model = RandomForestRegressor(n_estimators=140, random_state=42)
ridge_model = Ridge(alpha=1.0)
feature_columns: list[str] = []
last_training_info: dict = {
    "samples_count": len(BASE_DF),
    "actual_records_used": 0,
    "cv_mae": None,
}


def ensure_columns(db: DBAdapter, table_name: str, columns_spec: list[tuple[str, str]]) -> None:
    if db.is_pg:
        for col_name, col_type in columns_spec:
            db.execute(f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS {col_name} {col_type}")
        return
    pragma_rows = db.execute(f"PRAGMA table_info({table_name})").fetchall()
    existing_cols = {str(r["name"]) for r in pragma_rows}
    for col_name, col_type in columns_spec:
        if col_name not in existing_cols:
            db.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_type}")


def init_db() -> None:
    with get_db() as db:
        if db.is_pg:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS restaurants (
                    id SERIAL PRIMARY KEY,
                    name TEXT NOT NULL,
                    city TEXT NOT NULL DEFAULT 'كركوك',
                    plan TEXT NOT NULL DEFAULT 'trial',
                    billing_cycle TEXT NOT NULL DEFAULT 'monthly',
                    currency TEXT NOT NULL DEFAULT 'د.ع',
                    latitude DOUBLE PRECISION NOT NULL DEFAULT 35.4681,
                    longitude DOUBLE PRECISION NOT NULL DEFAULT 44.3922,
                    pin_code TEXT DEFAULT '',
                    subscription_status TEXT NOT NULL DEFAULT 'trial',
                    subscription_expires_at TEXT DEFAULT '',
                    setup_fee_paid INTEGER NOT NULL DEFAULT 0,
                    referral_code TEXT DEFAULT '',
                    is_active INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id SERIAL PRIMARY KEY,
                    restaurant_id INTEGER NOT NULL DEFAULT 1,
                    log_period TEXT NOT NULL DEFAULT 'daily',
                    created_at TEXT NOT NULL,
                    day_of_week TEXT NOT NULL,
                    is_holiday INTEGER NOT NULL,
                    has_event INTEGER NOT NULL,
                    prev_customers INTEGER NOT NULL,
                    is_rainy INTEGER NOT NULL,
                    temperature_c DOUBLE PRECISION NOT NULL,
                    predicted_customers INTEGER NOT NULL,
                    rice_kg DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    chicken_kg DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    meat_kg DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    suggested_items_json TEXT,
                    estimated_food_cost DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    estimated_revenue DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    predicted_waste_kg DOUBLE PRECISION NOT NULL,
                    predicted_waste_cost DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    action_suggestion TEXT NOT NULL,
                    actual_customers INTEGER,
                    surplus_action TEXT,
                    surplus_kg DOUBLE PRECISION DEFAULT 0.0,
                    surplus_value DOUBLE PRECISION DEFAULT 0.0,
                    discount_percent DOUBLE PRECISION DEFAULT 0.0
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS restaurant_dishes (
                    id SERIAL PRIMARY KEY,
                    restaurant_id INTEGER NOT NULL DEFAULT 1,
                    name TEXT NOT NULL,
                    portions_per_customer DOUBLE PRECISION NOT NULL,
                    selling_price DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    recipe_json TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS staff_users (
                    id SERIAL PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    phone_or_email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'operator',
                    allowed_restaurant_ids TEXT NOT NULL DEFAULT '[]',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id SERIAL PRIMARY KEY,
                    restaurant_id INTEGER NOT NULL DEFAULT 1,
                    actor_name TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS sales_reps (
                    id SERIAL PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    referral_code TEXT NOT NULL UNIQUE,
                    commission_pct DOUBLE PRECISION NOT NULL DEFAULT 15.0,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS stock_reconciliations (
                    id SERIAL PRIMARY KEY,
                    restaurant_id INTEGER NOT NULL DEFAULT 1,
                    ingredient TEXT NOT NULL,
                    unit TEXT NOT NULL DEFAULT 'كغم',
                    theoretical_qty DOUBLE PRECISION NOT NULL,
                    actual_qty DOUBLE PRECISION NOT NULL,
                    variance_qty DOUBLE PRECISION NOT NULL,
                    variance_cost DOUBLE PRECISION NOT NULL,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
        else:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS restaurants (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    city TEXT NOT NULL DEFAULT 'كركوك',
                    plan TEXT NOT NULL DEFAULT 'trial',
                    billing_cycle TEXT NOT NULL DEFAULT 'monthly',
                    currency TEXT NOT NULL DEFAULT 'د.ع',
                    latitude REAL NOT NULL DEFAULT 35.4681,
                    longitude REAL NOT NULL DEFAULT 44.3922,
                    pin_code TEXT DEFAULT '',
                    subscription_status TEXT NOT NULL DEFAULT 'trial',
                    subscription_expires_at TEXT DEFAULT '',
                    setup_fee_paid INTEGER NOT NULL DEFAULT 0,
                    referral_code TEXT DEFAULT '',
                    is_active INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    restaurant_id INTEGER NOT NULL DEFAULT 1,
                    log_period TEXT NOT NULL DEFAULT 'daily',
                    created_at TEXT NOT NULL,
                    day_of_week TEXT NOT NULL,
                    is_holiday INTEGER NOT NULL,
                    has_event INTEGER NOT NULL,
                    prev_customers INTEGER NOT NULL,
                    is_rainy INTEGER NOT NULL,
                    temperature_c REAL NOT NULL,
                    predicted_customers INTEGER NOT NULL,
                    rice_kg REAL NOT NULL DEFAULT 0.0,
                    chicken_kg REAL NOT NULL DEFAULT 0.0,
                    meat_kg REAL NOT NULL DEFAULT 0.0,
                    suggested_items_json TEXT,
                    estimated_food_cost REAL NOT NULL DEFAULT 0.0,
                    estimated_revenue REAL NOT NULL DEFAULT 0.0,
                    predicted_waste_kg REAL NOT NULL,
                    predicted_waste_cost REAL NOT NULL DEFAULT 0.0,
                    action_suggestion TEXT NOT NULL,
                    actual_customers INTEGER,
                    surplus_action TEXT,
                    surplus_kg REAL DEFAULT 0.0,
                    surplus_value REAL DEFAULT 0.0,
                    discount_percent REAL DEFAULT 0.0
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS restaurant_dishes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    restaurant_id INTEGER NOT NULL DEFAULT 1,
                    name TEXT NOT NULL,
                    portions_per_customer REAL NOT NULL,
                    selling_price REAL NOT NULL DEFAULT 0.0,
                    recipe_json TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS staff_users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    phone_or_email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'operator',
                    allowed_restaurant_ids TEXT NOT NULL DEFAULT '[]',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    restaurant_id INTEGER NOT NULL DEFAULT 1,
                    actor_name TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS sales_reps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    referral_code TEXT NOT NULL UNIQUE,
                    commission_pct REAL NOT NULL DEFAULT 15.0,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS stock_reconciliations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    restaurant_id INTEGER NOT NULL DEFAULT 1,
                    ingredient TEXT NOT NULL,
                    unit TEXT NOT NULL DEFAULT 'كغم',
                    theoretical_qty REAL NOT NULL,
                    actual_qty REAL NOT NULL,
                    variance_qty REAL NOT NULL,
                    variance_cost REAL NOT NULL,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )

        ensure_columns(db, "restaurants", [
            ("city", "TEXT NOT NULL DEFAULT 'كركوك'"),
            ("billing_cycle", "TEXT NOT NULL DEFAULT 'monthly'"),
            ("currency", "TEXT NOT NULL DEFAULT 'د.ع'"),
            ("pin_code", "TEXT DEFAULT ''"),
            ("subscription_status", "TEXT NOT NULL DEFAULT 'trial'"),
            ("subscription_expires_at", "TEXT DEFAULT ''"),
            ("setup_fee_paid", "INTEGER NOT NULL DEFAULT 0"),
            ("referral_code", "TEXT DEFAULT ''"),
            ("is_active", "INTEGER NOT NULL DEFAULT 0"),
        ])
        ensure_columns(db, "prediction_logs", [
            ("restaurant_id", "INTEGER NOT NULL DEFAULT 1"),
            ("log_period", "TEXT NOT NULL DEFAULT 'daily'"),
            ("rice_kg", "REAL NOT NULL DEFAULT 0.0"),
            ("chicken_kg", "REAL NOT NULL DEFAULT 0.0"),
            ("meat_kg", "REAL NOT NULL DEFAULT 0.0"),
            ("suggested_items_json", "TEXT"),
            ("estimated_food_cost", "REAL NOT NULL DEFAULT 0.0"),
            ("estimated_revenue", "REAL NOT NULL DEFAULT 0.0"),
            ("predicted_waste_cost", "REAL NOT NULL DEFAULT 0.0"),
            ("actual_customers", "INTEGER"),
            ("surplus_action", "TEXT"),
            ("surplus_kg", "REAL DEFAULT 0.0"),
            ("surplus_value", "REAL DEFAULT 0.0"),
            ("discount_percent", "REAL DEFAULT 0.0"),
        ])
        ensure_columns(db, "restaurant_dishes", [
            ("restaurant_id", "INTEGER NOT NULL DEFAULT 1"),
            ("selling_price", "REAL NOT NULL DEFAULT 0.0"),
        ])
        ensure_columns(db, "audit_logs", [
            ("restaurant_id", "INTEGER NOT NULL DEFAULT 1"),
            ("actor_name", "TEXT NOT NULL DEFAULT 'مستخدم مباشر'"),
            ("actor_role", "TEXT NOT NULL DEFAULT 'guest'"),
            ("action", "TEXT NOT NULL DEFAULT ''"),
            ("details", "TEXT NOT NULL DEFAULT ''"),
            ("created_at", "TEXT NOT NULL DEFAULT ''"),
        ])

        existing_rest = db.execute("SELECT COUNT(*) AS cnt FROM restaurants").fetchone()
        cnt_val = existing_rest["cnt"] if db.is_pg else existing_rest[0]
        now_iso = datetime.now().isoformat(timespec="seconds")
        trial_expiry = (datetime.now() + timedelta(days=14)).isoformat(timespec="seconds")

        if cnt_val == 0:
            db.execute(
                """
                INSERT INTO restaurants (
                    name, city, plan, billing_cycle, currency, latitude, longitude, pin_code,
                    subscription_status, subscription_expires_at, setup_fee_paid, referral_code, is_active, created_at
                )
                VALUES (?, 'كركوك', ?, 'monthly', ?, ?, ?, '', 'trial', ?, 0, '', 1, ?)
                """,
                ("مطعم كركوك النموذجي", "trial", "د.ع", 35.4681, 44.3922, trial_expiry, now_iso),
            )

        first_r = db.execute("SELECT id FROM restaurants ORDER BY id ASC LIMIT 1").fetchone()
        default_rest_id = first_r["id"] if db.is_pg else first_r[0]

        existing_dishes_row = db.execute(
            "SELECT COUNT(*) AS cnt FROM restaurant_dishes WHERE restaurant_id = ?",
            (default_rest_id,),
        ).fetchone()
        existing_dishes = existing_dishes_row["cnt"] if db.is_pg else existing_dishes_row[0]
        if existing_dishes == 0:
            for d in DEFAULT_DISHES:
                db.execute(
                    """
                    INSERT INTO restaurant_dishes (restaurant_id, name, portions_per_customer, selling_price, recipe_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        default_rest_id,
                        d["name"],
                        d["portions_per_customer"],
                        float(d.get("selling_price", 0.0)),
                        json.dumps(d["recipe"], ensure_ascii=False),
                    ),
                )

        staff_cnt_row = db.execute("SELECT COUNT(*) AS cnt FROM staff_users").fetchone()
        staff_cnt = staff_cnt_row["cnt"] if db.is_pg else staff_cnt_row[0]
        if staff_cnt == 0:
            db.execute(
                """
                INSERT INTO staff_users (full_name, phone_or_email, password_hash, role, allowed_restaurant_ids, is_active, created_at)
                VALUES (?, ?, ?, 'owner', ?, 1, ?)
                """,
                (
                    "مدير النظام",
                    "owner@mealpredictor.local",
                    hash_secret("owner123"),
                    json.dumps([int(default_rest_id)]),
                    now_iso,
                ),
            )

        rep_cnt_row = db.execute("SELECT COUNT(*) AS cnt FROM sales_reps").fetchone()
        rep_cnt = rep_cnt_row["cnt"] if db.is_pg else rep_cnt_row[0]
        if rep_cnt == 0:
            db.execute(
                """
                INSERT INTO sales_reps (full_name, referral_code, commission_pct, is_active, created_at)
                VALUES (?, ?, 15.0, 1, ?)
                """,
                ("مندوب الميدان الأول", "SALES15", now_iso),
            )


def enrich_restaurant_pricing(d: dict) -> dict:
    plan_meta = PLAN_LIMITS.get(d.get("plan") or "basic_lite", PLAN_LIMITS["basic_lite"])
    cycle = str(d.get("billing_cycle") or "monthly")
    monthly_iqd = int(plan_meta["monthly_price_iqd"])
    monthly_usd = int(plan_meta["monthly_price"])
    setup_fee = SETUP_PACKAGE_FEE_IQD if not d.get("setup_fee_paid") and d.get("plan") != "trial" else 0
    if cycle == "annual":
        charged_iqd = monthly_iqd * 10 + setup_fee
        charged_usd = monthly_usd * 10
        savings_iqd = monthly_iqd * 2
        savings_usd = monthly_usd * 2
        cycle_label = "سنوي (شهرين مجاناً)"
    else:
        charged_iqd = monthly_iqd + setup_fee
        charged_usd = monthly_usd
        savings_iqd = 0
        savings_usd = 0
        cycle_label = "شهري"

    d["city"] = d.get("city") or "كركوك"
    d["billing_cycle"] = cycle
    d["billing_cycle_label"] = cycle_label
    d["plan_label"] = plan_meta["label"]
    d["max_dishes"] = plan_meta["max_dishes"]
    d["max_staff"] = plan_meta["max_staff"]
    d["monthly_price_iqd"] = monthly_iqd
    d["monthly_price_usd"] = monthly_usd
    d["setup_fee_iqd"] = setup_fee
    d["charged_price_iqd"] = charged_iqd
    d["charged_price_usd"] = charged_usd
    d["annual_savings_iqd"] = savings_iqd
    d["annual_savings_usd"] = savings_usd
    return d


def is_subscription_expired_by_date(expires_at_str: Optional[str], status_str: Optional[str]) -> bool:
    if str(status_str or "").lower() == "expired":
        return True
    clean = str(expires_at_str or "").strip()
    if not clean:
        return False
    try:
        dt = datetime.fromisoformat(clean)
        return dt < datetime.now()
    except Exception:
        return False


def sanitize_restaurant_public(r: dict) -> dict:
    d = dict(r)
    pin = str(d.pop("pin_code", "") or "")
    d["pin_protected"] = bool(pin)
    expired = is_subscription_expired_by_date(d.get("subscription_expires_at"), d.get("subscription_status"))
    status = "expired" if expired else str(d.get("subscription_status") or "trial")
    d["subscription_status"] = status
    d["subscription_active"] = status in ("active", "trial")
    return enrich_restaurant_pricing(d)


def get_restaurants_raw() -> list[dict]:
    with get_db() as db:
        rows_db = db.execute("SELECT * FROM restaurants ORDER BY id ASC").fetchall()
    return [enrich_restaurant_pricing(dict(r)) for r in rows_db]


def get_active_restaurant_raw() -> dict:
    restaurants = get_restaurants_raw()
    for r in restaurants:
        if r.get("is_active"):
            return r
    return restaurants[0]


def resolve_restaurant_raw(restaurant_id: Optional[int] = None) -> dict:
    restaurants = get_restaurants_raw()
    if restaurant_id is not None:
        for r in restaurants:
            if int(r["id"]) == int(restaurant_id):
                return r
        raise HTTPException(status_code=404, detail="المطعم المطلوب غير موجود.")
    return get_active_restaurant_raw()


def resolve_restaurant(restaurant_id: Optional[int] = None) -> dict:
    return sanitize_restaurant_public(resolve_restaurant_raw(restaurant_id))


def ensure_subscription_active(restaurant_id: int) -> dict:
    pub = resolve_restaurant(restaurant_id)
    if not pub.get("subscription_active"):
        raise HTTPException(
            status_code=402,
            detail="انتهت فترة الاشتراك لهذا المطعم. يرجى التجديد من تبويب «الفروع والاشتراكات» لمتابعة الحسابات والتقارير.",
        )
    return pub


def get_dishes(restaurant_id: int) -> list[dict]:
    with get_db() as db:
        rows_db = db.execute(
            """
            SELECT id, restaurant_id, name, portions_per_customer, selling_price, recipe_json
            FROM restaurant_dishes
            WHERE restaurant_id = ?
            ORDER BY id ASC
            """,
            (restaurant_id,),
        ).fetchall()
    result = []
    for r in rows_db:
        try:
            recipe = json.loads(r["recipe_json"])
        except Exception:
            recipe = []
        cleaned_recipe = []
        portion_cost = 0.0
        for ing in recipe:
            ing_name = str(ing.get("ingredient", "")).strip()
            qty_per_p = float(ing.get("qty_per_portion", 0.0))
            raw_cost = float(ing.get("unit_cost", 0.0) or 0.0)
            unit_cost = infer_default_unit_cost(ing_name, raw_cost)
            stock_qty = float(ing.get("stock_qty", 50.0) if ing.get("stock_qty") is not None else 50.0)
            min_stock_qty = float(ing.get("min_stock_qty", 10.0) if ing.get("min_stock_qty") is not None else 10.0)
            portion_cost += qty_per_p * unit_cost
            cleaned_recipe.append({
                "ingredient": ing_name,
                "qty_per_portion": qty_per_p,
                "unit": str(ing.get("unit", "كغم")).strip() or "كغم",
                "unit_cost": unit_cost,
                "stock_qty": round(stock_qty, 2),
                "min_stock_qty": round(min_stock_qty, 2),
            })
        raw_selling = float(r["selling_price"] if "selling_price" in r.keys() and r["selling_price"] is not None else 0.0)
        portion_cost = round(portion_cost, 2)
        selling_price = effective_selling_price(raw_selling, portion_cost)
        portion_profit = round(max(0.0, selling_price - portion_cost), 2)
        margin_pct = round((portion_profit / selling_price) * 100.0, 1) if selling_price > 0 else 0.0
        result.append({
            "id": r["id"],
            "restaurant_id": r["restaurant_id"],
            "name": r["name"],
            "portions_per_customer": float(r["portions_per_customer"]),
            "selling_price": selling_price,
            "portion_cost": portion_cost,
            "portion_profit": portion_profit,
            "margin_pct": margin_pct,
            "recipe": cleaned_recipe,
        })
    return result


def deduct_inventory_stock(restaurant_id: int, consumed_map: dict[str, float]) -> None:
    if not consumed_map:
        return
    with get_db() as db:
        rows_db = db.execute(
            "SELECT id, recipe_json FROM restaurant_dishes WHERE restaurant_id = ?",
            (int(restaurant_id),),
        ).fetchall()
        for r in rows_db:
            try:
                recipe = json.loads(r["recipe_json"])
            except Exception:
                recipe = []
            changed = False
            for ing in recipe:
                ing_name = str(ing.get("ingredient", "")).strip()
                unit = str(ing.get("unit", "كغم")).strip() or "كغم"
                key = f"{ing_name}__{unit}"
                if key in consumed_map:
                    curr_stock = float(ing.get("stock_qty", 50.0) or 0.0)
                    new_stock = round(max(0.0, curr_stock - consumed_map[key]), 2)
                    ing["stock_qty"] = new_stock
                    changed = True
            if changed:
                db.execute(
                    "UPDATE restaurant_dishes SET recipe_json = ? WHERE id = ?",
                    (json.dumps(recipe, ensure_ascii=False), int(r["id"])),
                )


def train_model() -> None:
    global rf_model, ridge_model, feature_columns, last_training_info

    with get_db() as db:
        rows_db = db.execute(
            """
            SELECT day_of_week, is_holiday, has_event, prev_customers,
                   is_rainy, temperature_c, actual_customers AS customers_count
            FROM prediction_logs
            WHERE actual_customers IS NOT NULL AND actual_customers > 0
            ORDER BY id ASC
            """
        ).fetchall()
    actual_df = pd.DataFrame([dict(r) for r in rows_db])
    actual_count = len(actual_df)
    combined_df = pd.concat([BASE_DF, actual_df], ignore_index=True) if actual_count > 0 else BASE_DF.copy()

    encoded_X = pd.get_dummies(combined_df[FEATURE_COLS], drop_first=False)
    y = combined_df["customers_count"].astype(float)

    trained_rf = RandomForestRegressor(n_estimators=140, random_state=42).fit(encoded_X, y)
    trained_ridge = Ridge(alpha=2.0).fit(encoded_X, y)

    cv_mae = None
    if len(combined_df) >= 20:
        split_idx = int(len(combined_df) * 0.8)
        X_tr, X_te = encoded_X.iloc[:split_idx], encoded_X.iloc[split_idx:]
        y_tr, y_te = y.iloc[:split_idx], y.iloc[split_idx:]
        eval_rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_tr, y_tr)
        eval_rg = Ridge(alpha=2.0).fit(X_tr, y_tr)
        blend_te = 0.55 * eval_rf.predict(X_te) + 0.45 * eval_rg.predict(X_te)
        cv_mae = round(float(mean_absolute_error(y_te, blend_te)), 2)

    rf_model = trained_rf
    ridge_model = trained_ridge
    feature_columns = list(encoded_X.columns)
    last_training_info = {
        "samples_count": int(len(combined_df)),
        "actual_records_used": int(actual_count),
        "cv_mae": cv_mae,
    }


def predict_hybrid_customers(row_df: pd.DataFrame) -> int:
    encoded = pd.get_dummies(row_df[FEATURE_COLS], drop_first=False).reindex(columns=feature_columns, fill_value=0)
    rf_pred = float(rf_model.predict(encoded)[0])
    rg_pred = float(ridge_model.predict(encoded)[0])
    blended = 0.55 * rf_pred + 0.45 * rg_pred
    return int(max(10, min(1500, round(blended))))


def fetch_live_weather(latitude: float, longitude: float) -> tuple[int, float, str]:
    params = urlencode({"latitude": latitude, "longitude": longitude, "current": "temperature_2m,rain,precipitation"})
    url = f"https://api.open-meteo.com/v1/forecast?{params}"
    try:
        with urlopen(url, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        current = payload.get("current", {})
        temp = float(current.get("temperature_2m", 22.0))
        rain = float(current.get("rain", 0.0))
        precip = float(current.get("precipitation", 0.0))
        return (1 if (rain > 0.0 or precip > 0.0) else 0), round(temp, 1), "open-meteo-live"
    except (URLError, TimeoutError, ValueError, KeyError):
        return 0, 22.0, "fallback-default"


def calculate_from_dishes(
    predicted_customers: int,
    dishes: list[dict],
    is_rainy: int,
    has_event: int,
) -> tuple[list[dict], list[dict], list[str], float, float, float, float, str, float]:
    dish_breakdown = []
    ingredients_map: dict[str, dict] = {}
    total_mass_or_units = 0.0
    estimated_food_cost = 0.0
    estimated_revenue = 0.0
    weighted_cost_per_kg_sum = 0.0

    for dish in dishes:
        portions_total = round(predicted_customers * float(dish["portions_per_customer"]), 2)
        dish_ingredients = []
        dish_cost = 0.0

        for ing in dish.get("recipe", []):
            ing_name = str(ing.get("ingredient", "")).strip()
            qty_per_portion = float(ing.get("qty_per_portion", 0.0))
            unit = str(ing.get("unit", "كغم")).strip() or "كغم"
            raw_unit_cost = float(ing.get("unit_cost", 0.0) or 0.0)
            unit_cost = infer_default_unit_cost(ing_name, raw_unit_cost)
            stock_qty = float(ing.get("stock_qty", 50.0) if ing.get("stock_qty") is not None else 50.0)
            min_stock_qty = float(ing.get("min_stock_qty", 10.0) if ing.get("min_stock_qty") is not None else 10.0)
            if not ing_name or qty_per_portion <= 0:
                continue

            total_ing_qty = round(portions_total * qty_per_portion, 2)
            ing_cost = round(total_ing_qty * unit_cost, 2)
            dish_cost = round(dish_cost + ing_cost, 2)
            estimated_food_cost = round(estimated_food_cost + ing_cost, 2)

            dish_ingredients.append({
                "ingredient": ing_name,
                "qty_per_portion": qty_per_portion,
                "unit": unit,
                "unit_cost": unit_cost,
                "total_quantity": total_ing_qty,
                "total_cost": ing_cost,
            })

            key = f"{ing_name}__{unit}"
            if key not in ingredients_map:
                ingredients_map[key] = {
                    "ingredient": ing_name,
                    "unit": unit,
                    "unit_cost": unit_cost,
                    "total_quantity": 0.0,
                    "total_cost": 0.0,
                    "stock_qty": stock_qty,
                    "min_stock_qty": min_stock_qty,
                }
            ingredients_map[key]["total_quantity"] = round(ingredients_map[key]["total_quantity"] + total_ing_qty, 2)
            ingredients_map[key]["total_cost"] = round(ingredients_map[key]["total_cost"] + ing_cost, 2)
            eq_qty = total_ing_qty if unit in ("كغم", "kg", "لتر", "L") else total_ing_qty * 0.2
            total_mass_or_units += eq_qty
            weighted_cost_per_kg_sum += eq_qty * unit_cost

        portion_cost = round(dish_cost / portions_total, 2) if portions_total > 0 else 0.0
        selling_price = effective_selling_price(float(dish.get("selling_price") or 0.0), portion_cost)
        dish_revenue = round(portions_total * selling_price, 2)
        estimated_revenue = round(estimated_revenue + dish_revenue, 2)
        dish_profit = round(max(0.0, dish_revenue - dish_cost), 2)

        dish_breakdown.append({
            "dish": dish["name"],
            "portions_per_customer": float(dish["portions_per_customer"]),
            "total_portions": portions_total,
            "selling_price": selling_price,
            "dish_cost": dish_cost,
            "dish_revenue": dish_revenue,
            "dish_profit": dish_profit,
            "ingredients": dish_ingredients,
        })

    low_stock_alerts: list[str] = []
    ingredients_summary = []
    for item in ingredients_map.values():
        remaining_after = round(item["stock_qty"] - item["total_quantity"], 2)
        item["remaining_after_prep"] = remaining_after
        if remaining_after < 0:
            low_stock_alerts.append(f"نقص وشيك في ({item['ingredient']}): اطلب {round(abs(remaining_after), 2)} {item['unit']} فوراً.")
        elif remaining_after <= item["min_stock_qty"]:
            low_stock_alerts.append(f"تنبيه مخزون منخفض ({item['ingredient']}): المتبقي {remaining_after} {item['unit']}.")
        ingredients_summary.append(item)

    if total_mass_or_units <= 0:
        total_mass_or_units = predicted_customers * 0.25

    avg_unit_cost = (weighted_cost_per_kg_sum / total_mass_or_units) if weighted_cost_per_kg_sum > 0 else 3000.0
    waste_rate = 0.06 + (0.03 if is_rainy else 0.0) - (0.015 if has_event else 0.0)
    predicted_waste_kg = round(max(0.2, total_mass_or_units * waste_rate), 2)
    predicted_waste_cost = round(predicted_waste_kg * avg_unit_cost, 2)
    suggestion = "هدر متوقع مرتفع: خفّض التحضير المبدئي بنسبة 10%." if predicted_waste_kg >= 5.0 else "التزم بالكميات المحسوبة بدقة."

    return (
        dish_breakdown,
        ingredients_summary,
        low_stock_alerts,
        estimated_food_cost,
        estimated_revenue,
        predicted_waste_kg,
        predicted_waste_cost,
        suggestion,
        total_mass_or_units,
    )


def save_prediction_log(record: dict) -> int:
    with get_db() as db:
        return db.insert_returning_id(
            """
            INSERT INTO prediction_logs (
                restaurant_id, log_period, created_at, day_of_week, is_holiday, has_event,
                prev_customers, is_rainy, temperature_c,
                predicted_customers, rice_kg, chicken_kg, meat_kg,
                suggested_items_json, estimated_food_cost, estimated_revenue,
                predicted_waste_kg, predicted_waste_cost, action_suggestion
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["restaurant_id"],
                record.get("log_period", "daily"),
                record["created_at"],
                record["day_of_week"],
                record["is_holiday"],
                record["has_event"],
                record["prev_customers"],
                record["is_rainy"],
                record["temperature_c"],
                record["predicted_customers"],
                record["rice_kg"],
                record["chicken_kg"],
                record["meat_kg"],
                json.dumps(record["suggested_payload"], ensure_ascii=False),
                record["estimated_food_cost"],
                record["estimated_revenue"],
                record["predicted_waste_kg"],
                record["predicted_waste_cost"],
                record["action_suggestion"],
            ),
        )


init_db()
train_model()


class StaffLoginRequest(BaseModel):
    phone_or_email: str = Field(..., min_length=2, max_length=120)
    password: str = Field(..., min_length=3, max_length=120)


class ChangePasswordRequest(BaseModel):
    old_password: str = Field(..., min_length=3, max_length=120)
    new_password: str = Field(..., min_length=6, max_length=120)


class StaffCreateRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=100)
    phone_or_email: str = Field(..., min_length=3, max_length=120)
    password: str = Field(..., min_length=4, max_length=120)
    role: Literal["owner", "operator", "coordinator", "auditor"] = "operator"
    allowed_restaurant_ids: list[int] = Field(default_factory=list)


class StaffUpdateRequest(BaseModel):
    role: Optional[Literal["owner", "operator", "coordinator", "auditor"]] = None
    is_active: Optional[bool] = None
    allowed_restaurant_ids: Optional[list[int]] = None


class SalesRepCreateRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=100)
    referral_code: str = Field(..., min_length=3, max_length=30)
    commission_pct: float = Field(15.0, ge=1.0, le=50.0)


class ScenarioSimRequest(BaseModel):
    restaurant_id: Optional[int] = None
    base_customers: int = Field(..., ge=10, le=2000)
    waste_reduction_pct: float = Field(35.0, ge=5.0, le=90.0)
    operating_days: int = Field(30, ge=1, le=365)


class StockReconcileRequest(BaseModel):
    restaurant_id: Optional[int] = None
    ingredient: str = Field(..., min_length=1, max_length=80)
    actual_qty: float = Field(..., ge=0.0, le=50000.0)
    notes: str = Field("", max_length=200)


class PurchaseInvoiceRequest(BaseModel):
    restaurant_id: Optional[int] = None
    ingredient: str = Field(..., min_length=1, max_length=80)
    qty_purchased: float = Field(..., gt=0.0, le=50000.0)
    total_invoice_cost: float = Field(..., gt=0.0, le=500000000.0)
    supplier_name: str = Field("مجهّز محلي", max_length=100)


class DeliveryProfitRequest(BaseModel):
    restaurant_id: Optional[int] = None
    orders_count: int = Field(..., ge=1, le=5000)
    avg_order_value: float = Field(..., gt=0.0, le=1000000.0)
    avg_food_cost_per_order: float = Field(..., ge=0.0, le=1000000.0)
    commission_pct: float = Field(20.0, ge=0.0, le=60.0)
    packaging_cost_per_order: float = Field(500.0, ge=0.0, le=100000.0)


class SurplusBreakEvenRequest(BaseModel):
    restaurant_id: Optional[int] = None
    dish_id: Optional[int] = None
    leftover_portions: int = Field(..., ge=1, le=1000)
    target_discount_pct: float = Field(35.0, ge=5.0, le=80.0)


class PredictionRequest(BaseModel):
    restaurant_id: Optional[int] = None
    log_period: Literal["daily", "weekly", "monthly"] = "daily"
    day_of_week: str = Field(..., examples=["Thursday"])
    is_holiday: int = Field(0, ge=0, le=1)
    has_event: int = Field(0, ge=0, le=1)
    prev_customers: int = Field(..., ge=0)
    auto_weather: bool = Field(False)
    deduct_stock: bool = Field(False)
    latitude: Optional[float] = Field(None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(None, ge=-180.0, le=180.0)
    is_rainy: Optional[int] = Field(None, ge=0, le=1)
    temperature_c: Optional[float] = Field(None, ge=-10.0, le=55.0)


class ActualUpdateRequest(BaseModel):
    log_id: int
    actual_customers: int = Field(..., ge=1, le=5000)
    surplus_action: Optional[Literal["discount", "donate", "waste", "none"]] = "none"
    surplus_kg: float = Field(0.0, ge=0.0)
    surplus_value: float = Field(0.0, ge=0.0)
    discount_percent: float = Field(0.0, ge=0.0, le=100.0)


class IngredientItem(BaseModel):
    ingredient: str = Field(..., min_length=1, max_length=80)
    qty_per_portion: float = Field(..., gt=0.0, le=50.0)
    unit: str = Field("كغم", min_length=1, max_length=20)
    unit_cost: float = Field(0.0, ge=-1000000.0)
    stock_qty: float = Field(50.0, ge=0.0)
    min_stock_qty: float = Field(10.0, ge=0.0)


class DishCreateRequest(BaseModel):
    restaurant_id: Optional[int] = None
    name: str = Field(..., min_length=2, max_length=100)
    portions_per_customer: float = Field(..., gt=0.0, le=20.0)
    selling_price: float = Field(0.0, ge=0.0)
    ingredients: list[IngredientItem] = Field(..., min_length=1)


class StockRestockRequest(BaseModel):
    restaurant_id: Optional[int] = None
    ingredient: str = Field(..., min_length=1, max_length=80)
    add_qty: float = Field(..., gt=0.0, le=10000.0)


class RestaurantCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    city: str = Field("كركوك", min_length=2, max_length=60)
    plan: Literal["trial", "basic_lite", "branches_pack", "pro"] = "basic_lite"
    billing_cycle: Literal["monthly", "annual"] = "monthly"
    currency: str = Field("د.ع", min_length=1, max_length=15)
    latitude: float = Field(35.4681)
    longitude: float = Field(44.3922)
    referral_code: str = Field("", max_length=30)
    include_setup_service: bool = Field(False)


class SubscriptionUpdateRequest(BaseModel):
    restaurant_id: Optional[int] = None
    name: Optional[str] = Field(None, min_length=2, max_length=100)
    city: Optional[str] = Field(None, min_length=2, max_length=60)
    currency: Optional[str] = Field(None, min_length=1, max_length=15)
    plan: Literal["trial", "basic_lite", "branches_pack", "pro"] = "basic_lite"
    billing_cycle: Literal["monthly", "annual"] = "monthly"
    subscription_status: Literal["active", "trial", "expired"] = "active"
    include_setup_service: bool = Field(False)


@app.get("/")
def root():
    active = resolve_restaurant(None)
    return {
        "status": "ok",
        "version": "13.4-production",
        "storage_engine": "postgresql" if USE_POSTGRES else "sqlite",
        "ui_url": "/ui",
        "active_restaurant": active,
        "iraq_governorates": IRAQ_GOVERNORATES,
        "roles": ROLE_LABELS_AR,
        "setup_fee_iqd": SETUP_PACKAGE_FEE_IQD,
        "model_info": last_training_info,
    }


@app.get("/manifest.json")
def pwa_manifest():
    return JSONResponse({
        "name": "Smart Meal Predictor",
        "short_name": "MealPredictor",
        "description": "منصة ذكية لمطاعم العراق لإدارة الكميات وتقليل الهدر وزيادة الأرباح",
        "start_url": "/ui",
        "display": "standalone",
        "background_color": "#0f172a",
        "theme_color": "#0d9488",
        "lang": "ar",
        "dir": "rtl",
    })


@app.get("/.well-known/assetlinks.json")
def android_assetlinks():
    return JSONResponse([
        {
            "relation": ["delegate_permission/common.handle_all_urls"],
            "target": {
                "namespace": "android_app",
                "package_name": ANDROID_PACKAGE_NAME,
                "sha256_cert_fingerprints": [ANDROID_SHA256_FINGERPRINT],
            },
        }
    ])


@app.get("/privacy", response_class=HTMLResponse)
def privacy_policy():
    return """<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>سياسة الخصوصية — Smart Meal Predictor</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; line-height: 1.75; }
    .box { max-width: 820px; margin: 0 auto; background: #fff; border: 1px solid #e2e8f0; border-radius: 16px; padding: 28px; }
    h1 { margin-top: 0; color: #0d9488; }
  </style>
</head>
<body>
  <div class="box">
    <h1>سياسة الخصوصية — Smart Meal Predictor</h1>
    <p>يحفظ التطبيق بيانات تشغيل المطعم (الأطباق، المخزون، الجرد، التنبؤات، الفائض، حسابات الموظفين وسجل النشاط) لأغراض التشغيل والتقارير داخل المطعم فقط ولا تتم مشاركتها مع أي طرف ثالث.</p>
  </div>
</body>
</html>"""


@app.get("/ui", response_class=HTMLResponse)
def ui_dashboard():
    return """<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Smart Meal Predictor — منصة إدارة المطاعم الذكية</title>
  <link rel="manifest" href="/manifest.json" />
  <meta name="theme-color" content="#0d9488" />
  <style>
    :root {
      --bg: #f1f5f9;
      --surface: #ffffff;
      --surface-soft: #f8fafc;
      --text: #0f172a;
      --text-muted: #64748b;
      --primary: #0d9488;
      --primary-hover: #0f766e;
      --primary-light: #f0fdfa;
      --primary-border: #99f6e4;
      --border: #e2e8f0;
      --danger: #dc2626;
      --warn: #d97706;
      --warn-light: #fffbeb;
      --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
      --radius: 14px;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, "Segoe UI", Tahoma, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
    }
    .topbar {
      background: linear-gradient(135deg, #0f172a 0%, #115e59 100%);
      color: #fff;
      padding: 16px 24px;
      position: sticky;
      top: 0;
      z-index: 20;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.15);
    }
    .topbar-inner {
      max-width: 1240px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand-logo {
      width: 40px;
      height: 40px;
      border-radius: 11px;
      background: rgba(255, 255, 255, 0.14);
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 800;
      font-size: 1.1rem;
      color: #5eead4;
      border: 1px solid rgba(255, 255, 255, 0.2);
    }
    .brand h1 { margin: 0; font-size: 1.2rem; font-weight: 700; }
    .brand-sub { font-size: 0.82rem; color: #cbd5e1; margin-top: 2px; }
    .top-actions { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
    .pill-status {
      background: rgba(255, 255, 255, 0.12);
      border: 1px solid rgba(255, 255, 255, 0.18);
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 0.8rem;
      color: #e2e8f0;
    }
    .top-actions a { color: #99f6e4; text-decoration: none; font-size: 0.85rem; }
    .top-actions a:hover { text-decoration: underline; }

    .container { max-width: 1240px; margin: 22px auto; padding: 0 16px 60px; }

    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }
    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px 18px;
      box-shadow: var(--shadow-sm);
    }
    .kpi-title { font-size: 0.8rem; color: var(--text-muted); font-weight: 600; }
    .kpi-value { font-size: 1.22rem; font-weight: 800; color: var(--text); margin-top: 6px; }
    .kpi-foot { font-size: 0.78rem; color: var(--primary); margin-top: 4px; }

    .nav-tabs {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      background: var(--surface);
      padding: 8px;
      border-radius: var(--radius);
      border: 1px solid var(--border);
      margin-bottom: 20px;
      box-shadow: var(--shadow-sm);
    }
    .nav-tab {
      background: transparent;
      color: var(--text-muted);
      border: none;
      border-radius: 10px;
      padding: 10px 16px;
      font-size: 0.88rem;
      font-weight: 600;
      cursor: pointer;
    }
    .nav-tab:hover { background: var(--surface-soft); color: var(--text); }
    .nav-tab.active {
      background: var(--primary);
      color: #fff;
      box-shadow: 0 2px 6px rgba(13, 148, 136, 0.25);
    }

    .panel { display: none; }
    .panel.active { display: block; }

    .grid-2 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 18px;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 22px;
      box-shadow: var(--shadow-sm);
      margin-bottom: 18px;
    }
    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
      border-bottom: 1px solid var(--border);
      padding-bottom: 12px;
      margin-bottom: 16px;
    }
    .card-header h2 { margin: 0; font-size: 1.05rem; color: #0f766e; font-weight: 700; }

    .form-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 12px;
      margin-bottom: 14px;
    }
    label { display: block; font-size: 0.82rem; font-weight: 600; color: #475569; margin-bottom: 5px; }
    input, select, textarea {
      width: 100%;
      padding: 9px 12px;
      border: 1px solid #cbd5e1;
      border-radius: 9px;
      font-size: 0.9rem;
      background: #fff;
      color: var(--text);
      font-family: inherit;
    }
    input:focus, select:focus, textarea:focus {
      outline: none;
      border-color: var(--primary);
      box-shadow: 0 0 0 3px rgba(13, 148, 136, 0.12);
    }

    .check-row {
      display: flex;
      gap: 16px;
      flex-wrap: wrap;
      margin-bottom: 14px;
      font-size: 0.88rem;
      color: #334155;
    }
    .check-row label { display: inline-flex; align-items: center; gap: 7px; margin: 0; cursor: pointer; }
    .check-row input[type="checkbox"] { width: 16px; height: 16px; accent-color: var(--primary); }

    .btn-row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
    button {
      background: var(--primary);
      color: #fff;
      border: none;
      border-radius: 9px;
      padding: 10px 16px;
      font-size: 0.88rem;
      font-weight: 600;
      cursor: pointer;
    }
    button:hover { background: var(--primary-hover); }
    button.secondary { background: #334155; }
    button.secondary:hover { background: #1e293b; }
    button.outline {
      background: #fff;
      color: var(--text);
      border: 1px solid #cbd5e1;
    }
    button.outline:hover { background: var(--surface-soft); }
    button.danger { background: var(--danger); padding: 6px 11px; font-size: 0.8rem; }
    button.sm { padding: 6px 11px; font-size: 0.82rem; }

    .result-panel {
      background: var(--primary-light);
      border: 1px solid var(--primary-border);
      border-radius: 12px;
      padding: 16px;
      margin-top: 16px;
    }
    .result-metrics {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .metric-box {
      background: #fff;
      border: 1px solid #ccfbf1;
      border-radius: 10px;
      padding: 10px 12px;
    }
    .metric-box span { display: block; font-size: 0.76rem; color: var(--text-muted); }
    .metric-box strong { font-size: 1.05rem; color: #0f172a; }

    .alert-warn {
      background: var(--warn-light);
      border: 1px solid #fde68a;
      color: #92400e;
      border-radius: 10px;
      padding: 10px 12px;
      font-size: 0.86rem;
      margin-top: 10px;
    }
    .status-msg { font-size: 0.86rem; color: var(--primary-hover); font-weight: 600; margin-top: 10px; }

    .table-wrap { overflow-x: auto; margin-top: 12px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
    th, td { border-bottom: 1px solid var(--border); padding: 10px 12px; text-align: right; white-space: nowrap; }
    th { background: var(--surface-soft); color: #475569; font-weight: 700; }
    tr:hover td { background: #f8fafc; }

    .badge {
      display: inline-block;
      background: #e2e8f0;
      color: #334155;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
    }
    .badge-ok { background: #ccfbf1; color: #115e59; }
    .badge-warn { background: #fef3c7; color: #92400e; }
    .badge-danger { background: #fee2e2; color: #991b1b; }

    .ing-row {
      display: grid;
      grid-template-columns: 2fr 1fr 1fr 1fr 1fr auto;
      gap: 8px;
      align-items: end;
      background: var(--surface-soft);
      padding: 10px;
      border-radius: 10px;
      border: 1px solid var(--border);
      margin-bottom: 8px;
    }
    @media (max-width: 768px) {
      .ing-row { grid-template-columns: 1fr 1fr; }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <div class="brand-logo">SM</div>
        <div>
          <h1>Smart Meal Predictor</h1>
          <div id="activeRestBar" class="brand-sub">جاري تحميل بيانات المطعم...</div>
        </div>
      </div>
      <div class="top-actions">
        <span id="storageBadge" class="pill-status">وضع التخزين: ...</span>
        <a href="/privacy" target="_blank">الخصوصية</a>
        <a href="/docs" target="_blank">API</a>
      </div>
    </div>
  </header>

  <main class="container">
    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-title">المطعم / الفرع النشط</div>
        <div id="kpiRest" class="kpi-value">-</div>
        <div id="kpiCity" class="kpi-foot">-</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">الباقة والدورة الحالية</div>
        <div id="kpiPlan" class="kpi-value">-</div>
        <div id="kpiSubStatus" class="kpi-foot">-</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">دقة التوقع (MAE)</div>
        <div id="kpiMae" class="kpi-value">-</div>
        <div id="kpiSamples" class="kpi-foot">-</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">المستخدم الحالي</div>
        <div id="kpiStaff" class="kpi-value">زائر / وضع تجريبي</div>
        <div id="kpiRole" class="kpi-foot">سجّل الدخول لتفعيل الصلاحيات</div>
      </div>
    </section>

    <nav class="nav-tabs" aria-label="الأقسام الرئيسية">
      <button class="nav-tab active" data-panel="panel-forecast" onclick="openPanel('panel-forecast')">التشغيل وواتساب</button>
      <button class="nav-tab" data-panel="panel-menu" onclick="openPanel('panel-menu')">الأطباق والمخزون والجرد</button>
      <button class="nav-tab" data-panel="panel-analytics" onclick="openPanel('panel-analytics')">التقارير والتوصيل والفائض</button>
      <button class="nav-tab" data-panel="panel-plans" onclick="openPanel('panel-plans')">الفروع والاشتراكات</button>
      <button class="nav-tab" data-panel="panel-team" onclick="openPanel('panel-team')">الموظفون والمندوبون</button>
    </nav>

    <div id="panel-forecast" class="panel active">
      <div class="grid-2">
        <section class="card">
          <div class="card-header">
            <h2>1. حساب توقعات الزبائن والكميات</h2>
          </div>
          <div class="form-grid">
            <div>
              <label>يوم الأسبوع</label>
              <select id="dayOfWeek">
                <option value="Saturday">السبت</option>
                <option value="Sunday">الأحد</option>
                <option value="Monday">الاثنين</option>
                <option value="Tuesday">الثلاثاء</option>
                <option value="Wednesday">الأربعاء</option>
                <option value="Thursday" selected>الخميس</option>
                <option value="Friday">الجمعة</option>
              </select>
            </div>
            <div>
              <label>زبائن الأمس</label>
              <input id="prevCustomers" type="number" value="140" min="0" />
            </div>
            <div>
              <label>درجة الحرارة (°C)</label>
              <input id="tempC" type="number" step="0.5" value="22" />
            </div>
            <div>
              <label>عطلة رسمية؟</label>
              <select id="isHoliday">
                <option value="0">لا</option>
                <option value="1">نعم</option>
              </select>
            </div>
            <div>
              <label>فعالية / مناسبة قريبة؟</label>
              <select id="hasEvent">
                <option value="0">لا</option>
                <option value="1">نعم</option>
              </select>
            </div>
            <div>
              <label>حالة الطقس</label>
              <select id="isRainy">
                <option value="0">صحو / مستقر</option>
                <option value="1">ممطر</option>
              </select>
            </div>
          </div>
          <div class="check-row">
            <label><input id="autoWeatherChk" type="checkbox" /> جلب الطقس الحي تلقائياً حسب محافظة المطعم</label>
            <label><input id="deductStockChk" type="checkbox" /> خصم الكميات المحسوبة تلقائياً من المخزون</label>
          </div>
          <button type="button" onclick="runPrediction()">احسب التوقع والكميات</button>
          <div id="predBox" class="result-panel" style="display:none;"></div>
        </section>

        <section class="card">
          <div class="card-header">
            <h2>2. إغلاق اليوم وتدريب النموذج</h2>
          </div>
          <div class="form-grid">
            <div>
              <label>رقم السجل (#)</label>
              <input id="actualLogId" type="number" min="0" placeholder="تلقائي أو اختر من الجدول" />
            </div>
            <div>
              <label>الزبائن الفعليون (1 فأكثر)</label>
              <input id="actualCustomers" type="number" min="1" placeholder="مثال: 135" />
            </div>
            <div>
              <label>تصرف الفائض</label>
              <select id="surplusAction">
                <option value="none">بدون فائض</option>
                <option value="discount">خصم مسائي</option>
                <option value="donate">تبرع خيري</option>
                <option value="waste">هدر / تلف</option>
              </select>
            </div>
            <div>
              <label>كمية الفائض (كغم)</label>
              <input id="surplusKg" type="number" step="0.1" min="0" value="0" />
            </div>
          </div>
          <div class="btn-row">
            <button type="button" onclick="saveActualAndSurplus()">حفظ الفعلي وتدريب النموذج</button>
            <button type="button" class="outline" onclick="loadLogs()">تحديث</button>
          </div>
          <div id="actualMsg" class="status-msg"></div>
        </section>
      </div>

      <section class="card">
        <div class="card-header">
          <h2>رسائل واتساب الجاهزة (تحضير الشيف • قائمة التسوق • إغلاق المالك)</h2>
        </div>
        <div class="btn-row">
          <button type="button" class="outline sm" onclick="generateWhatsApp('kitchen')">ورقة تحضير الشيف</button>
          <button type="button" class="outline sm" onclick="generateWhatsApp('purchasing')">قائمة التسوق للمشتري</button>
          <button type="button" class="outline sm" onclick="generateWhatsApp('owner_closing')">تقرير الإغلاق للمالك</button>
          <button type="button" class="sm" onclick="copyWhatsAppText()">نسخ الرسالة</button>
        </div>
        <textarea id="waTextArea" rows="6" style="margin-top:12px;" placeholder="اضغط على أحد الأزرار لتوليد رسالة واتساب جاهزة..."></textarea>
        <div id="waCopyMsg" class="status-msg" style="display:none;"></div>
      </section>

      <section class="card">
        <div class="card-header">
          <h2>سجل التوقعات والنتائج الفعلية</h2>
          <a href="/logs/export.csv" target="_blank"><button class="outline sm" type="button">تصدير Excel (CSV)</button></a>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>اليوم</th>
                <th>المتوقع</th>
                <th>الفعلي</th>
                <th>الانحراف</th>
                <th>التكلفة</th>
                <th>الهدر المتوقع</th>
                <th>الفائض</th>
                <th>إجراء</th>
              </tr>
            </thead>
            <tbody id="logsBody"></tbody>
          </table>
        </div>
      </section>
    </div>

    <div id="panel-menu" class="panel">
      <section class="card">
        <div class="card-header">
          <h2>إضافة طبق جديد بمكونات متعددة</h2>
          <button class="outline sm" type="button" onclick="addIngredientRow()">+ إضافة مكون آخر للطبق</button>
        </div>
        <div class="form-grid">
          <div>
            <label>اسم الطبق</label>
            <input id="dishName" type="text" placeholder="مثال: برياني دجاج عراقي" />
          </div>
          <div>
            <label>متوسط الحصص لكل زبون</label>
            <input id="dishPortions" type="number" step="0.05" value="0.5" />
          </div>
          <div>
            <label>سعر بيع الحصة (د.ع)</label>
            <input id="dishPrice" type="number" step="250" value="7000" />
          </div>
        </div>
        <div id="ingredientsContainer"></div>
        <button type="button" onclick="saveMultiIngredientDish()">حفظ الطبق ومكوناته</button>
        <div id="dishMsg" class="status-msg"></div>
      </section>

      <div class="grid-2">
        <section class="card">
          <div class="card-header">
            <h2>قائمة الأطباق وتكاليفها وهوامش ربحها</h2>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>الطبق</th>
                  <th>التكلفة</th>
                  <th>سعر البيع</th>
                  <th>الربح/حصة</th>
                  <th>الهامش</th>
                  <th>حذف</th>
                </tr>
              </thead>
              <tbody id="dishesBody"></tbody>
            </table>
          </div>
        </section>

        <section class="card">
          <div class="card-header">
            <h2>مراقبة المخزون وإعادة التعبئة</h2>
          </div>
          <div class="form-grid">
            <div>
              <label>المادة / المكون</label>
              <input id="restockIngName" type="text" placeholder="مثال: رز" />
            </div>
            <div>
              <label>الكمية المضافة للمخزون</label>
              <input id="restockQty" type="number" step="1" min="1" value="20" />
            </div>
          </div>
          <button type="button" class="secondary" onclick="restockIngredient()">إضافة إلى المخزون</button>
          <div id="stockMsg" class="status-msg"></div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>المكون</th>
                  <th>المخزون</th>
                  <th>سعر الوحدة</th>
                  <th>الحالة</th>
                </tr>
              </thead>
              <tbody id="stockBody"></tbody>
            </table>
          </div>
        </section>
      </div>

      <div class="grid-2">
        <section class="card">
          <div class="card-header">
            <h2>الجرد الفعلي وكشف الهدر والعجز المخزني</h2>
          </div>
          <div class="form-grid">
            <div>
              <label>اسم المادة</label>
              <input id="recIngName" type="text" placeholder="مثال: لحم" />
            </div>
            <div>
              <label>الرصيد الفعلي الموجود على الرف</label>
              <input id="recActualQty" type="number" step="0.1" min="0" value="10" />
            </div>
            <div>
              <label>ملاحظة الجرد</label>
              <input id="recNotes" type="text" placeholder="جرد أسبوعي / مسائي" />
            </div>
          </div>
          <button type="button" onclick="runStockReconciliation()">اعتماد الجرد واحتساب العجز</button>
          <div id="recResultBox" class="result-panel" style="display:none;"></div>
        </section>

        <section class="card">
          <div class="card-header">
            <h2>تسجيل فاتورة شراء وتنبيه تغيّر الأسعار</h2>
          </div>
          <div class="form-grid">
            <div>
              <label>اسم المادة</label>
              <input id="invIngName" type="text" placeholder="مثال: لحم" />
            </div>
            <div>
              <label>الكمية المشتراة</label>
              <input id="invQty" type="number" step="0.1" min="0.1" value="10" />
            </div>
            <div>
              <label>إجمالي الفاتورة (د.ع)</label>
              <input id="invTotalCost" type="number" step="500" min="100" value="150000" />
            </div>
          </div>
          <button type="button" class="secondary" onclick="submitPurchaseInvoice()">تسجيل الفاتورة وتحديث الأسعار</button>
          <div id="invResultBox" class="result-panel" style="display:none;"></div>
        </section>
      </div>
    </div>

    <div id="panel-analytics" class="panel">
      <section class="card">
        <div class="card-header">
          <h2>ملخص الأداء المالي والتشغيلي</h2>
          <button type="button" class="outline sm" onclick="loadAnalytics()">تحديث التقرير</button>
        </div>
        <div id="analyticsGrid" class="kpi-grid"></div>
      </section>

      <div class="grid-2">
        <section class="card">
          <div class="card-header">
            <h2>صافي الربح الحقيقي لتطبيقات التوصيل</h2>
          </div>
          <div class="form-grid">
            <div>
              <label>عدد طلبات التوصيل</label>
              <input id="delOrders" type="number" min="1" value="40" />
            </div>
            <div>
              <label>متوسط قيمة الطلب (د.ع)</label>
              <input id="delAvgVal" type="number" step="500" value="12000" />
            </div>
            <div>
              <label>تكلفة المواد للطلب (د.ع)</label>
              <input id="delFoodCost" type="number" step="250" value="4200" />
            </div>
            <div>
              <label>عمولة التطبيق (%)</label>
              <input id="delCommPct" type="number" step="1" value="20" />
            </div>
          </div>
          <button type="button" onclick="calcDeliveryProfit()">احسب صافي التوصيل</button>
          <div id="delBox" class="result-panel" style="display:none;"></div>
        </section>

        <section class="card">
          <div class="card-header">
            <h2>حاسبة السعر الأدنى للخصم المسائي (الفائض)</h2>
          </div>
          <div class="form-grid">
            <div>
              <label>عدد الحصص المتبقية</label>
              <input id="surplusPortions" type="number" min="1" value="15" />
            </div>
            <div>
              <label>نسبة الخصم المقترحة (%)</label>
              <input id="surplusDiscPct" type="number" min="5" max="80" value="35" />
            </div>
          </div>
          <button type="button" class="secondary" onclick="calcSurplusBreakEven()">احسب سعر العرض وتوليد الإعلان</button>
          <div id="surplusCalcBox" class="result-panel" style="display:none;"></div>
        </section>
      </div>

      <section class="card">
        <div class="card-header">
          <h2>محاكاة توفير الهدر والعائد لصاحب المطعم (Paid Owner Tool)</h2>
        </div>
        <div class="form-grid">
          <div>
            <label>متوسط الزبائن اليومي</label>
            <input id="simCustomers" type="number" min="10" max="2000" value="150" />
          </div>
          <div>
            <label>نسبة تقليل الهدر المتوقعة (%)</label>
            <input id="simWasteRed" type="number" min="5" max="90" value="35" />
          </div>
          <div>
            <label>مدة التشغيل (أيام)</label>
            <input id="simDays" type="number" min="1" max="365" value="30" />
          </div>
        </div>
        <button type="button" onclick="runOwnerSimulation()">احسب الوفر المتوقع والعائد</button>
        <div id="simBox" class="result-panel" style="display:none;"></div>
      </section>
    </div>

    <div id="panel-plans" class="panel">
      <section class="card">
        <div class="card-header">
          <h2>إدارة المطاعم والفروع والاشتراك</h2>
        </div>
        <div id="pricingBanner" class="result-panel" style="margin-top:0;margin-bottom:14px;"></div>
        <div class="form-grid">
          <div>
            <label>اسم المطعم / الفرع</label>
            <input id="restName" type="text" placeholder="مثال: مطعم بغداد - الكرادة" />
          </div>
          <div>
            <label>المحافظة (لتحديد الطقس تلقائياً)</label>
            <select id="restCity"></select>
          </div>
          <div>
            <label>الباقة</label>
            <select id="restPlan" onchange="updatePricingBanner()">
              <option value="trial">تجربة مجانية (14 يوماً)</option>
              <option value="basic_lite" selected>الباقة الأساسية (25,000 د.ع / شهرياً)</option>
              <option value="branches_pack">باقة الفروع (60,000 د.ع / شهرياً)</option>
              <option value="pro">باقة المؤسسات الكبرى (120,000 د.ع / شهرياً)</option>
            </select>
          </div>
          <div>
            <label>دورة الدفع</label>
            <select id="restCycle" onchange="updatePricingBanner()">
              <option value="monthly">شهري</option>
              <option value="annual">سنوي (شهرين مجاناً)</option>
            </select>
          </div>
          <div>
            <label>كود المندوب (اختياري)</label>
            <input id="restRefCode" type="text" placeholder="مثال: SALES15" />
          </div>
        </div>
        <div class="check-row">
          <label><input id="setupServiceChk" type="checkbox" onchange="updatePricingBanner()" /> إضافة خدمة الإعداد الكامل للمنيو والوصفات (+50,000 د.ع)</label>
        </div>
        <div class="btn-row">
          <button type="button" onclick="createRestaurant()">إضافة مطعم / فرع جديد</button>
          <button type="button" class="secondary" onclick="updateSubscription()">تحديث بيانات وباقة المطعم النشط</button>
        </div>
        <div id="restMsg" class="status-msg"></div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>المطعم</th>
                <th>المحافظة</th>
                <th>الباقة</th>
                <th>الدورة</th>
                <th>الحالة</th>
                <th>تبديل</th>
              </tr>
            </thead>
            <tbody id="restaurantsBody"></tbody>
          </table>
        </div>
      </section>
    </div>

    <div id="panel-team" class="panel">
      <div class="grid-2">
        <section class="card">
          <div class="card-header">
            <h2>تسجيل الدخول وتغيير كلمة المرور</h2>
          </div>
          <div id="staffBadgeBox" style="margin-bottom:12px;"></div>
          <div class="form-grid">
            <div>
              <label>البريد الإلكتروني أو الهاتف</label>
              <input id="loginIdent" type="text" value="owner@mealpredictor.local" />
            </div>
            <div>
              <label>كلمة المرور</label>
              <input id="loginPass" type="password" value="owner123" />
            </div>
          </div>
          <div class="btn-row">
            <button type="button" onclick="loginStaff()">تسجيل دخول</button>
            <button type="button" class="outline" onclick="logoutStaff()">تسجيل خروج</button>
          </div>
          <hr style="border:0;border-top:1px solid var(--border);margin:16px 0;" />
          <div class="form-grid">
            <div>
              <label>كلمة المرور الحالية</label>
              <input id="oldPassInput" type="password" />
            </div>
            <div>
              <label>كلمة المرور الجديدة (6 أحرف+)</label>
              <input id="newPassInput" type="password" />
            </div>
          </div>
          <button type="button" class="secondary" onclick="changeMyPassword()">تحديث كلمة المرور</button>
          <div id="staffMsg" class="status-msg"></div>
        </section>

        <section class="card">
          <div class="card-header">
            <h2>إضافة موظف جديد</h2>
          </div>
          <div class="form-grid">
            <div>
              <label>الاسم الكامل</label>
              <input id="newStaffName" type="text" placeholder="مثال: علي حسين" />
            </div>
            <div>
              <label>البريد أو الهاتف</label>
              <input id="newStaffIdent" type="text" placeholder="ali@restaurant.iq" />
            </div>
            <div>
              <label>الدور الوظيفي</label>
              <select id="newStaffRole">
                <option value="operator">مشرف المطعم</option>
                <option value="coordinator">منسق الفائض</option>
                <option value="auditor">محاسب / مدقق</option>
                <option value="owner">مدير النظام / المالك</option>
              </select>
            </div>
            <div>
              <label>كلمة المرور</label>
              <input id="newStaffPass" type="password" placeholder="4 أحرف على الأقل" />
            </div>
          </div>
          <button type="button" onclick="addStaffUser()">إنشاء حساب موظف</button>
        </section>
      </div>

      <section class="card">
        <div class="card-header">
          <h2>إدارة فريق العمل وصلاحيات الموظفين</h2>
          <button type="button" class="outline sm" onclick="loadStaffList()">تحديث قائمة الموظفين</button>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>الاسم</th>
                <th>البريد / الهاتف</th>
                <th>الدور الحالي</th>
                <th>الحالة</th>
                <th>تغيير الدور / الحالة</th>
              </tr>
            </thead>
            <tbody id="staffListBody">
              <tr><td colspan="6">سجّل دخولك كمدير نظام لإدارة فريق العمل.</td></tr>
            </tbody>
          </table>
        </div>
      </section>

      <section class="card">
        <div class="card-header">
          <h2>مندوبو المبيعات والعمولات (توظيف وعمولات الإحالة)</h2>
        </div>
        <div class="form-grid">
          <div>
            <label>اسم المندوب</label>
            <input id="repName" type="text" placeholder="مثال: مصطفى أحمد" />
          </div>
          <div>
            <label>كود الإحالة</label>
            <input id="repCode" type="text" placeholder="مثال: MUSTAFA20" />
          </div>
          <div>
            <label>نسبة العمولة (%)</label>
            <input id="repComm" type="number" min="1" max="50" value="15" />
          </div>
        </div>
        <button type="button" class="secondary" onclick="createSalesRep()">إضافة مندوب مبيعات</button>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>المندوب</th>
                <th>الكود</th>
                <th>العمولة</th>
                <th>عدد المطاعم</th>
                <th>العمولة المستحقة</th>
              </tr>
            </thead>
            <tbody id="repsBody"></tbody>
          </table>
        </div>
      </section>

      <section class="card">
        <div class="card-header">
          <h2>سجل الرقابة ونشاط الموظفين (Audit Log)</h2>
          <button type="button" class="outline sm" onclick="loadAuditLogs()">تحديث السجل</button>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>الوقت</th>
                <th>الموظف</th>
                <th>الصلاحية</th>
                <th>العملية</th>
                <th>التفاصيل</th>
              </tr>
            </thead>
            <tbody id="auditBody">
              <tr><td colspan="6">سجّل دخولك بصلاحية مدير أو مدقق لعرض سجل النشاط.</td></tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  </main>

  <script>
    const PLAN_META = {
      trial: { label: "تجربة مجانية (14 يوماً)", monthly: 0, staff: 2 },
      basic_lite: { label: "الباقة الأساسية", monthly: 25000, staff: 5 },
      branches_pack: { label: "باقة الفروع (حتى 5 فروع)", monthly: 60000, staff: 20 },
      pro: { label: "باقة المؤسسات الكبرى", monthly: 120000, staff: 100 }
    };

    let authToken = "";
    try { authToken = localStorage.getItem("smp_token") || ""; } catch (_) {}
    let activeRestaurantId = null;
    let latestLogId = null;
    let governorates = [];

    function setText(id, val) {
      const el = document.getElementById(id);
      if (el) el.textContent = val;
    }

    function setHtml(id, val) {
      const el = document.getElementById(id);
      if (el) el.innerHTML = val;
    }

    async function safeParseResponse(res) {
      const rawText = await res.text();
      try {
        return JSON.parse(rawText);
      } catch (_) {
        return { detail: rawText || `خطأ HTTP (${res.status})` };
      }
    }

    function formatApiError(data, fallback = "تعذر تنفيذ العملية") {
      if (!data) return fallback;
      if (typeof data.detail === "string") return data.detail;
      if (Array.isArray(data.detail)) {
        return data.detail
          .map(e => (typeof e === "string" ? e : (e.msg || JSON.stringify(e))))
          .join(" — ");
      }
      return fallback;
    }

    function openPanel(panelId) {
      document.querySelectorAll(".nav-tab").forEach(t => t.classList.toggle("active", t.dataset.panel === panelId));
      document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === panelId));
      if (panelId === "panel-analytics") loadAnalytics();
      if (panelId === "panel-team") {
        loadSalesReps();
        if (authToken) {
          loadStaffList();
          loadAuditLogs();
        }
      }
    }

    function authHeaders() {
      const h = { "Content-Type": "application/json" };
      if (authToken) h["Authorization"] = "Bearer " + authToken;
      return h;
    }

    function addIngredientRow(defaults = {}) {
      const container = document.getElementById("ingredientsContainer");
      if (!container) return;
      const row = document.createElement("div");
      row.className = "ing-row";
      row.innerHTML = `
        <div>
          <label>اسم المكون</label>
          <input type="text" class="ing-name" placeholder="مثال: دجاج" value="${defaults.name || ""}" />
        </div>
        <div>
          <label>الكمية / حصة</label>
          <input type="number" step="0.01" class="ing-qty" value="${defaults.qty || 0.15}" />
        </div>
        <div>
          <label>الوحدة</label>
          <select class="ing-unit">
            <option value="كغم">كغم</option>
            <option value="لتر">لتر</option>
            <option value="قطعة">قطعة</option>
          </select>
        </div>
        <div>
          <label>سعر الوحدة (د.ع)</label>
          <input type="number" step="250" class="ing-cost" value="${defaults.cost || 0}" />
        </div>
        <div>
          <label>المخزون المتوفر</label>
          <input type="number" step="1" class="ing-stock" value="${defaults.stock || 40}" />
        </div>
        <button type="button" class="danger" onclick="this.parentElement.remove()">حذف</button>
      `;
      container.appendChild(row);
    }

    function updatePricingBanner() {
      const planEl = document.getElementById("restPlan");
      const cycleEl = document.getElementById("restCycle");
      const setupChk = document.getElementById("setupServiceChk");
      if (!planEl || !cycleEl) return;
      const plan = planEl.value;
      const cycle = cycleEl.value;
      const setupExtra = (setupChk && setupChk.checked && plan !== "trial") ? 50000 : 0;
      const meta = PLAN_META[plan] || PLAN_META.basic_lite;
      const setupText = setupExtra > 0 ? ` + <strong>${setupExtra.toLocaleString()} د.ع</strong> إعداد كامل` : "";
      if (cycle === "annual") {
        const total = meta.monthly * 10 + setupExtra;
        const saved = meta.monthly * 2;
        setHtml("pricingBanner",
          `<strong>${meta.label} — اشتراك سنوي:</strong> المبلغ <strong>${total.toLocaleString()} د.ع</strong>${setupText} (توفير ${saved.toLocaleString()} د.ع) • حتى <strong>${meta.staff}</strong> موظف.`
        );
      } else {
        const total = meta.monthly + setupExtra;
        setHtml("pricingBanner",
          `<strong>${meta.label} — اشتراك شهري:</strong> المبلغ <strong>${total.toLocaleString()} د.ع</strong>${setupText} • حتى <strong>${meta.staff}</strong> موظف.`
        );
      }
    }

    async function initApp() {
      try {
        addIngredientRow({ name: "رز", qty: 0.15, cost: 1500, stock: 50 });
        updatePricingBanner();
        await loadOverview();
        await refreshMe();
        await loadDishesAndStock();
        await loadLogs();
        await loadAnalytics();
        await loadSalesReps();
        if (authToken) {
          await loadStaffList();
          await loadAuditLogs();
        }
      } catch (err) {
        console.error("initApp error:", err);
      }
    }

    async function loadOverview() {
      try {
        const res = await fetch("/");
        const data = await safeParseResponse(res);
        governorates = data.iraq_governorates || [];
        const citySel = document.getElementById("restCity");
        if (citySel && governorates.length) {
          citySel.innerHTML = governorates.map(g => `<option value="${g.name}">${g.name}</option>`).join("");
        }
        setText("storageBadge",
          data.storage_engine === "postgresql" ? "قاعدة بيانات: PostgreSQL دائمة" : "قاعدة بيانات: SQLite محلية"
        );

        if (data.model_info) {
          setText("kpiMae",
            data.model_info.cv_mae !== null && data.model_info.cv_mae !== undefined ? `${data.model_info.cv_mae} زبون` : "-"
          );
          setText("kpiSamples",
            `سجلات فعلية: ${data.model_info.actual_records_used} / إجمالي ${data.model_info.samples_count}`
          );
        }

        if (data.active_restaurant) {
          const r = data.active_restaurant;
          activeRestaurantId = r.id;
          setText("activeRestBar",
            `${r.name || ""} (${r.city || "كركوك"}) • ${r.plan_label || ""} (${r.billing_cycle_label || ""})`
          );
          setText("kpiRest", r.name || "-");
          setText("kpiCity", `المحافظة: ${r.city || "كركوك"}`);
          setText("kpiPlan", r.plan_label || "-");
          setText("kpiSubStatus", r.subscription_active !== false ? `نشط — ${r.billing_cycle_label || "شهري"}` : "منتهي — جدّد الاشتراك");
        }
        await loadRestaurants();
      } catch (err) {
        console.error("loadOverview error:", err);
      }
    }

    async function refreshMe() {
      if (!authToken) {
        setHtml("staffBadgeBox", '<span class="badge">غير مسجّل دخول</span>');
        setText("kpiStaff", "زائر / وضع تجريبي");
        setText("kpiRole", "سجّل الدخول لتفعيل الصلاحيات");
        return;
      }
      try {
        const res = await fetch("/auth/me", { headers: authHeaders() });
        const data = await safeParseResponse(res);
        if (data.authenticated && data.user) {
          setHtml("staffBadgeBox",
            `مسجّل باسم: <strong>${data.user.full_name}</strong> <span class="badge badge-ok">${data.user.role_label}</span>`
          );
          setText("kpiStaff", data.user.full_name);
          setText("kpiRole", data.user.role_label);
        } else {
          logoutStaff();
        }
      } catch (_) {}
    }

    async function loginStaff() {
      try {
        const res = await fetch("/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            phone_or_email: document.getElementById("loginIdent").value.trim(),
            password: document.getElementById("loginPass").value,
          }),
        });
        const data = await safeParseResponse(res);
        if (!res.ok) {
          setText("staffMsg", formatApiError(data, "تعذر تسجيل الدخول"));
          return;
        }
        authToken = data.token;
        try { localStorage.setItem("smp_token", authToken); } catch (_) {}
        setText("staffMsg", "تم تسجيل الدخول بنجاح.");
        await refreshMe();
        await loadStaffList();
        await loadAuditLogs();
      } catch (err) {
        setText("staffMsg", "خطأ اتصال: " + err.message);
      }
    }

    function logoutStaff() {
      authToken = "";
      try { localStorage.removeItem("smp_token"); } catch (_) {}
      setHtml("staffBadgeBox", '<span class="badge">غير مسجّل دخول</span>');
      setText("kpiStaff", "زائر / وضع تجريبي");
      setText("kpiRole", "سجّل الدخول لتفعيل الصلاحيات");
      setHtml("staffListBody", '<tr><td colspan="6">سجّل دخولك كمدير نظام لإدارة فريق العمل.</td></tr>');
      setHtml("auditBody", '<tr><td colspan="6">تم تسجيل الخروج.</td></tr>');
    }

    async function changeMyPassword() {
      try {
        const res = await fetch("/auth/change-password", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            old_password: document.getElementById("oldPassInput").value,
            new_password: document.getElementById("newPassInput").value,
          }),
        });
        const data = await safeParseResponse(res);
        setText("staffMsg", res.ok
          ? "تم تحديث كلمة المرور بنجاح."
          : formatApiError(data, "تعذر تحديث كلمة المرور")
        );
      } catch (err) {
        setText("staffMsg", "خطأ اتصال: " + err.message);
      }
    }

    async function addStaffUser() {
      try {
        const res = await fetch("/staff", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            full_name: document.getElementById("newStaffName").value.trim(),
            phone_or_email: document.getElementById("newStaffIdent").value.trim(),
            role: document.getElementById("newStaffRole").value,
            password: document.getElementById("newStaffPass").value,
          }),
        });
        const data = await safeParseResponse(res);
        setText("staffMsg", res.ok
          ? `تم إنشاء حساب: ${data.user.full_name}`
          : formatApiError(data, "تعذر إنشاء الحساب")
        );
        if (res.ok) {
          await loadStaffList();
          await loadAuditLogs();
        }
      } catch (err) {
        setText("staffMsg", "خطأ اتصال: " + err.message);
      }
    }

    async function loadStaffList() {
      try {
        const res = await fetch("/staff", { headers: authHeaders() });
        const data = await safeParseResponse(res);
        if (!res.ok) {
          setHtml("staffListBody", `<tr><td colspan="6">${formatApiError(data, "غير مصرح")}</td></tr>`);
          return;
        }
        const staffList = data.staff || [];
        setHtml("staffListBody", staffList.map(s => `
          <tr>
            <td>#${s.id}</td>
            <td><strong>${s.full_name}</strong></td>
            <td>${s.phone_or_email}</td>
            <td><span class="badge badge-ok">${s.role_label}</span></td>
            <td>${s.is_active ? '<span class="badge badge-ok">نشط</span>' : '<span class="badge badge-danger">موقوف</span>'}</td>
            <td>
              <button type="button" class="outline sm" onclick="toggleStaffActive(${s.id}, ${!s.is_active})">${s.is_active ? "إيقاف" : "تفعيل"}</button>
            </td>
          </tr>
        `).join(""));
      } catch (_) {}
    }

    async function toggleStaffActive(staffId, nextActive) {
      try {
        const res = await fetch(`/staff/${staffId}`, {
          method: "PATCH",
          headers: authHeaders(),
          body: JSON.stringify({ is_active: nextActive }),
        });
        const data = await safeParseResponse(res);
        setText("staffMsg", res.ok ? "تم تحديث حالة الموظف." : formatApiError(data, "تعذر التحديث"));
        if (res.ok) {
          await loadStaffList();
          await loadAuditLogs();
        }
      } catch (_) {}
    }

    async function createSalesRep() {
      try {
        const res = await fetch("/sales-reps", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            full_name: document.getElementById("repName").value.trim(),
            referral_code: document.getElementById("repCode").value.trim(),
            commission_pct: Number(document.getElementById("repComm").value || 15),
          }),
        });
        const data = await safeParseResponse(res);
        setText("staffMsg", res.ok ? `تمت إضافة المندوب: ${data.rep.full_name}` : formatApiError(data, "تعذر الإضافة"));
        if (res.ok) await loadSalesReps();
      } catch (_) {}
    }

    async function loadSalesReps() {
      try {
        const res = await fetch("/sales-reps");
        const data = await safeParseResponse(res);
        const reps = data.reps || [];
        setHtml("repsBody", reps.length
          ? reps.map(r => `
              <tr>
                <td><strong>${r.full_name}</strong></td>
                <td><span class="badge badge-ok">${r.referral_code}</span></td>
                <td>${r.commission_pct}%</td>
                <td>${r.referred_restaurants_count}</td>
                <td><strong>${Number(r.estimated_commission_iqd).toLocaleString()} د.ع</strong></td>
              </tr>
            `).join("")
          : '<tr><td colspan="5">لا يوجد مندوبون مسجلون بعد.</td></tr>'
        );
      } catch (_) {}
    }

    async function runPrediction() {
      const box = document.getElementById("predBox");
      if (!box) return;
      box.style.display = "block";
      box.innerHTML = "<div>جاري حساب التوقع والكميات...</div>";

      try {
        const prevCust = Number(document.getElementById("prevCustomers").value || 0);
        const res = await fetch("/predict", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            restaurant_id: activeRestaurantId,
            day_of_week: document.getElementById("dayOfWeek").value,
            prev_customers: prevCust,
            temperature_c: Number(document.getElementById("tempC").value || 22),
            is_holiday: Number(document.getElementById("isHoliday").value),
            has_event: Number(document.getElementById("hasEvent").value),
            is_rainy: Number(document.getElementById("isRainy").value),
            auto_weather: document.getElementById("autoWeatherChk").checked,
            deduct_stock: document.getElementById("deductStockChk").checked,
          }),
        });
        const data = await safeParseResponse(res);
        if (!res.ok) {
          box.innerHTML = `<div class="alert-warn">${formatApiError(data, "حدث خطأ أثناء الحساب")}</div>`;
          return;
        }
        latestLogId = data.log_id;
        const logIdInput = document.getElementById("actualLogId");
        if (logIdInput) logIdInput.value = data.log_id;

        const zeroPrevWarn = prevCust === 0
          ? '<div class="alert-warn">ملاحظة: أدخلت «زبائن الأمس = 0». تأكد من الرقم الصحيح لزيادة دقة التوقع.</div>'
          : "";
        const ingsHtml = (data.ingredients_summary || []).map(i =>
          `<li><strong>${i.ingredient}:</strong> ${i.total_quantity} ${i.unit} (المتبقي بالمخزون: ${i.remaining_after_prep} ${i.unit})</li>`
        ).join("");
        const alertsHtml = (data.low_stock_alerts || []).map(a => `<div class="alert-warn">${a}</div>`).join("");

        box.innerHTML = `
          <div class="result-metrics">
            <div class="metric-box"><span>رقم السجل</span><strong>#${data.log_id}</strong></div>
            <div class="metric-box"><span>الزبائن المتوقعون</span><strong>${data.predicted_customers} زبون</strong></div>
            <div class="metric-box"><span>تكلفة المواد</span><strong>${Number(data.estimated_food_cost).toLocaleString()} ${data.currency || "د.ع"}</strong></div>
            <div class="metric-box"><span>الإيراد المتوقع</span><strong>${Number(data.estimated_revenue).toLocaleString()} ${data.currency || "د.ع"}</strong></div>
            <div class="metric-box"><span>الهدر المتوقع</span><strong>${data.predicted_waste_kg} كغم</strong></div>
          </div>
          <div><strong>التوصية التشغيلية:</strong> ${data.action_suggestion}</div>
          <ul style="margin:10px 0 0;padding-inline-start:20px;font-size:0.88rem;">${ingsHtml}</ul>
          ${zeroPrevWarn}
          ${alertsHtml}
        `;
        await loadLogs();
        await loadDishesAndStock();
        await loadAnalytics();
      } catch (err) {
        box.innerHTML = `<div class="alert-warn">تعذر الاتصال بالخادم: ${err.message}</div>`;
      }
    }

    async function generateWhatsApp(kind) {
      try {
        const q = activeRestaurantId ? `?restaurant_id=${activeRestaurantId}&kind=${kind}` : `?kind=${kind}`;
        const res = await fetch("/whatsapp/briefing" + q);
        const data = await safeParseResponse(res);
        const ta = document.getElementById("waTextArea");
        if (ta) ta.value = res.ok ? data.message : formatApiError(data, "تعذر توليد الرسالة");
        const copyEl = document.getElementById("waCopyMsg");
        if (copyEl) {
          copyEl.style.display = "none";
          copyEl.textContent = "";
        }
      } catch (_) {}
    }

    async function copyWhatsAppText() {
      const ta = document.getElementById("waTextArea");
      const txt = ta ? ta.value : "";
      if (!txt) return;
      try {
        await navigator.clipboard.writeText(txt);
      } catch (_) {}
      const copyEl = document.getElementById("waCopyMsg");
      if (copyEl) {
        copyEl.style.display = "none";
        copyEl.textContent = "";
      }
    }

    async function saveActualAndSurplus() {
      try {
        let logId = Number(document.getElementById("actualLogId").value || 0);
        if (!logId || logId < 1) {
          logId = latestLogId || 0;
        }
        if (!logId || logId < 1) {
          const q = activeRestaurantId ? `?restaurant_id=${activeRestaurantId}&limit=1` : "?limit=1";
          const logsRes = await fetch("/logs" + q);
          const logsData = await safeParseResponse(logsRes);
          if (logsData.logs && logsData.logs.length > 0) {
            logId = Number(logsData.logs[0].id);
          }
        }

        const actual = Number(document.getElementById("actualCustomers").value);
        const action = document.getElementById("surplusAction").value;
        const kg = Number(document.getElementById("surplusKg").value || 0);

        if (!logId || logId < 1) {
          setText("actualMsg", "احسب توقعاً أولاً لتوليد رقم سجل (#).");
          return;
        }
        document.getElementById("actualLogId").value = logId;

        if (!actual || actual < 1) {
          setText("actualMsg", "أدخل عدد الزبائن الفعليين (1 فأكثر).");
          return;
        }
        if (action !== "none" && kg <= 0) {
          setText("actualMsg", "أدخل كمية الفائض (أكبر من 0 كغم).");
          return;
        }

        const res = await fetch("/actuals", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            log_id: logId,
            actual_customers: actual,
            surplus_action: action,
            surplus_kg: kg,
          }),
        });
        const data = await safeParseResponse(res);
        setText("actualMsg", res.ok
          ? `تم حفظ النتيجة الفعلية (${actual} زبون) وتحديث النموذج.`
          : formatApiError(data, "تعذر الحفظ")
        );
        if (res.ok) {
          document.getElementById("actualCustomers").value = "";
          await loadOverview();
          await loadLogs();
          await loadAnalytics();
        }
      } catch (err) {
        setText("actualMsg", "تعذر الاتصال بالخادم: " + err.message);
      }
    }

    async function loadLogs() {
      try {
        const q = activeRestaurantId ? `?restaurant_id=${activeRestaurantId}&limit=15` : "?limit=15";
        const res = await fetch("/logs" + q);
        const data = await safeParseResponse(res);
        const logs = data.logs || [];
        if (!logs.length) {
          setHtml("logsBody", '<tr><td colspan="9">لا توجد سجلات بعد.</td></tr>');
          return;
        }
        latestLogId = Number(logs[0].id);
        const logIdInput = document.getElementById("actualLogId");
        if (logIdInput && !Number(logIdInput.value || 0)) {
          logIdInput.value = latestLogId;
        }
        setHtml("logsBody", logs.map(l => {
          const diff = (l.actual_customers !== null && l.actual_customers !== undefined)
            ? (Number(l.actual_customers) - Number(l.predicted_customers))
            : null;
          const diffText = diff === null ? "-" : (diff > 0 ? `+${diff}` : `${diff}`);
          return `
            <tr>
              <td><strong>#${l.id}</strong></td>
              <td>${l.day_of_week}</td>
              <td>${l.predicted_customers}</td>
              <td>${l.actual_customers ? `<span class="badge badge-ok">${l.actual_customers}</span>` : '<span class="badge">بانتظار الإغلاق</span>'}</td>
              <td>${diffText}</td>
              <td>${Number(l.estimated_food_cost || 0).toLocaleString()}</td>
              <td>${l.predicted_waste_kg} كغم</td>
              <td>${l.surplus_action && l.surplus_action !== "none" ? `${l.surplus_action} (${l.surplus_kg} كغم)` : "-"}</td>
              <td><button type="button" class="outline sm" onclick="document.getElementById('actualLogId').value=${l.id};document.getElementById('actualCustomers').focus();">إغلاق</button></td>
            </tr>
          `;
        }).join(""));
      } catch (_) {}
    }

    async function saveMultiIngredientDish() {
      const dishNameVal = document.getElementById("dishName").value.trim();
      const rows = document.querySelectorAll("#ingredientsContainer .ing-row");

      if (!dishNameVal || dishNameVal.length < 2) {
        setText("dishMsg", "أدخل اسم الطبق (حرفان على الأقل).");
        return;
      }

      if (!rows.length) {
        setText("dishMsg", "أضف مكوناً واحداً على الأقل بالضغط على (+ إضافة مكون آخر للطبق).");
        return;
      }

      const ingredients = [];
      let invalidQtyCount = 0;

      rows.forEach(r => {
        const nameInput = r.querySelector(".ing-name") || r.querySelector('input[type="text"]');
        const qtyInput = r.querySelector(".ing-qty") || r.querySelectorAll('input[type="number"]')[0];
        const unitSelect = r.querySelector(".ing-unit") || r.querySelector("select");
        const costInput = r.querySelector(".ing-cost") || r.querySelectorAll('input[type="number"]')[1];
        const stockInput = r.querySelector(".ing-stock") || r.querySelectorAll('input[type="number"]')[2];

        const name = (nameInput ? nameInput.value : "").trim();
        const qty = Number(qtyInput ? qtyInput.value : 0);
        const unit = unitSelect ? unitSelect.value : "كغم";
        const cost = Number(costInput ? costInput.value : 0);
        const stock = Number(stockInput ? stockInput.value : 40);

        if (name && qty > 0) {
          ingredients.push({
            ingredient: name,
            qty_per_portion: qty,
            unit,
            unit_cost: cost,
            stock_qty: stock >= 0 ? stock : 40,
            min_stock_qty: 10
          });
        } else if (name && qty <= 0) {
          invalidQtyCount += 1;
        }
      });

      if (invalidQtyCount > 0 && !ingredients.length) {
        setText("dishMsg", "تأكد أن (الكمية / حصة) أكبر من الصفر للمكون المدخل.");
        return;
      }

      if (!ingredients.length) {
        setText("dishMsg", "أدخل اسم المكون وكميته (أكبر من الصفر) في صف المكون قبل الحفظ.");
        return;
      }

      try {
        const res = await fetch("/dishes", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            restaurant_id: activeRestaurantId,
            name: dishNameVal,
            portions_per_customer: Number(document.getElementById("dishPortions").value || 0.5),
            selling_price: Number(document.getElementById("dishPrice").value || 0),
            ingredients,
          }),
        });
        const data = await safeParseResponse(res);
        setText("dishMsg", res.ok
          ? `تم حفظ الطبق: ${data.dish.name}`
          : formatApiError(data, "تعذر الحفظ")
        );
        if (res.ok) {
          document.getElementById("dishName").value = "";
          await loadDishesAndStock();
        }
      } catch (err) {
        setText("dishMsg", "خطأ اتصال: " + err.message);
      }
    }

    async function loadDishesAndStock() {
      try {
        const q = activeRestaurantId ? `?restaurant_id=${activeRestaurantId}` : "";
        const res = await fetch("/dishes" + q);
        const data = await safeParseResponse(res);
        const dishes = data.dishes || [];
        const stockMap = {};

        if (!dishes.length) {
          setHtml("dishesBody", '<tr><td colspan="6">لا توجد أطباق.</td></tr>');
        } else {
          setHtml("dishesBody", dishes.map(d => {
            (d.recipe || []).forEach(ing => {
              if (!stockMap[ing.ingredient]) stockMap[ing.ingredient] = ing;
            });
            return `
              <tr>
                <td><strong>${d.name}</strong><div style="font-size:0.76rem;color:#64748b;">${(d.recipe || []).map(x => x.ingredient).join(" + ")}</div></td>
                <td>${Number(d.portion_cost).toLocaleString()}</td>
                <td>${Number(d.selling_price).toLocaleString()}</td>
                <td><span class="badge badge-ok">${Number(d.portion_profit).toLocaleString()}</span></td>
                <td>${d.margin_pct}%</td>
                <td><button type="button" class="danger" onclick="deleteDish(${d.id})">حذف</button></td>
              </tr>
            `;
          }).join(""));
        }

        const items = Object.values(stockMap);
        if (!items.length) {
          setHtml("stockBody", '<tr><td colspan="4">لا توجد مواد مسجلة.</td></tr>');
        } else {
          setHtml("stockBody", items.map(s => {
            const low = s.stock_qty <= s.min_stock_qty;
            return `
              <tr>
                <td><strong>${s.ingredient}</strong></td>
                <td>${s.stock_qty} ${s.unit}</td>
                <td>${Number(s.unit_cost).toLocaleString()} د.ع</td>
                <td>${low ? '<span class="badge badge-danger">منخفض</span>' : '<span class="badge badge-ok">جيد</span>'}</td>
              </tr>
            `;
          }).join(""));
        }
      } catch (_) {}
    }

    async function deleteDish(dishId) {
      try {
        const res = await fetch(`/dishes/${dishId}`, { method: "DELETE", headers: authHeaders() });
        if (res.ok) await loadDishesAndStock();
      } catch (_) {}
    }

    async function restockIngredient() {
      try {
        const res = await fetch("/inventory/restock", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            restaurant_id: activeRestaurantId,
            ingredient: document.getElementById("restockIngName").value.trim(),
            add_qty: Number(document.getElementById("restockQty").value || 0),
          }),
        });
        const data = await safeParseResponse(res);
        setText("stockMsg", res.ok
          ? `تمت إضافة الكمية إلى مخزون (${data.ingredient}).`
          : formatApiError(data, "تعذر تحديث المخزون")
        );
        if (res.ok) await loadDishesAndStock();
      } catch (_) {}
    }

    async function runStockReconciliation() {
      const box = document.getElementById("recResultBox");
      if (!box) return;
      box.style.display = "block";
      try {
        const res = await fetch("/inventory/reconcile", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            restaurant_id: activeRestaurantId,
            ingredient: document.getElementById("recIngName").value.trim(),
            actual_qty: Number(document.getElementById("recActualQty").value || 0),
            notes: document.getElementById("recNotes").value.trim(),
          }),
        });
        const data = await safeParseResponse(res);
        if (!res.ok) {
          box.innerHTML = `<div class="alert-warn">${formatApiError(data, "تعذر الجرد")}</div>`;
          return;
        }
        box.innerHTML = `
          <div><strong>نتيجة الجرد (${data.ingredient}):</strong> الرصيد النظري <strong>${data.theoretical_qty}</strong> — الرصيد الفعلي <strong>${data.actual_qty}</strong></div>
          <div style="margin-top:6px;">الفرق: <strong>${data.variance_qty} ${data.unit}</strong> • القيمة المالية للفرق: <strong>${Number(data.variance_cost).toLocaleString()} د.ع</strong></div>
          <div class="alert-warn">${data.alert}</div>
        `;
        await loadDishesAndStock();
      } catch (_) {}
    }

    async function submitPurchaseInvoice() {
      const box = document.getElementById("invResultBox");
      if (!box) return;
      box.style.display = "block";
      try {
        const res = await fetch("/purchases/invoice", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            restaurant_id: activeRestaurantId,
            ingredient: document.getElementById("invIngName").value.trim(),
            qty_purchased: Number(document.getElementById("invQty").value || 0),
            total_invoice_cost: Number(document.getElementById("invTotalCost").value || 0),
          }),
        });
        const data = await safeParseResponse(res);
        if (!res.ok) {
          box.innerHTML = `<div class="alert-warn">${formatApiError(data, "تعذر تسجيل الفاتورة")}</div>`;
          return;
        }
        const driftHtml = (data.margin_alerts || []).map(m => `<div class="alert-warn">${m}</div>`).join("");
        box.innerHTML = `
          <div><strong>تم تحديث سعر (${data.ingredient}):</strong> ${Number(data.old_unit_cost).toLocaleString()} ← <strong>${Number(data.new_unit_cost).toLocaleString()} د.ع</strong></div>
          ${driftHtml || '<div style="margin-top:6px;">هوامش ربح الأطباق مستقرة ضمن الحدود المقبولة.</div>'}
        `;
        await loadDishesAndStock();
      } catch (_) {}
    }

    async function loadAnalytics() {
      try {
        const q = activeRestaurantId ? `?restaurant_id=${activeRestaurantId}` : "";
        const res = await fetch("/analytics/summary" + q);
        const data = await safeParseResponse(res);
        setHtml("analyticsGrid", `
          <div class="kpi-card">
            <div class="kpi-title">إجمالي الإيرادات التقديرية</div>
            <div class="kpi-value">${Number(data.total_revenue || 0).toLocaleString()} د.ع</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-title">إجمالي تكلفة المواد</div>
            <div class="kpi-value">${Number(data.total_food_cost || 0).toLocaleString()} د.ع</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-title">صافي الربح التقديري</div>
            <div class="kpi-value" style="color:#0d9488;">${Number(data.estimated_net_profit || 0).toLocaleString()} د.ع</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-title">إجمالي الفائض المسجّل</div>
            <div class="kpi-value">${Number(data.total_surplus_kg || 0).toLocaleString()} كغم</div>
            <div class="kpi-foot">أيام مغلقة: ${data.closed_days_count} / ${data.total_predictions_count}</div>
          </div>
        `);
      } catch (_) {}
    }

    async function calcDeliveryProfit() {
      const box = document.getElementById("delBox");
      if (!box) return;
      box.style.display = "block";
      try {
        const res = await fetch("/delivery/net-profit", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            restaurant_id: activeRestaurantId,
            orders_count: Number(document.getElementById("delOrders").value || 1),
            avg_order_value: Number(document.getElementById("delAvgVal").value || 0),
            avg_food_cost_per_order: Number(document.getElementById("delFoodCost").value || 0),
            commission_pct: Number(document.getElementById("delCommPct").value || 20),
          }),
        });
        const data = await safeParseResponse(res);
        box.innerHTML = res.ok
          ? `
            <div class="result-metrics">
              <div class="metric-box"><span>إجمالي مبيعات التوصيل</span><strong>${Number(data.gross_sales).toLocaleString()} د.ع</strong></div>
              <div class="metric-box"><span>عمولة التطبيقات</span><strong>${Number(data.commission_deducted).toLocaleString()} د.ع</strong></div>
              <div class="metric-box"><span>صافي الربح الفعلي</span><strong style="color:#0d9488;">${Number(data.net_profit).toLocaleString()} د.ع</strong></div>
              <div class="metric-box"><span>هامش التوصيل</span><strong>${data.net_margin_pct}%</strong></div>
            </div>
            <div>${data.note}</div>
          `
          : `<div class="alert-warn">${formatApiError(data, "تعذر الحساب")}</div>`;
      } catch (_) {}
    }

    async function calcSurplusBreakEven() {
      const box = document.getElementById("surplusCalcBox");
      if (!box) return;
      box.style.display = "block";
      try {
        const res = await fetch("/surplus/break-even", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            restaurant_id: activeRestaurantId,
            leftover_portions: Number(document.getElementById("surplusPortions").value || 1),
            target_discount_pct: Number(document.getElementById("surplusDiscPct").value || 35),
          }),
        });
        const data = await safeParseResponse(res);
        box.innerHTML = res.ok
          ? `
            <div><strong>سعر الحصة بعد الخصم:</strong> ${Number(data.discounted_price_per_portion).toLocaleString()} د.ع (الحد الأدنى لتغطية المواد: <strong>${Number(data.break_even_price_per_portion).toLocaleString()} د.ع</strong>)</div>
            <div style="margin-top:6px;"><strong>استرداد نقدي متوقع:</strong> ${Number(data.expected_cash_recovery).toLocaleString()} د.ع</div>
            <div style="margin-top:8px;background:#fff;padding:10px;border-radius:8px;border:1px solid #ccfbf1;">${data.promo_caption}</div>
          `
          : `<div class="alert-warn">${formatApiError(data, "تعذر الحساب")}</div>`;
      } catch (_) {}
    }

    async function runOwnerSimulation() {
      const box = document.getElementById("simBox");
      if (!box) return;
      box.style.display = "block";
      try {
        const res = await fetch("/analytics/simulate", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            restaurant_id: activeRestaurantId,
            base_customers: Number(document.getElementById("simCustomers").value || 150),
            waste_reduction_pct: Number(document.getElementById("simWasteRed").value || 35),
            operating_days: Number(document.getElementById("simDays").value || 30),
          }),
        });
        const data = await safeParseResponse(res);
        if (!res.ok) {
          box.innerHTML = `<div class="alert-warn">${formatApiError(data, "تعذر إجراء المحاكاة")}</div>`;
          return;
        }
        box.innerHTML = `
          <div class="result-metrics">
            <div class="metric-box"><span>تكلفة المواد للفترة</span><strong>${Number(data.period_food_cost).toLocaleString()} د.ع</strong></div>
            <div class="metric-box"><span>الهدر قبل التحسين</span><strong>${data.baseline_waste_kg} كغم</strong></div>
            <div class="metric-box"><span>الوفر المالي المتوقع</span><strong style="color:#0d9488;">${Number(data.estimated_savings_iqd).toLocaleString()} د.ع</strong></div>
            <div class="metric-box"><span>العائد الصافي بعد الاشتراك</span><strong>${Number(data.net_benefit_after_plan).toLocaleString()} د.ع</strong></div>
          </div>
          <div><strong>الخلاصة للمالك:</strong> ${data.verdict}</div>
        `;
      } catch (_) {}
    }

    async function loadRestaurants() {
      try {
        const res = await fetch("/restaurants");
        const data = await safeParseResponse(res);
        const list = data.restaurants || [];
        setHtml("restaurantsBody", list.map(r => `
          <tr>
            <td><strong>${r.name}</strong></td>
            <td>${r.city}</td>
            <td>${r.plan_label}</td>
            <td>${r.billing_cycle_label}</td>
            <td><span class="badge ${r.subscription_active !== false ? "badge-ok" : "badge-danger"}">${r.subscription_status || "active"}</span></td>
            <td>${r.is_active ? '<span class="badge badge-ok">نشط حالياً</span>' : `<button type="button" class="outline sm" onclick="activateRestaurant(${r.id})">تفعيل</button>`}</td>
          </tr>
        `).join(""));
      } catch (_) {}
    }

    async function createRestaurant() {
      try {
        const city = document.getElementById("restCity").value;
        const geo = governorates.find(g => g.name === city) || { lat: 35.4681, lon: 44.3922 };
        const res = await fetch("/restaurants", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            name: document.getElementById("restName").value.trim(),
            city,
            plan: document.getElementById("restPlan").value,
            billing_cycle: document.getElementById("restCycle").value,
            referral_code: document.getElementById("restRefCode").value.trim(),
            include_setup_service: document.getElementById("setupServiceChk").checked,
            currency: "د.ع",
            latitude: geo.lat,
            longitude: geo.lon,
          }),
        });
        const data = await safeParseResponse(res);
        setText("restMsg", res.ok ? `تمت إضافة الفرع: ${data.restaurant.name}` : formatApiError(data, "تعذر الإضافة"));
        if (res.ok) {
          await loadRestaurants();
          await loadSalesReps();
        }
      } catch (_) {}
    }

    async function activateRestaurant(restId) {
      try {
        const res = await fetch(`/restaurants/${restId}/activate`, { method: "POST", headers: authHeaders() });
        if (res.ok) {
          await loadOverview();
          await loadDishesAndStock();
          await loadLogs();
          await loadAnalytics();
        }
      } catch (_) {}
    }

    async function updateSubscription() {
      if (!activeRestaurantId) return;
      try {
        const nameVal = document.getElementById("restName").value.trim();
        const cityVal = document.getElementById("restCity").value;
        const res = await fetch("/subscription", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            restaurant_id: activeRestaurantId,
            name: nameVal || null,
            city: cityVal || null,
            plan: document.getElementById("restPlan").value,
            billing_cycle: document.getElementById("restCycle").value,
            include_setup_service: document.getElementById("setupServiceChk").checked,
            subscription_status: "active",
          }),
        });
        const data = await safeParseResponse(res);
        setText("restMsg", res.ok
          ? `تم تحديث المطعم والاشتراك: ${data.restaurant.name} — ${data.restaurant.plan_label} (${data.restaurant.billing_cycle_label})`
          : formatApiError(data, "تعذر التحديث")
        );
        if (res.ok) await loadOverview();
      } catch (_) {}
    }

    async function loadAuditLogs() {
      try {
        const q = activeRestaurantId ? `?restaurant_id=${activeRestaurantId}&limit=25` : "?limit=25";
        const res = await fetch("/audit-logs" + q, { headers: authHeaders() });
        const data = await safeParseResponse(res);
        if (!res.ok) {
          setHtml("auditBody", `<tr><td colspan="6">${formatApiError(data, "غير مصرح بعرض السجل")}</td></tr>`);
          return;
        }
        const logs = data.logs || [];
        setHtml("auditBody", logs.length
          ? logs.map(l => `
              <tr>
                <td>${l.id}</td>
                <td>${l.created_at}</td>
                <td>${l.actor_name}</td>
                <td>${l.actor_role_label || l.actor_role}</td>
                <td>${l.action}</td>
                <td>${l.details}</td>
              </tr>
            `).join("")
          : '<tr><td colspan="6">لا توجد سجلات نشاط بعد.</td></tr>'
        );
      } catch (_) {}
    }

    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", initApp);
    } else {
      initApp();
    }
  </script>
</body>
</html>"""


@app.post("/auth/login")
def auth_login(req: StaffLoginRequest):
    ident = req.phone_or_email.strip()
    with get_db() as db:
        row = db.execute(
            "SELECT * FROM staff_users WHERE lower(phone_or_email) = lower(?) AND is_active = 1",
            (ident,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="بيانات الدخول غير صحيحة أو الحساب متوقف.")
    user = dict(row)
    if not verify_secret_against_stored(user.get("password_hash"), req.password):
        raise HTTPException(status_code=401, detail="كلمة المرور غير صحيحة.")
    token = issue_staff_token(int(user["id"]), str(user["role"]))
    try:
        allowed_ids = json.loads(user.get("allowed_restaurant_ids") or "[]")
    except Exception:
        allowed_ids = []
    rest_id = int(allowed_ids[0]) if allowed_ids else int(get_active_restaurant_raw()["id"])
    write_audit_log(rest_id, "login", f"تسجيل دخول ({user['full_name']})", {"id": int(user["id"]), "full_name": user["full_name"], "role": user["role"]})
    return {
        "token": token,
        "user": {
            "id": int(user["id"]),
            "full_name": user["full_name"],
            "phone_or_email": user["phone_or_email"],
            "role": user["role"],
            "role_label": ROLE_LABELS_AR.get(user["role"], user["role"]),
            "allowed_restaurant_ids": allowed_ids,
        },
    }


@app.post("/auth/change-password")
def auth_change_password(req: ChangePasswordRequest, authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    if not staff:
        raise HTTPException(status_code=401, detail="يرجى تسجيل الدخول أولاً.")
    with get_db() as db:
        row = db.execute("SELECT password_hash FROM staff_users WHERE id = ?", (int(staff["id"]),)).fetchone()
        if not row or not verify_secret_against_stored(row["password_hash"], req.old_password):
            raise HTTPException(status_code=400, detail="كلمة المرور الحالية غير صحيحة.")
        db.execute(
            "UPDATE staff_users SET password_hash = ? WHERE id = ?",
            (hash_secret(req.new_password), int(staff["id"])),
        )
    write_audit_log(int(get_active_restaurant_raw()["id"]), "change_password", "تغيير كلمة مرور الحساب", staff)
    return {"status": "ok"}


@app.get("/auth/me")
def auth_me(authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    if not staff:
        return {"authenticated": False, "user": None}
    return {"authenticated": True, "user": staff}


@app.get("/staff")
def list_staff_users(authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    if not staff or staff.get("role") != "owner":
        raise HTTPException(status_code=403, detail="عرض وإدارة الموظفين متاحة لمدير النظام فقط.")
    with get_db() as db:
        rows_db = db.execute(
            "SELECT id, full_name, phone_or_email, role, allowed_restaurant_ids, is_active, created_at FROM staff_users ORDER BY id ASC"
        ).fetchall()
    out = []
    for r in rows_db:
        d = dict(r)
        d["is_active"] = bool(d.get("is_active"))
        d["role_label"] = ROLE_LABELS_AR.get(d["role"], d["role"])
        out.append(d)
    return {"staff": out}


@app.post("/staff")
def create_staff_user(req: StaffCreateRequest, authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    if not staff or staff.get("role") != "owner":
        raise HTTPException(status_code=403, detail="إضافة الموظفين متاحة لمدير النظام فقط.")
    active_rest = resolve_restaurant(None)
    with get_db() as db:
        cnt_row = db.execute("SELECT COUNT(*) AS cnt FROM staff_users").fetchone()
        curr_staff_cnt = cnt_row["cnt"] if db.is_pg else cnt_row[0]
        if curr_staff_cnt >= int(active_rest["max_staff"]):
            raise HTTPException(status_code=400, detail="تم بلوغ الحد الأقصى للموظفين في الباقة الحالية.")
        ident = req.phone_or_email.strip()
        existing = db.execute("SELECT id FROM staff_users WHERE lower(phone_or_email) = lower(?)", (ident,)).fetchone()
        if existing:
            raise HTTPException(status_code=400, detail="هذا البريد أو الهاتف مسجّل مسبقاً.")
        now_iso = datetime.now().isoformat(timespec="seconds")
        allowed = [int(x) for x in req.allowed_restaurant_ids] if req.allowed_restaurant_ids else [int(active_rest["id"])]
        new_id = db.insert_returning_id(
            """
            INSERT INTO staff_users (full_name, phone_or_email, password_hash, role, allowed_restaurant_ids, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, 1, ?)
            """,
            (req.full_name.strip(), ident, hash_secret(req.password), req.role, json.dumps(allowed), now_iso),
        )
    write_audit_log(allowed[0], "create_staff", f"إضافة موظف: {req.full_name.strip()}", staff)
    return {
        "status": "ok",
        "user": {
            "id": new_id,
            "full_name": req.full_name.strip(),
            "phone_or_email": ident,
            "role": req.role,
            "role_label": ROLE_LABELS_AR.get(req.role, req.role),
            "allowed_restaurant_ids": allowed,
        },
    }


@app.patch("/staff/{staff_id}")
def update_staff_user(staff_id: int, req: StaffUpdateRequest, authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    if not staff or staff.get("role") != "owner":
        raise HTTPException(status_code=403, detail="تعديل حسابات الموظفين متاح لمدير النظام فقط.")
    with get_db() as db:
        row = db.execute("SELECT id, full_name, role, is_active FROM staff_users WHERE id = ?", (int(staff_id),)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="الموظف غير موجود.")
        next_role = req.role or str(row["role"])
        next_active = int(req.is_active) if req.is_active is not None else int(row["is_active"])
        db.execute(
            "UPDATE staff_users SET role = ?, is_active = ? WHERE id = ?",
            (next_role, next_active, int(staff_id)),
        )
    write_audit_log(int(get_active_restaurant_raw()["id"]), "update_staff", f"تحديث الموظف #{staff_id}: حالة={next_active}, دور={next_role}", staff)
    return {"status": "ok", "id": int(staff_id), "role": next_role, "is_active": bool(next_active)}


@app.get("/sales-reps")
def list_sales_reps():
    restaurants = [sanitize_restaurant_public(r) for r in get_restaurants_raw()]
    with get_db() as db:
        rows_db = db.execute("SELECT * FROM sales_reps WHERE is_active = 1 ORDER BY id ASC").fetchall()
    out = []
    for r in rows_db:
        d = dict(r)
        code = str(d["referral_code"]).strip().upper()
        matched_rests = [rest for rest in restaurants if str(rest.get("referral_code") or "").strip().upper() == code]
        total_billed = sum(float(rest.get("charged_price_iqd") or 0.0) for rest in matched_rests)
        comm_iqd = round(total_billed * (float(d.get("commission_pct") or 15.0) / 100.0), 0)
        d["referred_restaurants_count"] = len(matched_rests)
        d["estimated_commission_iqd"] = comm_iqd
        out.append(d)
    return {"reps": out}


@app.post("/sales-reps")
def create_sales_rep(req: SalesRepCreateRequest, authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    require_role_and_restaurant(staff, {"owner"}, int(get_active_restaurant_raw()["id"]))
    clean_code = req.referral_code.strip().upper()
    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_db() as db:
        existing = db.execute("SELECT id FROM sales_reps WHERE upper(referral_code) = ?", (clean_code,)).fetchone()
        if existing:
            raise HTTPException(status_code=400, detail="كود الإحالة مستخدم مسبقاً.")
        new_id = db.insert_returning_id(
            """
            INSERT INTO sales_reps (full_name, referral_code, commission_pct, is_active, created_at)
            VALUES (?, ?, ?, 1, ?)
            """,
            (req.full_name.strip(), clean_code, float(req.commission_pct), now_iso),
        )
    return {"status": "ok", "rep": {"id": new_id, "full_name": req.full_name.strip(), "referral_code": clean_code, "commission_pct": float(req.commission_pct)}}


@app.get("/restaurants")
def list_restaurants():
    return {"restaurants": [sanitize_restaurant_public(r) for r in get_restaurants_raw()]}


@app.post("/restaurants")
def create_restaurant(req: RestaurantCreateRequest, authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    require_role_and_restaurant(staff, {"owner"}, int(get_active_restaurant_raw()["id"]))
    now_iso = datetime.now().isoformat(timespec="seconds")
    days_valid = 365 if req.billing_cycle == "annual" else (14 if req.plan == "trial" else 30)
    exp_iso = (datetime.now() + timedelta(days=days_valid)).isoformat(timespec="seconds")
    status = "trial" if req.plan == "trial" else "active"
    setup_paid = 1 if req.include_setup_service else 0
    ref_code = req.referral_code.strip().upper()
    with get_db() as db:
        new_id = db.insert_returning_id(
            """
            INSERT INTO restaurants (
                name, city, plan, billing_cycle, currency, latitude, longitude, pin_code,
                subscription_status, subscription_expires_at, setup_fee_paid, referral_code, is_active, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?, 0, ?)
            """,
            (req.name.strip(), req.city.strip(), req.plan, req.billing_cycle, req.currency.strip(), float(req.latitude), float(req.longitude), status, exp_iso, setup_paid, ref_code, now_iso),
        )
        for d in DEFAULT_DISHES:
            db.execute(
                """
                INSERT INTO restaurant_dishes (restaurant_id, name, portions_per_customer, selling_price, recipe_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (new_id, d["name"], d["portions_per_customer"], float(d.get("selling_price", 0.0)), json.dumps(d["recipe"], ensure_ascii=False)),
            )
    write_audit_log(new_id, "create_restaurant", f"إضافة مطعم: {req.name.strip()}", staff)
    return {"status": "ok", "restaurant": resolve_restaurant(new_id)}


@app.post("/restaurants/{restaurant_id}/activate")
def activate_restaurant(restaurant_id: int, authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    require_role_and_restaurant(staff, {"owner", "operator", "coordinator", "auditor"}, int(restaurant_id))
    resolve_restaurant_raw(restaurant_id)
    with get_db() as db:
        db.execute("UPDATE restaurants SET is_active = 0")
        db.execute("UPDATE restaurants SET is_active = 1 WHERE id = ?", (int(restaurant_id),))
    write_audit_log(int(restaurant_id), "activate_restaurant", f"تفعيل المطعم #{restaurant_id}", staff)
    return {"status": "ok", "active_restaurant": resolve_restaurant(restaurant_id)}


@app.post("/subscription")
def update_subscription(req: SubscriptionUpdateRequest, authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    rest = resolve_restaurant_raw(req.restaurant_id)
    rest_id = int(rest["id"])
    require_role_and_restaurant(staff, {"owner"}, rest_id)
    days_valid = 365 if req.billing_cycle == "annual" else (14 if req.plan == "trial" else 30)
    exp_iso = (datetime.now() + timedelta(days=days_valid)).isoformat(timespec="seconds")
    next_name = req.name.strip() if req.name else str(rest["name"])
    next_city = req.city.strip() if req.city else str(rest.get("city") or "كركوك")
    next_curr = req.currency.strip() if req.currency else str(rest.get("currency") or "د.ع")
    setup_paid = 1 if (req.include_setup_service or rest.get("setup_fee_paid")) else 0
    geo = next((g for g in IRAQ_GOVERNORATES if g["name"] == next_city), None)
    next_lat = float(geo["lat"]) if geo else float(rest["latitude"])
    next_lon = float(geo["lon"]) if geo else float(rest["longitude"])

    with get_db() as db:
        db.execute(
            """
            UPDATE restaurants
            SET name = ?, city = ?, currency = ?, latitude = ?, longitude = ?,
                plan = ?, billing_cycle = ?, subscription_status = ?, subscription_expires_at = ?, setup_fee_paid = ?
            WHERE id = ?
            """,
            (next_name, next_city, next_curr, next_lat, next_lon, req.plan, req.billing_cycle, req.subscription_status, exp_iso, setup_paid, rest_id),
        )
    write_audit_log(rest_id, "update_subscription", f"تحديث الاشتراك إلى {req.plan} ({req.billing_cycle})", staff)
    return {"status": "ok", "restaurant": resolve_restaurant(rest_id)}


@app.get("/dishes")
def list_dishes(restaurant_id: Optional[int] = Query(None)):
    rest = resolve_restaurant(restaurant_id)
    return {"restaurant_id": rest["id"], "dishes": get_dishes(int(rest["id"]))}


@app.post("/dishes")
def create_dish(req: DishCreateRequest, authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    rest = resolve_restaurant(req.restaurant_id)
    rest_id = int(rest["id"])
    require_role_and_restaurant(staff, {"owner", "operator"}, rest_id)
    ensure_subscription_active(rest_id)

    current_dishes = get_dishes(rest_id)
    if len(current_dishes) >= int(rest["max_dishes"]):
        raise HTTPException(status_code=400, detail="تم بلوغ الحد الأقصى للأطباق في الباقة الحالية.")

    recipe = []
    portion_cost = 0.0
    for item in req.ingredients:
        unit_cost = infer_default_unit_cost(item.ingredient, item.unit_cost)
        portion_cost += float(item.qty_per_portion) * unit_cost
        recipe.append({
            "ingredient": item.ingredient.strip(),
            "qty_per_portion": float(item.qty_per_portion),
            "unit": item.unit.strip() or "كغم",
            "unit_cost": unit_cost,
            "stock_qty": float(item.stock_qty),
            "min_stock_qty": float(item.min_stock_qty),
        })

    portion_cost = round(portion_cost, 2)
    selling_price = effective_selling_price(float(req.selling_price), portion_cost)

    with get_db() as db:
        new_id = db.insert_returning_id(
            """
            INSERT INTO restaurant_dishes (restaurant_id, name, portions_per_customer, selling_price, recipe_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (rest_id, req.name.strip(), float(req.portions_per_customer), selling_price, json.dumps(recipe, ensure_ascii=False)),
        )
    try:
        write_audit_log(rest_id, "create_dish", f"إضافة طبق متعدد المكونات: {req.name.strip()}", staff)
    except Exception:
        pass
    created = next((x for x in get_dishes(rest_id) if int(x["id"]) == new_id), None)
    return {"status": "ok", "dish": created}


@app.post("/inventory/restock")
def restock_inventory(req: StockRestockRequest, authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    rest = resolve_restaurant(req.restaurant_id)
    rest_id = int(rest["id"])
    require_role_and_restaurant(staff, {"owner", "operator"}, rest_id)
    ensure_subscription_active(rest_id)

    target_name = req.ingredient.strip().lower()
    updated = False
    with get_db() as db:
        rows_db = db.execute("SELECT id, recipe_json FROM restaurant_dishes WHERE restaurant_id = ?", (rest_id,)).fetchall()
        for r in rows_db:
            try:
                recipe = json.loads(r["recipe_json"])
            except Exception:
                recipe = []
            changed = False
            for ing in recipe:
                if str(ing.get("ingredient", "")).strip().lower() == target_name:
                    ing["stock_qty"] = round(float(ing.get("stock_qty", 0.0) or 0.0) + float(req.add_qty), 2)
                    changed = True
                    updated = True
            if changed:
                db.execute("UPDATE restaurant_dishes SET recipe_json = ? WHERE id = ?", (json.dumps(recipe, ensure_ascii=False), int(r["id"])))

    if not updated:
        raise HTTPException(status_code=404, detail="المكون غير موجود في وصفات الأطباق الحالية.")
    write_audit_log(rest_id, "restock_inventory", f"تعبئة مخزون ({req.ingredient.strip()}) بمقدار +{req.add_qty}", staff)
    return {"status": "ok", "ingredient": req.ingredient.strip()}


@app.post("/inventory/reconcile")
def reconcile_stock(req: StockReconcileRequest, authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    rest = resolve_restaurant(req.restaurant_id)
    rest_id = int(rest["id"])
    require_role_and_restaurant(staff, {"owner", "operator", "auditor"}, rest_id)
    ensure_subscription_active(rest_id)

    target_name = req.ingredient.strip().lower()
    found_unit = "كغم"
    found_cost = 2500.0
    theoretical_qty = None

    with get_db() as db:
        rows_db = db.execute("SELECT id, recipe_json FROM restaurant_dishes WHERE restaurant_id = ?", (rest_id,)).fetchall()
        for r in rows_db:
            try:
                recipe = json.loads(r["recipe_json"])
            except Exception:
                recipe = []
            changed = False
            for ing in recipe:
                if str(ing.get("ingredient", "")).strip().lower() == target_name:
                    if theoretical_qty is None:
                        theoretical_qty = float(ing.get("stock_qty", 0.0) or 0.0)
                    found_unit = str(ing.get("unit", "كغم"))
                    found_cost = infer_default_unit_cost(str(ing.get("ingredient", "")), float(ing.get("unit_cost", 0.0) or 0.0))
                    ing["stock_qty"] = round(float(req.actual_qty), 2)
                    changed = True
            if changed:
                db.execute("UPDATE restaurant_dishes SET recipe_json = ? WHERE id = ?", (json.dumps(recipe, ensure_ascii=False), int(r["id"])))

        if theoretical_qty is None:
            raise HTTPException(status_code=404, detail="المادة غير موجودة في المخزون.")

        variance_qty = round(float(req.actual_qty) - float(theoretical_qty), 2)
        variance_cost = round(variance_qty * found_cost, 2)
        now_iso = datetime.now().isoformat(timespec="seconds")
        db.execute(
            """
            INSERT INTO stock_reconciliations (restaurant_id, ingredient, unit, theoretical_qty, actual_qty, variance_qty, variance_cost, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (rest_id, req.ingredient.strip(), found_unit, round(theoretical_qty, 2), round(float(req.actual_qty), 2), variance_qty, variance_cost, req.notes.strip(), now_iso),
        )

    if variance_qty < -0.05:
        alert_msg = f"تنبيه عجز/هدر خفي: نقص {abs(variance_qty)} {found_unit} بقيمة {abs(variance_cost):,.0f} {rest['currency']} — راجع حركة الصرف والمخزن."
    elif variance_qty > 0.05:
        alert_msg = f"زيادة عن الرصيد النظري: +{variance_qty} {found_unit} — تحقق من عدم إدخال فاتورة شراء أو تسوية."
    else:
        alert_msg = "الجرد مطابق تماماً للرصيد النظري دون أي عجز."

    write_audit_log(rest_id, "reconcile_stock", f"جرد ({req.ingredient.strip()}): نظري={theoretical_qty} فعلي={req.actual_qty} فرق={variance_qty}", staff)
    return {
        "status": "ok",
        "ingredient": req.ingredient.strip(),
        "unit": found_unit,
        "theoretical_qty": round(theoretical_qty, 2),
        "actual_qty": round(float(req.actual_qty), 2),
        "variance_qty": variance_qty,
        "variance_cost": variance_cost,
        "alert": alert_msg,
    }


@app.post("/purchases/invoice")
def record_purchase_invoice(req: PurchaseInvoiceRequest, authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    rest = resolve_restaurant(req.restaurant_id)
    rest_id = int(rest["id"])
    require_role_and_restaurant(staff, {"owner", "operator", "auditor"}, rest_id)
    ensure_subscription_active(rest_id)

    new_unit_cost = round(float(req.total_invoice_cost) / float(req.qty_purchased), 2)
    target_name = req.ingredient.strip().lower()
    old_unit_cost = new_unit_cost
    updated_any = False

    with get_db() as db:
        rows_db = db.execute("SELECT id, recipe_json FROM restaurant_dishes WHERE restaurant_id = ?", (rest_id,)).fetchall()
        for r in rows_db:
            try:
                recipe = json.loads(r["recipe_json"])
            except Exception:
                recipe = []
            changed = False
            for ing in recipe:
                if str(ing.get("ingredient", "")).strip().lower() == target_name:
                    old_unit_cost = infer_default_unit_cost(str(ing.get("ingredient", "")), float(ing.get("unit_cost", 0.0) or 0.0))
                    ing["unit_cost"] = new_unit_cost
                    ing["stock_qty"] = round(float(ing.get("stock_qty", 0.0) or 0.0) + float(req.qty_purchased), 2)
                    changed = True
                    updated_any = True
            if changed:
                db.execute("UPDATE restaurant_dishes SET recipe_json = ? WHERE id = ?", (json.dumps(recipe, ensure_ascii=False), int(r["id"])))

    if not updated_any:
        raise HTTPException(status_code=404, detail="المادة غير موجودة في وصفات الأطباق.")

    margin_alerts = []
    for dish in get_dishes(rest_id):
        if any(str(x.get("ingredient", "")).strip().lower() == target_name for x in dish.get("recipe", [])):
            if dish["margin_pct"] < 25.0:
                margin_alerts.append(
                    f"تنبيه هامش الربح في ({dish['name']}): انخفض الهامش إلى {dish['margin_pct']}% بعد ارتفاع سعر المادة."
                )

    write_audit_log(
        rest_id,
        "purchase_invoice",
        f"فاتورة شراء ({req.ingredient.strip()}): {req.qty_purchased} بسعر وحدة {new_unit_cost:,.0f}",
        staff,
    )
    return {
        "status": "ok",
        "ingredient": req.ingredient.strip(),
        "old_unit_cost": old_unit_cost,
        "new_unit_cost": new_unit_cost,
        "margin_alerts": margin_alerts,
    }


@app.post("/delivery/net-profit")
def calc_delivery_net_profit(req: DeliveryProfitRequest):
    rest = resolve_restaurant(req.restaurant_id)
    orders = int(req.orders_count)
    gross_sales = round(orders * float(req.avg_order_value), 2)
    commission_deducted = round(gross_sales * (float(req.commission_pct) / 100.0), 2)
    food_cost_total = round(orders * float(req.avg_food_cost_per_order), 2)
    packaging_total = round(orders * float(req.packaging_cost_per_order), 2)
    net_profit = round(gross_sales - commission_deducted - food_cost_total - packaging_total, 2)
    net_margin_pct = round((net_profit / gross_sales) * 100.0, 1) if gross_sales > 0 else 0.0

    note = (
        f"صافي ربح التوصيل إيجابي ({net_profit:,.0f} {rest['currency']})."
        if net_profit >= 0
        else f"تنبيه: التوصيل يحقق خسارة صافية ({net_profit:,.0f} {rest['currency']}) بسبب العمولة والتغليف — راجع التسعير."
    )
    return {
        "gross_sales": gross_sales,
        "commission_deducted": commission_deducted,
        "food_cost_total": food_cost_total,
        "packaging_total": packaging_total,
        "net_profit": net_profit,
        "net_margin_pct": net_margin_pct,
        "note": note,
    }


@app.post("/surplus/break-even")
def calc_surplus_break_even(req: SurplusBreakEvenRequest):
    rest = resolve_restaurant(req.restaurant_id)
    dishes = get_dishes(int(rest["id"]))
    chosen = None
    if req.dish_id is not None:
        chosen = next((d for d in dishes if int(d["id"]) == int(req.dish_id)), None)
    if chosen is None and dishes:
        chosen = dishes[0]

    portion_cost = float(chosen["portion_cost"]) if chosen else 2500.0
    base_price = float(chosen["selling_price"]) if chosen else round(portion_cost * 1.75, 2)
    dish_name = str(chosen["name"]) if chosen else "الوجبات المتبقية"

    discounted_price = round(base_price * (1.0 - float(req.target_discount_pct) / 100.0), 0)
    break_even_price = round(portion_cost * 1.05, 0)
    is_above_breakeven = discounted_price >= break_even_price
    expected_cash = round(discounted_price * int(req.leftover_portions), 0)

    promo_caption = (
        f"عرض مسائي محدود ({int(req.target_discount_pct)}% خصم) على ({dish_name}): "
        f"{int(req.leftover_portions)} حصة فقط بسعر {int(discounted_price):,} {rest['currency']} بدلاً من {int(base_price):,} {rest['currency']} — احجز الآن قبل النفاد."
    )
    return {
        "dish_name": dish_name,
        "leftover_portions": int(req.leftover_portions),
        "portion_cost": portion_cost,
        "break_even_price_per_portion": break_even_price,
        "discounted_price_per_portion": discounted_price,
        "is_above_breakeven": is_above_breakeven,
        "expected_cash_recovery": expected_cash,
        "promo_caption": promo_caption,
    }


@app.get("/whatsapp/briefing")
def whatsapp_briefing(
    restaurant_id: Optional[int] = Query(None),
    kind: Literal["kitchen", "purchasing", "owner_closing"] = Query("kitchen"),
):
    rest = resolve_restaurant(restaurant_id)
    dishes = get_dishes(int(rest["id"]))

    with get_db() as db:
        latest_row = db.execute(
            """
            SELECT id, day_of_week, predicted_customers, actual_customers,
                   estimated_food_cost, estimated_revenue, predicted_waste_kg, surplus_kg
            FROM prediction_logs
            WHERE restaurant_id = ?
            ORDER BY id DESC LIMIT 1
            """,
            (int(rest["id"]),),
        ).fetchone()

    pred_cust = int(latest_row["predicted_customers"]) if latest_row else 120
    _, ingredients_summary, _, food_cost, rev, waste_kg, _, _, _ = calculate_from_dishes(pred_cust, dishes, 0, 0)

    if kind == "kitchen":
        lines = [
            f"*ورقة تحضير المطبخ — {rest['name']}*",
            f"الزبائن المتوقعون: *{pred_cust}*",
            "الكميات المطلوبة للتحضير:",
        ]
        for ing in ingredients_summary:
            lines.append(f"- {ing['ingredient']}: *{ing['total_quantity']} {ing['unit']}*")
        msg = "\n".join(lines)
    elif kind == "purchasing":
        low_items = [x for x in ingredients_summary if x["remaining_after_prep"] <= x["min_stock_qty"]]
        target_list = low_items if low_items else ingredients_summary
        lines = [
            f"*قائمة التجهيز والتسوق — {rest['name']} ({rest['city']})*",
            "المواد المطلوب تأمينها:",
        ]
        for ing in target_list:
            need_qty = max(5.0, round(ing["total_quantity"] - ing["stock_qty"] + ing["min_stock_qty"], 1))
            lines.append(f"- {ing['ingredient']}: *{need_qty} {ing['unit']}*")
        msg = "\n".join(lines)
    else:
        actual_c = latest_row["actual_customers"] if (latest_row and latest_row["actual_customers"]) else "لم يُغلق بعد"
        surplus_k = float(latest_row["surplus_kg"] or 0.0) if latest_row else 0.0
        lines = [
            f"*تقرير الإغلاق المسائي للمالك — {rest['name']}*",
            f"الزبائن المتوقعون: *{pred_cust}* | الفعلي: *{actual_c}*",
            f"تكلفة المواد التقديرية: *{food_cost:,.0f} {rest['currency']}*",
            f"الإيراد التقديري: *{rev:,.0f} {rest['currency']}*",
            f"الهدر المتوقع: *{waste_kg} كغم* | الفائض المسجّل: *{surplus_k} كغم*",
        ]
        msg = "\n".join(lines)

    return {"kind": kind, "restaurant_name": rest["name"], "message": msg}


@app.delete("/dishes/{dish_id}")
def delete_dish(dish_id: int, authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    with get_db() as db:
        row = db.execute("SELECT id, restaurant_id, name FROM restaurant_dishes WHERE id = ?", (int(dish_id),)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="الطبق غير موجود.")
        rest_id = int(row["restaurant_id"])
        dish_name = str(row["name"])
        require_role_and_restaurant(staff, {"owner", "operator"}, rest_id)
        db.execute("DELETE FROM restaurant_dishes WHERE id = ?", (int(dish_id),))
    write_audit_log(rest_id, "delete_dish", f"حذف طبق: {dish_name}", staff)
    return {"status": "ok", "deleted_id": int(dish_id)}


@app.get("/logs")
def get_logs(restaurant_id: Optional[int] = Query(None), limit: int = Query(30, ge=1, le=200)):
    rest = resolve_restaurant(restaurant_id)
    with get_db() as db:
        rows_db = db.execute(
            """
            SELECT id, restaurant_id, created_at, day_of_week, predicted_customers,
                   actual_customers, estimated_food_cost, estimated_revenue,
                   predicted_waste_kg, predicted_waste_cost,
                   surplus_action, surplus_kg, surplus_value
            FROM prediction_logs
            WHERE restaurant_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(rest["id"]), int(limit)),
        ).fetchall()
    return {"logs": [dict(r) for r in rows_db]}


@app.get("/logs/export.csv")
def export_logs_csv(restaurant_id: Optional[int] = Query(None)):
    rest = resolve_restaurant(restaurant_id)
    with get_db() as db:
        rows_db = db.execute(
            """
            SELECT id, created_at, day_of_week, predicted_customers, actual_customers,
                   estimated_food_cost, estimated_revenue, predicted_waste_kg, surplus_action, surplus_kg
            FROM prediction_logs
            WHERE restaurant_id = ?
            ORDER BY id DESC
            """,
            (int(rest["id"]),),
        ).fetchall()
    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output)
    writer.writerow(["ID", "Date", "Day", "Predicted", "Actual", "FoodCost", "Revenue", "WasteKg", "SurplusAction", "SurplusKg"])
    for r in rows_db:
        writer.writerow([
            r["id"], r["created_at"], r["day_of_week"], r["predicted_customers"],
            r["actual_customers"] or "", r["estimated_food_cost"], r["estimated_revenue"],
            r["predicted_waste_kg"], r["surplus_action"] or "", r["surplus_kg"] or 0,
        ])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=smart_meal_logs.csv"},
    )


@app.get("/analytics/summary")
def analytics_summary(restaurant_id: Optional[int] = Query(None)):
    rest = resolve_restaurant(restaurant_id)
    with get_db() as db:
        rows_db = db.execute(
            """
            SELECT estimated_food_cost, estimated_revenue, predicted_waste_cost, actual_customers, surplus_kg
            FROM prediction_logs
            WHERE restaurant_id = ?
            """,
            (int(rest["id"]),),
        ).fetchall()
    total_cost = sum(float(r["estimated_food_cost"] or 0.0) for r in rows_db)
    total_rev = sum(float(r["estimated_revenue"] or 0.0) for r in rows_db)
    total_waste_cost = sum(float(r["predicted_waste_cost"] or 0.0) for r in rows_db)
    total_surplus_kg = sum(float(r["surplus_kg"] or 0.0) for r in rows_db)
    closed_cnt = sum(1 for r in rows_db if r["actual_customers"] is not None and int(r["actual_customers"]) > 0)
    return {
        "total_predictions_count": len(rows_db),
        "closed_days_count": closed_cnt,
        "total_food_cost": round(total_cost, 2),
        "total_revenue": round(total_rev, 2),
        "total_waste_cost": round(total_waste_cost, 2),
        "total_surplus_kg": round(total_surplus_kg, 2),
        "estimated_net_profit": round(max(0.0, total_rev - total_cost), 2),
    }


@app.post("/analytics/simulate")
def simulate_owner_roi(req: ScenarioSimRequest):
    rest = resolve_restaurant(req.restaurant_id)
    dishes = get_dishes(int(rest["id"]))
    _, _, _, daily_cost, _, daily_waste_kg, daily_waste_cost, _, _ = calculate_from_dishes(
        int(req.base_customers), dishes, 0, 0
    )
    days = int(req.operating_days)
    period_food_cost = round(daily_cost * days, 2)
    baseline_waste_kg = round(daily_waste_kg * days, 2)
    saved_waste_cost = round(daily_waste_cost * (float(req.waste_reduction_pct) / 100.0) * days, 2)
    plan_cost = float(rest["monthly_price_iqd"]) if days <= 31 else float(rest["charged_price_iqd"])
    net_benefit = round(saved_waste_cost - plan_cost, 2)
    verdict = (
        f"الوفر المتوقع ({saved_waste_cost:,.0f} د.ع) يغطي تكلفة الباقة ويحقق فائضاً صافياً تقديرياً ({net_benefit:,.0f} د.ع)."
        if net_benefit >= 0
        else "في هذا الحجم التجريبي، ركّز على الباقة الأساسية أو التجريبية حتى يرتفع حجم التشغيل اليومي."
    )
    return {
        "period_food_cost": period_food_cost,
        "baseline_waste_kg": baseline_waste_kg,
        "estimated_savings_iqd": saved_waste_cost,
        "plan_cost_iqd": plan_cost,
        "net_benefit_after_plan": net_benefit,
        "verdict": verdict,
    }


@app.post("/actuals")
def record_actuals(req: ActualUpdateRequest, authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    action_clean = req.surplus_action or "none"
    if action_clean != "none" and float(req.surplus_kg) <= 0.0:
        raise HTTPException(status_code=400, detail="أدخل كمية الفائض (أكبر من 0 كغم) عند تحديد تصرف للفائض.")

    with get_db() as db:
        row = db.execute("SELECT id, restaurant_id FROM prediction_logs WHERE id = ?", (int(req.log_id),)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="سجل التنبؤ غير موجود.")
        rest_id = int(row["restaurant_id"])
        require_role_and_restaurant(staff, {"owner", "operator", "coordinator"}, rest_id)
        ensure_subscription_active(rest_id)
        db.execute(
            """
            UPDATE prediction_logs
            SET actual_customers = ?, surplus_action = ?, surplus_kg = ?, surplus_value = ?, discount_percent = ?
            WHERE id = ?
            """,
            (
                int(req.actual_customers),
                action_clean,
                float(req.surplus_kg),
                float(req.surplus_value),
                float(req.discount_percent),
                int(req.log_id),
            ),
        )
    train_model()
    write_audit_log(rest_id, "update_actuals", f"إغلاق السجل #{req.log_id}: {req.actual_customers} زبون فعلي", staff)
    return {"status": "ok", "log_id": int(req.log_id), "model_info": last_training_info}


@app.get("/audit-logs")
def get_audit_logs(
    restaurant_id: Optional[int] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    authorization: Optional[str] = Header(None),
):
    staff = get_current_staff(authorization)
    if not staff or staff.get("role") not in ("owner", "auditor"):
        raise HTTPException(status_code=403, detail="عرض سجل النشاط متاح لمدير النظام أو المدقق فقط.")
    rest = resolve_restaurant(restaurant_id)
    with get_db() as db:
        rows_db = db.execute(
            """
            SELECT id, restaurant_id, actor_name, actor_role, action, details, created_at
            FROM audit_logs
            WHERE restaurant_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(rest["id"]), int(limit)),
        ).fetchall()
    logs = []
    for r in rows_db:
        d = dict(r)
        d["actor_role_label"] = ROLE_LABELS_AR.get(d["actor_role"], d["actor_role"])
        logs.append(d)
    return {"logs": logs}


@app.post("/predict")
def predict_endpoint(req: PredictionRequest, authorization: Optional[str] = Header(None)):
    staff = get_current_staff(authorization)
    rest_raw = resolve_restaurant_raw(req.restaurant_id)
    rest_id = int(rest_raw["id"])
    require_role_and_restaurant(staff, {"owner", "operator", "coordinator", "auditor"}, rest_id)
    ensure_subscription_active(rest_id)

    day = req.day_of_week.strip()
    if day not in DAYS:
        raise HTTPException(status_code=400, detail=f"يوم غير صالح. القيم المسموحة: {', '.join(DAYS)}")

    if req.auto_weather:
        lat = req.latitude if req.latitude is not None else float(rest_raw["latitude"])
        lon = req.longitude if req.longitude is not None else float(rest_raw["longitude"])
        is_rainy, temp_c, _ = fetch_live_weather(lat, lon)
    else:
        is_rainy = int(req.is_rainy if req.is_rainy is not None else 0)
        temp_c = float(req.temperature_c if req.temperature_c is not None else 22.0)

    row_df = pd.DataFrame([{
        "day_of_week": day,
        "is_holiday": int(req.is_holiday),
        "has_event": int(req.has_event),
        "prev_customers": int(req.prev_customers),
        "is_rainy": int(is_rainy),
        "temperature_c": float(temp_c),
    }])

    predicted_customers = predict_hybrid_customers(row_df)
    dishes = get_dishes(rest_id)
    (
        dish_breakdown,
        ingredients_summary,
        low_stock_alerts,
        estimated_food_cost,
        estimated_revenue,
        predicted_waste_kg,
        predicted_waste_cost,
        suggestion,
        _,
    ) = calculate_from_dishes(predicted_customers, dishes, is_rainy, int(req.has_event))

    if req.deduct_stock:
        consumed_map = {f"{x['ingredient']}__{x['unit']}": float(x["total_quantity"]) for x in ingredients_summary}
        deduct_inventory_stock(rest_id, consumed_map)
        for item in ingredients_summary:
            item["stock_qty"] = max(0.0, round(item["stock_qty"] - item["total_quantity"], 2))

    rice_kg = sum(x["total_quantity"] for x in ingredients_summary if x["ingredient"] in ("رز", "تمن", "rice"))
    chicken_kg = sum(x["total_quantity"] for x in ingredients_summary if x["ingredient"] in ("دجاج", "chicken"))
    meat_kg = sum(x["total_quantity"] for x in ingredients_summary if x["ingredient"] in ("لحم", "meat", "beef"))

    now_iso = datetime.now().isoformat(timespec="seconds")
    log_id = save_prediction_log({
        "restaurant_id": rest_id,
        "log_period": req.log_period,
        "created_at": now_iso,
        "day_of_week": day,
        "is_holiday": int(req.is_holiday),
        "has_event": int(req.has_event),
        "prev_customers": int(req.prev_customers),
        "is_rainy": int(is_rainy),
        "temperature_c": float(temp_c),
        "predicted_customers": predicted_customers,
        "rice_kg": round(rice_kg, 2),
        "chicken_kg": round(chicken_kg, 2),
        "meat_kg": round(meat_kg, 2),
        "suggested_payload": {"dishes": dish_breakdown, "ingredients": ingredients_summary, "estimated_revenue": estimated_revenue},
        "estimated_food_cost": estimated_food_cost,
        "estimated_revenue": estimated_revenue,
        "predicted_waste_kg": predicted_waste_kg,
        "predicted_waste_cost": predicted_waste_cost,
        "action_suggestion": suggestion,
    })

    write_audit_log(
        rest_id,
        "predict",
        f"تنبؤ ليوم {DAY_NAMES_AR.get(day, day)}: {predicted_customers} زبون (سجل #{log_id})",
        staff,
    )

    return {
        "log_id": log_id,
        "restaurant_id": rest_id,
        "currency": rest_raw["currency"],
        "predicted_customers": predicted_customers,
        "estimated_food_cost": estimated_food_cost,
        "estimated_revenue": estimated_revenue,
        "predicted_waste_kg": predicted_waste_kg,
        "predicted_waste_cost": predicted_waste_cost,
        "action_suggestion": suggestion,
        "low_stock_alerts": low_stock_alerts,
        "ingredients_summary": ingredients_summary,
        "dish_breakdown": dish_breakdown,
    }