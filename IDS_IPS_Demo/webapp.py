# =========================================================
#  Intelligent IDS/IPS Demo (Streamlit)
#  - Loads trained model + preprocessor from ../joblib/
#  - Supports: Single Flow / Batch CSV / Advanced JSON
# =========================================================

import os
import json
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse

# ---------- PATHS ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOBLIB_DIR = os.path.join(BASE_DIR, "..", "joblib")

MODEL_PATHS = [
    os.path.join(JOBLIB_DIR, "model_rf_best.joblib"),
    os.path.join(JOBLIB_DIR, "rf_model_best.joblib"),
    os.path.join(JOBLIB_DIR, "model.joblib"),
    os.path.join(BASE_DIR, "..", "results", "model_rf_best.joblib"),
]
PREPROC_PATHS = [os.path.join(JOBLIB_DIR, "preprocessor.joblib")]
SCALER_PATH = os.path.join(JOBLIB_DIR, "scaler.joblib")
ENCODER_PATH = os.path.join(JOBLIB_DIR, "encoder.joblib")

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="IDS/IPS Model Demo", layout="centered")
st.title("Intelligent IDS/IPS — Web Demo")
st.caption("ระบบตรวจจับการบุกรุกเครือข่าย: วิเคราะห์ Flow Traffic ว่าเป็นปกติ (Benign) หรือผิดปกติ (Attack)")

# =========================================================
#               HELPER: ALIGN COLUMNS & CLEAN DATA
# =========================================================
def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """ปรับ dtype ให้ถูกต้อง, แปลงค่าผิดรูปแบบ และลบค่าว่าง"""
    df = df.copy()

    # แยกคอลัมน์ตัวเลขและหมวดหมู่
    numeric_cols = [
        "dur", "sbytes", "dbytes", "spkts", "dpkts", "sttl", "dttl",
        "sport", "dsport", "smeansz", "dmeansz", "sintpkt", "dintpkt"
    ]
    cat_cols = ["proto", "state", "service"]

    # ตัวเลข: แปลงให้เป็น float (ถ้า string ก็ coercion)
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # หมวดหมู่: แปลงเป็น string + lowercase + strip
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()

    # เติม missing ด้วยค่า default
    df = df.fillna(0)

    return df


def align_columns(df, reference_cols):
    """เติมคอลัมน์ที่หายไปให้ครบตาม preprocessor.feature_names_in_"""
    missing = set(reference_cols) - set(df.columns)
    if missing:
        st.warning(f"พบคอลัมน์หายไป {len(missing)} columns — จะเติมค่า default 0 ให้")
        for col in missing:
            df[col] = 0
    # จัดเรียงตาม preprocessor เดิม
    return df[reference_cols]


# =========================================================
#               LOAD ARTIFACTS
# =========================================================
@st.cache_resource(show_spinner=True)
def load_model_and_preprocessor():
    model = None
    for p in MODEL_PATHS:
        if os.path.exists(p):
            model = joblib.load(p)
            model_path = p
            break
    if model is None:
        raise FileNotFoundError("ไม่พบไฟล์โมเดลใน ../joblib/ (เช็คชื่อไฟล์: model_rf_best.joblib)")

    preproc = None
    for p in PREPROC_PATHS:
        if os.path.exists(p):
            preproc = joblib.load(p)
            preproc_path = p
            break

    scaler = encoder = None
    if preproc is None:
        if os.path.exists(SCALER_PATH):
            scaler = joblib.load(SCALER_PATH)
        if os.path.exists(ENCODER_PATH):
            encoder = joblib.load(ENCODER_PATH)
        if scaler is None and encoder is None:
            raise FileNotFoundError("ไม่พบ preprocessor.joblib หรือ scaler.joblib/encoder.joblib")
        preproc_path = "(scaler + encoder)"

    return model, preproc, scaler, encoder, model_path, preproc_path


with st.spinner("กำลังโหลดโมเดลและตัวแปลงข้อมูล..."):
    model, PREPROC_PIPE, SCALER, ENCODER, MODEL_USED, PREPROC_USED = load_model_and_preprocessor()

st.info(f"ใช้งานโมเดลจาก: {os.path.basename(MODEL_USED)} | ตัวแปลง: {os.path.basename(PREPROC_USED) if isinstance(PREPROC_USED, str) else PREPROC_USED}")

# =========================================================
#               PREPROCESSING
# =========================================================
def _ensure_2d(X):
    if sparse.issparse(X):
        X = X.toarray()
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    return X


def preprocess_df(df: pd.DataFrame) -> np.ndarray:
    """ทำความสะอาดข้อมูลและแปลงให้พร้อมเข้าโมเดล"""
    df = clean_dataframe(df)

    if PREPROC_PIPE is not None:
        if hasattr(PREPROC_PIPE, "feature_names_in_"):
            ref_cols = PREPROC_PIPE.feature_names_in_
            df = align_columns(df, ref_cols)
        try:
            X = PREPROC_PIPE.transform(df)
        except Exception as e:
            st.error("เกิดข้อผิดพลาดระหว่างการแปลงข้อมูล — ตรวจสอบคอลัมน์และชนิดข้อมูลอีกครั้ง")
            st.exception(e)
            raise e
        return _ensure_2d(X)

    # fallback: ใช้ scaler + encoder แยก
    num_df = df.select_dtypes(include=[np.number])
    cat_df = df.select_dtypes(exclude=[np.number])

    X_num = SCALER.transform(num_df) if SCALER is not None and not num_df.empty else None
    X_cat = ENCODER.transform(cat_df) if ENCODER is not None and not cat_df.empty else None

    if X_num is None and X_cat is None:
        raise ValueError("ไม่มีข้อมูลให้แปลง (คอลัมน์ว่าง)")
    if X_num is None:
        X = X_cat
    elif X_cat is None:
        X = X_num
    else:
        X = np.concatenate([X_num, X_cat], axis=1)

    return _ensure_2d(X)


def predict_scores(X: np.ndarray):
    pred = model.predict(X)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        raw = model.decision_function(X)
        scores = 1 / (1 + np.exp(-np.clip(raw, -20, 20)))
    else:
        scores = pred.astype(float)
    return pred, scores

# =========================================================
#               UI: SELECT MODE
# =========================================================
st.markdown("---")
mode = st.radio(
    "เลือกโหมดการทดสอบ",
    [
        "Single Flow",
        "อัปโหลดไฟล์ CSV",
        "Advanced JSON (กำหนดฟีเจอร์เอง)",
    ],
)

DEFAULT_COLUMNS = {
    "dur": 0.10,
    "proto": "tcp",
    "state": "CON",
    "sbytes": 350,
    "dbytes": 1200,
    "spkts": 3,
    "dpkts": 2,
    "sttl": 64,
    "dttl": 64,
}

# =========================================================
#               MODE 1: Single Flow
# =========================================================
if mode == "Single Flow":
    st.subheader("กรอกข้อมูล Flow เพื่อทดสอบเดี่ยว")
    c1, c2 = st.columns(2)
    with c1:
        dur = st.number_input("dur", 0.0, None, float(DEFAULT_COLUMNS["dur"]))
        proto = st.selectbox("proto", ["tcp", "udp", "icmp"])
        state = st.text_input("state", value=DEFAULT_COLUMNS["state"])
        sbytes = st.number_input("sbytes", 0.0, None, float(DEFAULT_COLUMNS["sbytes"]))
        dbytes = st.number_input("dbytes", 0.0, None, float(DEFAULT_COLUMNS["dbytes"]))
    with c2:
        spkts = st.number_input("spkts", 0, None, int(DEFAULT_COLUMNS["spkts"]))
        dpkts = st.number_input("dpkts", 0, None, int(DEFAULT_COLUMNS["dpkts"]))
        sttl = st.number_input("sttl", 0, None, int(DEFAULT_COLUMNS["sttl"]))
        dttl = st.number_input("dttl", 0, None, int(DEFAULT_COLUMNS["dttl"]))

    df = pd.DataFrame([{
        "dur": dur, "proto": proto, "state": state,
        "sbytes": sbytes, "dbytes": dbytes,
        "spkts": spkts, "dpkts": dpkts, "sttl": sttl, "dttl": dttl,
    }])

    if st.button("Predict"):
        try:
            X = preprocess_df(df)
            pred, scores = predict_scores(X)
            is_attack = int(pred[0]) == 1
            score = float(scores[0])
            if is_attack:
                st.error(f"Attack Detected!  (Confidence: {score:.2%})")
            else:
                st.success(f"Normal Traffic  (Confidence: {(1 - score):.2%})")
            st.dataframe(df)
        except Exception as e:
            st.exception(e)

# =========================================================
#               MODE 2: Batch CSV
# =========================================================
elif mode == "อัปโหลดไฟล์ CSV":
    st.subheader("อัปโหลดไฟล์ CSV เพื่อวิเคราะห์ Flow Traffic")
    st.caption("ระบบจะเก็บไฟล์ไว้ชั่วคราวในโฟลเดอร์ temp_uploads/ เพื่อวิเคราะห์")

    TEMP_DIR = os.path.join(BASE_DIR, "temp_uploads")
    os.makedirs(TEMP_DIR, exist_ok=True)

    sample_df = pd.DataFrame([DEFAULT_COLUMNS])
    csv_sample = sample_df.to_csv(index=False).encode("utf-8")
    st.download_button("ดาวน์โหลด CSV ตัวอย่าง", data=csv_sample,
                       file_name="sample_flow.csv", mime="text/csv")

    uploaded_file = st.file_uploader("ลากไฟล์มาวาง หรือ Browse เพื่ออัปโหลดไฟล์ CSV", type=["csv"])
    if uploaded_file is not None:
        temp_path = os.path.join(TEMP_DIR, uploaded_file.name)
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.success(f"อัปโหลดสำเร็จ: {uploaded_file.name}")
        df = pd.read_csv(temp_path)
        st.dataframe(df.head())

        if st.button("เริ่มวิเคราะห์ไฟล์"):
            try:
                X = preprocess_df(df)
                preds, scores = predict_scores(X)
                res = df.copy()
                res["Prediction"] = np.where(preds == 1, "Attack", "Normal")
                res["Confidence"] = np.round(scores, 4)
                st.success("วิเคราะห์เสร็จสิ้น")
                st.dataframe(res.head(30))
                st.bar_chart(res["Prediction"].value_counts())
                csv_bytes = res.to_csv(index=False).encode("utf-8")
                st.download_button("ดาวน์โหลดผลลัพธ์ (CSV)",
                                   data=csv_bytes, file_name="predictions.csv", mime="text/csv")
            except Exception as e:
                st.error("เกิดข้อผิดพลาดระหว่างการวิเคราะห์")
                st.exception(e)

# =========================================================
#               MODE 3: Advanced JSON
# =========================================================
elif mode == "Advanced JSON (กำหนดฟีเจอร์เอง)":
    st.subheader("ป้อนข้อมูลฟีเจอร์เองในรูปแบบ JSON")
    example = json.dumps(DEFAULT_COLUMNS, indent=2)
    txt = st.text_area("ใส่ JSON หนึ่งแถวของฟีเจอร์", value=example, height=220)

    if st.button("Predict (JSON)"):
        try:
            row = json.loads(txt)
            df = pd.DataFrame([row])
            X = preprocess_df(df)
            pred, scores = predict_scores(X)
            is_attack = int(pred[0]) == 1
            score = float(scores[0])
            if is_attack:
                st.error(f"Attack Detected!  (Confidence: {score:.2%})")
            else:
                st.success(f"Normal Traffic  (Confidence: {(1 - score):.2%})")
            st.dataframe(df)
        except Exception as e:
            st.exception(e)

# =========================================================
#               FOOTER
# =========================================================
st.markdown("---")
st.caption("Tips: ตรวจสอบให้แน่ใจว่าคอลัมน์ของ CSV/JSON ตรงกับตอนที่ใช้เทรนโมเดล และ preprocessor ตั้งค่า handle_unknown='ignore' ไว้แล้ว")
