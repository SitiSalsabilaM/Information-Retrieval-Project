"""
Serving UI (Streamlit) for Evidence-Aware Sentiment & Emotion RAG (Use Case B).
Run:
  streamlit run app_ui.py
"""

import json
from pathlib import Path
import requests
import streamlit as st

st.set_page_config(page_title="Use Case B: Evidence-Aware Sentiment & Emotion", layout="wide")
st.title("Evidence-Aware Indonesian Sentiment & Emotion (Use Case B)")
st.caption("Hybrid RAG (Policy + Train Precedents) | guideline_v1.0 + emotion_guideline_v1.0")

api_url = st.sidebar.text_input("FastAPI Endpoint", "http://localhost:8000/predict")
text_input = st.text_area("Masukkan teks opini / tweet Indonesia:", height=110, placeholder="Contoh: Wah mantap sekali pelayanannya, baru dibuka langsung force close terus 😂")

if st.button("Analisis Sentimen & Emosi", type="primary") and text_input.strip():
    try:
        resp = requests.post(api_url, json={"text": text_input}, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        pred = data["prediction"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sentiment", pred["sentiment"])
        c2.metric("Emotion", pred["emotion"])
        c3.metric("Policy Ref", pred["policy_ref"])
        c4.metric("Abstain", str(pred["abstain"]))

        st.subheader("Evidence Span")
        st.info(pred["evidence_span"] or "(Tidak ada / Abstain)")

        if data.get("guard_flags"):
            st.warning(f"Guardrail flags: {data['guard_flags']}")

        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Retrieved Policy Rules")
            st.json(data["retrieved_policies"])
        with col_r:
            st.subheader("Retrieved Train Precedents")
            st.json(data["retrieved_precedents"])

        st.caption(f"Mode: {data['mode']} | Latency: {data['latency_ms']} ms | Guideline: {data['guideline_version']}")
    except Exception as e:
        st.error(f"Gagal memanggil API ({api_url}). Pastikan `uvicorn app_api:app --port 8000` berjalan. Error: {e}")

exp_summary = Path(__file__).resolve().parent / "data" / "experiments" / "ablation_a1_a2.json"
if exp_summary.exists():
    with st.expander("Lihat Hasil Retrieval Ablation A1 & A2"):
        st.json(json.loads(exp_summary.read_text(encoding="utf-8")))
