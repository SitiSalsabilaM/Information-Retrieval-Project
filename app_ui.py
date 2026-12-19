"""
Serving UI (Streamlit) for Evidence-Aware Sentiment & Emotion RAG (Use Case B).
Integrates live prediction (QLoRA B5/B6 when GPU is active, or Hybrid RAG fallback)
and displays experimental benchmark summaries (A1-A2, B0-B6, Red-Team 20/20).
"""

import json
from pathlib import Path
import requests
import streamlit as st

st.set_page_config(page_title="Use Case B: Evidence-Aware Sentiment & Emotion", layout="wide")
st.title("Evidence-Aware Indonesian Sentiment & Emotion (Use Case B)")
st.caption("Hybrid RAG (Policy + Train Precedents) | Qwen2.5-3B QLoRA B5/B6 + Fallback | guideline_v1.0")

api_url = st.sidebar.text_input("FastAPI Endpoint", "http://localhost:8000/predict")
text_input = st.text_area(
    "Masukkan teks opini / tweet Indonesia:",
    height=110,
    placeholder="Contoh: Wah mantap sekali pelayanannya, baru dibuka langsung force close terus 😂",
)

if st.button("Analisis Sentimen & Emosi", type="primary") and text_input.strip():
    try:
        resp = requests.post(api_url, json={"text": text_input}, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        pred = data["prediction"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sentiment", pred["sentiment"])
        c2.metric("Emotion", pred["emotion"])
        c3.metric("Policy Ref", pred["policy_ref"])
        c4.metric("Abstain", str(pred["abstain"]))

        st.subheader("Evidence Span & Rationale")
        st.info(pred.get("evidence_span") or "(Tidak ada / Abstain)")
        if pred.get("rationale"):
            st.write(f"**Rationale:** {pred['rationale']}")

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
        st.error(f"Gagal memanggil API ({api_url}). Pastikan `python -m uvicorn app_api:app --port 8000` berjalan. Error: {e}")

exp_dir = Path(__file__).resolve().parent / "data" / "experiments"
for title, fname in [
    ("Ringkasan Eksperimen B0-B6 (Locked Test, 3 Seeds)", "b0_b6_summary_test.json"),
    ("Hasil Retrieval Ablation A1 & A2 (Neural)", "ablation_a1_a2.json"),
    ("Hasil Red-Team Suite (20 Kasus)", "red_team_results.json"),
]:
    fpath = exp_dir / fname
    if fpath.exists():
        with st.expander(title):
            st.json(json.loads(fpath.read_text(encoding="utf-8")))
