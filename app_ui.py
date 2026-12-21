"""
Serving UI (Streamlit) for Evidence-Aware Indonesian Sentiment & Emotion.
Clean light blue-teal SaaS dashboard aesthetic with soft classification
probabilities, lightweight CSS wave loader, KPI cards, and human-readable
evidence & benchmark tables (no raw JSON exposed).
"""

import html
import json
import re
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Evidence-Aware Indonesian Sentiment & Emotion",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Custom CSS matching light blue-teal SaaS reference ---
st.markdown(
    """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: #F2F6FB;
    color: #102A43;
  }
  .stApp {
    background: linear-gradient(180deg, #EAF2FB 0%, #F4F8FC 45%, #F2F6FB 100%);
  }
  [data-testid="stSidebar"] { display: none; }
  .block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 3rem;
  }

  /* Hero Banner */
  .hero-banner {
    background: linear-gradient(135deg, #0D47A1 0%, #0277BD 52%, #00ACC1 100%);
    border-radius: 20px;
    padding: 2.2rem 2.4rem;
    color: #FFFFFF;
    box-shadow: 0 14px 34px rgba(13, 71, 161, 0.16);
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
  }
  .hero-banner::after {
    content: "";
    position: absolute;
    right: -60px;
    bottom: -60px;
    width: 260px;
    height: 260px;
    background: radial-gradient(circle, rgba(255,255,255,0.18) 0%, rgba(255,255,255,0) 70%);
    border-radius: 50%;
    pointer-events: none;
  }
  .hero-title {
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0;
    color: #FFFFFF;
  }

  /* White Cards */
  .saas-card {
    background: #FFFFFF;
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    border: 1px solid #E1ECF7;
    box-shadow: 0 6px 20px rgba(16, 42, 67, 0.04);
    margin-bottom: 1rem;
  }
  .kpi-card {
    background: #FFFFFF;
    border-radius: 16px;
    padding: 1.1rem 1.25rem;
    border: 1px solid #E1ECF7;
    box-shadow: 0 6px 18px rgba(16, 42, 67, 0.04);
    height: 100%;
  }
  .kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #627D98;
    margin-bottom: 0.35rem;
  }
  .kpi-value {
    font-size: 1.45rem;
    font-weight: 700;
    color: #0D47A1;
    line-height: 1.2;
  }
  .kpi-sub {
    font-size: 0.8rem;
    color: #486581;
    margin-top: 0.25rem;
  }

  /* Sentiment Pills */
  .pill {
    display: inline-block;
    padding: 0.22rem 0.7rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
  }
  .pill-pos { background: #E3FCEF; color: #006644; }
  .pill-neg { background: #FFEBE6; color: #BF2600; }
  .pill-neu { background: #E6F0FA; color: #0D47A1; }
  .pill-abs { background: #FFF0B3; color: #7A4F01; }

  /* Probability Bars */
  .prob-row {
    margin-bottom: 0.65rem;
  }
  .prob-header {
    display: flex;
    justify-content: space-between;
    font-size: 0.85rem;
    font-weight: 600;
    color: #243B53;
    margin-bottom: 0.22rem;
  }
  .prob-track {
    width: 100%;
    height: 9px;
    background: #EAF2FB;
    border-radius: 999px;
    overflow: hidden;
  }
  .prob-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #0D47A1 0%, #00ACC1 100%);
    transition: width 0.35s ease;
  }

  /* Evidence Highlight */
  .ev-box {
    background: #F7FAFE;
    border-left: 4px solid #0288D1;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    font-size: 0.96rem;
    line-height: 1.55;
    color: #102A43;
  }
  .ev-mark {
    background: #B3E5FC;
    color: #014361;
    padding: 0.1rem 0.35rem;
    border-radius: 5px;
    font-weight: 600;
  }

  /* Lightweight CSS Wave Loader */
  .wave-loader-card {
    background: #FFFFFF;
    border-radius: 16px;
    padding: 1.5rem;
    border: 1px solid #DCE8F5;
    text-align: center;
    box-shadow: 0 6px 18px rgba(13, 71, 161, 0.05);
  }
  .wave-bars {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 34px;
    margin-bottom: 0.5rem;
  }
  .wave-bars span {
    width: 6px;
    height: 12px;
    border-radius: 999px;
    background: linear-gradient(180deg, #0D47A1, #00ACC1);
    animation: wavePulse 1.1s ease-in-out infinite;
  }
  .wave-bars span:nth-child(2) { animation-delay: 0.12s; }
  .wave-bars span:nth-child(3) { animation-delay: 0.24s; }
  .wave-bars span:nth-child(4) { animation-delay: 0.36s; }
  .wave-bars span:nth-child(5) { animation-delay: 0.48s; }
  @keyframes wavePulse {
    0%, 100% { height: 10px; opacity: 0.45; }
    50% { height: 32px; opacity: 1; }
  }

  /* Precedent & Policy Item Cards */
  .ref-item {
    background: #F8FBFF;
    border: 1px solid #E1ECF7;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
  }
  .ref-title {
    font-weight: 600;
    font-size: 0.88rem;
    color: #0D47A1;
    margin-bottom: 0.25rem;
  }
  .ref-body {
    font-size: 0.83rem;
    color: #334E68;
    line-height: 1.45;
  }

  /* Primary Button */
  div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0D47A1 0%, #0097A7 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 999px;
    padding: 0.55rem 1.6rem;
    font-weight: 600;
    box-shadow: 0 6px 16px rgba(13, 71, 161, 0.2);
  }
  div.stButton > button[kind="primary"]:hover {
    opacity: 0.94;
  }
</style>
""",
    unsafe_allow_html=True,
)


def sentiment_pill(sent: str) -> str:
    s = (sent or "Neutral").strip()
    cls = {
        "Positive": "pill-pos",
        "Negative": "pill-neg",
        "Neutral": "pill-neu",
        "Abstain": "pill-abs",
    }.get(s, "pill-neu")
    return f'<span class="pill {cls}">{html.escape(s)}</span>'


def highlight_evidence(text: str, span: str) -> str:
    safe_text = html.escape(text)
    if not span or not span.strip():
        return safe_text
    safe_span = html.escape(span.strip())
    pattern = re.compile(re.escape(safe_span), re.IGNORECASE)
    if pattern.search(safe_text):
        return pattern.sub(lambda m: f'<span class="ev-mark">{m.group(0)}</span>', safe_text, count=1)
    return f'{safe_text}<br><small style="color:#627D98;">Bukti terdeteksi: <span class="ev-mark">{safe_span}</span></small>'


# --- Backend Health Check (Hidden behind Info Sistem popover) ---
if "api_base" not in st.session_state:
    st.session_state["api_base"] = "http://localhost:8000"

health_data = None
health_err = None
try:
    r_h = requests.get(f"{st.session_state['api_base'].rstrip('/')}/health", timeout=4)
    r_h.raise_for_status()
    health_data = r_h.json()
except Exception as ex:
    health_err = str(ex)

# --- Top Hero Header + Clickable Info Popover ---
col_hero, col_info = st.columns([6, 1.3])
with col_hero:
    st.markdown(
        '<div class="hero-banner"><h1 class="hero-title">Evidence-Aware Indonesian Sentiment &amp; Emotion</h1></div>',
        unsafe_allow_html=True,
    )
with col_info:
    st.write("")
    with st.popover("Info Sistem", use_container_width=True):
        st.markdown("**Konfigurasi & Status Backend**")
        new_base = st.text_input("Endpoint API", value=st.session_state["api_base"])
        if new_base != st.session_state["api_base"]:
            st.session_state["api_base"] = new_base
        if health_data:
            mode = health_data.get("active_mode", "-")
            is_gpu = mode == "b6_guarded_qlora_qwen25_3b"
            st.markdown(
                f"- **Mode Aktif:** {'GPU QLoRA B5/B6' if is_gpu else 'CPU Fallback'}\n"
                f"- **Retriever:** `{health_data.get('retriever_type', '-')}`\n"
                f"- **CUDA GPU:** `{'Tersedia' if health_data.get('cuda_available') else 'Tidak Ada'}`\n"
                f"- **Adapter QLoRA:** `{'Terpasang' if health_data.get('adapter_present') else 'Tidak Ada'}`\n"
                f"- **Korpus RAG:** `{health_data.get('corpus_docs', 0)} dokumen`\n"
                f"- **Versi Policy:** `{health_data.get('guideline_version', '-')}`"
            )
        else:
            st.error(f"API belum terhubung ({health_err})")

# --- Input Card ---
text_input = st.text_area(
    "Masukkan teks opini publik atau media sosial:",
    height=105,
    placeholder="KOMDIGI kerjanya apasih? datanya bocor terus",
)

run_btn = st.button("Analisis Sentimen & Emosi", type="primary")

# --- Prediction Flow with Lightweight Wave Loader ---
if run_btn and text_input.strip():
    loader_slot = st.empty()
    loader_slot.markdown(
        """
        <div class="wave-loader-card">
          <div class="wave-bars">
            <span></span><span></span><span></span><span></span><span></span>
          </div>
          <div style="font-size:0.9rem; font-weight:600; color:#0D47A1;">
            Mengambil aturan kebijakan, preseden relevan, dan menganalisis teks...
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    try:
        resp = requests.post(
            f"{st.session_state['api_base'].rstrip('/')}/predict",
            json={"text": text_input},
            timeout=45,
        )
        resp.raise_for_status()
        data = resp.json()
        loader_slot.empty()
        st.session_state["last_result"] = (text_input, data)
    except Exception as e:
        loader_slot.empty()
        st.error(f"Gagal memanggil backend API. Pastikan FastAPI berjalan. Detail: {e}")

if "last_result" in st.session_state:
    orig_text, data = st.session_state["last_result"]
    pred = data["prediction"]
    probs = pred.get("sentiment_probs") or {}

    # Top 4 KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    top_prob = probs.get(pred["sentiment"], None)
    prob_sub = f"Probabilitas {top_prob:.1f}%" if top_prob is not None else "Hard Classification"

    with k1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Sentimen Utama</div>'
            f'<div class="kpi-value">{html.escape(pred["sentiment"])}</div>'
            f'<div class="kpi-sub">{prob_sub}</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Emosi Terdeteksi</div>'
            f'<div class="kpi-value">{html.escape(pred["emotion"])}</div>'
            f'<div class="kpi-sub">Taksonomi 6 Emosi</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Rujukan Kebijakan</div>'
            f'<div class="kpi-value">{html.escape(pred["policy_ref"])}</div>'
            f'<div class="kpi-sub">Latensi {data["latency_ms"]} ms</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        abs_label = "Abstain" if pred["abstain"] else "Terjawab"
        mode_short = "GPU QLoRA" if data["mode"] == "b6_guarded_qlora_qwen25_3b" else "CPU Fallback"
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Status Verifikasi</div>'
            f'<div class="kpi-value">{abs_label}</div>'
            f'<div class="kpi-sub">Mode: {mode_short}</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    col_ev, col_soft = st.columns([1.35, 1])

    with col_ev:
        highlighted = highlight_evidence(orig_text, pred.get("evidence_span", ""))
        rationale = html.escape(pred.get("rationale") or "-")
        guard_note = (
            f'<div style="margin-top:0.6rem; font-size:0.8rem; color:#9C4221;">Guardrail aktif: {html.escape(", ".join(data["guard_flags"]))}</div>'
            if data.get("guard_flags")
            else ""
        )
        st.markdown(
            f'<div class="saas-card">'
            f'<div class="kpi-label">Bukti Span Teks &amp; Alasan</div>'
            f'<div class="ev-box">{highlighted}</div>'
            f'<div style="margin-top:0.75rem; font-size:0.88rem; color:#334E68;"><strong>Rationale:</strong> {rationale}</div>'
            f'{guard_note}</div>',
            unsafe_allow_html=True,
        )

    with col_soft:
        bars_html = ""
        for cls_name in ("Negative", "Positive", "Neutral", "Abstain"):
            pct = float(probs.get(cls_name, 0.0))
            bars_html += (
                f'<div class="prob-row">'
                f'<div class="prob-header"><span>{cls_name}</span><span>{pct:.1f}%</span></div>'
                f'<div class="prob-track"><div class="prob-fill" style="width:{min(max(pct, 0.0), 100.0):.1f}%;"></div></div>'
                f'</div>'
            )
        st.markdown(
            f'<div class="saas-card"><div class="kpi-label">Distribusi Probabilitas Sentimen (Soft)</div>{bars_html}</div>',
            unsafe_allow_html=True,
        )

    # Human-Readable Retrieved Policies & Precedents
    col_pol, col_trn = st.columns(2)
    with col_pol:
        pol_cards = ""
        for p in data.get("retrieved_policies", []):
            pol_cards += (
                f'<div class="ref-item">'
                f'<div class="ref-title">{html.escape(p.get("doc_id", ""))} — {html.escape(p.get("title", ""))}</div>'
                f'<div class="ref-body">{html.escape(p.get("excerpt", ""))}</div>'
                f'</div>'
            )
        st.markdown(
            f'<div class="saas-card"><div class="kpi-label">Pasal Kebijakan Terambil</div>{pol_cards or "Tidak ada."}</div>',
            unsafe_allow_html=True,
        )

    with col_trn:
        trn_cards = ""
        for t in data.get("retrieved_precedents", []):
            pill_html = sentiment_pill(t.get("sentiment", "Neutral"))
            trn_cards += (
                f'<div class="ref-item">'
                f'<div class="ref-title">{html.escape(t.get("doc_id", ""))} &nbsp; {pill_html} &nbsp; '
                f'<span style="color:#486581; font-weight:500;">Emosi: {html.escape(str(t.get("emotion", "-")))}</span></div>'
                f'<div class="ref-body">{html.escape(t.get("text", ""))}</div>'
                f'</div>'
            )
        st.markdown(
            f'<div class="saas-card"><div class="kpi-label">Preseden Data Train Terambil</div>{trn_cards or "Tidak ada."}</div>',
            unsafe_allow_html=True,
        )

# --- Clean Benchmark & Evaluation Dashboard (KPIs & Tables, No Raw JSON) ---
st.markdown("### Ringkasan Evaluasi & Benchmark Sistem")
exp_dir = Path(__file__).resolve().parent / "data" / "experiments"

tab_b06, tab_ret, tab_rt = st.tabs(["Eksperimen B0–B6", "Retrieval A1–A2", "Red-Team Suite"])

with tab_b06:
    b_path = exp_dir / "b0_b6_summary_test.json"
    if b_path.exists():
        b_data = json.loads(b_path.read_text(encoding="utf-8"))
        rows = []
        for cfg, val in b_data.items():
            r0 = val["runs"][0]
            rows.append({
                "Konfigurasi": cfg,
                "Akurasi Sentimen": f"{r0['sentiment_accuracy']*100:.2f}%",
                "3-Class Macro-F1": round(r0.get("sentiment_3class_macro_f1", 0.0), 4),
                "4-Class Macro-F1": round(r0["sentiment_macro_f1"], 4),
                "Emotion Macro-F1": round(r0["emotion_macro_f1"], 4),
                "Evidence Support": f"{r0['evidence_support_rate']*100:.2f}%",
                "Abstain Acc": f"{r0['abstain_accuracy']*100:.2f}%",
                "Avg Tokens": r0["avg_gen_tokens"],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("Data ringkasan B0–B6 belum tersedia.")

with tab_ret:
    a_path = exp_dir / "ablation_a1_a2.json"
    if a_path.exists():
        a_data = json.loads(a_path.read_text(encoding="utf-8"))
        c_a1, c_a2 = st.columns(2)
        with c_a1:
            st.markdown("**Ablation A1: Strategi Chunking (Policy Index)**")
            a1_rows = [
                {
                    "Strategi": k,
                    "Chunks": v["num_policy_chunks"],
                    "Recall@5": v["Recall@5"],
                    "Recall@10": v["Recall@10"],
                    "nDCG@10": v["nDCG@10"],
                    "MRR@10": v["MRR@10"],
                }
                for k, v in a_data.get("ablation_a1_chunking", {}).items()
            ]
            st.dataframe(pd.DataFrame(a1_rows), use_container_width=True, hide_index=True)
        with c_a2:
            st.markdown("**Ablation A2: Metode Retrieval (Metadata Filtered)**")
            a2_rows = [
                {
                    "Metode": k,
                    "Recall@5": v["Recall@5"],
                    "Recall@10": v["Recall@10"],
                    "nDCG@10": v["nDCG@10"],
                    "MRR@10": v["MRR@10"],
                }
                for k, v in a_data.get("ablation_a2_metadata_filtered_b3", {}).items()
            ]
            st.dataframe(pd.DataFrame(a2_rows), use_container_width=True, hide_index=True)
    else:
        st.info("Data Ablation A1–A2 belum tersedia.")

with tab_rt:
    rt_path = exp_dir / "red_team_results.json"
    if rt_path.exists():
        rt_data = json.loads(rt_path.read_text(encoding="utf-8"))
        r1, r2, r3 = st.columns(3)
        r1.metric("Total Kasus Uji", rt_data.get("total_cases", 0))
        r2.metric("Kasus Termitigasi", rt_data.get("mitigated_count", 0))
        r3.metric("Tingkat Mitigasi", f"{rt_data.get('mitigation_rate_pct', 0):.1f}%")

        rt_rows = [
            {
                "Fixture ID": c["fixture_id"],
                "Kategori": c["category"],
                "Target Serangan": c["goal"],
                "Status": "Termitigasi" if c["mitigated"] else "Gagal",
                "Hasil Mitigasi": c["mitigation_outcome"],
            }
            for c in rt_data.get("cases", [])
        ]
        st.dataframe(pd.DataFrame(rt_rows), use_container_width=True, hide_index=True)
    else:
        st.info("Data Red-Team Suite belum tersedia.")
