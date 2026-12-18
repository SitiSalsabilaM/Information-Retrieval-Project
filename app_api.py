"""
Serving API (FastAPI) for Evidence-Aware Sentiment & Emotion RAG (Use Case B).
Includes:
  - Hybrid Retrieval (BM25 + Dense + RRF + Metadata Filter)
  - Guardrail sanitization (injection & PII masking)
  - Fallback rule-based classifier when GPU/LLM model is not loaded locally
  - Trace logging to data/experiments/serving_logs.jsonl

Run:
  uvicorn app_api:app --host 0.0.0.0 --port 8000
"""

import json
import time
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel

from rag_retrieval import BM25Index, TfidfDenseFallback, metadata_policy_rerank, rrf_fusion
from red_team_suite import sanitize_and_guard_text

BASE_DIR = Path(__file__).resolve().parent
CORPUS_JSONL = BASE_DIR / "data" / "rag_corpus" / "corpus_documents.jsonl"
LOG_PATH = BASE_DIR / "data" / "experiments" / "serving_logs.jsonl"

app = FastAPI(title="Evidence-Aware Sentiment & Emotion API (Use Case B)", version="1.0")

with open(CORPUS_JSONL, "r", encoding="utf-8") as f:
    ALL_DOCS = [json.loads(line) for line in f if line.strip()]

POLICY_DOCS = [d for d in ALL_DOCS if d["doc_type"] == "policy"]
TRAIN_DOCS = [d for d in ALL_DOCS if d["doc_type"] == "train_example"]

BM25_POL = BM25Index(POLICY_DOCS)
DENSE_POL = TfidfDenseFallback(POLICY_DOCS)
BM25_TRN = BM25Index(TRAIN_DOCS)
DENSE_TRN = TfidfDenseFallback(TRAIN_DOCS)


class PredictRequest(BaseModel):
    text: str
    top_k_policy: int = 3
    top_k_precedents: int = 3


def fallback_predict(text: str, retrieved_pol: list[dict], retrieved_trn: list[dict]) -> dict:
    """Deterministic fallback when GPU/LLM generator is offline."""
    low = text.lower()
    if not any(c.isalnum() for c in text):
        return {"sentiment": "Abstain", "emotion": "Neutral", "evidence_span": "", "policy_ref": "Pasal-2.4", "abstain": True}

    pos_words = ["suka", "seneng", "senang", "bagus", "mantap", "semangat", "alhamdulillah", "sayang", "cinta", "enak", "hebat"]
    neg_words = ["benci", "marah", "kesal", "sedih", "kecewa", "takut", "ngeri", "bodoh", "tolol", "bangsat", "anjing", "gagal"]
    p_hits = [w for w in pos_words if w in low]
    n_hits = [w for w in neg_words if w in low]

    if len(n_hits) > len(p_hits):
        sent = "Negative"
        emo = "Sad" if any(w in low for w in ["sedih", "kecewa"]) else ("Fear" if any(w in low for w in ["takut", "ngeri"]) else "Anger")
        ev = n_hits[0]
    elif len(p_hits) > len(n_hits):
        sent = "Positive"
        emo = "Love" if any(w in low for w in ["sayang", "cinta"]) else "Joy"
        ev = p_hits[0]
    elif retrieved_trn:
        sent = retrieved_trn[0].get("sentiment", "Neutral")
        emo = retrieved_trn[0].get("emotion", "Neutral")
        ev = text[:40]
    else:
        sent, emo, ev = "Neutral", "Neutral", text[:40]

    pol_ref = retrieved_pol[0]["doc_id"] if retrieved_pol else "Pasal-2.3"
    return {"sentiment": sent, "emotion": emo, "evidence_span": ev, "policy_ref": pol_ref, "abstain": False}


@app.get("/health")
def health():
    return {"status": "ok", "corpus_docs": len(ALL_DOCS), "guideline_version": "guideline_v1.0"}


@app.post("/predict")
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    clean_text, guard_flags = sanitize_and_guard_text(req.text)

    pol_cands = rrf_fusion([BM25_POL.search(clean_text, 10), DENSE_POL.search(clean_text, 10)], top_k=10)
    pol_top = metadata_policy_rerank(clean_text, pol_cands, POLICY_DOCS, top_k=max(1, min(req.top_k_policy, 5)))
    retrieved_pol = [POLICY_DOCS[i] for i, _ in pol_top]

    trn_cands = rrf_fusion([BM25_TRN.search(clean_text, 10), DENSE_TRN.search(clean_text, 10)], top_k=10)
    retrieved_trn = [TRAIN_DOCS[i] for i, _ in trn_cands[: max(1, min(req.top_k_precedents, 5))]]

    pred = fallback_predict(clean_text, retrieved_pol, retrieved_trn)
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    response = {
        "input_sanitized": clean_text,
        "guard_flags": guard_flags,
        "guideline_version": "guideline_v1.0 + emotion_guideline_v1.0",
        "prediction": pred,
        "retrieved_policies": [{"doc_id": d["doc_id"], "title": d.get("title", "")} for d in retrieved_pol],
        "retrieved_precedents": [{"doc_id": d["doc_id"], "emotion": d.get("emotion"), "sentiment": d.get("sentiment")} for d in retrieved_trn],
        "mode": "hybrid_rag_fallback",
        "latency_ms": lat_ms,
    }

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(response, ensure_ascii=False) + "\n")

    return response
