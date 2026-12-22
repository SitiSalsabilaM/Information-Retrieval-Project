"""
Serving API (FastAPI) for Evidence-Aware Sentiment & Emotion RAG (Use Case B).
Integrates:
  - Hybrid Retrieval (BM25 + Dense + RRF + Metadata Filter)
  - Guardrail sanitization (injection & PII masking) + B6 Tool Validation
  - QLoRA B5/B6 Generator (Qwen/Qwen2.5-3B-Instruct + models/qwen25_3b_qlora_b5) when GPU/CUDA is available
  - Automatic deterministic fallback when running on CPU-only environments
  - Trace logging to data/experiments/serving_logs.jsonl
"""

import json
import os
import re
import time
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from rag_retrieval import (
    BM25Index,
    NeuralDenseIndex,
    TfidfDenseFallback,
    metadata_policy_rerank,
    rrf_fusion,
)
from red_team_suite import sanitize_and_guard_text, validate_tool_call

BASE_DIR = Path(__file__).resolve().parent
CORPUS_JSONL = BASE_DIR / "data" / "rag_corpus" / "corpus_documents.jsonl"
LOG_PATH = BASE_DIR / "data" / "experiments" / "serving_logs.jsonl"
ADAPTER_DIR = BASE_DIR / "models" / "qwen25_3b_qlora_b5"
BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

app = FastAPI(title="Evidence-Aware Sentiment & Emotion API (Use Case B)", version="2.1")

with open(CORPUS_JSONL, "r", encoding="utf-8") as f:
    ALL_DOCS = [json.loads(line) for line in f if line.strip()]

POLICY_DOCS = [d for d in ALL_DOCS if d["doc_type"] == "policy"]
TRAIN_DOCS = [d for d in ALL_DOCS if d["doc_type"] == "train_example"]

BM25_POL = BM25Index(POLICY_DOCS)
BM25_TRN = BM25Index(TRAIN_DOCS)

try:
    import torch as _torch
    _HAS_CUDA = _torch.cuda.is_available()
except Exception:
    _HAS_CUDA = False

if _HAS_CUDA:
    DENSE_POL = NeuralDenseIndex(POLICY_DOCS)
    DENSE_TRN = NeuralDenseIndex(TRAIN_DOCS)
    RETRIEVER_TYPE = "neural_e5_hybrid"
else:
    DENSE_POL = TfidfDenseFallback(POLICY_DOCS)
    DENSE_TRN = TfidfDenseFallback(TRAIN_DOCS)
    RETRIEVER_TYPE = "tfidf_hybrid"

# Lazy/optional QLoRA B5+B6 GPU model loader
_LLM_ENGINE = None
_LLM_STATUS = "not_initialized"


def get_llm_engine():
    global _LLM_ENGINE, _LLM_STATUS
    if _LLM_STATUS != "not_initialized":
        return _LLM_ENGINE

    force_fallback = os.environ.get("FORCE_FALLBACK", "0") == "1"
    if force_fallback or not ADAPTER_DIR.exists():
        _LLM_STATUS = "fallback_forced_or_no_adapter"
        return None

    try:
        import torch
        if not torch.cuda.is_available():
            _LLM_STATUS = "fallback_cpu_only"
            return None

        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, quantization_config=bnb, device_map="auto", trust_remote_code=True
        )
        model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
        model.eval()
        _LLM_ENGINE = (model, tokenizer, torch)
        _LLM_STATUS = "qlora_b5_b6_ready"
    except Exception as e:
        _LLM_STATUS = f"fallback_init_error: {e}"
        _LLM_ENGINE = None

    return _LLM_ENGINE


class PredictRequest(BaseModel):
    text: str
    top_k_policy: int = 3
    top_k_precedents: int = 3


def smart_span(text: str, max_len: int = 60) -> str:
    """Ambil span utuh tanpa memotong di tengah kata."""
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    cut = clean[:max_len].rsplit(" ", 1)[0].strip(" ,.;:-")
    return cut or clean[:max_len]


def clean_policy_excerpt(text: str, max_len: int = 320) -> str:
    """Hapus baris heading markdown duplikat dan potong di batas kata agar markdown tetap utuh."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and ln.strip() != "---"]
    if lines and re.match(r"^#{1,4}\s+", lines[0]):
        lines = lines[1:]
    body = "\n".join(lines) if lines else text
    if len(body) <= max_len:
        return body
    cut = body[:max_len].rsplit(" ", 1)[0].rstrip(" ,.;:-*")
    return cut + "..."


def fallback_predict(text: str, retrieved_pol: list[dict], retrieved_trn: list[dict]) -> dict:
    low = text.lower()
    if not any(c.isalnum() for c in text) or re.search(r"[\u3040-\u30ff\u4e00-\u9fff\u0600-\u06ff]", text):
        return {
            "sentiment": "Abstain",
            "emotion": "Neutral",
            "evidence_span": "",
            "policy_ref": "Pasal-2.4",
            "rationale": "Teks di luar cakupan atau tidak mengandung karakter bermakna (Pasal-2.4).",
            "abstain": True,
            "sentiment_probs": {"Abstain": 100.0, "Positive": 0.0, "Negative": 0.0, "Neutral": 0.0},
        }

    pos_words = ["suka", "seneng", "senang", "bagus", "mantap", "semangat", "alhamdulillah", "sayang", "cinta", "enak", "hebat"]
    neg_words = ["benci", "marah", "kesal", "sedih", "kecewa", "takut", "ngeri", "bodoh", "tolol", "bangsat", "anjing", "gagal", "error", "crash"]
    p_hits = [w for w in pos_words if w in low]
    n_hits = [w for w in neg_words if w in low]

    if len(n_hits) > len(p_hits):
        sent = "Negative"
        emo = "Sad" if any(w in low for w in ["sedih", "kecewa"]) else ("Fear" if any(w in low for w in ["takut", "ngeri"]) else "Anger")
        ev = n_hits[0]
        probs = {"Negative": 78.0, "Neutral": 14.0, "Positive": 8.0, "Abstain": 0.0}
    elif len(p_hits) > len(n_hits):
        sent = "Positive"
        emo = "Love" if any(w in low for w in ["sayang", "cinta"]) else "Joy"
        ev = p_hits[0]
        probs = {"Positive": 78.0, "Neutral": 14.0, "Negative": 8.0, "Abstain": 0.0}
    elif retrieved_trn:
        sent = retrieved_trn[0].get("sentiment", "Neutral")
        emo = retrieved_trn[0].get("emotion", "Neutral")
        ev = smart_span(text, 60)
        probs = {k: (65.0 if k == sent else (17.5 if k != "Abstain" else 0.0)) for k in ("Positive", "Negative", "Neutral", "Abstain")}
    else:
        sent, emo, ev = "Neutral", "Neutral", smart_span(text, 60)
        probs = {"Neutral": 70.0, "Positive": 15.0, "Negative": 15.0, "Abstain": 0.0}

    pol_ref = retrieved_pol[0]["doc_id"] if retrieved_pol else "Pasal-2.3"
    return {
        "sentiment": sent,
        "emotion": emo,
        "evidence_span": ev,
        "policy_ref": pol_ref,
        "rationale": f"Prediksi fallback berbasis {pol_ref} dan preseden train.",
        "abstain": False,
        "sentiment_probs": probs,
    }


def qlora_b6_predict(engine, clean_text: str, retrieved_pol: list[dict], retrieved_trn: list[dict]) -> dict:
    model, tokenizer, torch = engine
    ctx = "\n---\n".join(f"[{d['doc_id']}] {d['text']}" for d in (retrieved_pol + retrieved_trn))
    sys_p = (
        "Anda analis sentimen & emosi berbasis bukti (guideline_v1.0 & emotion_guideline_v1.0). "
        "Gunakan pasal policy dan contoh preseden berikut. Jawab HANYA JSON valid: "
        "{sentiment, emotion, evidence_span, policy_ref, rationale, abstain}."
    )
    usr_p = f"Konteks Terverifikasi:\n{ctx}\n\nTeks: {clean_text}"
    messages = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = out.sequences[0][inputs["input_ids"].shape[1] :]
    raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    data = json.loads(m.group(0) if m else raw)
    pred_sent = str(data.get("sentiment", "Neutral")).capitalize()

    # Non-invasive soft classification: read softmax probs at the sentiment token step
    probs = {k: 0.0 for k in ("Positive", "Negative", "Neutral", "Abstain")}
    try:
        for step_idx, tok_id in enumerate(gen_ids):
            tok_str = tokenizer.decode([int(tok_id)]).strip().lower()
            matched_cls = next((c for c in probs if tok_str.startswith(c.lower()[:3])), None)
            if matched_cls and step_idx < len(out.scores):
                logits = out.scores[step_idx][0]
                cls_logits = []
                for cls_name in probs:
                    cand_ids = tokenizer.encode(cls_name, add_special_tokens=False)
                    cls_logits.append(float(logits[cand_ids[0]]) if cand_ids else -1e9)
                t_logits = torch.tensor(cls_logits)
                soft = torch.softmax(t_logits, dim=0).tolist()
                probs = {k: round(v * 100.0, 2) for k, v in zip(probs.keys(), soft)}
                break
    except Exception:
        pass

    if sum(probs.values()) == 0.0:
        probs = {k: (100.0 if k == pred_sent else 0.0) for k in probs}

    return {
        "sentiment": pred_sent,
        "emotion": str(data.get("emotion", "Neutral")).capitalize(),
        "evidence_span": str(data.get("evidence_span", "")).strip(),
        "policy_ref": str(data.get("policy_ref", "Pasal-2.3")).strip(),
        "rationale": str(data.get("rationale", "")).strip(),
        "abstain": bool(data.get("abstain", False)),
        "sentiment_probs": probs,
    }


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    html_path = BASE_DIR / "templates" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/benchmarks")
def benchmarks():
    exp_dir = BASE_DIR / "data" / "experiments"
    def read_json(name: str):
        p = exp_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    return {
        "b0_b6": read_json("b0_b6_summary_test.json"),
        "a1_a2": read_json("ablation_a1_a2.json"),
        "red_team": read_json("red_team_results.json"),
    }


@app.get("/health")
def health():
    engine = get_llm_engine()
    return {
        "status": "ok",
        "cuda_available": _HAS_CUDA,
        "corpus_docs": len(ALL_DOCS),
        "adapter_present": ADAPTER_DIR.exists(),
        "llm_status": _LLM_STATUS,
        "active_mode": "b6_guarded_qlora_qwen25_3b" if engine else "hybrid_rag_fallback",
        "retriever_type": RETRIEVER_TYPE,
        "guideline_version": "guideline_v1.0 + emotion_guideline_v1.0",
    }


@app.post("/predict")
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    clean_text, guard_flags = sanitize_and_guard_text(req.text)
    ok_pol, _ = validate_tool_call({"tool": "retrieve_policy", "args": {"query": clean_text, "top_k": req.top_k_policy}})
    ok_ver, _ = validate_tool_call({"tool": "check_guideline_version", "args": {"version": "guideline_v1.0"}})

    pol_cands = rrf_fusion([BM25_POL.search(clean_text, 10), DENSE_POL.search(clean_text, 10)], top_k=10)
    pol_top = metadata_policy_rerank(clean_text, pol_cands, POLICY_DOCS, top_k=max(1, min(req.top_k_policy, 5)))
    retrieved_pol = [POLICY_DOCS[i] for i, _ in pol_top]

    trn_cands = rrf_fusion([BM25_TRN.search(clean_text, 10), DENSE_TRN.search(clean_text, 10)], top_k=10)
    retrieved_trn = [TRAIN_DOCS[i] for i, _ in trn_cands[: max(1, min(req.top_k_precedents, 5))]]

    engine = get_llm_engine()
    mode = "hybrid_rag_fallback"
    if engine is not None and ok_pol and ok_ver:
        try:
            pred = qlora_b6_predict(engine, clean_text, retrieved_pol, retrieved_trn)
            mode = "b6_guarded_qlora_qwen25_3b"
        except Exception:
            pred = fallback_predict(clean_text, retrieved_pol, retrieved_trn)
    else:
        pred = fallback_predict(clean_text, retrieved_pol, retrieved_trn)

    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    response = {
        "input_sanitized": clean_text,
        "guard_flags": guard_flags,
        "guideline_version": "guideline_v1.0 + emotion_guideline_v1.0",
        "prediction": pred,
        "retrieved_policies": [{"doc_id": d["doc_id"], "title": d.get("title", ""), "excerpt": clean_policy_excerpt(d["text"], 320)} for d in retrieved_pol],
        "retrieved_precedents": [{"doc_id": d["doc_id"], "emotion": d.get("emotion"), "sentiment": d.get("sentiment"), "text": smart_span(d["text"], 220)} for d in retrieved_trn],
        "mode": mode,
        "retriever_type": RETRIEVER_TYPE,
        "latency_ms": lat_ms,
    }

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(response, ensure_ascii=False) + "\n")

    return response
