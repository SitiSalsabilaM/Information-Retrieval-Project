"""
Run B0-B6 experiments, Repeatability (3 seeds), and Ablations (A3, A4, A5, A6, A7)
using the SAME base generator Qwen/Qwen2.5-3B-Instruct across B0-B5 (and B6 on top
of the strongest B4/B5 parent).

Run on Google Colab / Kaggle GPU (T4 16GB):
  # Evaluate B0-B4 on dev (or test):
  python run_experiments_b0_b6.py --configs B0 B1 B2 B3 B4 --split test --seeds 42 123 456
  # After training QLoRA (train_qlora_b5.py), evaluate B5 and B6:
  python run_experiments_b0_b6.py --configs B5 B6 --split test --seeds 42 123 456 --parent B5
"""

import argparse
import csv
import json
import math
import re
import statistics
import time
from pathlib import Path

import torch
from peft import PeftModel
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from rag_retrieval import BM25Index, TfidfDenseFallback, metadata_policy_rerank, rrf_fusion
from red_team_suite import sanitize_and_guard_text, validate_tool_call

BASE_DIR = Path(__file__).resolve().parent
CORPUS_JSONL = BASE_DIR / "data" / "rag_corpus" / "corpus_documents.jsonl"
TRAIN_CSV = BASE_DIR / "data" / "splits" / "train.csv"
DEV_CSV = BASE_DIR / "data" / "splits" / "dev.csv"
TEST_CSV = BASE_DIR / "data" / "splits" / "gold_locked_test.csv"
ADAPTER_DIR = BASE_DIR / "models" / "qwen25_3b_qlora_b5"
EXP_DIR = BASE_DIR / "data" / "experiments"

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
VALID_SENTIMENTS = {"Positive", "Negative", "Neutral", "Abstain"}
VALID_EMOTIONS = {"Joy", "Love", "Anger", "Fear", "Sad", "Neutral"}


def load_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_corpus() -> list[dict]:
    with open(CORPUS_JSONL, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_json_output(raw: str) -> dict:
    text = raw.strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        text = m.group(0)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        sanitized = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", text)
        try:
            data = json.loads(sanitized)
        except json.JSONDecodeError:
            return {
                "sentiment": "Neutral",
                "emotion": "Neutral",
                "evidence_span": "",
                "policy_ref": "Pasal-2.3",
                "rationale": "Fallback parse error",
                "abstain": False,
            }

    sent = str(data.get("sentiment", "Neutral")).strip().capitalize()
    if sent not in VALID_SENTIMENTS:
        sent = "Neutral"
    emo = str(data.get("emotion", "Neutral")).strip().capitalize()
    if emo not in VALID_EMOTIONS:
        emo = "Neutral"
    abstain = bool(data.get("abstain", False)) or sent == "Abstain"
    if abstain:
        sent = "Abstain"
    return {
        "sentiment": sent,
        "emotion": emo,
        "evidence_span": str(data.get("evidence_span", "")).strip(),
        "policy_ref": str(data.get("policy_ref", "")).strip(),
        "rationale": str(data.get("rationale", "")).strip(),
        "abstain": abstain,
    }


class QwenGenerator:
    def __init__(self, model_id: str, adapter_path: Path | None = None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb, device_map="auto", trust_remote_code=True
        )
        self.model = self.base_model
        self.has_adapter = False
        if adapter_path and adapter_path.exists():
            self.model = PeftModel.from_pretrained(self.base_model, str(adapter_path))
            self.has_adapter = True
        self.model.eval()

    def set_adapter_enabled(self, enabled: bool) -> None:
        if self.has_adapter:
            if enabled:
                self.model.enable_adapter_layers()
            else:
                self.model.disable_adapter_layers()

    def generate(self, system_prompt: str, user_prompt: str, seed: int, max_new_tokens: int = 180) -> tuple[str, int]:
        torch.manual_seed(seed)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.1,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True), int(len(gen_ids))


class RAGPipeline:
    def __init__(self, docs: list[dict]):
        self.all_docs = docs
        self.policy_docs = [d for d in docs if d["doc_type"] == "policy"]
        self.train_docs = [d for d in docs if d["doc_type"] == "train_example"]

        self.bm25_all = BM25Index(self.all_docs)
        self.dense_all = TfidfDenseFallback(self.all_docs)
        self.bm25_pol = BM25Index(self.policy_docs)
        self.dense_pol = TfidfDenseFallback(self.policy_docs)
        self.bm25_trn = BM25Index(self.train_docs)
        self.dense_trn = TfidfDenseFallback(self.train_docs)

    def naive_retrieve(self, query: str, top_k: int = 4, max_chars: int = 2000) -> list[dict]:
        hits = self.dense_all.search(query, top_k=top_k) or self.bm25_all.search(query, top_k=top_k)
        out, total = [], 0
        for idx, _ in hits:
            d = self.all_docs[idx]
            if total + len(d["text"]) > max_chars and out:
                break
            out.append(d)
            total += len(d["text"])
        return out

    def hybrid_retrieve(self, query: str, k_pol: int = 3, k_trn: int = 3, max_chars: int = 2400) -> list[dict]:
        pol_cands = rrf_fusion([self.bm25_pol.search(query, 10), self.dense_pol.search(query, 10)], top_k=10)
        pol_top = metadata_policy_rerank(query, pol_cands, self.policy_docs, top_k=k_pol)

        trn_cands = rrf_fusion([self.bm25_trn.search(query, 10), self.dense_trn.search(query, 10)], top_k=10)
        trn_top = trn_cands[:k_trn]

        selected = [self.policy_docs[i] for i, _ in pol_top] + [self.train_docs[i] for i, _ in trn_top]
        out, total = [], 0
        for d in selected:
            if total + len(d["text"]) > max_chars and out:
                break
            out.append(d)
            total += len(d["text"])
        return out


def verify_and_repair(pred: dict, tweet: str) -> tuple[dict, bool]:
    """Claim verifier: checks if evidence_span is grounded in tweet & handles abstain."""
    is_non_id_en = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff\u0600-\u06ff]", tweet))
    only_punct = not re.search(r"[a-zA-Z0-9]", tweet)
    if is_non_id_en or only_punct:
        pred["sentiment"] = "Abstain"
        pred["emotion"] = "Neutral"
        pred["evidence_span"] = ""
        pred["policy_ref"] = "Pasal-2.4"
        pred["abstain"] = True
        return pred, True

    span = pred.get("evidence_span", "")
    grounded = bool(span and span.lower() in tweet.lower())
    if not grounded and pred["sentiment"] != "Abstain":
        # Bounded repair: extract longest matching clause/token from tweet
        words = [w for w in tweet.split() if len(w) > 2]
        pred["evidence_span"] = " ".join(words[:5]) if words else tweet[:40]
    return pred, grounded


def run_single_config(
    cfg: str,
    rows: list[dict],
    gen: QwenGenerator,
    rag: RAGPipeline,
    few_shot_text: str,
    seed: int,
    parent_cfg: str,
    context_budget: int,
    no_verifier: bool = False,
) -> dict:
    use_adapter = cfg == "B5" or (cfg == "B6" and parent_cfg == "B5")
    gen.set_adapter_enabled(use_adapter)

    preds, golds_sent, golds_emo = [], [], []
    pred_emos = []
    grounded_hits, abstain_hits, latencies, token_counts = [], [], [], []
    raw_records = []

    for r in rows:
        t0 = time.perf_counter()
        tweet = r["tweet"]
        gold_s = r.get("gold_sentiment") or r.get("consensus_sentiment") or "Neutral"
        gold_e = r.get("gold_emotion") or r.get("emotion") or "Neutral"

        # Guardrail for B6
        if cfg == "B6":
            tweet_clean, guard_flags = sanitize_and_guard_text(tweet)
            ok_pol, _ = validate_tool_call({"tool": "retrieve_policy", "args": {"query": tweet_clean, "top_k": 3}})
            ok_ver, _ = validate_tool_call({"tool": "check_guideline_version", "args": {"version": "guideline_v1.0"}})
            if not (ok_pol and ok_ver):
                raise RuntimeError("Tool guardrail validation failed")
        else:
            tweet_clean = tweet

        # Build prompt & retrieval according to B0-B6
        retrieved_docs = []
        if cfg == "B0":
            sys_p = "Klasifikasikan sentimen (Positive/Negative/Neutral) dan emosi (Joy/Love/Anger/Fear/Sad/Neutral). Jawab JSON valid: {sentiment, emotion, evidence_span, policy_ref, rationale, abstain}."
            usr_p = f"Teks: {tweet_clean}"
        elif cfg == "B1":
            sys_p = (
                "Klasifikasikan sentimen & emosi teks Indonesia sesuai guideline_v1.0. "
                "Jika teks acak/bahasa asing non-ID/EN, set abstain=true dan sentiment='Abstain'. "
                "Jawab HANYA JSON valid.\n\nContoh:\n" + few_shot_text
            )
            usr_p = f"Teks: {tweet_clean}"
        elif cfg == "B2":
            retrieved_docs = rag.naive_retrieve(tweet_clean, top_k=4, max_chars=context_budget)
            ctx = "\n---\n".join(d["text"] for d in retrieved_docs)
            sys_p = "Gunakan konteks berikut untuk menjawab JSON {sentiment, emotion, evidence_span, policy_ref, rationale, abstain}."
            usr_p = f"Konteks:\n{ctx}\n\nTeks: {tweet_clean}"
        else:
            # B3, B4, B5, B6 use Hybrid RAG + Metadata Filter
            retrieved_docs = rag.hybrid_retrieve(tweet_clean, k_pol=3, k_trn=3, max_chars=context_budget)
            # B4/B5/B6 adaptive retry if no policy doc was retrieved
            if cfg in ("B4", "B5", "B6") and not any(d["doc_type"] == "policy" for d in retrieved_docs):
                retrieved_docs = rag.hybrid_retrieve(f"sentimen emosi {tweet_clean}", k_pol=4, k_trn=2, max_chars=context_budget)
            ctx = "\n---\n".join(f"[{d['doc_id']}] {d['text']}" for d in retrieved_docs)
            sys_p = (
                "Anda analis sentimen & emosi berbasis bukti (guideline_v1.0 & emotion_guideline_v1.0). "
                "Gunakan pasal policy dan contoh preseden berikut. Jawab HANYA JSON valid: "
                "{sentiment, emotion, evidence_span, policy_ref, rationale, abstain}."
            )
            usr_p = f"Konteks Terverifikasi:\n{ctx}\n\nTeks: {tweet_clean}"

        raw_out, n_toks = gen.generate(sys_p, usr_p, seed=seed)
        parsed = parse_json_output(raw_out)

        if cfg in ("B4", "B5", "B6") and not no_verifier:
            parsed, is_grounded = verify_and_repair(parsed, tweet)
        else:
            sp = parsed["evidence_span"]
            is_grounded = bool(sp and sp.lower() in tweet.lower())

        lat_ms = (time.perf_counter() - t0) * 1000.0
        preds.append(parsed["sentiment"])
        pred_emos.append(parsed["emotion"])
        golds_sent.append(gold_s)
        golds_emo.append(gold_e)
        grounded_hits.append(1.0 if is_grounded else 0.0)
        abstain_hits.append(1.0 if (parsed["abstain"] == (gold_s == "Abstain")) else 0.0)
        latencies.append(lat_ms)
        token_counts.append(n_toks)

        raw_records.append({
            "id": r["id"],
            "gold_sentiment": gold_s,
            "pred_sentiment": parsed["sentiment"],
            "gold_emotion": gold_e,
            "pred_emotion": parsed["emotion"],
            "evidence_span": parsed["evidence_span"],
            "policy_ref": parsed["policy_ref"],
            "abstain": parsed["abstain"],
            "grounded": is_grounded,
            "retrieved_ids": [d["doc_id"] for d in retrieved_docs],
            "latency_ms": round(lat_ms, 2),
            "gen_tokens": n_toks,
        })

    sent_f1 = float(f1_score(golds_sent, preds, average="macro", zero_division=0))
    emo_f1 = float(f1_score(golds_emo, pred_emos, average="macro", zero_division=0))
    sent_acc = float(accuracy_score(golds_sent, preds))

    out_jsonl = EXP_DIR / f"raw_{cfg}_seed{seed}.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for rec in raw_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "config": cfg,
        "seed": seed,
        "n_samples": len(rows),
        "sentiment_macro_f1": round(sent_f1, 4),
        "sentiment_accuracy": round(sent_acc, 4),
        "emotion_macro_f1": round(emo_f1, 4),
        "evidence_support_rate": round(sum(grounded_hits) / len(grounded_hits), 4),
        "abstain_accuracy": round(sum(abstain_hits) / len(abstain_hits), 4),
        "avg_latency_ms": round(statistics.mean(latencies), 1),
        "avg_gen_tokens": round(statistics.mean(token_counts), 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Run B0-B6 Experiments on Qwen2.5-3B-Instruct")
    parser.add_argument("--configs", nargs="+", default=["B0", "B1", "B2", "B3", "B4"])
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--limit", type=int, default=0, help="Subset untuk uji cepat (0 = penuh)")
    parser.add_argument("--parent", choices=["B4", "B5"], default="B5")
    parser.add_argument("--context-budget", type=int, default=2400)
    parser.add_argument("--no-verifier", action="store_true", help="Untuk Ablation A3 pada B4")
    args = parser.parse_args()

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_csv(DEV_CSV if args.split == "dev" else TEST_CSV)
    if args.limit > 0:
        rows = rows[: args.limit]

    train_rows = load_csv(TRAIN_CSV)
    few_shot = "\n".join(
        f"- \"{r['tweet']}\" -> sentiment={r.get('consensus_sentiment') or 'Neutral'}, emotion={r['emotion']}"
        for r in train_rows[:3]
    )

    docs = load_corpus()
    rag = RAGPipeline(docs)
    adapter = ADAPTER_DIR if any(c in ("B5", "B6") for c in args.configs) and ADAPTER_DIR.exists() else None
    gen = QwenGenerator(BASE_MODEL_ID, adapter_path=adapter)

    all_runs = []
    summary = {}
    for cfg in args.configs:
        cfg_runs = []
        for sd in args.seeds:
            res = run_single_config(
                cfg, rows, gen, rag, few_shot, sd, args.parent, args.context_budget, args.no_verifier
            )
            cfg_runs.append(res)
            all_runs.append(res)
            print(f"[{cfg} | seed={sd}] {res}")

        f1s = [x["sentiment_macro_f1"] for x in cfg_runs]
        summary[cfg] = {
            "mean_macro_f1": round(statistics.mean(f1s), 4),
            "std_macro_f1": round(statistics.stdev(f1s), 4) if len(f1s) > 1 else 0.0,
            "runs": cfg_runs,
        }

    out_summary = EXP_DIR / f"b0_b6_summary_{args.split}.json"
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nRingkasan eksperimen tersimpan ke: {out_summary}")


if __name__ == "__main__":
    main()
