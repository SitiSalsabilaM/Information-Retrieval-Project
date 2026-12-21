"""
B5 Parameter-Efficient Fine-Tuning (QLoRA 4-bit) on Qwen/Qwen2.5-3B-Instruct
using ONLY data/splits/train.csv (840 rows) and validated on data/splits/dev.csv.
Aligned with RAG inference format (includes retrieved policy + precedent context).
Saves the LoRA adapter and training logs to models/qwen25_3b_qlora_b5/.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from rag_retrieval import BM25Index, rrf_fusion

BASE_DIR = Path(__file__).resolve().parent
TRAIN_CSV = BASE_DIR / "data" / "splits" / "train.csv"
DEV_CSV = BASE_DIR / "data" / "splits" / "dev.csv"
CORPUS_JSONL = BASE_DIR / "data" / "rag_corpus" / "corpus_documents.jsonl"
OUT_DIR = BASE_DIR / "models" / "qwen25_3b_qlora_b5"

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

SYSTEM_PROMPT = (
    "Anda analis sentimen & emosi berbasis bukti (guideline_v1.0 & emotion_guideline_v1.0). "
    "Gunakan pasal policy dan contoh preseden berikut. "
    "HANYA gunakan Abstain untuk huruf acak atau bahasa asing non-ID/EN. "
    "Jawab HANYA JSON valid: {sentiment, emotion, evidence_span, policy_ref, rationale, abstain}."
)


def load_rows(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_corpus() -> list[dict]:
    with open(CORPUS_JSONL, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def row_to_target_json(r: dict) -> str:
    sent = (r.get("consensus_sentiment") or r.get("qwen_sentiment") or r.get("gemini_sentiment") or "Neutral").strip()
    ev = (r.get("qwen_evidence") or r.get("gemini_evidence") or "").strip()
    pol = (r.get("qwen_policy") or r.get("gemini_policy") or "Pasal-2.3").strip()
    emo = r.get("emotion", "Neutral").strip()
    return json.dumps(
        {
            "sentiment": sent,
            "emotion": emo,
            "evidence_span": ev,
            "policy_ref": pol,
            "rationale": f"Berdasarkan {pol} dan ciri emosi {emo}.",
            "abstain": sent == "Abstain",
        },
        ensure_ascii=False,
    )


def build_context(tweet: str, row_id: str, pol_docs: list[dict], trn_docs: list[dict], bm25_pol: BM25Index, bm25_trn: BM25Index) -> str:
    p_hits = bm25_pol.search(tweet, top_k=2)
    t_hits = [h for h in bm25_trn.search(tweet, top_k=4) if trn_docs[h[0]]["doc_id"] != f"TRAIN_{row_id}"][:2]
    chosen = [pol_docs[i] for i, _ in p_hits] + [trn_docs[i] for i, _ in t_hits]
    return "\n---\n".join(f"[{d['doc_id']}] {d['text'][:240]}" for d in chosen)


def format_example(r: dict, ctx: str, tokenizer, max_len: int = 768) -> dict:
    user_msg = f"Konteks Terverifikasi:\n{ctx}\n\nTeks: {r['tweet']}"
    target_json = row_to_target_json(r)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": target_json},
    ]
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prompt_only = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)

    full_ids = tokenizer(full_text, truncation=True, max_length=max_len)["input_ids"]
    prompt_len = len(tokenizer(prompt_only, truncation=True, max_length=max_len)["input_ids"])

    labels = [-100] * min(prompt_len, len(full_ids)) + full_ids[prompt_len:]
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def main():
    parser = argparse.ArgumentParser(description="QLoRA Fine-Tuning for B5 (Qwen2.5-3B-Instruct)")
    parser.add_argument("--model-id", default=BASE_MODEL_ID)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    docs = load_corpus()
    pol_docs = [d for d in docs if d["doc_type"] == "policy"]
    trn_docs = [d for d in docs if d["doc_type"] == "train_example"]
    bm25_pol = BM25Index(pol_docs)
    bm25_trn = BM25Index(trn_docs)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_rows = load_rows(TRAIN_CSV)
    dev_rows = load_rows(DEV_CSV)
    train_ds = Dataset.from_list([
        format_example(r, build_context(r["tweet"], r["id"], pol_docs, trn_docs, bm25_pol, bm25_trn), tokenizer)
        for r in train_rows
    ])
    dev_ds = Dataset.from_list([
        format_example(r, build_context(r["tweet"], r["id"], pol_docs, trn_docs, bm25_pol, bm25_trn), tokenizer)
        for r in dev_rows
    ])

    training_args = TrainingArguments(
        output_dir=str(OUT_DIR / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        fp16=True,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
    )

    train_res = trainer.train()
    model.save_pretrained(str(OUT_DIR))
    tokenizer.save_pretrained(str(OUT_DIR))

    log_summary = {
        "base_model": args.model_id,
        "train_samples": len(train_rows),
        "dev_samples": len(dev_rows),
        "epochs": args.epochs,
        "lora_r": 32,
        "lr": args.lr,
        "seed": args.seed,
        "train_loss": train_res.training_loss,
        "duration_sec": round(time.time() - t0, 2),
        "log_history": trainer.state.log_history,
    }
    with open(OUT_DIR / "training_logs.json", "w", encoding="utf-8") as f:
        json.dump(log_summary, f, indent=2, ensure_ascii=False)

    print(f"QLoRA adapter & logs tersimpan di: {OUT_DIR}")


if __name__ == "__main__":
    main()
