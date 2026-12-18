"""
Build:
1. data/splits/gold_locked_test.csv  (Human-adjudicated gold standard for 180 test queries)
2. data/rag_corpus/corpus_documents.jsonl (Policy chunks + 840 train split examples; >300 docs, zero dev/test leakage)
3. data/qrels/qrels_test.json (Relevance judgments for each test query -> policy section IDs + unanswerable/abstain flag)
"""

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SPLITS_DIR = BASE_DIR / "data" / "splits"
REVIEW_DIR = BASE_DIR / "data" / "human_review"
CORPUS_DIR = BASE_DIR / "data" / "rag_corpus"
QRELS_DIR = BASE_DIR / "data" / "qrels"

SENTIMENT_GUIDELINE = BASE_DIR / "guideline_v1.md"
EMOTION_GUIDELINE = BASE_DIR / "emotion_guideline_v1.md"

EMOTION_TO_POLICY = {
    "Love": "Emosi-2.1",
    "Joy": "Emosi-2.2",
    "Anger": "Emosi-2.3",
    "Fear": "Emosi-2.4",
    "Sad": "Emosi-2.5",
    "Neutral": "Emosi-2.6",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        sample = f.read(2048)
        f.seek(0)
        first_line = sample.splitlines()[0] if sample else ""
        if ";" in first_line and "," not in first_line:
            delimiter = ";"
        elif "\t" in first_line and "," not in first_line:
            delimiter = "\t"
        else:
            delimiter = ","
        return list(csv.DictReader(f, delimiter=delimiter))


def parse_policy_sections(md_path: Path, policy_type: str, version: str) -> list[dict]:
    """Split markdown guideline into heading-aware policy documents."""
    text = md_path.read_text(encoding="utf-8")
    sections = []
    current_id = None
    current_title = ""
    buf = []

    for line in text.splitlines():
        m = re.match(r"^#{2,3}\s+\[([^\]]+)\]\s*(.*)$", line.strip())
        if m:
            if current_id and buf:
                sections.append({
                    "doc_id": current_id,
                    "doc_type": "policy",
                    "policy_type": policy_type,
                    "version": version,
                    "title": current_title,
                    "text": "\n".join(buf).strip(),
                })
            current_id = m.group(1).strip()
            current_title = m.group(2).strip()
            buf = [line]
        elif current_id:
            buf.append(line)

    if current_id and buf:
        sections.append({
            "doc_id": current_id,
            "doc_type": "policy",
            "policy_type": policy_type,
            "version": version,
            "title": current_title,
            "text": "\n".join(buf).strip(),
        })
    return sections


def build_gold_locked_test() -> list[dict]:
    locked_rows = load_csv(SPLITS_DIR / "locked_test.csv")
    ann1 = {r["id"]: r for r in load_csv(REVIEW_DIR / "annotator_1_blind_test.csv")}
    ann2 = {r["id"]: r for r in load_csv(REVIEW_DIR / "annotator_2_blind_test.csv")}
    adj = {r["id"]: r for r in load_csv(REVIEW_DIR / "test_disagreement_log.csv")}

    gold_rows = []
    for r in locked_rows:
        rid = r["id"]
        a1 = ann1[rid]
        a2 = ann2[rid]
        if rid in adj and adj[rid]["final_adjudicated_sentiment"].strip():
            gold_sent = adj[rid]["final_adjudicated_sentiment"].strip().capitalize()
            gold_ev = adj[rid]["final_evidence_span"].strip()
            source = "adjudicated"
        else:
            gold_sent = a1["human_sentiment"].strip().capitalize()
            gold_ev = a1["human_evidence_span"].strip() or a2["human_evidence_span"].strip()
            source = "human_agreed"

        gold_rows.append({
            "id": rid,
            "tweet": r["tweet"],
            "gold_sentiment": gold_sent,
            "gold_emotion": r["emotion"],
            "gold_evidence_span": gold_ev,
            "human_policy_ref": a1["human_policy_ref"].strip() or a2["human_policy_ref"].strip(),
            "adjudication_source": source,
            "is_unanswerable_abstain": str(gold_sent == "Abstain"),
        })

    out_path = SPLITS_DIR / "gold_locked_test.csv"
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(gold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(gold_rows)

    print(f"[Gold Locked Test] {len(gold_rows)} baris -> {out_path}")
    print("  Distribusi gold_sentiment:", dict(Counter(r["gold_sentiment"] for r in gold_rows)))
    return gold_rows


def build_rag_corpus() -> list[dict]:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    docs = []
    docs.extend(parse_policy_sections(SENTIMENT_GUIDELINE, "sentiment", "guideline_v1.0"))
    docs.extend(parse_policy_sections(EMOTION_GUIDELINE, "emotion", "emotion_guideline_v1.0"))

    # Add 840 licensed examples from train.csv ONLY (zero dev/test leakage!)
    train_rows = load_csv(SPLITS_DIR / "train.csv")
    for r in train_rows:
        sent = r.get("consensus_sentiment") or r.get("qwen_sentiment") or r.get("gemini_sentiment") or "Neutral"
        ev = r.get("qwen_evidence") or r.get("gemini_evidence") or ""
        pol = r.get("qwen_policy") or r.get("gemini_policy") or ""
        docs.append({
            "doc_id": f"TRAIN_{r['id']}",
            "doc_type": "train_example",
            "policy_type": "precedent",
            "version": "train_split_v1.0",
            "emotion": r["emotion"],
            "sentiment": sent,
            "policy_ref": pol,
            "text": (
                f"Contoh Teks: {r['tweet']}\n"
                f"Emosi: {r['emotion']} | Sentimen: {sent} | "
                f"Evidence: {ev} | Rujukan: {pol}"
            ),
        })

    corpus_path = CORPUS_DIR / "corpus_documents.jsonl"
    with open(corpus_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    manifest = {
        "total_documents": len(docs),
        "policy_documents": sum(1 for d in docs if d["doc_type"] == "policy"),
        "train_example_documents": sum(1 for d in docs if d["doc_type"] == "train_example"),
        "sha256": sha256_file(corpus_path),
        "leakage_check": "train_only_no_dev_no_test",
    }
    with open(CORPUS_DIR / "corpus_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"[RAG Corpus] {len(docs)} dokumen (min syarat 300) -> {corpus_path}")
    return docs


def build_qrels(gold_rows: list[dict], corpus_docs: list[dict]) -> None:
    QRELS_DIR.mkdir(parents=True, exist_ok=True)
    valid_policy_ids = {d["doc_id"] for d in corpus_docs if d["doc_type"] == "policy"}
    qrels = {}

    for r in gold_rows:
        rid = r["id"]
        is_abstain = r["gold_sentiment"] == "Abstain"
        rel_docs = {}

        # Extract policy IDs from human_policy_ref (e.g. Pasal-2.2, Emosi-2.3)
        for token in re.findall(r"(?:Pasal|Emosi)-[0-9]+(?:\.[0-9]+)?", r["human_policy_ref"]):
            if token in valid_policy_ids:
                rel_docs[token] = 2  # Highly relevant policy rule

        # Ensure emotion policy section is included
        emo_pid = EMOTION_TO_POLICY.get(r["gold_emotion"])
        if emo_pid and emo_pid in valid_policy_ids and emo_pid not in rel_docs:
            rel_docs[emo_pid] = 1

        qrels[rid] = {
            "query_id": rid,
            "answerable": not is_abstain,
            "gold_sentiment": r["gold_sentiment"],
            "gold_emotion": r["gold_emotion"],
            "relevant_docs": rel_docs,
            "annotation_rule": "guideline_v1.0 + emotion_guideline_v1.0",
        }

    qrels_path = QRELS_DIR / "qrels_test.json"
    with open(qrels_path, "w", encoding="utf-8") as f:
        json.dump(qrels, f, indent=2, ensure_ascii=False)

    print(f"[Qrels] {len(qrels)} query test -> {qrels_path}")


def main():
    gold_rows = build_gold_locked_test()
    corpus_docs = build_rag_corpus()
    build_qrels(gold_rows, corpus_docs)


if __name__ == "__main__":
    main()
