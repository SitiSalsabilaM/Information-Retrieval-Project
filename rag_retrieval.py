"""
Local Retrieval Engine & Ablation A1 (Chunking) / A2 (BM25 vs Dense vs Hybrid vs Hybrid+Rerank).
Evaluates Recall@5, Recall@10, nDCG@10, MRR@10 against data/qrels/qrels_test.json
and saves results to data/experiments/ablation_a1_a2.json.

Usage:
  python rag_retrieval.py --use-neural   # uses sentence-transformers (multilingual-e5-small + reranker)
  python rag_retrieval.py                # fast CPU mode (BM25 + char/word TF-IDF dense + lexical rerank)
"""

import argparse
import csv
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CORPUS_JSONL = BASE_DIR / "data" / "rag_corpus" / "corpus_documents.jsonl"
QRELS_JSON = BASE_DIR / "data" / "qrels" / "qrels_test.json"
GOLD_TEST_CSV = BASE_DIR / "data" / "splits" / "gold_locked_test.csv"
EXP_DIR = BASE_DIR / "data" / "experiments"

SENTIMENT_MD = BASE_DIR / "guideline_v1.md"
EMOTION_MD = BASE_DIR / "emotion_guideline_v1.md"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(d["text"]) for d in docs]
        self.doc_lens = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / max(1, len(self.doc_lens))
        self.tf = [Counter(t) for t in self.doc_tokens]
        self.df = Counter()
        for tset in (set(t) for t in self.doc_tokens):
            for tok in tset:
                self.df[tok] += 1
        self.n = len(docs)

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        q_tokens = tokenize(query)
        scores = []
        for idx, tf_doc in enumerate(self.tf):
            dl = self.doc_lens[idx]
            s = 0.0
            for qt in q_tokens:
                if qt not in tf_doc:
                    continue
                df = self.df[qt]
                idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
                f = tf_doc[qt]
                denom = f + self.k1 * (1 - self.b + self.b * dl / max(1e-9, self.avgdl))
                s += idf * (f * (self.k1 + 1)) / max(1e-9, denom)
            if s > 0:
                scores.append((idx, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class TfidfDenseFallback:
    """Lightweight char+word TF-IDF cosine retriever when sentence-transformers is not used."""
    def __init__(self, docs: list[dict]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.docs = docs
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.mat = self.vec.fit_transform([d["text"] for d in docs])

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        qv = self.vec.transform([query])
        sims = (self.mat @ qv.T).toarray().ravel()
        top_idx = sims.argsort()[::-1][:top_k]
        return [(int(i), float(sims[i])) for i in top_idx if sims[i] > 0]


class NeuralDenseIndex:
    """Dense retriever using sentence-transformers (intfloat/multilingual-e5-small)."""
    def __init__(self, docs: list[dict], model_name: str = "intfloat/multilingual-e5-small"):
        from sentence_transformers import SentenceTransformer
        import numpy as np
        self.docs = docs
        self.np = np
        self.model = SentenceTransformer(model_name)
        passages = [f"passage: {d['text']}" for d in docs]
        self.emb = self.model.encode(passages, normalize_embeddings=True, show_progress_bar=False)

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        q_emb = self.model.encode([f"query: {query}"], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = self.emb @ q_emb
        top_idx = sims.argsort()[::-1][:top_k]
        return [(int(i), float(sims[i])) for i in top_idx]


def rrf_fusion(
    rankings: list[list[tuple[int, float]]], k: int = 60, top_k: int = 20
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for rank_list in rankings:
        for rank, (doc_idx, _) in enumerate(rank_list, start=1):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused[:top_k]


def metadata_policy_rerank(
    query: str,
    candidates: list[tuple[int, float]],
    docs: list[dict],
    cross_encoder=None,
    top_k: int = 10,
) -> list[tuple[int, float]]:
    """
    Rerank candidates using CrossEncoder (if provided) + metadata policy balance
    so both sentiment policy rules and emotion rules/precedents are represented.
    """
    if cross_encoder is not None and candidates:
        pairs = [(query, docs[idx]["text"][:512]) for idx, _ in candidates]
        ce_scores = cross_encoder.predict(pairs)
        reranked = [(candidates[i][0], float(ce_scores[i])) for i in range(len(candidates))]
    else:
        q_toks = set(tokenize(query))
        reranked = []
        for idx, base_score in candidates:
            d = docs[idx]
            d_toks = set(tokenize(d["text"]))
            overlap = len(q_toks & d_toks) / max(1, len(q_toks))
            policy_boost = 0.15 if d.get("doc_type") == "policy" else 0.0
            reranked.append((idx, base_score + 0.25 * overlap + policy_boost))

    reranked.sort(key=lambda x: x[1], reverse=True)
    return reranked[:top_k]


def build_chunk_variants(base_docs: list[dict]) -> dict[str, list[dict]]:
    """Build 3 chunking strategies for Ablation A1: fixed, heading, hierarchical."""
    train_docs = [d for d in base_docs if d["doc_type"] == "train_example"]
    policy_docs = [d for d in base_docs if d["doc_type"] == "policy"]

    # 1. Fixed chunking (300-char windows with 50-char overlap on raw markdown)
    fixed_docs = []
    for fname, ptype in [(SENTIMENT_MD, "sentiment"), (EMOTION_MD, "emotion")]:
        raw = fname.read_text(encoding="utf-8")
        step, win = 250, 300
        for i in range(0, len(raw), step):
            chunk = raw[i : i + win].strip()
            if chunk:
                # Map chunk to any [Pasal-...] / [Emosi-...] tag inside it for qrels eval
                ids = re.findall(r"(?:Pasal|Emosi)-[0-9]+(?:\.[0-9]+)?", chunk)
                doc_id = ids[0] if ids else f"FIXED_{ptype}_{i}"
                fixed_docs.append({
                    "doc_id": doc_id,
                    "doc_type": "policy",
                    "policy_type": ptype,
                    "text": chunk,
                })
    fixed_docs.extend(train_docs)

    # 2. Heading-aware (already in corpus_documents.jsonl)
    heading_docs = list(base_docs)

    # 3. Hierarchical (parent category summary + child clause + keywords)
    hier_docs = []
    for d in policy_docs:
        if d["policy_type"] == "sentiment":
            parent = (
                "Kategori Sentimen (guideline_v1.0): Positive, Negative, Neutral, Abstain; "
                "aturan campuran (Pasal-3.1), sarkasme (Pasal-3.2), pertanyaan (Pasal-3.3), slang/emoji (Pasal-3.4)."
            )
        else:
            parent = (
                "Kategori Emosi (emotion_guideline_v1.0): Love, Joy, Anger, Fear, Sad, Neutral "
                "berbasis hierarki kata bahasa Indonesia Riccosan (2022/2023) & PRDECT-ID (2022)."
            )
        enriched = dict(d)
        enriched["text"] = f"[HIERARCHY: {parent}]\n[SECTION: {d['doc_id']} - {d.get('title','')}]\n{d['text']}"
        hier_docs.append(enriched)
    hier_docs.extend(train_docs)

    return {
        "fixed": fixed_docs,
        "heading": heading_docs,
        "hierarchical": hier_docs,
    }


def evaluate_retrieval(
    queries: list[dict],
    qrels: dict,
    docs: list[dict],
    search_fn,
) -> dict:
    r5_list, r10_list, ndcg10_list, mrr10_list = [], [], [], []
    latencies = []

    for q in queries:
        qid = q["id"]
        qr = qrels.get(qid, {})
        if not qr.get("answerable", False) or not qr.get("relevant_docs"):
            continue
        rel = qr["relevant_docs"]  # {doc_id: rel_level}
        total_rel = len(rel)

        t0 = time.perf_counter()
        hits = search_fn(q["tweet"], top_k=10)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        # Deduplicate doc_ids while preserving rank order
        seen = set()
        ranked_ids = []
        for idx, _ in hits:
            did = docs[idx]["doc_id"]
            if did not in seen:
                seen.add(did)
                ranked_ids.append(did)

        # Recall@5 and Recall@10
        hits5 = sum(1 for d in ranked_ids[:5] if d in rel)
        hits10 = sum(1 for d in ranked_ids[:10] if d in rel)
        r5_list.append(hits5 / total_rel)
        r10_list.append(hits10 / total_rel)

        # MRR@10
        mrr = 0.0
        for rank, d in enumerate(ranked_ids[:10], start=1):
            if d in rel:
                mrr = 1.0 / rank
                break
        mrr10_list.append(mrr)

        # nDCG@10
        dcg = sum(
            (2 ** rel[d] - 1) / math.log2(rank + 1)
            for rank, d in enumerate(ranked_ids[:10], start=1)
            if d in rel
        )
        ideal_rels = sorted(rel.values(), reverse=True)[:10]
        idcg = sum(
            (2 ** rv - 1) / math.log2(rank + 1)
            for rank, rv in enumerate(ideal_rels, start=1)
        )
        ndcg10_list.append(dcg / idcg if idcg > 0 else 0.0)

    n = max(1, len(r10_list))
    return {
        "n_eval_queries": len(r10_list),
        "Recall@5": round(sum(r5_list) / n, 4),
        "Recall@10": round(sum(r10_list) / n, 4),
        "nDCG@10": round(sum(ndcg10_list) / n, 4),
        "MRR@10": round(sum(mrr10_list) / n, 4),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Run Retrieval Ablation A1 & A2")
    parser.add_argument(
        "--use-neural",
        action="store_true",
        help="Gunakan sentence-transformers (multilingual-e5-small + CrossEncoder).",
    )
    args = parser.parse_args()

    with open(CORPUS_JSONL, "r", encoding="utf-8") as f:
        base_docs = [json.loads(line) for line in f if line.strip()]
    with open(QRELS_JSON, "r", encoding="utf-8") as f:
        qrels = json.load(f)
    with open(GOLD_TEST_CSV, "r", encoding="utf-8") as f:
        queries = list(csv.DictReader(f))

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    cross_encoder = None
    if args.use_neural:
        from sentence_transformers import CrossEncoder
        print("Memuat CrossEncoder reranker multilingual (BAAI/bge-reranker-v2-m3)...")
        cross_encoder = CrossEncoder("BAAI/bge-reranker-v2-m3")

    # === ABLATION A1: Chunking (fixed vs heading vs hierarchical) on Policy Index (BM25) ===
    print("\n=== ABLATION A1: Chunking pada Policy Index (BM25) ===")
    chunk_variants = build_chunk_variants(base_docs)
    a1_results = {}
    for cname, cdocs in chunk_variants.items():
        pol_only = [d for d in cdocs if d["doc_type"] == "policy"]
        bm25 = BM25Index(pol_only)
        metrics = evaluate_retrieval(queries, qrels, pol_only, bm25.search)
        avg_ctx_len = round(sum(len(d["text"]) for d in pol_only) / max(1, len(pol_only)), 1)
        a1_results[cname] = {
            "num_policy_chunks": len(pol_only),
            "avg_chunk_chars": avg_ctx_len,
            **metrics,
        }
        print(f"A1 [{cname:12s}] policy_chunks={len(pol_only):3d} | {metrics}")

    # === ABLATION A2: BM25 vs Dense vs Hybrid vs Hybrid+Rerank on heading corpus ===
    print("\n=== ABLATION A2a: Full 862 Docs Tanpa Metadata Filter (Gaya B2) ===")
    docs = chunk_variants["heading"]
    bm25 = BM25Index(docs)
    dense = NeuralDenseIndex(docs) if args.use_neural else TfidfDenseFallback(docs)

    def hybrid_search(query: str, top_k: int = 10):
        b_hits = bm25.search(query, top_k=20)
        d_hits = dense.search(query, top_k=20)
        return rrf_fusion([b_hits, d_hits], top_k=top_k)

    def hybrid_rerank_search(query: str, top_k: int = 10):
        cands = hybrid_search(query, top_k=20)
        return metadata_policy_rerank(query, cands, docs, cross_encoder=cross_encoder, top_k=top_k)

    a2_unfiltered = {}
    for rname, rfn in [
        ("bm25", bm25.search),
        ("dense", dense.search),
        ("hybrid", hybrid_search),
        ("hybrid_rerank", hybrid_rerank_search),
    ]:
        metrics = evaluate_retrieval(queries, qrels, docs, rfn)
        a2_unfiltered[rname] = metrics
        print(f"A2a [{rname:14s}] {metrics}")

    print("\n=== ABLATION A2b: Metadata Filter doc_type='policy' (Gaya B3 Hybrid RAG) ===")
    p_docs = [d for d in docs if d["doc_type"] == "policy"]
    p_bm25 = BM25Index(p_docs)
    p_dense = NeuralDenseIndex(p_docs) if args.use_neural else TfidfDenseFallback(p_docs)

    def p_hybrid_search(query: str, top_k: int = 10):
        b_hits = p_bm25.search(query, top_k=20)
        d_hits = p_dense.search(query, top_k=20)
        return rrf_fusion([b_hits, d_hits], top_k=top_k)

    def p_hybrid_rerank_search(query: str, top_k: int = 10):
        cands = p_hybrid_search(query, top_k=20)
        return metadata_policy_rerank(query, cands, p_docs, cross_encoder=cross_encoder, top_k=top_k)

    a2_filtered = {}
    for rname, rfn in [
        ("bm25", p_bm25.search),
        ("dense", p_dense.search),
        ("hybrid", p_hybrid_search),
        ("hybrid_rerank", p_hybrid_rerank_search),
    ]:
        metrics = evaluate_retrieval(queries, qrels, p_docs, rfn)
        a2_filtered[rname] = metrics
        print(f"A2b [{rname:14s}] {metrics}")

    out_path = EXP_DIR / "ablation_a1_a2.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "ablation_a1_chunking": a1_results,
                "ablation_a2_unfiltered_b2": a2_unfiltered,
                "ablation_a2_metadata_filtered_b3": a2_filtered,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nHasil Ablation A1 & A2 tersimpan ke: {out_path}")


if __name__ == "__main__":
    main()
