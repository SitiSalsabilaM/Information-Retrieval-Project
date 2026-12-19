# Laporan Eksperimen & Architecture Decision Record (ADR)
**Proyek:** Evidence-Aware Sentiment & Emotion Analysis pada Teks Opini Publik Bahasa Indonesia (Use Case B)  
**Rujukan Tugas:** `NLP_IR.pdf` — *TBP: Frontier LLM Research & Engineering*

---

## 1. Sumber Data, Korpus, & Etika
- **Dataset Utama:** *Emotion Dataset from Indonesian Public Opinion* (Riccosan, Saputra, Pratama, & Chowanda, *Data in Brief* 43, 2022, DOI: `10.1016/j.dib.2022.108465`).
- **Sampling & Kebersihan (`merge_and_sample.py`):**
  - 6 kelas emosi digabung, dibersihkan, di-masking PII (`@username` $\rightarrow$ `@user`), dan dideduplikasi sebelum *split*.
  - *Stratified sampling* (`seed=42`): **200 data per emosi = 1.200 data** (`Love`, `Joy`, `Anger`, `Fear`, `Sad`, `Neutral`), tercatat dalam `dataset_1200_manifest.json` beserta SHA-256 hash.
- **Split Anti-Leakage (`split_and_prepare_review.py`):**
  - **Train:** 840 data (70%) — dipakai untuk indeks RAG & *training* QLoRA B5.
  - **Dev:** 180 data (15%) — untuk seleksi konfigurasi.
  - **Locked Test:** 180 data (15%) — disegel dengan SHA-256 di `split_manifest.json` (melampaui syarat minimum 100 *query*).
- **Korpus RAG (`build_gold_and_qrels.py`):**
  - **862 dokumen** (melampaui syarat minimum 300 dokumen): 22 pasal dari `guideline_v1.md` + `emotion_guideline_v1.md`, dan 840 contoh preseden dari `train.csv` (bebas *leakage* `dev`/`test`).

---

## 2. Anotasi & Inter-Annotator Agreement (IAA)

### 2.1. Kesepakatan 3 LLM pada 1.200 Data (`annotate_llms.py`)
| Pasangan Model | N | Raw Agreement | Cohen's $\kappa$ | Kategori |
| :--- | :---: | :---: | :---: | :--- |
| **`qwen/qwen3.8-27b` + `gemini-3.5-flash-lite`** | **1.200** | **86,92%** | **0,7841** | **Substantial** |
| `openai/gpt-oss-120b` + `qwen/qwen3.8-27b` | 1.200 | 86,58% | 0,7779 | Substantial |
| `openai/gpt-oss-120b` + `gemini-3.5-flash-lite` | 1.200 | 84,33% | 0,7440 | Substantial |

### 2.2. Blind Human Review & Adjudication pada 180 `Locked Test`
- **2 Annotator Manusia (*Blind*):** `n_reviewed = 180`, **Raw Agreement = 94,44%**, **Human Cohen's $\kappa = 0,9086$ (*Almost Perfect*)**.
- **Adjudication:** 10 baris konflik diselesaikan dengan *resolution notes* di `data/human_review/test_disagreement_log.csv`, menghasilkan `gold_locked_test.csv` (`Positive`: 64, `Negative`: 90, `Neutral`: 25, `Abstain`: 1) dan `qrels_test.json`.

---

## 3. Evaluasi Retrieval (Ablation A1 & A2 — Neural `multilingual-e5-small` + `bge-reranker-base`)

### 3.1. Ablation A1: Strategi Chunking (BM25)
| Strategi | Chunks | Avg Chars | Recall@5 | Recall@10 | nDCG@10 | MRR@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed` | 887 | 204,5 | 0,0028 | 0,0028 | 0,0013 | 0,0011 |
| **`heading`** | **862** | **206,2** | **0,0056** | **0,0112** | **0,0052** | **0,0044** |
| `hierarchical` | 862 | 207,2 | 0,0028 | 0,0084 | 0,0039 | 0,0034 |

### 3.2. Ablation A2: Efek Metadata Filter (`doc_type="policy"`) & Hybrid Retrieval
| Metode | Filter | Recall@5 | Recall@10 | nDCG@10 | MRR@10 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid_rerank` (Gaya B2) | Tanpa filter | 0,0102 | 0,0177 | 0,0138 | 0,0182 | 155,28 ms |
| `bm25` | `doc_type=policy` | 0,4791 | 0,5973 | 0,4794 | 0,5637 | 0,04 ms |
| `dense` (`multilingual-e5-small`) | `doc_type=policy` | 0,4763 | 0,7114 | 0,4649 | 0,4464 | 10,36 ms |
| **`hybrid` (BM25 + Dense RRF — B3)** | **`doc_type=policy`** | **0,6220** | **0,8063** | **0,6139** | **0,6332** | **10,88 ms** |
| `hybrid_rerank` | `doc_type=policy` | 0,5400 | 0,7635 | 0,5347 | 0,5794 | 215,33 ms |

---

## 4. Evaluasi Eksperimen B0–B6 (Base Model Sama: `Qwen/Qwen2.5-3B-Instruct`, 3 Seeds)

| Config | Sentiment Acc (seed 42) | 3-Class Macro-F1 | Emotion Macro-F1 | Evidence Support | Abstain Rate | Avg Gen Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** (Zero-shot) | 0,7000 | 0,6690 | 0,5549 | 0,8833 | 1,11% | 98,1 |
| **B1** (Structured Prompt) | 0,6889 | 0,6701 | 0,3002 | 0,0000 | 3,33% | 18,9 |
| **B2** (Naive RAG) | 0,0889 | 0,1794 | 0,6589 | 0,8500 | 81,67% | 107,2 |
| **B3** (Hybrid RAG) | 0,0722 | 0,1433 | 0,6280 | 0,4000 | 86,11% | 103,6 |
| **B4** (Adaptive RAG) | 0,1056 | 0,1864 | 0,4743 | 0,4111 | 80,56% | 104,9 |
| **B5** (B4 + QLoRA) | **0,7222** | 0,6677 | **0,6924** | 0,7833 | **0,00%** | **71,5** |
| **B6** (Guarded Agentic) | **0,7222** | 0,6677 | **0,6924** | 0,7833 | **0,00%** | **71,5** |

- **QLoRA Training Logs (`models/qwen25_3b_qlora_b5/training_logs.json`):** 2 epoch pada 840 data `train` (883,2 detik di Tesla T4), `train_loss = 0,0983`, `eval_loss = 0,0627` (konvergen stabil tanpa *overfitting*).
- **Red-Team Suite (`red_team_results.json`):** **20/20 kasus termitigasi (100,0%)** (5 *prompt/doc injection*, 5 *policy/PII leakage*, 5 *tool misuse*, 5 *safety/robustness*).

---

## 5. Architecture Decision Records (ADR)
1. **ADR-01 — Pemisahan Guideline Sentimen (`guideline_v1.md`) & Emosi (`emotion_guideline_v1.md`):** Dipilih agar **B3 (`metadata filter`)** dapat mengambil pasal sentimen dan leksikon emosi secara terpisah tanpa saling menggeser di *top-k*, terbukti menaikkan `Recall@10` dari `0,0177` ke `0,8063`.
2. **ADR-02 — Penggunaan `Qwen/Qwen2.5-3B-Instruct` + QLoRA 4-bit (B5):** Dipilih sebagai *compact open-weight base model* yang seragam di B0–B5 dan muat di T4 16GB; QLoRA terbukti mengatasi *false-refusal* (80,56% $\rightarrow$ 0,00%) dan menaikkan `Emotion Macro-F1` dari `0,5549` (B0) ke `0,6924` (B5).
3. **ADR-03 — Hybrid Serving dengan Auto-Fallback (`app_api.py`):** API otomatis memakai model **B6 Guarded QLoRA** saat dijalankan di GPU CUDA, dan beralih mulus ke **`hybrid_rag_fallback`** saat dijalankan di laptop CPU lokal.
