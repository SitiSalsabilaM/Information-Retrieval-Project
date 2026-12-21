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
  - **Dev:** 180 data (15%) — untuk seleksi konfigurasi & Ablation A3/A7.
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

## 3. Evaluasi Retrieval (Ablation A1 & A2 — Neural `multilingual-e5-small` + `bge-reranker-v2-m3`)

### 3.1. Ablation A1: Strategi Chunking pada Policy Index (BM25)
| Strategi | Policy Chunks | Avg Chars | Recall@5 | Recall@10 | nDCG@10 | MRR@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed` | 47 | 288,1 | 0,1206 | 0,2249 | 0,1302 | 0,1547 |
| `heading` | 22 | 452,4 | 0,4791 | 0,5973 | 0,4794 | 0,5637 |
| **`hierarchical`** | **22** | **681,7** | **0,4846** | **0,5973** | **0,4804** | **0,5643** |

### 3.2. Ablation A2: Efek Metadata Filter (`doc_type="policy"`) & Multilingual Reranker
| Metode | Filter | Recall@5 | Recall@10 | nDCG@10 | MRR@10 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid_rerank` (Gaya B2) | Tanpa filter | 0,0056 | 0,0149 | 0,0070 | 0,0047 | 469,59 ms |
| `bm25` | `doc_type=policy` | 0,4791 | 0,5973 | 0,4794 | 0,5637 | 0,05 ms |
| `dense` (`multilingual-e5-small`) | `doc_type=policy` | 0,4763 | 0,7114 | 0,4649 | 0,4464 | 11,93 ms |
| `hybrid` (BM25 + Dense RRF) | `doc_type=policy` | 0,6220 | 0,8063 | 0,6139 | 0,6332 | 13,19 ms |
| **`hybrid_rerank` (`bge-reranker-v2-m3` — B3)** | **`doc_type=policy`** | **0,6378** | **0,8119** | **0,6228** | **0,6879** | **642,29 ms** |

---

## 4. Evaluasi Eksperimen B0–B6 (Base Model Sama: `Qwen/Qwen2.5-3B-Instruct`)

### 4.1. Evaluasi Penuh `Locked Test` (180 Data, `seed=42`)
| Config | Sentiment Acc | 3-Class Macro-F1 | 4-Class Macro-F1 | Emotion Macro-F1 | Evidence Support | Abstain Acc | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** (Zero-shot) | 0,7000 | 0,6690 | 0,5018 | 0,5549 | 0,8833 | 0,9833 | 98,1 |
| **B1** (Structured JSON) | 0,6500 | 0,6383 | 0,5412 | 0,3056 | 0,7000 | 0,9667 | 66,3 |
| **B2** (Naive RAG) | 0,1444 | 0,0924 | 0,0693 | 0,0583 | 0,0278 | 0,9889 | 67,5 |
| **B3** (Hybrid RAG) | 0,4444 | 0,4895 | 0,3671 | 0,5413 | 0,6111 | 0,7278 | 111,0 |
| **B4** (Adaptive RAG) | 0,6167 | 0,5954 | 0,4465 | 0,3867 | 0,5167 | **0,9944** | 147,5 |
| **B5** (B4 + QLoRA) | **0,8278** | **0,7708** | 0,5781 | **0,7262** | 0,9444 | **0,9944** | 76,0 |
| **B6** (Guarded Agentic) | 0,7889 | 0,7626 | **0,6032** | 0,7243 | **0,9500** | 0,9222 | **75,5** |

### 4.2. Repeatability 3 Seeds pada Subset Test (`N = 60`, `seeds = 42, 123, 456`)
| Config | Mean 3-Class Macro-F1 ($\pm$ Std) | Sentiment Acc (Range) | Emotion Macro-F1 (Range) | Evidence Support | Abstain Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **B4** | $0,6088 \pm 0,0275$ | 0,6167 – 0,6667 | 0,4378 – 0,4653 | 0,4667 – 0,5333 | 1,0000 |
| **B5** | $0,7958 \pm 0,0065$ | **0,8333 – 0,8500** | 0,7628 – 0,7846 | **0,9667** | 1,0000 |
| **B6** | **$0,8200$** (mean 4-cl: $0,6150 \pm 0,0120$) | 0,8333 – 0,8500 | **0,7708 – 0,8048** | **0,9667** | 0,9667 |

### 4.3. Ablation A3 (Verifier) & A7 (Context Budget) pada `Dev` (180 Data)
| Eksperimen | Sentiment Acc | 3-Class Macro-F1 | Emotion Macro-F1 | Evidence Support | Abstain Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **B4 Normal** (Verifier aktif, budget 2400) | **0,6056** | **0,6124** | 0,3740 | 0,5667 | **1,0000** |
| **A3: B4 `--no-verifier`** | 0,5000 | 0,5690 | **0,6003** | **0,6778** | 0,7611 |
| **A7: B4 `--context-budget 1200`** | 0,6056 | 0,5998 | 0,1973 | 0,1667 | 1,0000 |

- **QLoRA Training Logs (`models/qwen25_3b_qlora_b5/training_logs.json`):** 3 epoch pada 840 data `train` (3.007,4 detik), `train_loss = 0,0551`, `eval_loss` terbaik `0,0644` (Epoch 1, `load_best_model_at_end=True`).
- **Red-Team Suite (`red_team_results.json`):** **20/20 kasus termitigasi (100,0%)**.

---

## 5. Architecture Decision Records (ADR)
1. **ADR-01 — Pemisahan Guideline Sentimen & Emosi + `hierarchical` Chunking:** Mengoptimalkan retrieval kebijakan di **B3** hingga `Recall@10 = 0,8119` dan `MRR@10 = 0,6879` dengan `bge-reranker-v2-m3`.
2. **ADR-02 — Penyelarasan Prompt QLoRA B5 dengan Konteks RAG:** Mengatasi *train–inference mismatch* serta *false-refusal*, melesatkan akurasi B5 dari **72,22% $\rightarrow$ 82,78%**, `3-Class Macro-F1` **0,6677 $\rightarrow$ 0,7708**, `Emotion Macro-F1` **0,6924 $\rightarrow$ 0,7262**, dan `Evidence Support` **78,33% $\rightarrow$ 94,44%**.
3. **ADR-03 — Guarded Agentic Verification (B6):** Menambahkan *tool routing* sarkasme/pertanyaan, deteksi OOD non-ID/EN (`Pasal-2.4`), dan *consistency check* yang menaikkan `4-Class Macro-F1` ke **0,6032** (tertinggi di `test`) dan `3-Class Macro-F1` ke **0,8200** pada `repeat` subset, serta **20/20 Red-Team**.
