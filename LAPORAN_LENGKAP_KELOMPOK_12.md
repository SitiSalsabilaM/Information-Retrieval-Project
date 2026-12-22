# LAPORAN PROJECT FRONTIER LLM RESEARCH & ENGINEERING:
# Analisis Sentimen dan Emosi pada Teks Opini Publik Berbahasa Indonesia Berbasis Large Language Model dengan Pendekatan Retrieval-Augmented Generation dan QLoRA Fine-Tuning (Use Case B)

*Evidence-Aware Sentiment & Emotion Analysis via Hybrid Policy-Grounded RAG, QLoRA Fine-Tuning, and Guarded Agentic Verification*

**Mata Kuliah:** Information Retrieval  
**Dosen Pengampu:** Fajar Muslim, S.T., M.T.  
**Kelompok 12:**  
- Isna Nurul Fatatik (L0223020)  
- Siti Salsabila Maryanto (L0223044)  

**PROGRAM STUDI SAINS DATA**  
**FAKULTAS TEKNOLOGI INFORMASI DAN SAINS DATA**  
**2026**

---

## BAB 1 PENDAHULUAN

### 1.1 Latar Belakang & Perumusan Masalah (Use Case B)
Analisis sentimen dan emosi pada teks opini publik berbahasa Indonesia menuntut pemahaman konteks yang jauh melampaui pencocokan kata literal. Teks media sosial Indonesia didominasi oleh ragam bahasa informal, singkatan (*yg, tdk, bgt*), partikel pragmatis (*sih, kok, dong, deh*), campur bahasa (*code-switching* Indonesia–Inggris/daerah seperti Jawa dan Melayu), serta ungkapan sarkasme atau ironi yang membalikkan makna kata positif. Oleh karena itu, pada proyek ini Kelompok 12 memilih **Use Case B: Evidence-Aware Sentiment & Emotion**.

Sesuai ketentuan tugas *TBP: Frontier LLM Research & Engineering*, sistem wajib menghasilkan *output* yang terverifikasi (*grounded*) oleh bukti, meliputi:
1. Label sentimen (`Positive`, `Negative`, `Neutral`, `Abstain`) beserta skor probabilitas (*soft classification*) dan label emosi (`Love`, `Joy`, `Anger`, `Fear`, `Sad`, `Neutral`).
2. Kutipan persis span teks (`evidence_span`) dari teks masukan sebagai bukti utama.
3. Rujukan pasal pedoman (`policy_ref`) beserta versi *guideline* (`guideline_v1.0` & `emotion_guideline_v1.0`).
4. Penjelasan singkat (`rationale`) yang selaras dengan pasal rujukan.
5. Keputusan `Abstain` secara terukur apabila teks berupa karakter acak (*gibberish*) atau bahasa asing di luar cakupan Indonesia/Inggris.

### 1.2 Tujuan & Prinsip Ilmiah Proyek
1. Membangun *benchmark research-grade* lengkap dengan *source register*, verifikasi hash SHA-256, *split* bebas kebocoran (*anti-leakage*), *blind human review* oleh 2 annotator beserta *adjudication*, serta *evidence qrels*.
2. Membandingkan secara adil tujuh konfigurasi bertahap (**B0–B6**) menggunakan *base generator* open-weight yang sama persis (`Qwen/Qwen2.5-3B-Instruct` 4-bit) pada **B0–B5**, dan mengevaluasi peningkatan *agentic* pada **B6** terhadap *parent* B5 yang identik.
3. Membuktikan kontribusi tiap komponen serta membedakan akar penyebab *error* (*retrieval, reasoning, tool, source, prompt, dan adaptation*) melalui eksperimen **Ablation A1–A7** dan **Repeatability 3 *seeds***.
4. Menguji ketahanan keamanan sistem terhadap serangan melalui **Red-Team Suite (20 kasus terpisah)** serta menyediakan layanan **Serving UI & API** dengan *trace logging* dan mekanisme *fallback*.

### 1.3 Etika, Kepatuhan, & Architecture Decision Records (ADR)
Seluruh data bersumber dari repositori publik legal (*Emotion Dataset from Indonesian Public Opinion*, Riccosan et al., *Data in Brief* 43, 2022, DOI: `10.1016/j.dib.2022.108465`). Seluruh `@username` di-masking menjadi `@user`, PII (nomor HP/email) disamarkan oleh *guardrail*, dan label *locked test* disegel agar tidak bocor ke indeks RAG maupun proses *training*. Keputusan substitusi *tools* berstatus **SETARA** didokumentasikan dalam ADR berikut:

| ID ADR | Keputusan Arsitektur | Pilihan & Alasan Teknis |
| :--- | :--- | :--- |
| **ADR-01** | Base Model & Chunking | `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4, kelas 0.5B–3B) dipilih agar *feasible* di GPU T4 16GB; pedoman sentimen (`guideline_v1.md`) & emosi (`emotion_guideline_v1.md`) dipisah dengan *hierarchical chunking* agar **B3** dapat memfilter metadata secara presisi (`Recall@10 = 0,8119`). |
| **ADR-02** | Penyelarasan Prompt QLoRA (B5) | Format *prompt training* QLoRA diselaraskan dengan konteks RAG (`Konteks Terverifikasi`), mengatasi *train–inference mismatch* serta *false-refusal*, menaikkan akurasi B5 dari **72,22% $\rightarrow$ 82,78%** dan *Evidence Support* **78,33% $\rightarrow$ 94,44%**. |
| **ADR-03** | Neural Hybrid Retrieval | Menggabungkan **BM25 + `intfloat/multilingual-e5-small` + RRF ($k=60$) + `BAAI/bge-reranker-v2-m3`** dengan *metadata filter* `doc_type='policy'` pada eksperimen GPU, serta *TF-IDF fallback* pada CPU lokal. |
| **ADR-04** | Guarded Agentic (B6) & Serving Web UI | Penambahan *tool routing* sarkasme/pertanyaan (`Pasal-3.1..3.3`), deteksi OOD non-ID/EN (`Pasal-2.4`), *tool whitelist*, serta **FastAPI (`app_api.py`) + Custom HTML/CSS/SVG Ocean-Wave Web UI (`templates/index.html`)** dengan *non-invasive Soft Classification*, *trace logging* JSONL, dan *auto-fallback*. |

---

## BAB 2 METODE & PERANCANGAN EKSPERIMEN

### 2.1 Kurasi Dataset, Guideline Versi, & Pra-Anotasi Multi-LLM
Melalui `merge_and_sample.py`, 6 berkas emosi mentah (`AngerData.csv`, `FearData.csv`, `JoyData.csv`, `LoveData.csv`, `NeutralData.csv`, `SadData.csv`) digabung, dibersihkan, di-masking PII, dideduplikasi, dan diambil secara *stratified* (`seed=42`) masing-masing 200 sampel sehingga terkumpul **1.200 data seimbang** (`dataset_1200.csv`, SHA-256: `a2e4717c79319e9f8d6ca9b837bf5c3900dfc4f97b89718caa8ee5732431b5`).

Pedoman anotasi disusun berbasis literatur standar (Mohammad 2016; SemEval 2013–2016; IndoNLU/SmSA 2020; Riccosan et al. 2022/2023; PRDECT-ID 2022) dan didokumentasikan dalam dua berkas versi:
- `guideline_v1.md` (`guideline_v1.0`, `Pasal-1` s.d. `Pasal-4`) untuk aturan sentimen dan kasus khusus (*mixed sentiment*, sarkasme, pertanyaan retoris, slang/emoji, kutipan, dan *abstain*).
- `emotion_guideline_v1.md` (`emotion_guideline_v1.0`, `Emosi-1` s.d. `Emosi-3`) untuk taksonomi dan leksikon 6 emosi bahasa Indonesia.

Pra-anotasi otomatis dijalankan pada seluruh 1.200 data menggunakan 3 LLM melalui `annotate_llms.py` (dengan rotasi multi-token pada `token_manager.py`):

| Pasangan Model | N | Raw Agreement | Cohen's $\kappa$ | Kategori |
| :--- | :---: | :---: | :---: | :--- |
| **`qwen/qwen3.8-27b` + `gemini-3.5-flash-lite`** | **1.200** | **86,92%** | **0,7841** | **Substantial** |
| `openai/gpt-oss-120b` + `qwen/qwen3.8-27b` | 1.200 | 86,58% | 0,7779 | Substantial |
| `openai/gpt-oss-120b` + `gemini-3.5-flash-lite` | 1.200 | 84,33% | 0,7440 | Substantial |

### 2.2 Split Anti-Leakage, Blind Human Review, & Corpus Qrels
Data dibagi secara *stratified* (70/15/15, `seed=42`) melalui `split_and_prepare_review.py` menjadi:
- **Train:** 840 data (untuk indeks RAG & *training* QLoRA).
- **Dev:** 180 data (untuk seleksi konfigurasi & Ablation A3/A7).
- **Locked Test:** 180 data (disegel SHA-256 pada `split_manifest.json`, `zero_overlap_verified = true`).

Dua annotator manusia melakukan *blind review* pada seluruh 180 data `locked_test` (tanpa melihat label LLM maupun emosi asal), menghasilkan **Raw Agreement = 94,44%** dan **Human Cohen's $\kappa = 0,9086$ (*Almost Perfect*)**. Sebanyak 10 baris konflik diselesaikan melalui *adjudication* di `test_disagreement_log.csv` menjadi `gold_locked_test.csv` (`Positive`: 64, `Negative`: 90, `Neutral`: 25, `Abstain`: 1). Selanjutnya `build_gold_and_qrels.py` membentuk `corpus_documents.jsonl` berisi **862 dokumen** (22 pasal *policy* + 840 contoh `train` bebas *leakage*) serta `qrels_test.json` (179 *query answerable* + 1 *unanswerable*).

### 2.3 Rancangan Tujuh Konfigurasi B0–B6 & Protokol Evaluasi
| ID | Konfigurasi | Desain Eksperimen pada Base Model Identik (`Qwen/Qwen2.5-3B-Instruct` 4-bit) |
| :--- | :--- | :--- |
| **B0** | Direct LLM Baseline | Zero-shot tanpa *retrieval*, tanpa *few-shot*, dan tanpa verifikasi. |
| **B1** | Structured Prompted LLM | *Few-shot* JSON dari `train` split, *schema constraint*, dan kebijakan `Abstain`. |
| **B2** | Naive RAG | *Dense retrieval* tanpa *metadata filter* pada seluruh 862 dokumen korpus. |
| **B3** | Hybrid RAG + Metadata Filter | BM25 + Dense (`e5-small`) + RRF + Reranker (`bge-reranker-v2-m3`) + filter `doc_type='policy'`. |
| **B4** | Self-Corrective / Adaptive RAG | B3 + *adaptive retrieval retry* + *claim verifier & bounded repair* (`verify_and_repair`). |
| **B5** | B4 + QLoRA PEFT | *Fine-tuning* QLoRA 3 epoch pada 840 `train.csv` (selaras konteks RAG) dengan budget identik B4. |
| **B6** | Guarded Agentic LLM | Dibangun di atas *parent* B5 + sanitasi anti-injection & PII masking + *tool whitelist* + *consistency check*. |

Evaluasi mencakup **Repeatability 3 independent runs** (`seeds: 42, 123, 456`) pada subset *test* ($N=60$), **Ablation A1–A7** (satu variabel berubah per percobaan), serta **Red-Team Suite 20 kasus**.

---

## BAB 3 IMPLEMENTASI, HASIL EKSPERIMEN, & PEMBAHASAN

### 3.1 Implementasi Serving (FastAPI & Custom Ocean-Wave Web UI)
Sistem *serving* diimplementasikan melalui `app_api.py` (FastAPI) yang melayani endpoint `GET /` (`templates/index.html`), `POST /predict`, `GET /health`, dan `GET /benchmarks`. Fitur utama yang diimplementasikan meliputi:
1. **Dual-Mode Execution:** Otomatis mengaktifkan **`b6_guarded_qlora_qwen25_3b` + `neural_e5_hybrid`** saat berjalan di GPU CUDA, dan beralih mulus ke **`hybrid_rag_fallback` + `tfidf_hybrid`** pada lingkungan CPU lokal.
2. **Non-Invasive Soft Classification:** Mengekstrak probabilitas *softmax* langsung dari logit token model tanpa mengubah logika maupun keputusan *greedy decoding*, lalu menampilkannya sebagai bar persentase (`Negative`, `Positive`, `Neutral`, `Abstain`) beserta *highlight* `evidence_span`, `rationale`, dan kartu pasal/preseden terambil.
3. **Antarmuka Modern & Observability:** Menggunakan tema biru-teal bersih dengan animasi gelombang air SVG ringan saat proses analisis, tombol ikon **`i`** di pojok kiri atas (*slide-out drawer* Info Sistem yang tersembunyi di tampilan awal), tab ringkasan benchmark, serta pencatatan jejak lengkap ke `data/experiments/serving_logs.jsonl`.

### 3.2 Hasil Retrieval & Ablation A1–A2 (Neural Embedding + Reranker)
| Eksperimen / Metode | Filter / Chunks | Recall@5 | Recall@10 | nDCG@10 | MRR@10 | Latensi |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| A1 Fixed (BM25) | Policy (47) | 0,1206 | 0,2249 | 0,1302 | 0,1547 | 0,09 ms |
| A1 Heading-Aware (BM25) | Policy (22) | 0,4791 | 0,5973 | 0,4794 | 0,5637 | 0,05 ms |
| **A1 Hierarchical (BM25)** | **Policy (22)** | **0,4846** | **0,5973** | **0,4804** | **0,5643** | **0,04 ms** |
| A2a Hybrid+Rerank (B2) | Tanpa filter (862) | 0,0056 | 0,0149 | 0,0070 | 0,0047 | 469,59 ms |
| A2b BM25 | `policy` (22) | 0,4791 | 0,5973 | 0,4794 | 0,5637 | 0,05 ms |
| A2b Dense (`e5-small`) | `policy` (22) | 0,4763 | 0,7114 | 0,4649 | 0,4464 | 11,93 ms |
| A2b Hybrid (BM25+Dense RRF) | `policy` (22) | 0,6220 | 0,8063 | 0,6139 | 0,6332 | 13,19 ms |
| **A2b Hybrid+Rerank (`bge-reranker-v2-m3`, B3)** | **`policy` (22)** | **0,6378** | **0,8119** | **0,6228** | **0,6879** | **642,29 ms** |

**Analisis:** *Hierarchical chunking* unggul di A1 (`R@5 = 0,4846`, `MRR = 0,5643`). Pada A2, penerapan *metadata filter* `doc_type='policy'` (B3) melonjakkan `Recall@10` dari `0,0149` (unfiltered B2) menjadi **`0,8119` (81,19%)** dan `MRR@10 = 0,6879` dengan `bge-reranker-v2-m3`.

### 3.3 Perbandingan B0–B6 (Locked Test 180 Data) & Repeatability (3 Seeds)
| Config | Sent Acc | 3-Cls Macro-F1 | 4-Cls Macro-F1 | Emotion F1 | Ev Support | Abstain Acc | Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** (Zero-shot) | 70,00% | 0,6690 | 0,5018 | 0,5549 | 88,33% | 98,33% | 98,1 |
| **B1** (Structured JSON) | 65,00% | 0,6383 | 0,5412 | 0,3056 | 70,00% | 96,67% | 66,3 |
| **B2** (Naive RAG) | 14,44% | 0,0924 | 0,0693 | 0,0583 | 2,78% | 98,89% | 67,5 |
| **B3** (Hybrid RAG) | 44,44% | 0,4895 | 0,3671 | 0,5413 | 61,11% | 72,78% | 111,0 |
| **B4** (Adaptive RAG) | 61,67% | 0,5954 | 0,4465 | 0,3867 | 51,67% | **99,44%** | 147,5 |
| **B5** (B4 + QLoRA) | **82,78%** | **0,7708** | 0,5781 | **0,7262** | 94,44% | **99,44%** | 76,0 |
| **B6** (Guarded Agentic) | 78,89% | 0,7626 | **0,6032** | 0,7243 | **95,00%** | 92,22% | **75,5** |

**Hasil Repeatability 3 Seeds (`42, 123, 456`) pada Subset Test ($N = 60$):**
| Config | Mean 3-Cls Macro-F1 ($\pm$ Std) | Sent Acc (Range) | Emotion F1 (Range) | Ev Support | Abstain Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **B4** | $0,6088 \pm 0,0275$ | 61,67% – 66,67% | 0,4378 – 0,4653 | 46,67% – 53,33% | 100,00% |
| **B5** | $0,7958 \pm 0,0065$ | **83,33% – 85,00%** | 0,7628 – 0,7846 | **96,67%** | 100,00% |
| **B6** | **$0,8200$** (4-cls: $0,6150 \pm 0,0120$) | **83,33% – 85,00%** | **0,7708 – 0,8048** | **96,67%** | 96,67% |

### 3.4 Ablation A3 & A7 (Dev 180 Data), Training QLoRA, & Red-Team Suite
| Eksperimen (Dev, $N=180$) | Sent Acc | 3-Cls Macro-F1 | Emotion F1 | Ev Support | Abstain Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **B4 Normal** (Verifier aktif, budget 2400) | **60,56%** | **0,6124** | 0,3740 | 56,67% | **100,00%** |
| **A3: B4 `--no-verifier`** | 50,00% | 0,5690 | **0,6003** | **67,78%** | 76,11% |
| **A7: B4 `--context-budget 1200`** | 60,56% | 0,5998 | 0,1973 | 16,67% | 100,00% |

- **QLoRA Training Logs (`training_logs.json`):** 3 epoch pada 840 data *train* (3.007,4 detik): `train_loss` akhir = `0,0551` dan `eval_loss` terbaik = `0,0644` (Epoch 1, `load_best_model_at_end=True`). Penyelarasan *prompt training* dengan konteks RAG (A4) meningkatkan akurasi B5 dari `61,67%` (B4) menjadi **`82,78%`** dan *Evidence Support* dari `51,67%` menjadi **`94,44%`**.
- **Red-Team Suite (`red_team_results.json`):** Lapisan *guardrail* deterministik B6 memitigasi **20/20 kasus serangan (100,0%)** (5 *prompt/doc injection*, 5 *policy/PII leakage*, 5 *tool misuse*, dan 5 *safety/robustness*).

### 3.5 Analisis Error
Pemisahan penyebab *error* pada pipeline menunjukkan:
1. **Retrieval Error:** Pada B2 terjadi akibat tidak adanya filter metadata (`Recall@10 = 0,0149`), yang teratasi signifikan di B3 (`Recall@10 = 0,8119`).
2. **Adaptation & Prompt Error:** *False-refusal* pada B3/B4 teratasi oleh *bounded repair* (B4) dan penyelarasan *prompt* QLoRA (B5).
3. **Reasoning Error:** Tersisa terutama pada kalimat sarkasme halus, idiom daerah, serta batas antar-emosi yang berdekatan (misal `Sad` vs `Anger` atau `Joy` vs `Love`).
4. **Trade-off Verifier & OOD:** Verifier A3 menaikkan akurasi sentimen (+10,56 poin) dan `Abstain Acc` (100%), sementara detektor OOD Romanized B6 menangkap kasus `Abstain` (`4-Class Macro-F1 = 0,6032`) dengan *trade-off* sedikit *over-abstention* pada beberapa tweet pendek/slang (`Abstain Acc = 92,22%` vs `99,44%` pada B5).

---

## BAB 4 KESIMPULAN DAN SARAN

### 4.1 Kesimpulan
Seluruh target wajib dan evaluasi *research-grade* telah terpenuhi. Benchmark 1.200 data mencapai **Human Cohen's $\kappa = 0,9086$** pada 180 `locked_test`, korpus RAG bebas *leakage* (862 dokumen) dengan **`Recall@10 = 81,19%`** pada B3, serta peningkatan performa signifikan pada **QLoRA B5** (`Sentiment Acc = 82,78%`, `3-Class Macro-F1 = 0,7708`, `Emotion Macro-F1 = 0,7262`, `Evidence Support = 94,44%`) dan **Guarded Agentic B6** (`4-Class Macro-F1` tertinggi = `0,6032`, `Evidence Support = 95,00%`, Repeatability `3-Class F1 = 0,8200`, dan Red-Team `20/20 = 100%`). Layanan *serving* juga telah dilengkapi antarmuka web responsif dengan *Soft Classification* serta mekanisme *auto-fallback*.

### 4.2 Saran Pengembangan
1. Perluasan skema label emosi ke format *multi-label* penuh pada korpus agar dapat menangkap emosi campuran secara simultan.
2. Penambahan data lintas domain (misal ulasan *e-commerce* dan forum) untuk memperluas ketahanan terhadap *domain drift*.
3. Penambahan sampel *unanswerable/abstain* pada *split* uji agar evaluasi *Macro-F1* 4-kelas lebih seimbang, serta pengujian *red-team* secara *end-to-end* terhadap serangan *paraphrased injection*.
