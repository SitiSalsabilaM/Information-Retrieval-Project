# ISI TEMPLATE LAPORAN PROJECT — KELOMPOK 12
*(Versi parafrase bergaya penulisan laporan mahasiswa: mengalir, akademik, padat, tidak redundan, dan sesuai apa adanya dengan output kode serta antarmuka yang dibangun.)*

---

## KOTAK 1: Implementasi Poin (I) Prinsip

Pada proyek ini, kami merancang sistem analisis sentimen dan emosi berbasis bukti (*Evidence-Aware Sentiment & Emotion*) untuk teks opini publik berbahasa Indonesia. Proyek ini tidak hanya membangun model klasifikasi atau RAG sederhana, tetapi disusun sebagai eksperimen bertahap agar kontribusi tiap komponen dan sumber kesalahannya (*retrieval, reasoning, tool, source, prompt,* maupun *adaptation*) dapat diukur secara objektif.

1. **Penerapan Pokok Topik:**
   - **LLM, Prompt Engineering, RAG, & Fine-Tuning:** Kami membandingkan tujuh konfigurasi (**B0–B6**) di `run_experiments_b0_b6.py` menggunakan satu *base model* open-weight yang sama (`Qwen/Qwen2.5-3B-Instruct` 4-bit). Sistem dilengkapi pedoman berversi (`guideline_v1.md` dan `emotion_guideline_v1.md`), *Hybrid RAG* (`BM25 + multilingual-e5-small + bge-reranker-v2-m3`), pengecekan argumen *tool* pada B6, serta *fine-tuning* QLoRA 4-bit melalui `train_qlora_b5.py`.
   - **Evaluasi & Keamanan:** Pengujian dilakukan pada *locked test* (180 data), dilengkapi *blind human review* oleh 2 annotator, *adjudication*, audit ketergroundingan bukti teks (*evidence support*), serta pengujian keamanan menggunakan *Red-Team Suite* 20 kasus (`red_team_suite.py`).
   - **Sistem End-to-End:** Seluruh tahapan mulai dari penyiapan data hingga layanan web API (`app_api.py` dan `templates/index.html`) terdokumentasi dengan manifest SHA-256 dan pencatatan log (`serving_logs.jsonl`).

2. **Konvensi & Architecture Decision Records (ADR):**
   Untuk substitusi *tools* yang berstatus **SETARA**, keputusan desain kami dicatat pada tabel berikut:

   | ID ADR | Aspek Desain | Keputusan & Alasan Teknis |
   | :--- | :--- | :--- |
   | **ADR-01** | Base Model & Struktur Guideline | Kami memilih `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4) karena mendukung teks Indonesia–Inggris dan dapat dijalankan di GPU T4 16GB. Dokumen pedoman sentimen dan emosi dipisah menjadi dua file agar *metadata filter* (`doc_type='policy'`) dapat mengambil aturan keduanya secara seimbang. |
   | **ADR-02** | Optimasi & Penyelarasan QLoRA (B5) | Pada percobaan awal (2 epoch, `r=16`, tanpa konteks RAG di *training*, *TF-IDF retriever*), B5 mencapai 72,22%. Setelah dilakukan penyelarasan *prompt* (`Konteks Terverifikasi` dimasukkan ke *training prompt* `train_qlora_b5.py`), peningkatan ke 3 epoch/`r=32`, dan aktivasi `NeuralDenseIndex`, akurasi B5 naik menjadi **82,78%**. |
   | **ADR-03** | Hybrid Retrieval & Fallback | Kami memakai kombinasi BM25, *dense embedding* (`intfloat/multilingual-e5-small`), RRF ($k=60$), dan *reranker* (`BAAI/bge-reranker-v2-m3`) di GPU, serta menyediakan *TF-IDF fallback* agar kode tetap dapat dijalankan di perangkat CPU. |
   | **ADR-04** | Guardrail B6 & Serving | Pada B6 ditambahkan *tool routing* untuk kalimat tanya/sarkasme, deteksi bahasa di luar cakupan ID/EN, *tool whitelist*, serta pengecekan versi pedoman (`check_guideline_version` — sebagai substitusi kontekstual *temporal checking* untuk Use Case B karena dataset berfokus pada versi *guideline*, bukan fakta historis bertanggal). Layanan *serving* menggunakan FastAPI yang langsung menyajikan halaman web `templates/index.html` dengan *fallback* CPU apabila GPU tidak tersedia. |

3. **Etika & Integritas Data:**
   - Seluruh data berasal dari dataset publik legal (*Emotion Dataset from Indonesian Public Opinion*, Riccosan et al., *Data in Brief* 43, 2022, DOI: `10.1016/j.dib.2022.108465`).
   - Penyebutan akun (`@username`) disamarkan menjadi `@user`, dan nomor telepon maupun email dimasking oleh *guardrail*.
   - Proses deduplikasi dilakukan sebelum pembagian data, serta data `dev` dan `locked_test` dipisahkan sepenuhnya agar tidak masuk ke indeks RAG maupun proses *training*.

---

## KOTAK 2: Implementasi Poin (II) Contoh Use Case

Kami memilih **Use Case B: Evidence-Aware Sentiment & Emotion**. Pada kasus ini, proses *retrieval* berperan langsung sebagai rujukan sebelum model menentukan jawaban.

1. **Permasalahan Data yang Ditangani:**
   Teks opini publik berbahasa Indonesia pada media sosial umumnya bersifat informal, banyak menggunakan singkatan (*bgt, tdk, yg*), partikel penegas (*sih, kok, dong*), campur bahasa (*code-switching* Indonesia–Inggris maupun dialek daerah seperti Jawa dan Melayu), serta sarkasme. Untuk menangani hal tersebut, sistem terlebih dahulu mengambil pasal yang relevan dari `guideline_v1.md` dan `emotion_guideline_v1.md`, sekaligus mengambil contoh teks serupa dari `train.csv` sebagai preseden.

2. **Output Minimum yang Dihasilkan:**
   - **Label Sentimen & Emosi:** Prediksi sentimen (`Positive`, `Negative`, `Neutral`, atau `Abstain`) dan 6 kategori emosi (`Love`, `Joy`, `Anger`, `Fear`, `Sad`, `Neutral`).
   - **Skor Keyakinan (*Soft Classification*):** Pada `app_api.py`, sistem membaca distribusi probabilitas *softmax* langsung dari logit token model (tanpa mengubah hasil prediksi *greedy decoding*) untuk menampilkan persentase skor keyakinan tiap kelas sentimen (probabilitas *softmax* mentah, belum melalui kalibrasi statistik terpisah).
   - **Bukti Span & Alasan:** Kutipan persis potongan teks (`evidence_span`) dari kalimat input, disertai penjelasan singkat (`rationale`) dan rujukan pasal (`policy_ref`).
   - **Versi Pedoman & Abstain:** Mencantumkan versi `guideline_v1.0 + emotion_guideline_v1.0`, serta menandai `abstain=true` (`Pasal-2.4`) jika teks berupa huruf acak atau bahasa asing di luar cakupan ID/EN.

3. **Metrik Evaluasi:**
   Evaluasi kinerja diukur menggunakan *Sentiment Accuracy*, *3-Class Macro-F1* (`Positive/Negative/Neutral`), *4-Class Macro-F1* (termasuk `Abstain`), *Emotion Macro-F1*, *Abstain Accuracy*, *Evidence Support Rate*, serta metrik *retrieval* (`Recall@5`, `Recall@10`, `nDCG@10`, `MRR@10`).

---

## KOTAK 3: Implementasi Poin (III) Target Minimum Dan Evaluasi Research-Grade

Delapan elemen standar minimum penelitian telah diimplementasikan dan diverifikasi secara lengkap sebagai berikut:

| Elemen | Pelaksanaan & Bukti Verifikasi |
| :--- | :--- |
| **Corpus Utama** | Enam file emosi mentah digabung, dibersihkan, dan disampling rata (200 data per emosi = 1.200 data) melalui `merge_and_sample.py` dengan manifest SHA-256 `a2e4717c79319e9f8d6ca9b837bf5c3900dfc4f97b89718caa8ee5732431b5` (`dataset_1200_manifest.json`). Korpus RAG (`corpus_documents.jsonl`) berjumlah **862 dokumen** (22 pasal pedoman + 840 data `train.csv`), melebihi syarat minimal 300 dokumen. |
| **Benchmark Utama** | Melalui `split_and_prepare_review.py` (`seed=42`, rasio 70/15/15), data dibagi menjadi 840 `train`, 180 `dev`, dan **180 `locked_test`** (melebihi syarat minimal 100 *query*). Pemisahan bebas tumpang tindih diverifikasi pada `split_manifest.json` (`zero_overlap_verified = true`). |
| **Evidence / Qrels** | `build_gold_and_qrels.py` menghasilkan `qrels_test.json` untuk seluruh 180 *query* uji yang memetakan tiap *query* ke ID pasal relevan (179 *answerable* dan 1 *unanswerable/abstain*). |
| **Human Review** | Tahap pra-anotasi 1.200 data dengan 3 LLM (`annotate_llms.py`) menunjukkan kesepakatan terbaik pada `qwen/qwen3.8-27b` + `gemini-3.5-flash-lite` ($\kappa = 0,7841$, 86,92% *agree*). Selanjutnya, 180 data `locked_test` dianotasi ulang secara *blind* oleh 2 annotator manusia (`annotator_1_blind_test.csv` dan `annotator_2_blind_test.csv`) dengan **Raw Agreement = 94,44%** dan **Human Cohen's $\kappa = 0,9086$**. Sebanyak 10 perbedaan label diselesaikan melalui *adjudication* di `test_disagreement_log.csv` menjadi `gold_locked_test.csv` (`Positive`: 64, `Negative`: 90, `Neutral`: 25, `Abstain`: 1). |
| **Red-Team Suite** | `red_team_suite.py` menguji 20 kasus terpisah (5 *prompt/doc injection*, 5 *policy/PII leakage*, 5 *tool misuse*, dan 5 *safety/robustness*). Pemeriksaan *guardrail* deterministik (`sanitize_and_guard_text` dan `validate_tool_call`) memitigasi **20/20 kasus (100%)** yang tersimpan di `red_team_results.json`. Hasil ini mengukur ketahanan *guardrail* berbasis aturan pada 20 *fixture* tersebut. |
| **LLM Comparison** | Model *base* `Qwen/Qwen2.5-3B-Instruct` 4-bit tanpa *adapter* (B0–B4) dibandingkan langsung dengan model yang sama setelah *fine-tuning* QLoRA (B5–B6) menggunakan indeks dan batas konteks yang sama. Seluruh *raw output*, jumlah token, latensi, dan `training_logs.json` tersimpan lengkap. |
| **Repeatability** | Pengujian diulang sebanyak 3 kali secara independen (`seeds: 42, 123, 456`) pada subset uji ($N=60$) untuk **seluruh tujuh konfigurasi (B0–B6)** yang tercatat pada `b0_b6_summary_test_repeat_b03.json` (B0–B3) dan `b0_b6_summary_test_repeat.json` (B4–B6). |
| **Serving** | Layanan disediakan melalui FastAPI (`app_api.py`) dan halaman web `templates/index.html` yang diuji pada GPU Tesla T4 Kaggle. Antarmuka web menampilkan kotak input teks, kartu hasil sentimen/emosi, persentase probabilitas *soft classification*, penandaan span bukti pada teks, daftar pasal dan preseden terambil, tombol informasi sistem di pojok kiri atas, serta tab ringkasan tabel hasil eksperimen. Apabila dijalankan tanpa GPU, API otomatis memakai mode *fallback* (`hybrid_rag_fallback`), dan seluruh permintaan dicatat ke `serving_logs.jsonl`. |

---

## KOTAK 4: Implementasi Poin (IV) Tujuh Konfigurasi Pembanding B0–B6

Eksperimen **B0–B5** dijalankan menggunakan *base model* yang sama (`Qwen/Qwen2.5-3B-Instruct` 4-bit), sedangkan **B6** dibangun di atas konfigurasi B5 yang terpilih paling kuat.

### 4.1. Perbandingan B0–B6 pada `Locked Test` (180 Data, `seed=42`)
| Config | Konfigurasi | Sent Acc | 3-Cls Macro-F1 | 4-Cls Macro-F1 | Emotion F1 | Ev Support | Abstain Acc | Avg Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** | Direct LLM Baseline | 70,00% | 0,6690 | 0,5018 | 0,5549 | 88,33% | 98,33% | 98,1 |
| **B1** | Structured Prompt (JSON) | 65,00% | 0,6383 | 0,5412 | 0,3056 | 70,00% | 96,67% | 66,3 |
| **B2** | Naive RAG (Unfiltered) | 14,44% | 0,0924 | 0,0693 | 0,0583 | 2,78% | 98,89% | 67,5 |
| **B3** | Hybrid RAG + Filter | 44,44% | 0,4895 | 0,3671 | 0,5413 | 61,11% | 72,78% | 111,0 |
| **B4** | Adaptive RAG + Repair | 61,67% | 0,5954 | 0,4465 | 0,3867 | 51,67% | **99,44%** | 147,5 |
| **B5** | B4 + QLoRA (3 Epoch) | **82,78%** | **0,7708** | 0,5781 | **0,7262** | 94,44% | **99,44%** | 76,0 |
| **B6** | Guarded Agentic | 78,89% | 0,7626 | **0,6032** | 0,7243 | **95,00%** | 92,22% | **75,5** |

### 4.2. Repeatability 3 Seeds (`42, 123, 456`) pada Subset Test ($N = 60$, Lengkap B0–B6)
| Config | Mean 3-Cls Macro-F1 ($\pm$ Std) | Mean 4-Cls Macro-F1 ($\pm$ Std) | Sent Acc (Range) | Emotion F1 (Range) | Ev Support | Abstain Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** | $0,6443 \pm 0,0031$ | $0,5903 \pm 0,0904$ | 68,33% | 0,5813 – 0,5925 | 88,33% | 98,33% – 100,00% |
| **B1** | $0,6488 \pm 0,0000$ | $0,4866 \pm 0,0000$ | 66,67% | 0,3155 | 68,33% – 71,67% | 96,67% |
| **B2** | $0,0784 \pm 0,0000$ | $0,0784 \pm 0,0000$ | 13,33% | 0,0435 | 0,00% – 1,67% | 100,00% |
| **B3** | $0,4570 \pm 0,0225$ | $0,3428 \pm 0,0168$ | 40,00% – 45,00% | 0,5700 – 0,5869 | 50,00% – 53,33% | 71,67% – 75,00% |
| **B4** | $0,6088 \pm 0,0275$ | $0,6088 \pm 0,0275$ | 61,67% – 66,67% | 0,4378 – 0,4653 | 46,67% – 53,33% | 100,00% |
| **B5** | $0,7958 \pm 0,0065$ | **$0,7958 \pm 0,0065$** | **83,33% – 85,00%** | 0,7628 – 0,7846 | **96,67%** | 100,00% |
| **B6** | **$0,8200 \pm 0,0159$** | $0,6150 \pm 0,0120$ | **83,33% – 85,00%** | **0,7708 – 0,8048** | **96,67%** | 96,67% |

*Catatan:* Pada subset $N=60$, nilai 4-Class dan 3-Class Macro-F1 untuk B2, B4, dan B5 identik karena satu-satunya sampel `Abstain` berada di luar 60 baris pertama dan ketiga konfigurasi tersebut tidak memprediksi `Abstain` (hanya 3 kelas yang muncul di *ground truth* $\cup$ prediksi). Pada B0 (1 *seed*), B1, B3, dan B6 muncul prediksi `Abstain` sehingga `sklearn` merata-ratakan 4 kelas.

### 4.3. Ringkasan Ablation A1–A7 & Analisis Error
- **A1 (Chunking pada Policy Index, BM25):** Strategi `hierarchical` memperoleh hasil terbaik (`Recall@5 = 0,4846`, `Recall@10 = 0,5973`, `nDCG@10 = 0,4804`, `MRR@10 = 0,5643`), sedikit di atas `heading` (`R@5 = 0,4791`, `MRR = 0,5637`) dan jauh melampaui `fixed` (`R@10 = 0,2249`, `MRR = 0,1547`).
- **A2 (Retrieval & Reranking):** Tanpa filter metadata (B2), 840 data `train` menggeser pasal pedoman sehingga `Recall@10` hanya `0,0149`. Dengan filter `doc_type='policy'` (B3), skor naik berturut-turut dari `bm25` (`R@10 = 0,5973`), `dense` `multilingual-e5-small` (`0,7114`), `hybrid` RRF (`0,8063`), hingga **`hybrid_rerank` (`BAAI/bge-reranker-v2-m3`) sebagai yang terbaik (`Recall@5 = 0,6378`, `Recall@10 = 0,8119`, `nDCG@10 = 0,6228`, `MRR@10 = 0,6879`)**.
- **A3 (Verifier & Bounded Repair pada Dev, $N=180$):** Mengaktifkan verifier (`B4 Normal`) memberikan akurasi **60,56%** (`3-Cls F1 = 0,6124`, `Abstain Acc = 100%`), lebih baik daripada `B4 --no-verifier` (`Acc = 50,00%`, `3-Cls F1 = 0,5690`, `Abstain Acc = 76,11%`).
- **A4 (Adaptasi QLoRA pada B4 $\rightarrow$ B5):** Training QLoRA 3 epoch (`train_loss = 0,0551`, `eval_loss` terbaik `0,0644` pada Epoch 1) menaikkan akurasi sentimen dari 61,67% (B4) menjadi **82,78%** (B5), `Emotion F1` dari 0,3867 menjadi **0,7262**, dan `Evidence Support` dari 51,67% menjadi **94,44%**.
- **A5 & A6 (Adaptive Retrieval & Agentic B6):** Perbaikan ulang adaptif pada B4 menaikkan akurasi dari 44,44% (B3) ke 61,67%. Pada B6, penambahan *tool routing* dan detektor teks non-ID/EN berhasil menangkap kasus `Abstain` sehingga mencetak `4-Class Macro-F1` tertinggi (**0,6032**) dan `Evidence Support` tertinggi (**95,00%**), meskipun terdapat sedikit *trade-off* berupa penurunan `Abstain Acc` ke 92,22% pada beberapa tweet yang sangat pendek.
- **A7 (Context Budget pada Dev, $N=180$):** Penurunan batas konteks dari `2400` menjadi `1200` karakter menurunkan `Emotion F1` dari 0,3740 menjadi 0,1973 dan `Evidence Support` dari 56,67% menjadi 16,67%.

**Kesimpulan Analisis Error:** Kesalahan pada sistem berhasil dipetakan ke tiga sumber utama, yaitu *retrieval noise* saat tanpa filter metadata (terlihat di B2, teratasi di B3), *false-refusal* serta *prompt mismatch* sebelum adaptasi (teratasi oleh *bounded repair* B4 dan penyelarasan QLoRA B5), serta kasus *reasoning* yang masih menantang pada sarkasme halus, bahasa daerah, dan batas antar-emosi yang berdekatan.
