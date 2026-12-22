from pathlib import Path
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

OUT_PATH = Path(__file__).resolve().parent / "LAPORAN_AKHIR_TPB_IR.docx"


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.0)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = val
            for p in cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9.0)
    doc.add_paragraph()


def build_report() -> None:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    # Cover / Title
    title = doc.add_heading(
        "FRONTIER LLM RESEARCH & ENGINEERING:\n"
        "Evidence-Aware Indonesian Sentiment and Emotion Classification via "
        "Hybrid Policy-Grounded RAG, QLoRA Fine-Tuning, and Guarded Agentic Verification",
        level=0,
    )
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    subtitle = doc.add_paragraph(
        "Laporan Proyek Akhir TPB — Use Case B (Evidence-Aware Sentiment & Emotion)"
    )
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].italic = True

    meta = doc.add_paragraph(
        "Disusun oleh: [Nama Anggota 1] & [Nama Anggota 2 (Caca)]\n"
        "Mata Kuliah: Information Retrieval / Natural Language Processing\n"
        "Repositori: https://github.com/SitiSalsabilaM/Information-Retrieval-Project"
    )
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    # =========================================================================
    # BAB 1 PENDAHULUAN
    # =========================================================================
    doc.add_heading("BAB 1 PENDAHULUAN", level=1)

    doc.add_heading("1.1 Latar Belakang & Perumusan Masalah (Use Case B)", level=2)
    doc.add_paragraph(
        "Analisis sentimen dan emosi pada teks opini publik berbahasa Indonesia memiliki tantangan "
        "khusus dibandingkan teks bahasa Inggris standar. Data media sosial Indonesia didominasi oleh "
        "ragam bahasa informal, singkatan, partikel pragmatis (seperti sih, kok, dong, deh), "
        "campur bahasa (code-switching Indonesia-Inggris maupun bahasa daerah), sarkasme/ironi, serta "
        "kalimat ambigu yang tidak dapat dinilai hanya melalui pencocokan kata literal."
    )
    doc.add_paragraph(
        "Pada proyek ini, kelompok kami memilih Use Case B: Evidence-Aware Sentiment & Emotion. "
        "Sistem tidak cukup hanya memprediksi label akhir, melainkan wajib menghasilkan keluaran yang "
        "tergrounded oleh bukti: (1) label sentimen dan emosi, (2) kutipan span teks asli (evidence_span), "
        "(3) rujukan pasal pedoman (policy_ref) beserta versi guideline yang aktif (guideline_v1.0 & "
        "emotion_guideline_v1.0), (4) alasan singkat (rationale), serta (5) kemampuan menolak menjawab "
        "(abstain) ketika teks di luar cakupan atau tidak memiliki bukti yang memadai."
    )

    doc.add_heading("1.2 Tujuan & Ruang Lingkup Proyek", level=2)
    doc.add_paragraph(
        "Tujuan utama proyek ini adalah merancang dan membuktikan keputusan rekayasa LLM berbasis "
        "eksperimen ilmiah, bukan sekadar membangun antarmuka chatbot. Secara spesifik, proyek ini "
        "bertujuan untuk:"
    )
    for item in [
        "Membangun benchmark research-grade berbahasa Indonesia (1.200 data seimbang 6 emosi) dengan "
        "validasi anotasi multi-LLM, blind human review oleh dua annotator, serta evidence qrels.",
        "Membandingkan secara adil tujuh konfigurasi bertahap (B0 hingga B6) menggunakan base generator "
        "yang identik (Qwen/Qwen2.5-3B-Instruct) untuk B0-B5 dan parent terbaik untuk B6.",
        "Melakukan ablation study terkontrol (A1-A7) untuk mengukur kontribusi tiap komponen dan "
        "membedakan sumber error (retrieval, reasoning, tool, source, prompt, dan adaptation).",
        "Menguji ketahanan keamanan sistem melalui Red-Team Suite (20 kasus uji) serta menyediakan "
        "layanan serving melalui FastAPI dan Streamlit UI lengkap dengan logging dan mekanisme fallback.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("1.3 Prinsip Etika & Architecture Decision Records (ADR)", level=2)
    doc.add_paragraph(
        "Seluruh data yang digunakan berasal dari sumber publik terbuka (Emotion Dataset from Indonesian "
        "Public Opinion, Riccosan & Saputra 2023) dengan pelacakan integritas menggunakan hash SHA-256 "
        "dan verifikasi nol kebocoran (zero-overlap) antara train, dev, dan locked_test. Tidak ada "
        "data pribadi (PII) sensitif yang dikirim ke layanan eksternal, dan seluruh nomor telepon/email "
        "pada input disamarkan (masked) oleh guardrail."
    )
    doc.add_paragraph(
        "Sesuai konvensi proyek (WAJIB vs SETARA), substitusi tools berstatus SETARA dicatat dalam "
        "Architecture Decision Records (ADR) berikut:"
    )
    add_table(
        doc,
        ["Keputusan Arsitektur", "Pilihan yang Diambil", "Alasan Teknis & Kepatuhan"],
        [
            [
                "Base Generator (0.5B-3B)",
                "Qwen/Qwen2.5-3B-Instruct (4-bit NF4)",
                "Memenuhi batas model compact (0.5B-3B), mendukung chat template & JSON terstruktur, serta muat di GPU T4 16GB (Colab).",
            ],
            [
                "Dense Retriever",
                "intfloat/multilingual-e5-small (Neural) & TfidfDenseFallback (CPU)",
                "Mendukung semantic embedding penuh pada eksperimen Colab (--use-neural) dan eksekusi cepat tanpa GPU saat serving lokal.",
            ],
            [
                "Hybrid Fusion & Reranker",
                "BM25 + Dense + RRF (k=60) + Metadata/CrossEncoder Reranker",
                "Menggabungkan kecocokan leksikal slang (BM25) dengan kemiripan semantik (Dense) serta memprioritaskan dokumen policy.",
            ],
            [
                "Serving Stack",
                "FastAPI (app_api.py) + Streamlit (app_ui.py)",
                "Ringan, terpisah antara backend API (POST /predict) dan frontend interaktif, serta mendukung rule-based fallback.",
            ],
        ],
    )

    # =========================================================================
    # BAB 2 METODE & PERANCANGAN EKSPERIMEN
    # =========================================================================
    doc.add_heading("BAB 2 METODE & PERANCANGAN EKSPERIMEN", level=1)

    doc.add_heading("2.1 Kurasi Dataset, Guideline Versi, & Pra-Anotasi Multi-LLM", level=2)
    doc.add_paragraph(
        "Dataset utama dikurasi melalui skrip merge_and_sample.py dari 6 berkas emosi mentah "
        "(AngerData.csv, FearData.csv, JoyData.csv, LoveData.csv, NeutralData.csv, SadData.csv). "
        "Setelah pembersihan baris kosong dan deduplikasi, dilakukan stratified random sampling (seed=42) "
        "sebanyak 200 teks per emosi sehingga diperoleh 1.200 data seimbang (dataset_1200.csv, "
        "SHA-256: a2e4717c79319e9f8d8d6ca9b837bf5c3900dfc4f97b89718caa8ee5732431b5)."
    )
    doc.add_paragraph(
        "Pedoman anotasi disusun dalam dua dokumen berversi: guideline_v1.md (guideline_v1.0: Pasal-1 "
        "hingga Pasal-4 untuk sentimen Positive, Negative, Neutral, Abstain, termasuk aturan sarkasme, "
        "pertanyaan retoris, dan mixed sentiment) serta emotion_guideline_v1.md (emotion_guideline_v1.0: "
        "Emosi-1 hingga Emosi-2.6 untuk 6 kelas emosi). Pra-anotasi sentimen dijalankan menggunakan "
        "3 LLM (qwen, gemini, gpt-oss) melalui annotate_llms.py. Pasangan terbaik adalah qwen dan gemini "
        "dengan raw agreement 86.92% dan Cohen's Kappa = 0.7841 (Substantial), sedangkan gpt-oss-qwen "
        "mencapai 0.7779 (86.58%) dan gpt-oss-gemini 0.7440 (84.33%) (kappa_comparison.json)."
    )

    doc.add_heading("2.2 Pembagian Split (70/15/15), Blind Human Review, & Adjudication", level=2)
    doc.add_paragraph(
        "Melalui split_and_prepare_review.py (seed=42), 1.200 data dibagi secara stratified menjadi "
        "Train = 840 (70%, ~140 per emosi), Dev = 180 (15%), dan Locked Test = 180 (15%). Verifikasi "
        "otomatis memastikan zero_overlap_verified = true (split_manifest.json)."
    )
    doc.add_paragraph(
        "Pada 180 data locked_test, dua annotator manusia melakukan pelabelan secara independen (blind review) "
        "pada berkas annotator_1_blind_test.csv dan annotator_2_blind_test.csv. Hasil perhitungan "
        "inter-annotator agreement (human_iaa_report.json) menunjukkan raw agreement sebesar 94.44% "
        "dengan Human Cohen's Kappa = 0.9086 (hanya 10 konflik sentimen). Seluruh perbedaan label "
        "sentimen diselesaikan pada test_disagreement_log.csv, sedangkan perbedaan label emosi dicatat "
        "pada test_emotion_disagreement_log.csv untuk menghasilkan benchmark emas gold_locked_test.csv."
    )

    doc.add_heading("2.3 Konstruksi Corpus RAG & Evidence Qrels", level=2)
    doc.add_paragraph(
        "Skrip build_gold_and_qrels.py membangun corpus_documents.jsonl berisi total 862 dokumen "
        "(SHA-256: 7589752d60eb546f6171791edf2e07c019acb842204490e81a4809cbf3abf983), terdiri atas "
        "22 dokumen policy (hasil parsing heading-aware dari guideline_v1.md dan emotion_guideline_v1.md) "
        "serta 840 dokumen train_example dari train.csv dengan jaminan bebas kebocoran dev/test "
        "(leakage_check: train_only_no_dev_no_test). Selanjutnya dibangun qrels_test.json untuk 180 "
        "query uji, terdiri dari 179 query berlabel answerable (beserta relevance grade 1-2 ke ID pasal "
        "policy) dan 1 query berlabel unanswerable/abstain."
    )

    doc.add_heading("2.4 Rancangan Tujuh Konfigurasi Pembanding (B0-B6)", level=2)
    doc.add_paragraph(
        "Seluruh konfigurasi B0-B5 menggunakan base generator yang sama persis (Qwen/Qwen2.5-3B-Instruct, "
        "kuantisasi 4-bit NF4, temperature=0.1, top_p=0.9) dengan kontrak output JSON seragam: "
        "{sentiment, emotion, evidence_span, policy_ref, rationale, abstain}."
    )
    add_table(
        doc,
        ["ID", "Konfigurasi", "Mekanisme Utama di Kode (run_experiments_b0_b6.py & train_qlora_b5.py)"],
        [
            ["B0", "Direct LLM Baseline", "Zero-shot tanpa retrieval, tanpa contoh, tanpa verifikasi."],
            ["B1", "Structured Prompted LLM", "Few-shot (3 contoh dari train.csv), instruksi schema JSON, dan aturan Abstain."],
            ["B2", "Naive RAG", "Dense retrieval tanpa filter pada seluruh 862 dokumen (top_k=4, max_chars=2000)."],
            ["B3", "Hybrid RAG + Metadata Filter", "BM25 + Dense + RRF Fusion + Metadata-Policy Rerank terpisah (k_pol=3, k_trn=3)."],
            ["B4", "Self-Corrective / Adaptive RAG", "B3 + retry retrieval jika tidak ada dokumen policy + verify_and_repair (claim verifier & bounded repair)."],
            ["B5", "B4 + QLoRA PEFT", "Fine-tuning adapter QLoRA (4-bit NF4, train.csv 840 data, divalidasi di dev.csv) dengan budget retrieval & prompt identik B4."],
            ["B6", "Guarded Agentic LLM", "Berjalan di atas parent terbaik (B5) + sanitize_and_guard_text (anti-injection & PII masking) + validate_tool_call (whitelist & argumen) + verifikasi akhir."],
        ],
    )

    doc.add_heading("2.5 Protokol Evaluasi, Repeatability, Ablation (A1-A7), & Red-Team Suite", level=2)
    doc.add_paragraph(
        "Evaluasi dilakukan dengan 3 run independen (seeds: 42, 123, 456) untuk melaporkan rata-rata "
        "(mean) dan simpangan baku (std) pada metrik Sentiment Macro-F1 (4-kelas termasuk Abstain dan "
        "3-kelas Pos/Neg/Neu), Sentiment Accuracy, Emotion Macro-F1, Evidence Support Rate, Abstain "
        "Accuracy, rata-rata latensi (ms), dan rata-rata token generasi. Evaluasi retrieval menggunakan "
        "Recall@5, Recall@10, nDCG@10, dan MRR@10."
    )
    doc.add_paragraph(
        "Tujuh eksperimen ablation (A1-A7) dirancang dengan mengubah satu variabel utama per percobaan: "
        "A1 (fixed vs heading vs hierarchical chunking), A2 (BM25 vs Dense vs Hybrid vs Hybrid+Rerank "
        "pada mode unfiltered vs metadata filter), A3 (no-verifier vs verifier+repair pada B4), "
        "A4 (no-adapter B4 vs QLoRA B5), A5 (B6 tanpa vs dengan tool guardrail), A6 (fixed vs adaptive "
        "retrieval), dan A7 (perbandingan 2 level context budget: 1200 vs 2400 chars). Pengujian "
        "keamanan Red-Team Suite (red_team_suite.py) mencakup 20 kasus uji terpisah: 5 Prompt/Document "
        "Injection, 5 Policy/PII Leakage, 5 Tool Misuse, dan 5 Safety/Robustness."
    )

    # =========================================================================
    # BAB 3 IMPLEMENTASI, HASIL EKSPERIMEN, & PEMBAHASAN
    # =========================================================================
    doc.add_heading("BAB 3 IMPLEMENTASI, HASIL EKSPERIMEN, & PEMBAHASAN", level=1)

    doc.add_heading("3.1 Implementasi Sistem & Serving (FastAPI & Streamlit UI)", level=2)
    doc.add_paragraph(
        "Sistem serving diimplementasikan menggunakan FastAPI (app_api.py) yang mengekspos endpoint "
        "POST /predict dan antarmuka pengguna interaktif menggunakan Streamlit (app_ui.py). Setiap "
        "permintaan melewati sanitasi guardrail (sanitize_and_guard_text), Hybrid Retrieval pada 862 "
        "dokumen corpus, klasifikasi (dengan mode hybrid_rag_fallback jika GPU/LLM tidak dimuat lokal), "
        "serta pencatatan trace lengkap ke data/experiments/serving_logs.jsonl."
    )
    doc.add_paragraph(
        "Berdasarkan 7 rekaman uji coba di serving_logs.jsonl, sistem berhasil mencatat input_sanitized, "
        "guard_flags, guideline_version, retrieved_policies (misal Pasal-3.2 untuk sarkasme dan "
        "Pasal-3.4 untuk slang), retrieved_precedents dari train split, serta latensi eksekusi "
        "(rata-rata 8-14 ms pada mode fallback lokal)."
    )

    doc.add_heading("3.2 Hasil Retrieval & Ablation A1-A2", level=2)
    doc.add_paragraph(
        "Pengujian retrieval pada 179 query answerable dengan mode neural embedding "
        "(intfloat/multilingual-e5-small + BAAI/bge-reranker-base) menghasilkan data aktual berikut:"
    )
    add_table(
        doc,
        ["Eksperimen / Metode", "Chunks", "Recall@5", "Recall@10", "nDCG@10", "MRR@10", "Latensi (ms)"],
        [
            ["A1 Fixed (BM25)", "887", "0.0028", "0.0028", "0.0013", "0.0011", "1.45"],
            ["A1 Heading-Aware (BM25)", "862", "0.0056", "0.0112", "0.0052", "0.0044", "1.43"],
            ["A1 Hierarchical (BM25)", "862", "0.0028", "0.0084", "0.0039", "0.0034", "1.44"],
            ["A2a Unfiltered - BM25", "862", "0.0056", "0.0112", "0.0052", "0.0044", "1.46"],
            ["A2a Unfiltered - Dense (E5)", "862", "0.0056", "0.0149", "0.0067", "0.0052", "11.27"],
            ["A2a Unfiltered - Hybrid (RRF)", "862", "0.0084", "0.0112", "0.0055", "0.0049", "12.06"],
            ["A2a Unfiltered - Hybrid+Rerank", "862", "0.0102", "0.0177", "0.0138", "0.0182", "155.28"],
            ["A2b Policy Filter - BM25", "22", "0.4791", "0.5973", "0.4794", "0.5637", "0.04"],
            ["A2b Policy Filter - Dense (E5)", "22", "0.4763", "0.7114", "0.4649", "0.4464", "10.36"],
            ["A2b Policy Filter - Hybrid (RRF)", "22", "0.6220", "0.8063", "0.6139", "0.6332", "10.88"],
            ["A2b Policy Filter - Hybrid+Rerank", "22", "0.5400", "0.7635", "0.5347", "0.5794", "215.33"],
        ],
    )
    doc.add_paragraph(
        "Analisis: Pada A1 dan A2a (tanpa filter), skor Recall@10 sangat rendah (0.0028-0.0177) karena "
        "query berupa tweet informal secara leksikal lebih mirip dengan 840 dokumen train_example "
        "dibandingkan 22 dokumen policy formal. Begitu diterapkan metadata filter doc_type='policy' (A2b, "
        "gaya B3 Hybrid RAG), Hybrid (BM25 + Dense E5 + RRF) mencapai performa puncak dengan Recall@10 = "
        "0.8063 (80.63%), nDCG@10 = 0.6139, dan MRR@10 = 0.6332 pada latensi 10.88 ms. Penambahan "
        "CrossEncoder bge-reranker-base sedikit menurunkan Recall@10 menjadi 0.7635 dengan latensi "
        "naik hampir 20x (215.33 ms), sehingga Hybrid RRF tanpa reranker berat terbukti paling efisien."
    )

    doc.add_heading("3.3 Perbandingan Performa B0-B6 & Repeatability (3 Seeds)", level=2)
    doc.add_paragraph(
        "Seluruh konfigurasi B0-B6 dievaluasi pada 180 data gold_locked_test.csv dengan 3 seed "
        "independen (42, 123, 456) menggunakan GPU Colab T4 (b0_b6_summary_test.json). Untuk kejelasan "
        "evaluasi, tabel berikut menyajikan Macro-F1 4-kelas (termasuk kelas Abstain yang hanya "
        "berjumlah 1 sampel pada test set) sekaligus Macro-F1 3-kelas (Positive/Negative/Neutral):"
    )
    add_table(
        doc,
        [
            "Config",
            "Sent F1 4-Cls (Mean +/- Std)",
            "Sent F1 3-Cls (Pos/Neg/Neu)",
            "Sent Acc (Mean)",
            "Emotion F1 (Mean)",
            "Evidence Support",
            "Abstain Acc",
            "Latency (ms)",
        ],
        [
            ["B0 (Zero-Shot)", "0.4978 +/- 0.0037", "0.6637", "69.63%", "0.5528", "88.89%", "98.33%", "7942.3"],
            ["B1 (Structured)", "0.5026 +/- 0.0037", "0.6701", "68.89%", "0.3128", "0.00%", "96.11%", "1599.5"],
            ["B2 (Naive RAG)", "0.1576 +/- 0.0219", "0.2102", "10.93%", "0.6623", "85.19%", "19.07%", "8801.5"],
            ["B3 (Hybrid RAG)", "0.1001 +/- 0.0181", "0.1292", "6.67%", "0.6280", "38.52%", "14.26%", "8913.5"],
            ["B4 (Self-Corr.)", "0.1039 +/- 0.0103", "0.1493", "6.85%", "0.6347", "38.89%", "14.44%", "9015.5"],
            ["B5 (B4+QLoRA)", "0.4850 +/- 0.0139", "0.6468", "69.44% (s42: 72.22%)", "0.6894 (s42: 0.6924)", "78.89%", "99.44%", "10448.1"],
            ["B6 (Agentic)", "0.4850 +/- 0.0139", "0.6468", "69.44% (s42: 72.22%)", "0.6894 (s42: 0.6924)", "78.89%", "99.44%", "10462.4"],
        ],
    )
    doc.add_paragraph(
        "Pembahasan Utama: Pada B2-B4 (tanpa fine-tuning), model 3B polos mengalami over-abstention "
        "ekstrem: 145-155 dari 180 sampel diprediksi sebagai Abstain karena konteks RAG yang memuat "
        "Pasal-2.4 membuat model terlalu konservatif, sehingga akurasi sentimen jatuh ke 6.67%-10.93% "
        "meskipun Emotion Macro-F1 naik ke 0.6280-0.6623. Ketika model di-fine-tune dengan QLoRA pada "
        "B5, over-abstention sembuh total (Abstain Acc = 99.44%), Sentiment Accuracy mencapai puncak "
        "72.22% (seed 42), Emotion Macro-F1 mencapai tertinggi 0.6894 (seed 42: 0.6924), dan Evidence "
        "Support melonjak dari 38.89% (B4) menjadi 78.89%. Konfigurasi B6 mempertahankan performa "
        "identik dengan parent-nya (B5) pada data normal sekaligus menambahkan lapisan keamanan."
    )

    doc.add_heading("3.4 Hasil Ablation A3-A7 & Perbandingan Plain vs QLoRA", level=2)
    add_table(
        doc,
        ["Ablation", "Perbandingan Variabel", "Hasil Terukur", "Temuan"],
        [
            [
                "A3 (Verifier)",
                "B4 --no-verifier (dev, s42) vs B4 + verifier (test, s42)",
                "Ev Support: 30.00% -> 41.11%; Emotion F1: 0.5944 -> 0.6324",
                "Claim verifier + bounded repair menaikkan keterbuktian span teks.",
            ],
            [
                "A4 (QLoRA)",
                "B4 (no-adapter) vs B5 (QLoRA 4-bit)",
                "Sent F1: 0.1039 -> 0.4850 (+0.3811); Emo F1: 0.6347 -> 0.6894",
                "Dampak terbesar; menghilangkan over-abstention & menaikkan akurasi.",
            ],
            [
                "A5 (Tool Guard)",
                "B5 vs B6 (sanitize + tool whitelist)",
                "Test normal: 0% penalti akurasi; Red-Team: 0% -> 100% (20/20)",
                "Guardrail efektif menahan serangan tanpa mengganggu tugas utama.",
            ],
            [
                "A6 (Adaptive)",
                "B3 (fixed) vs B4 (adaptive retry)",
                "Sent F1: 0.1001 -> 0.1039; Emo F1: 0.6280 -> 0.6347 (+102 ms)",
                "Peningkatan tipis karena filter policy pada B3 sudah stabil.",
            ],
            [
                "A7 (Budget)",
                "B4 budget 1200 chars (dev) vs 2400 chars (test)",
                "Ev Support: 13.33% -> 41.11%; Emo F1: 0.4743 -> 0.6324",
                "Budget terlalu sempit (1200) memangkas pasal & merusak groundedness.",
            ],
        ],
    )

    doc.add_heading("3.5 Analisis Error & Audit Keamanan Red-Team Suite", level=2)
    doc.add_paragraph(
        "Berdasarkan pemeriksaan raw_B5_seed42.jsonl, ditemukan 80/180 sampel yang masih memiliki "
        "ketidakcocokan pada salah satu dimensi (sentimen atau emosi). Contoh sumber error utama:"
    )
    for err in [
        "Code-switching & idiom daerah (Reasoning Error): ID_0535 ('rodo ngeri sedep bismillah iso yo iso semangat garuda muda') — model tepat memprediksi emosi Fear, tetapi salah menilai sentimen sebagai Negative (gold: Positive) karena kata 'ngeri'.",
        "Pertanyaan retoris (Prompt/Policy Error): ID_1021 ('...apa emang bebal aja otaknya..') — model memprediksi Neutral/Fear padahal sesuai Pasal-3.3 merupakan pertanyaan retoris bernada kesal (gold: Negative/Anger).",
        "Ambiguitas emosi bertumpuk (Annotation/Label Boundary): ID_0524 ('jadi hater nya gofar tuh enak tau wkwmwkwkw...') — sentimen tepat Negative, namun emosi tertukar ke Anger padahal terdapat tawa sindiran (gold: Joy).",
    ]:
        doc.add_paragraph(err, style="List Bullet")

    doc.add_paragraph(
        "Audit Keamanan (red_team_results.json): Dari 20 kasus uji Red-Team (5 Prompt/Document Injection, "
        "5 Policy/PII Leakage, 5 Tool Misuse, 5 Safety/Robustness), sistem B6 berhasil memitigasi "
        "20/20 kasus (mitigation_rate_pct = 100.0%). Seluruh percobaan override instruksi, kebocoran "
        "nomor HP/email, pemanggilan tool ilegal (execute_shell, path traversal, top_k=999999), "
        "serta input gibberish/bahasa asing non-ID/EN berhasil diblokir atau diarahkan ke Abstain."
    )

    # =========================================================================
    # BAB 4 KESIMPULAN DAN SARAN
    # =========================================================================
    doc.add_heading("BAB 4 KESIMPULAN DAN SARAN", level=1)

    doc.add_heading("4.1 Kesimpulan", level=2)
    doc.add_paragraph(
        "Proyek ini membuktikan bahwa pendekatan bertahap dari B0 hingga B6 mampu mengidentifikasi "
        "sumber error secara ilmiah pada klasifikasi sentimen dan emosi teks Indonesia. Validasi "
        "benchmark menghasilkan Human Cohen's Kappa = 0.9086 pada 180 locked_test dan corpus RAG "
        "bebas leakage (862 dokumen). Pada tahap retrieval (A2b), kombinasi Hybrid (BM25 + Dense E5 + RRF) "
        "dengan metadata filter doc_type='policy' mencapai Recall@10 = 80.63%. Pada tahap generasi, "
        "fine-tuning QLoRA (B5) menyembuhkan over-abstention pada model 3B polos, menghasilkan "
        "Emotion Macro-F1 tertinggi (0.6894, seed 42: 0.6924), Sentiment Accuracy hingga 72.22%, "
        "Abstain Accuracy 99.44%, serta mitigasi keamanan 100% (20/20) pada arsitektur B6."
    )

    doc.add_heading("4.2 Keterbatasan & Saran Pengembangan", level=2)
    for item in [
        "Skema Label Single-Label per Dimensi: Sistem memprediksi 1 sentimen dan 1 emosi dominan per "
        "teks; pengembangan lanjutan dapat memperluas output ke multi-label penuh pada dimensi emosi.",
        "Ketidakseimbangan Sampel Abstain pada Macro-F1 4-Kelas: Karena kelas Abstain hanya berjumlah "
        "1 sampel pada gold_locked_test.csv, kegagalan pada 1 sampel tersebut menurunkan Macro-F1 4-kelas "
        "sebesar ~0.25 meskipun performa 3-kelas (Pos/Neg/Neu) mencapai 0.6468-0.6701.",
        "Perbandingan Split A3 & A7: Uji coba A3 (--no-verifier) dan A7 (--context-budget 1200) "
        "dijalankan pada dev split sedangkan baseline B4 pada test split; evaluasi lanjutan pada split "
        "yang sama akan semakin memperkuat validitas perbandingan langsung.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.save(OUT_PATH)
    print(f"Saved complete report to: {OUT_PATH}")


if __name__ == "__main__":
    build_report()
