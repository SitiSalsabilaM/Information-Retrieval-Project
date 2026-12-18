# Guideline Anotasi Emosi Teks Bahasa Indonesia (Versi 1.0)

**ID Kebijakan:** `emotion_guideline_v1.0`  
**Rujukan Akademik Utama:**  
- Riccosan, Saputra, K. E., Pratama, G. D., & Chowanda, A. (2022). *Emotion Dataset from Indonesian Public Opinion*. Data in Brief, 43, 108465. (DOI: 10.1016/j.dib.2022.108465 — sumber dataset utama: 6 emosi *anger, fear, joy, love, sad, neutral*).  
- Riccosan & Saputra, K. E. (2023). *Multilabel multiclass sentiment and emotion dataset from indonesian mobile application review*. Data in Brief, 50, 109576. (Tabel 4: Hierarki Emosi Bahasa Indonesia berbasis Shaver et al. & Parrott).  
- Sutoyo, R., Achmad, S., Chowanda, A., Andangsari, E. W., & Isa, S. M. (2022). *PRDECT-ID: Indonesian product reviews dataset for emotions classification tasks*. Data in Brief, 44, 108554. (Tabel 1: Kriteria Anotasi Emosi).

---

## [Emosi-1] Prinsip Umum Klasifikasi Emosi
1. Teks diklasifikasikan ke dalam **6 kelas emosi**: `Joy` (*Happiness*), `Love`, `Anger`, `Fear`, `Sad` (*Sadness*), dan `Neutral`.
2. Penentuan emosi mengacu pada **daftar kata subordinat emosi bahasa Indonesia** (Tabel 4, Riccosan & Saputra, 2023) serta **ciri kalimat** (Tabel 1, Sutoyo et al., 2022).
3. Jika kalimat tidak mengandung kata eksplisit dari daftar leksikon, annotator/model wajib **menginterpretasikan makna keseluruhan kalimat secara utuh** (Riccosan & Saputra, 2023, hal. 5–6).
4. **Relasi Umum Emosi $\rightarrow$ Sentimen** (catatan: tetap ikuti aturan konteks & sarkasme pada `guideline_v1.0`):
   - `Joy`, `Love` $\rightarrow$ umumnya **Positive**
   - `Anger`, `Fear`, `Sad` $\rightarrow$ umumnya **Negative**
   - `Neutral` $\rightarrow$ **Neutral**

---

## [Emosi-2] Definisi, Ciri Kalimat, dan Leksikon 6 Kelas Emosi

### [Emosi-2.1] Love
- **Ciri Kalimat (PRDECT-ID, 2022):**
  - Mengandung perasaan atau ekspresi cinta, sayang, atau suka yang mendalam.
  - Kepuasan tinggi terhadap objek/layanan disertai ekspresi berlebihan (*hyperbole*, misal pengulangan huruf/tanda seru: *"produknyaaa bagus dan sukaaakkk banggettt!!!"*).
  - Mengandung pujian dan rasa bangga yang hangat.
- **Leksikon Subordinat Bahasa Indonesia (Riccosan & Saputra, 2023):**
  1. *Adoration/Affection:* pujaan, kasih, cinta, kegemaran, kesukaan, daya tarik, kepedulian, kelembutan, belas kasih, sentimental.
  2. *Desire/Passion:* gairah, hasrat, nafsu, semangat, jatuh hati.
  3. *Longing:* rindu.

### [Emosi-2.2] Joy (Happiness)
- **Ciri Kalimat (PRDECT-ID, 2022):**
  - Mengandung pujian, rasa suka, atau ekspresi kepuasan (*"mantep adminnya selalu merhatiin pembeli. Respect, proses super cepat..."*).
  - Mengandung kebanggaan atau penilaian kualitas positif tanpa ekspresi cinta/hiperbola romantis.
- **Leksikon Subordinat Bahasa Indonesia (Riccosan & Saputra, 2023):**
  1. *Cheerfulness/Joy:* hiburan, kebahagiaan, kegembiraan, keriangan, keriaan, gaul, sukacita, menyenangkan, kenikmatan, sorak bahagia, kegirangan hati, kepuasan, luar biasa gembira, euforia.
  2. *Enthusiasm/Zest:* antusiasme, semangat, gairah semangat, ketertarikan, sensasi.
  3. *Contentment/Pride:* kepuasan, kelezatan, kebanggaan, kemenangan.
  4. *Optimism:* keinginan, harapan, optimisme.
  5. *Enthrallment:* pesona, girang melayang.
  6. *Relief:* kelegaan.

### [Emosi-2.3] Anger
- **Ciri Kalimat (PRDECT-ID, 2022):**
  - Mengandung kata umpatan/makian (*swearing words*) atau ekspresi kemarahan.
  - Berisi keluhan keras dan ketidaksukaan terhadap suatu hal/layanan/orang.
  - Sering ditandai tanda baca berlebih (`!!!`) atau huruf kapital penuh.
  - Mengandung kata-kata yang mengekspresikan kejengkelan atau kebencian.
- **Leksikon Subordinat Bahasa Indonesia (Riccosan & Saputra, 2023):**
  1. *Irritation:* jengkel, iritasi, agitasi, ketergangguan, kekesalan, amarah.
  2. *Exasperation:* kejengkelan, frustasi.
  3. *Rage/Hate:* marah, gusar, kebiadaban, murka, sangat murka, kebencian, keganasan, kepahitan, benci, cemooh, dengki, dendam, tidak suka, kedendaman.
  4. *Disgust:* jijik, muak, penghinaan.
  5. *Envy:* iri, cemburu.
  6. *Torment:* siksaan.

### [Emosi-2.4] Fear
- **Ciri Kalimat (PRDECT-ID, 2022):**
  - Mengandung kalimat peringatan (*warnings*) kepada orang lain.
  - Mengekspresikan kekhawatiran atau kecemasan terhadap suatu hal/kejadian.
  - Mengandung keraguan dan pertanyaan penuh kecemasan/kewaspadaan.
- **Leksikon Subordinat Bahasa Indonesia (Riccosan & Saputra, 2023):**
  1. *Horror/Panic:* alarm, terkejut, takut, ngeri, horor, teror, panik, histeris, malu.
  2. *Nervousness/Anxiety:* kecemasan, kegugupan, ketegangan, gelisah, prihatin, khawatir, kesulitan, ketakutan.

### [Emosi-2.5] Sad (Sadness)
- **Ciri Kalimat (PRDECT-ID, 2022):**
  - Mengekspresikan rasa kecewa yang mendalam (*"sangat kecewa, ... tidak lengkap..."*).
  - Mengekspresikan penyesalan, kesedihan, kehilangan, atau rasa tidak berdaya.
- **Leksikon Subordinat Bahasa Indonesia (Riccosan & Saputra, 2023):**
  1. *Suffering:* penderitaan, sengsara, sakit, derita.
  2. *Sadness/Despair:* depresi, putus asa, keputusasaan, suram, kesuraman, kesedihan, ketidakbahagiaan, duka, nestapa, duka cita, melarat, melankolis.
  3. *Disappointment:* cemas, kecewa, ketidaksenangan.
  4. *Shame/Neglect/Regret:* kesalahan, rasa malu, sesal, rasa bersalah, pengasingan, isolasi, ketelantaran, kesendirian, penolakan, kerinduan, kekalahan, ketidakamanan, kejengahan, penghinaan, penistaan.
  5. *Sympathy:* belas, simpati.

### [Emosi-2.6] Neutral
- **Aturan Penentuan (Riccosan & Saputra, 2023, hal. 6):**
  - Diterapkan pada teks berbentuk **pengumuman, berita objektif, kalimat notifikasi, atau huruf acak/*gibberish*** (contoh: `"awdj!! #zv^v%s kwdn!@r goodrt"`).
  - Diterapkan pada kalimat yang **tidak mengandung kata atau makna emosional** dari lima emosi dasar di atas (`Love`, `Joy`, `Anger`, `Fear`, `Sad`).

---

## [Emosi-3] Penanganan Kasus Ambigu & Multi-Label
1. Jika satu teks mengandung lebih dari satu emosi (misal kecewa sekaligus marah: *Sad* + *Anger*), tentukan emosi yang paling dominan sebagai label utama dan catat emosi sekunder bila mode *multi-label* aktif.
2. Untuk teks singkat/rusak yang tidak memiliki sinyal emosi maupun makna yang dapat ditafsirkan secara objektif, gunakan `Neutral` (untuk fakta/pengumuman) atau `Abstain` (jika teks terpotong/di luar cakupan bahasa).
