# Guideline Anotasi Sentimen & Emosi Teks Bahasa Indonesia (Versi 1.0)

**ID Kebijakan:** `guideline_v1.0`  
**Rujukan Akademik:**  
- Mohammad, S. M. (2016). *A Practical Guide to Sentiment Annotation: Challenges and Solutions*. ACL Anthology (W16-0429).  
- Rosenthal, S., et al. / Nakov, P., et al. *SemEval Sentiment Analysis in Twitter Guidelines* (SemEval 2013–2016).  
- Wilie, B., et al. (2020). *IndoNLU (SmSA)* & Riccosan & Saputra (2023), *Data in Brief* 50.

---

## [Pasal-1] Tujuan & Prinsip Umum
1. Setiap teks (tweet/opini publik berbahasa Indonesia, informal, maupun *code-switching* Indonesia–Inggris/daerah) harus diberi **1 label sentimen utama**: `Positive`, `Negative`, `Neutral`, atau `Abstain`.
2. Keputusan sentimen harus dinilai berdasarkan **maksud dan makna keseluruhan dalam konteks kalimat**, bukan hanya mencocokkan kata per kata dari kamus.
3. Setiap keputusan wajib disertai **Evidence Span** (kutipan persis kata/frasa dari teks asli yang menjadi bukti utama) dan **Rationale** singkat yang merujuk pada pasal di dokumen ini.

---

## [Pasal-2] Definisi Kelas Sentimen

### [Pasal-2.1] Positive
Teks diklasifikasikan sebagai **Positive** jika mengekspresikan:
- Kepuasan, pujian, kekaguman, dukungan, rekomendasi, rasa syukur, kelegaan, antusiasme, atau harapan baik terhadap suatu objek, layanan, peristiwa, atau orang.
- Selaras dengan emosi positif seperti **Joy/Happy** (*senang, puas, bangga, gembira, lega, optimis*) dan **Love** (*cinta, sayang, suka banget, peduli, rindu yang hangat*).

### [Pasal-2.2] Negative
Teks diklasifikasikan sebagai **Negative** jika mengekspresikan:
- Ketidakpuasan, keluhan, kritik, penolakan, kemarahan, kekesalan, kekecewaan, kesedihan, penyesalan, ketakutan, kecemasan, atau kekhawatiran terhadap suatu objek, layanan, peristiwa, atau orang.
- Selaras dengan emosi negatif seperti **Anger** (*marah, kesal, muak, benci, menghina*), **Sad** (*sedih, kecewa, putus asa, menyesal*), dan **Fear** (*takut, cemas, khawatir, panik, ngeri*).

### [Pasal-2.3] Neutral
Teks diklasifikasikan sebagai **Neutral** jika:
- **Objektif / Informatif (Aturan SemEval-2016):** Teks hanya menyampaikan fakta, berita, jadwal, pengumuman, atau deskripsi tanpa muatan opini atau emosi penulis.
- **Netral / Indifferent:** Penulis bersikap biasa saja, tidak memihak, atau tidak menunjukkan kecenderungan emosional positif maupun negatif.
- **Pertanyaan Informatif Murni:** Kalimat tanya yang murni meminta informasi tanpa nada frustrasi/sindiran (misal: *"Kapan jadwal rilisnya?"* atau *"Apakah obat ini menyebabkan mual?"*).

### [Pasal-2.4] Abstain (Tidak Dapat Dipastikan)
Teks diklasifikasikan sebagai **Abstain** (`abstain = true`) hanya jika:
- Teks berupa karakter acak/*gibberish*, teks terpotong parah tanpa konteks, atau sepenuhnya berbahasa asing di luar cakupan Indonesia/Inggris sehingga polaritasnya tidak dapat dipertanggungjawabkan secara objektif.

---

## [Pasal-3] Aturan Kasus Khusus (Edge Cases)

### [Pasal-3.1] Aturan Dominansi pada Sentimen Campuran (Mixed Sentiment)
- Jika satu teks mengandung unsur positif dan negatif sekaligus (misal: *"Pelayanannya ramah banget, tapi pengirimannya lama bikin emosi"*), pilih **sentimen yang paling dominan/kuat** secara keseluruhan.
- Jika unsur positif dan negatif benar-benar seimbang dan saling meniadakan tanpa ada yang dominan $\rightarrow$ beri label **Neutral**.

### [Pasal-3.2] Aturan Sarkasme, Ironi, dan Sindiran
- Sarkasme membalikkan makna literal kata. Jangan menilai dari kata positif literalnya saja, melainkan dari **niat/maksud pembicara terhadap target**.
- Contoh: *"Wah mantap sekali pelayanannya, sampai harus nunggu dua jam"* $\rightarrow$ **Negative** (meski ada kata *"mantap sekali"*).

### [Pasal-3.3] Aturan Kalimat Tanya vs Pertanyaan Retoris
- **Pertanyaan murni** untuk mencari informasi $\rightarrow$ **Neutral**.
- **Pertanyaan retoris** yang mengekspresikan kekesalan, frustrasi, atau sindiran (misal: *"Kenapa sih sistemnya harus error terus tiap mau bayar?!"*) $\rightarrow$ **Negative**.

### [Pasal-3.4] Konteks Slang, Partikel Pragmatis, Emoji, & Code-Switching
- Nilai kata slang berdasarkan pemakaian gaulnya (misal: *"keren parah"*, *"gila bagus banget"* $\rightarrow$ **Positive**).
- Partikel pragmatis Indonesia (*sih, kok, dong, deh, nih*), tanda baca berulang (`!!!`, `???`), huruf kapital, dan emoji/emotikon digunakan untuk memperkuat arah sentimen dan mendeteksi ironi.

### [Pasal-3.5] Kutipan / Reported Speech
- Jika penulis hanya mengutip ucapan orang lain atau berita tanpa menyatakan sikap setuju/tidak setuju, nilai sebagai **Neutral** kecuali jelas terlihat sikap penulis terhadap kutipan tersebut.

---

## [Pasal-4] Format Output & Bukti (Evidence-Aware)
Setiap anotasi wajib menghasilkan JSON:
```json
{
  "sentiment": "Positive | Negative | Neutral | Abstain",
  "confidence": 0.0,
  "evidence_span": "kutipan persis dari teks input (kosong jika Abstain)",
  "policy_ref": "Pasal-2.1 / Pasal-3.2 / dst.",
  "rationale": "penjelasan singkat 1 kalimat"
}
```
