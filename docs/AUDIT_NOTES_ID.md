> **Catatan:** dokumen ini mencatat audit pada 1 Desember 2026 terhadap draf awal (Edit V2). Penomoran tabel dan gambar di sini mengikuti draf lama. Tabel prediksi 13 ulasan baru (temuan B7) sudah dihapus dari naskah final karena datanya tidak tersedia, dan seluruh angka naskah final terverifikasi 42/42 PASS (lihat `results/VERIFICATION_REPORT.md`).

# Temuan Audit Reproduksi — 1 Desember 2026

Hasil audit ini didapat dengan menjalankan ulang seluruh analisis dari data beku (lihat `README.md`). Semua angka di bawah berasal dari `results/`.

## A. Yang sudah terbukti (bisa dipertanggungjawabkan)

1. **Angka utama model terreproduksi persis.** Angka yang dicek: akurasi 0.8853; precision, recall, dan F1 weighted (0.8870 / 0.8853 / 0.8852); confusion matrix 918 / 113 / 104 / 756; AUC 0.96; jumlah label 1.031 OR / 860 CG; tabel sentimen 542 / 318 / 462 / 569; χ² = 62.45; φ = 0.18. Totalnya **22 dari 24 angka PASS** (lihat `results/VERIFICATION_REPORT.md`).
2. **Konfigurasi yang dipakai di paper sudah teridentifikasi**, yaitu `StratifiedKFold(10)` tanpa shuffle. Notebook asli menampilkan angka berbeda (0.8963) karena menjalankan file label yang lain (958 OR / 933 CG) dengan shuffle.
3. **Kebocoran TF-IDF tidak mengubah kesimpulan.** Selisih F1 antara versi asli dan versi `Pipeline` ≤ 0.002.
4. **Hasil stabil.** CV berulang 10×10 dengan shuffle menghasilkan akurasi 0.890 ± 0.023, dengan rentang 95% 0.852–0.931.
5. **SVM unggul atas baseline** (F1 weighted, tanpa kebocoran): NB 0.865 (p = 0.11, tidak signifikan), LR 0.858 (p = 0.037), RF 0.843 (p = 0.006), Dummy 0.385. Nilai p berasal dari uji Wilcoxon per fold.

## B. Yang belum bisa dipertanggungjawabkan (perlu tindakan)

| # | Temuan | Bukti | Tindakan |
|---|---|---|---|
| 1 | **Teks final di paper dihasilkan oleh langkah yang tidak ada di notebook.** 47,6% ulasan berbeda dengan output kode. File final memakai daftar stopword lain yang mempertahankan *tidak*, *saya*, dan *jangan*, serta kamus normalisasi kata (mis. *lot → lambat*, *gun → guna*, *drivernya → kemudi*). | Notebook 01: kode asli cocok 100% dengan `data_preprocessing.csv`, tetapi hanya 52,4% cocok dengan file final | **Minta skrip atau kamus normalisasi dan daftar stopword dari Mutiara**, lalu tambahkan ke `src/pipeline.py`. Kalau tidak bisa ditemukan, deskripsi metode di paper harus menyebut langkah ini apa adanya. |
| 2 | **Label LDA tidak bisa diregenerasi bit-per-bit.** LDA ulang (`random_state=42`) pada teks final menghasilkan 1.048 / 843 dengan kesesuaian 98,6% terhadap label beku 1.031 / 860. | Notebook 01 | Paper memakai label beku (hash tercatat). Sebutkan di paper bahwa label adalah artefak tetap yang dirilis bersama data. Pilihan lain: regenerasi label dengan versi library terkunci, lalu laporkan ulang semua angka. |
| 3 | **Isi topik:** topik "CG" berisi kata keluhan (*tidak, saya, bisa, driver, udah, order, pesan*), sedangkan topik "OR" berisi kata pujian (*baik, bagus, moga, jogjakita*). Sebanyak 37,4% ulasan CG berbintang 1, dibanding 19,6% pada OR. Rating saja sudah bisa menebak label dengan akurasi 64% (baseline mayoritas 54,5%). | Notebook 01, 03, 04 | Ini memperkuat framing *proxy label* di V2. Temuan "CG cenderung negatif" sebagian **terjadi karena cara label dibentuk**. Tambahkan tabel kata teratas per topik ke paper dan bahas hal ini secara eksplisit. |
| 4 | **Label sumbu Gambar 6 (Confusion Matrix) di paper tertukar.** | Baris "CG" di gambar berjumlah 1.031, padahal itu jumlah OR | Ganti dengan `results/figures/fig6_confusion_matrix_CORRECTED.png`. |
| 5 | **Nilai Tabel 8 (TF-IDF) tidak bisa direproduksi** dari rumus mana pun di kode. | Notebook 02 | Ganti dengan `results/tables/table8_tfidf_review1586.csv`, yang dihasilkan vectorizer yang sama dengan model. Sesuaikan Persamaan 2.1 menjadi `idf = ln((1+N)/(1+df)) + 1` dengan normalisasi L2. |
| 6 | **File `trained_model.pkl` di notebook asli bukan model yang dievaluasi.** File itu `SVC()` RBF yang dilatih pada `X_train`, padahal `X_train` tidak didefinisikan di notebook. | Sel 90 notebook asli | Pakai `results/svm_linear_tfidf_pipeline.joblib`. |
| 7 | **13 ulasan baru (Tabel 9) tidak tersedia.** | Tidak ada di repositori GitHub | Minta file dari Mutiara, simpan di `data/raw/new_reviews.csv`, lalu jalankan notebook 02 dan 05. Kalau tidak ada, hapus Tabel 9 dari paper. |
| 8 | **Sentimen (googletrans + TextBlob) tidak deterministik.** Layanan terjemahan berubah dari waktu ke waktu. | Notebook 03 | Hasil dibekukan. Jalankan ulang opsional (`RUN_TRANSLATION=True`) untuk melaporkan tingkat kesesuaiannya. |

## C. Koreksi kecil pada Edit V2

- Precision kelas CG ditulis 86,99%. Yang benar **87,00%** (756/869 = 0,86996). Koreksi ini sudah diterapkan di Edit V2.docx.
