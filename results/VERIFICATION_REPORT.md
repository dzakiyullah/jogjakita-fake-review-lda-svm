# Verification Report — JogjaKita Fake Review Study

Python 3.13.18 · scikit-learn 1.6.1 · pandas 2.2.3 · numpy 2.2.6 · Linux-6.18.44-fc-v1045-x86_64-with-glibc2.39

**42 PASS · 0 FAIL · 0 tidak dapat diverifikasi** dari 42 angka.

| angka                 |   di_paper |   hasil_hitung | status   |
|:----------------------|-----------:|---------------:|:---------|
| n_reviews             |  1891      |      1891      | PASS     |
| n_OR                  |  1031      |      1031      | PASS     |
| n_CG                  |   860      |       860      | PASS     |
| cv_accuracy           |     0.8853 |         0.8853 | PASS     |
| cv_precision_weighted |     0.887  |         0.887  | PASS     |
| cv_recall_weighted    |     0.8853 |         0.8853 | PASS     |
| cv_f1_weighted        |     0.8852 |         0.8852 | PASS     |
| cm_TN_OR_as_OR        |   918      |       918      | PASS     |
| cm_FP_OR_as_CG        |   113      |       113      | PASS     |
| cm_FN_CG_as_OR        |   104      |       104      | PASS     |
| cm_TP_CG_as_CG        |   756      |       756      | PASS     |
| pooled_accuracy       |     0.8852 |         0.8852 | PASS     |
| pooled_precision_CG   |     0.87   |         0.87   | PASS     |
| pooled_recall_CG      |     0.8791 |         0.8791 | PASS     |
| pooled_f1_CG          |     0.8745 |         0.8745 | PASS     |
| auc                   |     0.96   |         0.9618 | PASS     |
| CG_negative           |   542      |       542      | PASS     |
| CG_positive           |   318      |       318      | PASS     |
| OR_negative           |   462      |       462      | PASS     |
| OR_positive           |   569      |       569      | PASS     |
| chi2                  |    62.45   |        62.449  | PASS     |
| phi                   |     0.18   |         0.1817 | PASS     |
| f1w_NB                |     0.865  |         0.8649 | PASS     |
| f1w_LR                |     0.858  |         0.8583 | PASS     |
| f1w_RF                |     0.843  |         0.8431 | PASS     |
| f1w_Dummy             |     0.385  |         0.3847 | PASS     |
| f1w_SVM_leakfree      |     0.886  |         0.8857 | PASS     |
| p_NB                  |     0.11   |         0.1055 | PASS     |
| p_LR                  |     0.037  |         0.0371 | PASS     |
| p_RF                  |     0.006  |         0.0059 | PASS     |
| rep_acc_mean          |     0.89   |         0.8901 | PASS     |
| rep_acc_std           |     0.023  |         0.0228 | PASS     |
| rep_acc_ci_low        |     0.852  |         0.8519 | PASS     |
| rep_acc_ci_high       |     0.931  |         0.9312 | PASS     |
| rating_only_acc       |     0.642  |         0.642  | PASS     |
| majority_share        |     0.545  |         0.5452 | PASS     |
| refit_lda_agreement   |     0.986  |         0.9857 | PASS     |
| linear_rule_agreement |     0.958  |         0.9582 | PASS     |
| linear_rule_auc       |     0.992  |         0.992  | PASS     |
| CG_1star_share        |     0.374  |         0.3744 | PASS     |
| OR_1star_share        |     0.196  |         0.1959 | PASS     |
| OR_5star_share        |     0.65   |         0.6499 | PASS     |

## Reproduksi LDA dari data mentah

| teks             |   n_topik0(OR) |   n_topik1(CG) |   kesesuaian_dengan_label_beku | top_topik0                                                  | top_topik1                                                      |
|:-----------------|---------------:|---------------:|-------------------------------:|:------------------------------------------------------------|:----------------------------------------------------------------|
| kode_asli        |            958 |            933 |                         0.3363 | driver aplikasi nya gak yg ga aja udah order masuk          | aplikasi jogja bagus jogjakita moga bantu mantap murah yg layan |
| teks_final_paper |           1048 |            843 |                         0.9857 | aplikasi jogja baik bagus driver nya moga bisa jogjakita yg | tidak saya bisa driver aplikasi yg udah mantap order pesan      |

## Catatan

- Semua angka model dihitung dari label beku `data/frozen/hasil_sentimen_lengkap.csv` (hash di `data/MANIFEST.json`).
- Konfigurasi CV yang mereproduksi paper: `StratifiedKFold(n_splits=10)` tanpa shuffle, TF-IDF di-fit pada seluruh data.
- Hasil tanpa kebocoran dan baseline ada di `results/tables/`.