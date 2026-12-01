# Weakly Supervised Fake Review Detection for a Local Ride-Hailing App (LDA + Linear SVM)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24706170.svg)](https://doi.org/10.5281/zenodo.24706170)

Reproducibility package for the manuscript

> Dzakiyullah, N.R., Maharani, M.P., Wicaksono, Y., Setiawan, E.: *Weakly Supervised Fake Review Detection and Sentiment Profiling for a Local Ride-Hailing Application Using Latent Dirichlet Allocation and a Linear Support Vector Machine.* Submitted to the Journal of Universal Computer Science (J.UCS).

The package recomputes **every number reported in the paper** from frozen, checksummed data and reports PASS/FAIL for each one (`results/VERIFICATION_REPORT.md`). Current status: **42 / 42 PASS**.

Archived release: v1.0.0, DOI [10.5281/zenodo.24706170](https://doi.org/10.5281/zenodo.24706170).

## Quick start

```bash
git clone https://github.com/dzakiyullah/jogjakita-fake-review-lda-svm.git
cd jogjakita-fake-review-lda-svm
bash run_all.sh                     # creates .venv, installs pinned versions, runs all notebooks
cat results/VERIFICATION_REPORT.md
```

`run_all.sh` also registers a Jupyter kernel called **JogjaKita Repro**. To work interactively, open the notebooks in VS Code or JupyterLab and select that kernel.

**Already have Anaconda or Python 3.11–3.13?** Install the missing packages into your kernel (`%pip install -r requirements.txt`), then run the notebooks in this order: **00 → 01 → 02 → 03 → 04 → 06 → 05**. Notebook 00 checks the environment and the data checksums and stops with a clear message if anything is missing.

Runtime: about 3–6 minutes on a laptop.

## Repository layout

| Path | Content |
|---|---|
| `data/raw/hasil_scraping_jogjakita.csv` | 1,891 Google Play reviews of JogjaKita (Dec 2019 – Mar 2025), usernames pseudonymised |
| `data/frozen/hasil_sentimen_lengkap.csv` | Final dataset used for all reported numbers: preprocessed text, fixed LDA labels (0 = OR, 1 = CG), sentiment |
| `data/frozen/*.csv` | Intermediate outputs of the original analysis, kept for provenance |
| `data/MANIFEST.json` | SHA-256 of every data file, plus the hashes of the source files before pseudonymisation |
| `src/pipeline.py` | Preprocessing, LDA, and helper functions; `PAPER` holds every number in the manuscript |
| `notebooks/00_environment_and_data_check.ipynb` | Library versions and data integrity |
| `notebooks/01_preprocessing_and_lda.ipynb` | Re-runs preprocessing and LDA from raw data and compares with the frozen labels |
| `notebooks/02_svm_evaluation.ipynb` | TF-IDF + linear SVM, stratified 10-fold CV, confusion matrix, ROC, leakage-free variant, final model |
| `notebooks/03_sentiment_analysis.ipynb` | Sentiment by label and chi-square test |
| `notebooks/04_baselines_and_robustness.ipynb` | Naïve Bayes, logistic regression, Random Forest, majority baseline; Wilcoxon tests; 10×10 repeated CV |
| `notebooks/06_label_learnability.ipynb` | Closed-form linear LDA rule (Eq. 5), topic words, rating profile |
| `notebooks/05_verify_paper_numbers.ipynb` | Compares all computed values with the paper and writes the verification report |
| `notebooks/_original_OLAH_DATA_FIX_v4.ipynb` | The original Colab notebook, with outputs cleared because they displayed real usernames |
| `results/` | JSON results, CSV tables, 300-dpi figures, the fitted model, and `VERIFICATION_REPORT.md` |
| `docs/AUDIT_NOTES_ID.md` | Audit notes (Indonesian) documenting differences between the original code, data, and earlier drafts |

## Exact configuration behind the reported numbers

- `TfidfVectorizer()` with default settings and `SVC(kernel='linear')`
- `StratifiedKFold(n_splits=10)` without shuffling, with TF-IDF fitted on all reviews, as in the original analysis
- A leakage-free variant, with TF-IDF fitted inside each training fold, changes every metric by ≤ 0.002 (`results/tables/svm_replication_vs_leakfree.csv`)

## Important caveat on the labels

OR (*Original Review*) and CG (*Computer Generated*) are **proxy labels** derived from a two-topic LDA model. They are not human-verified ground truth. Notebook 06 shows that the LDA labelling rule is approximately linear in word counts and reproduces 95.8% of the labels without any training. Classifier scores against these labels therefore measure **agreement with the proxy labels** and are an upper bound on true fake review detection performance. See Section 4 of the paper.

## Known provenance gaps

- The final preprocessed text, which uses a slang-normalisation dictionary and a custom stopword list keeping *tidak*, *jangan*, and *saya*, was produced outside the original notebook. Notebook 01 quantifies the difference.
- Re-running LDA with the current scikit-learn reproduces 98.6% of the published labels. The published labels are therefore released as a fixed artefact.
- Sentiment labels come from googletrans + TextBlob, which is not deterministic. They are frozen. Notebook 03 has an optional re-run cell.

## Data source and licence

Raw reviews were collected from the public Google Play Store by M.P. Maharani (original repository: `github.com/mutiarapuspitamaharani/scrapping.jogjakita`, commit `d12f4ed`). Review texts remain the property of their authors and are redistributed here, with usernames pseudonymised, solely for research reproducibility. The code is released under the MIT License. The derived labels and results are released under CC BY 4.0. See `LICENSE`.

## Citation

See `CITATION.cff`. Please cite the paper once published.
