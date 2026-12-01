#!/usr/bin/env bash
# Jalankan seluruh analisis dari nol: venv -> install -> eksekusi notebook 00-05.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  echo ">> Membuat virtual environment (.venv) dengan $($PY --version)"
  $PY -m venv .venv
fi
source .venv/bin/activate
echo ">> Install library (versi terkunci)"
pip install -q --upgrade pip
pip install -q -r requirements.txt
python -c "import nltk; nltk.download('stopwords', quiet=True)"
echo ">> Mendaftarkan kernel Jupyter 'JogjaKita Repro' (pilih kernel ini di VS Code/Jupyter)"
python -m ipykernel install --user --name jogjakita-repro --display-name "JogjaKita Repro" >/dev/null

for nb in notebooks/0[0-4]_*.ipynb notebooks/06_*.ipynb notebooks/05_*.ipynb; do
  echo ">> Menjalankan $nb"
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1800 "$nb"
done

echo
echo "================ HASIL VERIFIKASI ================"
sed -n '1,6p' results/VERIFICATION_REPORT.md
echo "Laporan lengkap: results/VERIFICATION_REPORT.md"
