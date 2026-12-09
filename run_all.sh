#!/usr/bin/env bash
# Reproduce todo desde los archivos WPP 2024 (variante Medium). Semilla 2026.
# Requisitos: python3 (numpy, scipy, pandas, scikit-learn, matplotlib); opcional pdflatex.
set -euo pipefail
cd "$(dirname "$0")"
for f in WPP2024_Demographic_Indicators_Medium_csv.gz WPP2024_Supplement_Births_and_LE60.csv; do
  [ -f "data/$f" ] || { echo "Falta data/$f (ver data/README.md)"; exit 1; }
done
ln -sf data/WPP2024_Demographic_Indicators_Medium_csv.gz .   # los scripts lo buscan en la carpeta de trabajo
export PYTHONPATH=src
python3 src/prueba_motor.py                     # el muestreador recupera parámetros sintéticos
python3 src/04_cap1_convergencia.py             # cap. 1: beta, bootstrap bayesiano, calendario
python3 src/05_cap2_pronostico.py               # cap. 2: validación retrospectiva (lento)
python3 src/06_cap3_piso.py                     # cap. 3: auditoría ONU y piso (lento)
python3 src/07_cap4_migracion.py                # cap. 4 / apéndice A: migración
python3 src/08_articulo_edad_mediana.py         # resultados de edad mediana + figuras
python3 src/09_tablas_latex.py                  # tablas LaTeX desde los CSV
(cd paper && ln -sfn ../figuras figuras && ln -sfn ../tablas tablas && ln -sfn ../resultados_bayes resultados_bayes \
  && python3 ../src/build_articulo.py)          # ensambla paper/articulo_v2.tex
python3 src/10_verificar_numeros.py data/WPP2024_Supplement_Births_and_LE60.csv | tee docs/verificacion_numeros.txt | tail -3
command -v pdflatex >/dev/null && (cd paper && pdflatex -interaction=nonstopmode articulo_v2.tex >/dev/null && pdflatex -interaction=nonstopmode articulo_v2.tex >/dev/null && echo "paper/articulo_v2.pdf listo") || true
