"""Ensambla articulo_v2.tex.

Las secciones nuevas (edad mediana, fecundidad como explicación) están aquí; los
tramos bayesianos ya verificados se toman de bayes_overleaf.tex y sus tablas se
sustituyen por \\input de tablas/*.tex (generadas desde los CSV por 09_tablas_latex.py).
Uso: python build_articulo.py
"""
import re
from pathlib import Path

B = Path("bayes_overleaf.tex").read_text(encoding="utf-8")


def tramo(ini, fin):
    a = B.index(ini)
    b = B.index(fin, a) if fin else len(B)
    return B[a:b].rstrip() + "\n"


def sin_tabla(txt, nombres):
    """Reemplaza cada tabular por \\input{tablas/...} en el orden dado."""
    it = iter(nombres)
    return re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}",
                  lambda m: "\\input{tablas/%s}" % next(it), txt, flags=re.S)


# --- tramos bayesianos reutilizados ---------------------------------------
metodos = tramo("\\paragraph{Data and grid.}", "\\paragraph{(v) Net migration with shocks.}")
metodos = metodos.replace(
    "Partial pooling\nacross subregions and the country-level drift $g_c$ replace the hierarchical\n"
    "model with region-specific means for the transition time $\\tau_c$ of the\n"
    "previous draft, which is deleted. Three extensions",
    "Partial pooling\nacross subregions and the country-level drift $g_c$ stabilise the estimates\n"
    "for subregions with few countries. Three extensions")
assert "previous draft" not in metodos
metodos = metodos.replace("\\paragraph{Data and grid.}",
                          "\\paragraph{Data and grid.}", 1)
met_mig = tramo("\\paragraph{(v) Net migration with shocks.}",
                "% ------------------------------- Section 5: results")

res_beta = tramo("\\subsection{Fertility: absolute versus relative convergence and timing}",
                 "% Table: convergence")
a = B.index("% Table: convergence")
b = B.index("\\subsection{Predictive performance of the hierarchical model}")
tab_beta = sin_tabla(B[a:b], ["beta_tfr"]).rstrip() + "\n"
res_cv_txt = tramo("\\subsection{Predictive performance of the hierarchical model}",
                   "\\begin{table}[ht]")
a = B.index("\\begin{table}[ht]\n\\centering\\small\n\\begin{tabular}{lrrrr|rrrr}")
b = B.index("\\subsection{The UN medium variant and the fertility floor}")
tab_cv = sin_tabla(B[a:b], ["cv"]).rstrip() + "\n"
res_piso_txt = tramo("\\subsection{The UN medium variant and the fertility floor}",
                     "\\begin{table}[ht]")
a = B.index("\\begin{table}[ht]\n\\centering\\small\n\\begin{tabular}{lrr}")
b = B.index("\\subsection{Net migration with shocks}")
tab_piso = sin_tabla(B[a:b], ["piso"]).rstrip() + "\n"
res_mig_txt = tramo("\\subsection{Net migration with shocks}", "\\begin{table}[ht]")
a = B.index("\\begin{table}[ht]\n\\centering\\small\n\\begin{tabular}{lrrrrrr}")
b = B.index("% ----------------------------- Section 6: limitations")
tab_mig = sin_tabla(B[a:b], ["mig"]).rstrip() + "\n"

# el cubrimiento del horizonte de 10 años es 0.855 -> la tabla (desde el CSV) dice 0.85
res_cv_txt = res_cv_txt.replace("0.86 (5 years), 0.86 (10), 0.89 (20)",
                                "0.86 (5 years), 0.85 (10), 0.89 (20)")
assert "0.85 (10)" in res_cv_txt
res_cv_txt = res_cv_txt.replace("\\subsection{Predictive performance of the hierarchical model}",
                                "\\subsection{Predictive performance of the hierarchical model (H8)}")
res_piso_txt = res_piso_txt.replace("\\subsection{The UN medium variant and the fertility floor}",
                                    "\\subsection{The UN medium variant and the fertility floor (H9)}")
res_beta = res_beta.replace("\\subsection{Fertility: absolute versus relative convergence and timing}",
                            "\\subsection{Fertility: absolute versus relative convergence and timing (H6)}")

lim = tramo("\\item \\textbf{Estimates are model outputs.}", "% ---------------------------------- References")
lim = lim.replace("The sampler is custom code, but\nthe sampler is custom code and the diagnostics",
                  "The sampler is custom code and the diagnostics")
assert "but\nthe sampler" not in lim
met_mig = met_mig.replace("The validation design is that of (iii)", "The validation design is that of Section~\\ref{sec:bayes}(iii)")
assert "Section~\\ref{sec:bayes}(iii)" in met_mig
res_beta = res_beta.replace("(H6)}\n", "(H6)}\n\\label{sec:h6}\nThis subsection and the next two report the Bayesian block of\nSection~\\ref{sec:bayes}, which examines the fertility assumption behind the projected fall in\ndispersion.\n\n", 1)
assert "sec:h6" in res_beta

plantilla = Path("articulo_plantilla.tex").read_text(encoding="utf-8")
sust = {
    "%%BAYES_METODOS%%": metodos,
    "%%BAYES_RES_BETA%%": res_beta,
    "%%TAB_BETA_TFR%%": tab_beta,
    "%%BAYES_RES_CV%%": res_cv_txt,
    "%%TAB_CV%%": tab_cv,
    "%%BAYES_RES_PISO%%": res_piso_txt,
    "%%TAB_PISO%%": tab_piso,
    "%%MIG_METODOS%%": met_mig,
    "%%MIG_RESULTADOS%%": res_mig_txt,
    "%%TAB_MIG%%": tab_mig,
    "%%LIMITACIONES%%": lim,
}
for k, v in sust.items():
    assert k in plantilla, k
    plantilla = plantilla.replace(k, v)
assert "%%" not in plantilla.replace("%%%", ""), "marcadores sin sustituir"
Path("articulo_v2.tex").write_text(plantilla, encoding="utf-8")
print("articulo_v2.tex:", len(plantilla.splitlines()), "líneas")
