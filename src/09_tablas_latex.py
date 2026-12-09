"""Genera las tablas LaTeX del artículo directamente desde los CSV de resultados.

Cada tabla es solo un `tabular` (sin caption) en tablas/*.tex; el artículo las
incluye con \\input. Así ningún número de las tablas se teclea a mano.
Uso:  python 09_tablas_latex.py   (después de 04, 05, 06, 07 y 08)
"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("resultados_bayes")
OUT = Path("tablas")
OUT.mkdir(exist_ok=True)


def f(x, d=3, signo=False):
    s = f"{x:+.{d}f}" if signo else f"{x:.{d}f}"
    s = s.replace("-", "$-$") if s.startswith("-") else s
    return s.replace("+", "$+$")


def pr(p):
    if p >= 0.9995:
        return "$>$0.999"
    if p <= 0.0005:
        return "$<$0.001"
    return f"{p:.3f}" if (p >= 0.99 or p <= 0.01) else f"{p:.2f}"


def ic(lo, hi, d=4):
    return f"[{f(lo, d, True)}, {f(hi, d, True)}]"


ANCHAS = {"beta_tfr", "beta_edad", "suficiencia", "cv"}


def guardar(nombre, filas, cab, formato):
    cuerpo = "\n".join(filas)
    txt = (f"\\begin{{tabular}}{{{formato}}}\n\\toprule\n{cab}\n\\midrule\n"
           f"{cuerpo}\n\\bottomrule\n\\end{{tabular}}\n")
    if nombre in ANCHAS:       # se reduce solo si excede el ancho del texto
        txt = f"\\adjustbox{{max width=\\textwidth}}{{%\n{txt}}}\n"
    (OUT / f"{nombre}.tex").write_text(txt, encoding="utf-8")


# ------------------------------------------------ beta de fecundidad (cap1)
def tab_beta_tfr():
    b = pd.read_csv(R / "cap1/beta_bayes.csv")
    b = b[(b["ponderado"] == "no") & b["fija"]]
    filas = []
    for a, z in [(1950, 1990), (1950, 2023), (1990, 2023), (2023, 2100)]:
        for esc in ["absoluta", "relativa"]:
            g = b[(b.inicio == a) & (b.fin == z) & (b.escala == esc)]
            r = g[g.previa == "plana"].iloc[0]
            t = {p: g[g.previa == p].iloc[0]["prob_beta_neg"]
                 for p in ["tau=0.001", "tau=0.005", "tau=0.02"]}
            per = f"{a}--{z}" + (" (UN medium)" if a == 2023 else "")
            filas.append(f"{per} & {'absolute' if esc == 'absoluta' else 'relative'} & "
                         f"{f(r.beta, 4, True)} & {ic(r.ic95_inf, r.ic95_sup)} & "
                         f"{pr(r.prob_beta_neg)} & {pr(t['tau=0.001'])} & "
                         f"{pr(t['tau=0.005'])} & {pr(t['tau=0.02'])}\\\\")
    guardar("beta_tfr", filas,
            " & & \\multicolumn{3}{c|}{Flat prior (reference)} & "
            "\\multicolumn{3}{c}{$P(\\beta<0)$ with $\\mathcal N(0,\\tau^2)$}\\\\\n"
            "Period & Scale & $\\hat\\beta$ & 95\\% CI & $P(\\beta<0)$ & "
            "$\\tau=.001$ & $\\tau=.005$ & $\\tau=.02$\\\\", "llrrr|rrr")


# ------------------------------------------------ beta de edad mediana (08)
def tab_beta_edad():
    b = pd.read_csv(R / "art/beta_edad.csv")
    b = b[b.variable == "MedianAgePop"]
    filas = []
    for a, z in [(1950, 1990), (1990, 2023), (1950, 2023), (2023, 2100), (1950, 2100)]:
        for esc in ["absoluta", "relativa"]:
            fila = f"{a}--{z} & {'absolute' if esc == 'absoluta' else 'relative'}"
            for pond in ["no", "si"]:
                r = b[(b.inicio == a) & (b.fin == z) & (b.escala == esc) &
                      (b.ponderado == pond)].iloc[0]
                fila += (f" & {f(r.beta, 4, True)} & {ic(r.ic95_inf, r.ic95_sup)} & "
                         f"{pr(r.prob_beta_neg)}")
            filas.append(fila + "\\\\")
    guardar("beta_edad", filas,
            " & & \\multicolumn{3}{c|}{Unweighted} & \\multicolumn{3}{c}{Population-weighted}\\\\\n"
            "Period & Scale & $\\hat\\beta$ & 95\\% CI & $P(\\beta<0)$ & "
            "$\\hat\\beta$ & 95\\% CI & $P(\\beta<0)$\\\\", "llrrr|rrr")


# ------------------------------------------------ dispersión (08)
def tab_dispersion():
    d = pd.read_csv(R / "art/dispersion.csv")
    nombres = {"MedianAgePop": "Median age (years)", "LEx": "$e_0$ (years)",
               "LE65": "$e_{65}$ (years)", "LE80": "$e_{80}$ (years)",
               "TFR": "TFR (children per woman)"}
    filas = []
    for v, n in nombres.items():
        sd = d[(d.variable == v) & (d.medida == "sd")].set_index("anio")["valor"]
        cv = d[(d.variable == v) & (d.medida == "cv")].set_index("anio")["valor"]
        k = sd.idxmax()
        pico = "2100$^{\\dagger}$" if k == 2100 else str(k)
        filas.append(f"{n} & {sd[1950]:.2f} & {sd[2023]:.2f} & {sd[2100]:.2f} & "
                     f"{pico} & {cv[1950]:.3f} & {cv[2023]:.3f} & {cv[2100]:.3f}\\\\")
    guardar("dispersion", filas,
            " & \\multicolumn{3}{c}{SD across countries} & Year of max. & "
            "\\multicolumn{3}{c}{Coefficient of variation}\\\\\n"
            "Indicator & 1950 & 2023 & 2100 & of SD & 1950 & 2023 & 2100\\\\",
            "lrrrrrrr")


# ------------------------------------------------ grupos (08)
def tab_grupos():
    p = pd.read_csv(R / "art/grupos_perfil.csv")
    g = pd.read_csv(R / "art/grupos_paises.csv")
    k = g["grupo"].nunique()
    n = g["grupo"].value_counts().sort_index()
    etq = {"MedianAgePop": "Median age 2023 (years)", "TFR": "TFR 2023",
           "LE65": "$e_{65}$ 2023 (years)", "CNMR": "Net migration rate 2023 (per 1\\,000)"}
    filas = ["Countries & " + " & ".join(str(n[j]) for j in range(1, k + 1)) + " & &\\\\"]
    for v in ["MedianAgePop", "TFR", "LE65", "CNMR"]:
        r = p[p.variable == v].iloc[0]
        med = " & ".join(f(r[f'mediana_g{j}'], 2) for j in range(1, k + 1))
        filas.append(f"{etq[v]} & {med} & {r.H:.1f} & {r.eta2_H:.2f}\\\\")
    cab = ("Median by group & " + " & ".join(f"G{j}" for j in range(1, k + 1)) +
           " & $H$ & $\\eta^2_H$\\\\")
    guardar("grupos", filas, cab, "l" + "r" * k + "rr")


# ------------------------------------------------ suficiencia (08)
def tab_suficiencia():
    """Cada fila se compara con el índice de referencia (PCA de cuatro indicadores).

    Fila 1: el orden por edad mediana sola. Filas siguientes: otras construcciones
    del índice; la última columna de cada año da su correlación con la edad mediana.
    """
    s = pd.read_csv(R / "art/suficiencia.csv")
    etq = {"PCA base (referencia)": "Median age alone",
           "pesos iguales": "Equal weights, four indicators",
           "PCA ponderado": "Population-weighted PCA",
           "PCA seis indicadores": "PCA, six indicators",
           "PCA tres indicadores (sin M)": "PCA, three indicators (no median age)"}
    filas = []
    for var, n in etq.items():
        fila = n
        for a in [2023, 2060]:
            r = s[(s.variante == var) & (s.anio == a)].iloc[0]
            if var.startswith("PCA base"):
                rho, rhoM = r.spearman_M_indice, "--"
            else:
                rho, rhoM = r.spearman_con_referencia, f"{r.spearman_M_indice:.3f}"
            fila += (f" & {rho:.3f} & {r.desplaz_medio:.1f} & "
                     f"{100 * r.pct_mas_de_10:.0f} & {rhoM}")
        filas.append(fila + "\\\\")
    guardar("suficiencia", filas,
            " & \\multicolumn{4}{c|}{2023} & \\multicolumn{4}{c}{2060}\\\\\n"
            "Compared with the reference index & $\\rho_S$ & Disp. & \\%$>$10 & $\\rho_S(M)$ "
            "& $\\rho_S$ & Disp. & \\%$>$10 & $\\rho_S(M)$\\\\",
            "lrrrr|rrrr")


# ------------------------------------------------ validación fecundidad (cap2)
def tab_cv():
    r = pd.read_csv(R / "cap2/resumen_por_horizonte.csv")
    nom = [("bayes_base", "Bayesian, no shocks (base)"),
           ("bayes_regional", "Bayesian, regional shocks"),
           ("bayes_global", "Bayesian, global shocks"),
           ("bayes_global_momento", "Bayesian, global shocks + momentum"),
           ("rw_deriva", "Random walk with country drift"),
           ("rw0", "Random walk, no drift")]
    H = [5, 10, 20, 30]
    filas = []
    for m, n in nom:
        g = r[r.modelo == m].set_index("horizonte")
        filas.append(n + " & " + " & ".join(f"{g.loc[h, 'crps']:.3f}" for h in H) + " & " +
                     " & ".join(f"{g.loc[h, 'cob80']:.2f}" for h in H) + "\\\\")
    guardar("cv", filas,
            " & \\multicolumn{4}{c|}{CRPS} & \\multicolumn{4}{c}{80\\% coverage}\\\\\n"
            "Model & 5y & 10y & 20y & 30y & 5y & 10y & 20y & 30y\\\\", "lrrrr|rrrr")


# ------------------------------------------------ piso (cap3)
def tab_piso():
    p = pd.read_csv(R / "cap3/piso_subregion.csv")
    p = p[p.modelo == "base"].set_index("subregion")
    orden = ["(efecto poblacional)", "Eastern Asia", "Southern Europe", "Western Europe",
             "South-Eastern Asia", "Northern America", "Eastern Europe", "Western Asia",
             "South America", "Central Asia", "Middle Africa"]
    filas = []
    for s in orden:
        r = p.loc[s]
        n = "Pooled effect" if s.startswith("(") else s
        filas.append(f"{n} & {r.piso_mediana:.2f} ({r.piso_q10:.2f}--{r.piso_q90:.2f}) & "
                     f"{r.frac_con_piso:.2f}\\\\")
    guardar("piso", filas, "Subregion & Floor (median, 80\\% CI) & Draws with a floor\\\\", "lrr")


# ------------------------------------------------ migración (cap4)
def tab_mig():
    r = pd.read_csv(R / "cap4/resumen_por_horizonte.csv")
    nom = [("bayes_t4", "Bayesian, $t_4$ errors"), ("bayes_normal", "Bayesian, normal errors"),
           ("media_pais", "Country mean"), ("rw0", "Random walk")]
    H = [5, 10, 20]
    filas = []
    for m, n in nom:
        g = r[r.modelo == m].set_index("horizonte")
        filas.append(n + " & " + " & ".join(f"{g.loc[h, 'crps']:.2f}" for h in H) + " & " +
                     " & ".join(f"{g.loc[h, 'cob80']:.2f}" for h in H) + "\\\\")
    guardar("mig", filas,
            " & \\multicolumn{3}{c}{CRPS} & \\multicolumn{3}{c}{80\\% coverage}\\\\\n"
            "Model & 5y & 10y & 20y & 5y & 10y & 20y\\\\", "lrrrrrr")


if __name__ == "__main__":
    for fn in [tab_beta_tfr, tab_beta_edad, tab_dispersion, tab_grupos,
               tab_suficiencia, tab_cv, tab_piso, tab_mig]:
        fn()
    print(sorted(p.name for p in OUT.glob("*.tex")))
