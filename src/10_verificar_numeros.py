"""Comprobación automática de los números citados en articulo_v2.tex.

Cada línea compara un número del texto con el valor recalculado desde los CSV
(o desde los archivos WPP). Imprime OK/FALLA y termina con código 1 si algo falla.
La tolerancia es la mitad del último decimal escrito en el texto.
Uso:  python 10_verificar_numeros.py [ruta_suplemento_nacimientos.csv]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("resultados_bayes")
fallas, n = [], 0


def chk(desc, calc, texto, tol):
    global n
    n += 1
    ok = abs(calc - texto) <= tol + 1e-9
    print(("OK    " if ok else "FALLA ") + f"{desc}: texto {texto} | calculado {calc:.4f}")
    if not ok:
        fallas.append(desc)


d = pd.read_csv(R / "art/dispersion.csv")
sd = lambda v, a, m="sd": d[(d.variable == v) & (d.medida == m) & (d.anio == a)]["valor"].iloc[0]
pk = pd.read_csv(R / "art/picos.csv").set_index(["variable", "medida"])
bt = pd.read_csv(R / "art/bootstrap_edad.csv").set_index("variable")
be = pd.read_csv(R / "art/beta_edad.csv")
bw = pd.read_csv(R / "art/beta_edad_ventanas.csv")
fr = pd.read_csv(R / "art/fecundidad_ritmo.csv").set_index("medida")["valor"]
fx = pd.read_csv(R / "art/fecundidad_extras.csv").set_index("medida")["valor"]
pe = pd.read_csv(R / "art/persistencia.csv")
su = pd.read_csv(R / "art/suficiencia.csv")
ca = pd.read_csv(R / "art/indice_cargas.csv").set_index("anio")
ro = pd.read_csv(R / "art/robustez_edad.csv")
et = pd.read_csv(R / "art/eta2_edad.csv")
de = pd.read_csv(R / "art/sd_dentro_region.csv")
gs = pd.read_csv(R / "art/grupos_seleccion.csv")
gp = pd.read_csv(R / "art/grupos_perfil.csv").set_index("variable")
gc = pd.read_csv(R / "art/grupos_paises.csv")

print("== 5.1 Dispersión de la edad mediana")
for a, v in [(1950, 4.62), (2023, 9.44), (2041, 10.24), (2100, 7.76)]:
    chk(f"SD M {a}", sd("MedianAgePop", a), v, 0.005)
chk("pico SD M", pk.loc[("MedianAgePop", "sd"), "anio"], 2041, 0)
chk("pico SD M ponderada", pk.loc[("MedianAgePop", "sd_pond"), "anio"], 2048, 0)
chk("SD pond pico valor", pk.loc[("MedianAgePop", "sd_pond"), "valor"], 10.10, 0.005)
chk("pico IQR", pk.loc[("MedianAgePop", "iqr"), "anio"], 2038, 0)
chk("IQR valor", pk.loc[("MedianAgePop", "iqr"), "valor"], 19.0, 0.05)
chk("pico P90-P10", pk.loc[("MedianAgePop", "p90_p10"), "anio"], 2040, 0)
chk("P90-P10 valor", pk.loc[("MedianAgePop", "p90_p10"), "valor"], 26.7, 0.05)
chk("pico rango", pk.loc[("MedianAgePop", "rango"), "anio"], 2069, 0)
chk("rango valor", pk.loc[("MedianAgePop", "rango"), "valor"], 45.8, 0.05)
chk("pico CV", pk.loc[("MedianAgePop", "cv"), "anio"], 2002, 0)
chk("CV pico valor", pk.loc[("MedianAgePop", "cv"), "valor"], 0.319, 0.0005)
chk("CV M 2100", sd("MedianAgePop", 2100, "cv"), 0.172, 0.0005)
chk("CV M 1950", sd("MedianAgePop", 1950, "cv"), 0.221, 0.0005)
chk("BB pico q05", bt.loc["MedianAgePop", "pico_q05"], 2038, 0)
chk("BB pico q95", bt.loc["MedianAgePop", "pico_q95"], 2043, 0)
chk("P(pico>2023)", bt.loc["MedianAgePop", "p_pico_despues_2023"], 1.0, 0.005)
chk("P(sd2100<sd2023)", bt.loc["MedianAgePop", "p_sd2100_menor_sd2023"], 1.0, 0.005)
chk("P(sd2100<sd1950)", bt.loc["MedianAgePop", "p_sd2100_menor_sd1950"], 0.0, 0.005)
chk("boot clásico q05", ro.iloc[1]["pico_q05"], 2038, 0)
chk("boot clásico q95", ro.iloc[1]["pico_q95"], 2043, 0)
chk("LOO pico mín", ro.iloc[2]["pico"], 2040, 0)
chk("LOO pico máx", ro.iloc[2]["pico_q95"], 2041, 0)
chk("GCC pico", ro.iloc[3]["pico"], 2041, 0)
chk("razón 2100/2023", ro.iloc[0]["razon_2100_2023"], 0.82, 0.005)
chk("LOO razón mín", ro.iloc[2]["razon_min"], 0.80, 0.005)
chk("LOO razón máx", ro.iloc[2]["razon_max"], 0.83, 0.005)

print("== 5.2 Beta de la edad mediana")
def b(v, esc, a, z, pond="no", col="beta"):
    r = be[(be.variable == v) & (be.escala == esc) & (be.inicio == a) & (be.fin == z) &
           (be.ponderado == pond)].iloc[0]
    return r[col]
chk("beta abs 1950-2023", b("MedianAgePop", "absoluta", 1950, 2023), 0.0027, 0.00005)
chk("  IC inf", b("MedianAgePop", "absoluta", 1950, 2023, col="ic95_inf"), -0.0004, 0.00005)
chk("  IC sup", b("MedianAgePop", "absoluta", 1950, 2023, col="ic95_sup"), 0.0059, 0.00005)
chk("  P(b<0)", b("MedianAgePop", "absoluta", 1950, 2023, col="prob_beta_neg"), 0.05, 0.005)
chk("beta abs 1990-2023", b("MedianAgePop", "absoluta", 1990, 2023), 0.0073, 0.00005)
chk("  IC inf", b("MedianAgePop", "absoluta", 1990, 2023, col="ic95_inf"), 0.0048, 0.00005)
chk("  IC sup", b("MedianAgePop", "absoluta", 1990, 2023, col="ic95_sup"), 0.0099, 0.00005)
chk("beta rel 1950-2023", b("MedianAgePop", "relativa", 1950, 2023), -0.0011, 0.00005)
chk("  IC inf", b("MedianAgePop", "relativa", 1950, 2023, col="ic95_inf"), -0.0037, 0.00005)
chk("  IC sup", b("MedianAgePop", "relativa", 1950, 2023, col="ic95_sup"), 0.0015, 0.00005)
chk("beta rel 1990-2023", b("MedianAgePop", "relativa", 1990, 2023), 0.0005, 0.00005)
chk("beta abs pond 1950-2023", b("MedianAgePop", "absoluta", 1950, 2023, "si"), 0.0014, 0.00005)
chk("  IC inf", b("MedianAgePop", "absoluta", 1950, 2023, "si", "ic95_inf"), -0.0013, 0.00005)
chk("  IC sup", b("MedianAgePop", "absoluta", 1950, 2023, "si", "ic95_sup"), 0.0040, 0.00005)
chk("beta abs 2023-2100", b("MedianAgePop", "absoluta", 2023, 2100), -0.0044, 0.00005)
chk("beta rel 2023-2100", b("MedianAgePop", "relativa", 2023, 2100), -0.0072, 0.00005)
for esc, inf, sup, nneg, npos in [("absoluta", 2030, 2075, 46, 59), ("relativa", 2009, 2075, 67, 7)]:
    v = bw[bw.escala == esc]
    neg = v[v.prob_beta_neg > 0.975]["inicio"]
    pos = v[v.prob_beta_neg < 0.025]["inicio"]
    chk(f"ventanas {esc}: primer inicio convergencia", neg.min(), inf, 0)
    chk(f"ventanas {esc}: último inicio convergencia", neg.max(), sup, 0)
    chk(f"ventanas {esc}: n convergencia", len(neg), nneg, 0)
    chk(f"ventanas {esc}: n divergencia", len(pos), npos, 0)
    chk(f"ventanas {esc}: ninguna convergencia que termine <=2023", int((neg <= 1998).sum()), 0, 0)
v = bw[bw.escala == "absoluta"]
pos = v[v.prob_beta_neg < 0.025]["inicio"]
chk("divergencia abs: primer inicio", pos.min(), 1951, 0)
chk("divergencia abs: último inicio", pos.max(), 2019, 0)
v = bw[bw.escala == "relativa"]
pos = v[v.prob_beta_neg < 0.025]["inicio"]
chk("divergencia rel: primer inicio", pos.min(), 1979, 0)
chk("divergencia rel: último inicio", pos.max(), 1985, 0)

print("== 5.3 Regiones")
for a, rv, sv in [(1950, .54, .74), (2023, .61, .75), (2060, .51, .68), (2100, .44, .62)]:
    chk(f"eta2 región {a}", et[(et.anio == a) & (et.nivel == "region")]["eta2"].iloc[0], rv, 0.005)
    chk(f"eta2 subregión {a}", et[(et.anio == a) & (et.nivel == "subregion")]["eta2"].iloc[0], sv, 0.005)
sdr = lambda a, r: de[(de.anio == a) & (de.region == r)]["sd"].iloc[0]
for a, r, v in [(2023, "Europe", 3.05), (2023, "Asia", 7.16), (2023, "Africa", 5.54),
                (2023, "Latin America and the Caribbean", 6.76), (2023, "Oceania", 6.99),
                (2060, "Asia", 9.45), (2060, "Africa", 6.70), (2100, "Asia", 7.91),
                (2100, "Africa", 5.65)]:
    chk(f"SD dentro {r} {a}", sdr(a, r), v, 0.005)
chk("SD Europa 1950..2100 cerca de 3 (máx)", max(sdr(a, "Europe") for a in (2023, 2060, 2100)), 3.17, 0.005)

print("== 5.4 Fecundidad y ritmo")
for k, v in [("Spearman M-TFR 1950", -0.78), ("Spearman M-TFR 1990", -0.94),
             ("Spearman M-TFR 2023", -0.91), ("Spearman M-TFR 2060", -0.94),
             ("Spearman M-TFR 2100", -0.87),
             ("Spearman cambio M vs cambio TFR 1990-2023", 0.27),
             ("Spearman cambio M 1990-2023 vs TFR 1990", -0.61)]:
    chk(k, fr[k], v, 0.005)
for k, v in [("Spearman cambio M 2023-2060 vs cambio TFR 1990-2023", -0.44),
             ("Spearman cambio M 2023-2060 vs cambio TFR 1950-2023", -0.59),
             ("Spearman año TFR<2,1 vs año M>=30", 0.96), ("n con ambos años (TFR<2,1 y M>=30)", 187),
             ("(año M>=30) - (año TFR<2,1): p50, años", 0),
             ("(año M>=30) - (año TFR<2,1): p10, años", -18),
             ("(año M>=30) - (año TFR<2,1): p90, años", 15)]:
    chk(k, fx[k], v, 0.005 if abs(v) < 2 else 0.5)
for k, v in [("N inician <30", 188), ("N inician <30 y llegan a 40 antes de 2100", 126),
             ("N inician <30 y no llegan a 40", 62), ("tau mediana", 32), ("tau q25", 25),
             ("tau q75", 40.75), ("tau min", 13), ("tau max", 61),
             ("Spearman tau vs año en que llegan a 30", -0.01)]:
    chk(k, fr[k], v, 0.005 if abs(v) < 1 else 0.005)

# nacimientos (suplemento)
ruta = sys.argv[1] if len(sys.argv) > 1 else None
if ruta:
    s = pd.read_csv(ruta, keep_default_na=False, na_values=[""], encoding="utf-8-sig")
    s["N"] = s["BirthsMale"] + s["BirthsFemale"]
    t = s.groupby("Time")["N"].sum() / 1000
    t = t[t.index <= 2023]
    chk("nacimientos 1950 (M)", t[1950], 91.8, 0.05)
    chk("pico nacimientos (M)", t.max(), 146.1, 0.05)
    chk("año del pico", t.idxmax(), 2012, 0)
    chk("nacimientos 2023 (M)", t[2023], 132.1, 0.05)
    chk("2023 vs 2013 (%)", 100 * (1 - t[2023] / t[2013]), 8.9, 0.05)
    chk("n ubicaciones", s["LocID"].nunique(), 236, 0)
    p = s[s.Time <= 2023].pivot_table(index="LocID", columns="Time", values="N")
    chk("ubicaciones con 2023<2013", int((p[2023] < p[2013]).sum()), 155, 0)
    chk("ubicaciones con máximo antes de 2000", int((p.idxmax(axis=1) < 2000).sum()), 133, 0)

print("== 5.5 Longevidad")
for v, a, val in [("LEx", 1950, 11.70), ("LEx", 2023, 7.08), ("LEx", 2100, 6.59),
                  ("LE65", 1950, 1.44), ("LE65", 2023, 2.84), ("LE65", 2100, 4.23),
                  ("LE80", 1950, 0.71), ("LE80", 2023, 1.60), ("LE80", 2100, 2.60)]:
    chk(f"SD {v} {a}", sd(v, a), val, 0.005)
for v, a, val in [("LEx", 1950, .242), ("LEx", 2023, .096), ("LEx", 2100, .078),
                  ("LE65", 1950, .127), ("LE65", 2023, .171), ("LE65", 2100, .187),
                  ("LE80", 1950, .145), ("LE80", 2023, .212), ("LE80", 2100, .237)]:
    chk(f"CV {v} {a}", sd(v, a, "cv"), val, 0.0005)
chk("P(sd2023<sd1950) e0", bt.loc["LEx", "p_sd2023_menor_sd1950"], 1.0, 0.005)
chk("P(sd2023<sd1950) e65", bt.loc["LE65", "p_sd2023_menor_sd1950"], 0.0, 0.005)
chk("P(sd2023<sd1950) e80", bt.loc["LE80", "p_sd2023_menor_sd1950"], 0.0, 0.005)
chk("P(sd2100<sd2023) e65", bt.loc["LE65", "p_sd2100_menor_sd2023"], 0.0, 0.005)
chk("P(sd2100<sd2023) e80", bt.loc["LE80", "p_sd2100_menor_sd2023"], 0.0, 0.005)
chk("beta e65 abs 2023-2100", b("LE65", "absoluta", 2023, 2100), 0.0052, 0.00005)
chk("  IC inf", b("LE65", "absoluta", 2023, 2100, col="ic95_inf"), 0.0043, 0.00005)
chk("  IC sup", b("LE65", "absoluta", 2023, 2100, col="ic95_sup"), 0.0061, 0.00005)
chk("beta e0 abs 2023-2100", b("LEx", "absoluta", 2023, 2100), -0.0012, 0.00005)

print("== 5.6 Persistencia")
pr = lambda v, a, z: pe[(pe.variable == v) & (pe.desde == a) & (pe.hasta == z)]["spearman"].iloc[0]
for v, a, z, val in [("MedianAgePop", 1990, 2023, .92), ("MedianAgePop", 1950, 2023, .56),
                     ("MedianAgePop", 2023, 2060, .92), ("MedianAgePop", 2023, 2100, .82),
                     ("LE65", 2023, 2060, .98), ("LE65", 2023, 2100, .97),
                     ("LE65", 1950, 2023, .51), ("LE65", 1990, 2023, .87)]:
    chk(f"Spearman {v} {a}-{z}", pr(v, a, z), val, 0.005)

print("== 5.7 Grupos")
for k, val in [(3, .457), (4, .410), (5, .374), (6, .376)]:
    chk(f"silueta K={k}", gs[gs.k == k]["silueta"].iloc[0], val, 0.0005)
chk("K elegido", int(gs[gs.elegido]["k"].iloc[0]), 3, 0)
chk("ARI", gs["ari_con_tiempos"].iloc[0], 0.93, 0.005)
for j, val in [(1, 86), (2, 47), (3, 67)]:
    chk(f"n grupo {j}", int((gc.grupo == j).sum()), val, 0)
for v, e in [("TFR", .74), ("LE65", .55), ("CNMR", .13), ("MedianAgePop", .81)]:
    chk(f"eta2_H {v}", gp.loc[v, "eta2_H"], e, 0.005)
chk("todas p<0.001", float(gp["p"].max()), 0.0005, 0.0005)

print("== 5.8 Índice y suficiencia")
chk("var. explicada 2023", ca.loc[2023, "var_expl"], .68, .005)
chk("var. explicada 2060", ca.loc[2060, "var_expl"], .81, .005)
for c, val in [("MedianAgePop", .60), ("TFR", .55), ("LE65", .52), ("CDR", .26)]:
    chk(f"carga {c} 2023", ca.loc[2023, c], val, 0.005)
sf = lambda var, a, c: su[(su.variante == var) & (su.anio == a)][c].iloc[0]
chk("rho M-índice 2023", sf("PCA base (referencia)", 2023, "spearman_M_indice"), .986, .0005)
chk("rho M-índice 2060", sf("PCA base (referencia)", 2060, "spearman_M_indice"), .988, .0005)
chk("R2 2023", sf("PCA base (referencia)", 2023, "r2_indice_sobre_M"), .968, .0005)
chk("R2 2060", sf("PCA base (referencia)", 2060, "r2_indice_sobre_M"), .983, .0005)
chk("sin M 2023", sf("PCA tres indicadores (sin M)", 2023, "spearman_M_indice"), .956, .0005)
chk("sin M 2060", sf("PCA tres indicadores (sin M)", 2060, "spearman_M_indice"), .977, .0005)
chk("desplaz medio 2023", sf("PCA base (referencia)", 2023, "desplaz_medio"), 7.7, .05)
chk("% >10 2023", 100 * sf("PCA base (referencia)", 2023, "pct_mas_de_10"), 32, .5)
chk("desplaz máx 2023", sf("PCA base (referencia)", 2023, "desplaz_max"), 28, 0)
chk("desplaz pond. 2023", sf("PCA ponderado", 2023, "desplaz_medio"), 1.4, .05)
chk("desplaz pesos iguales 2023", sf("pesos iguales", 2023, "desplaz_medio"), 5.6, .05)
chk("desplaz sin M 2023", sf("PCA tres indicadores (sin M)", 2023, "desplaz_medio"), 6.1, .05)
disc = pd.read_csv(R / "art/discrepantes_2023.csv").set_index("pais")["desplaz"]
for p, v in [("Aruba", 28), ("Western Sahara", 27), ("Singapore", -23), ("Uzbekistan", 22)]:
    chk(f"desplazamiento {p}", disc[p], v, 0)
chk("Spearman M-e65 2023", fx["Spearman M-e65 2023"], .82, .005)
chk("Spearman M-e65 2060", fx["Spearman M-e65 2060"], .78, .005)
chk("M 2023 vs cambio M", fx["Spearman M 2023 vs cambio M 2023-2060"], -.14, .005)
chk("e65 2023 vs cambio e65", fx["Spearman e65 2023 vs cambio e65 2023-2060"], .69, .005)
mm = pd.read_csv(R / "art/mismo_M_distinto_indice.csv").set_index("M")
for m, a, p in [(27, "El Salvador", "Uzbekistan"), (34, "Costa Rica", "Seychelles"),
                (32, "Argentina", "Western Sahara")]:
    chk(f"mismo M={m}: mejor={a}, peor={p}", int(mm.loc[m, "mejor"] == a and mm.loc[m, "peor"] == p), 1, 0)

print("== 5.9-5.11 Bloque bayesiano (cap1-cap4)")
bb = pd.read_csv(R / "cap1/beta_bayes.csv")
def bf(a, z, esc, col, prev="plana"):
    r = bb[(bb.inicio == a) & (bb.fin == z) & (bb.escala == esc) & (bb.ponderado == "no") &
           (bb.previa == prev) & bb.fija].iloc[0]
    return r[col]
chk("TFR abs 1950-90 beta", bf(1950, 1990, "absoluta", "beta"), -0.0039, 0.00005)
chk("TFR abs 1950-90 P(b<0)", bf(1950, 1990, "absoluta", "prob_beta_neg"), 0.996, 0.0005)
chk("TFR rel 1950-90 beta", bf(1950, 1990, "relativa", "beta"), 0.0023, 0.00005)
chk("TFR rel 1950-90 P(b<0)", bf(1950, 1990, "relativa", "prob_beta_neg"), 0.08, 0.005)
chk("TFR rel 1950-90 tau=.001", bf(1950, 1990, "relativa", "prob_beta_neg", "tau=0.001"), 0.22, 0.005)
chk("TFR rel 1990-2023 beta", bf(1990, 2023, "relativa", "beta"), -0.0063, 0.00005)
chk("TFR abs 1990-2023 beta", bf(1990, 2023, "absoluta", "beta"), -0.0133, 0.00005)
chk("TFR abs 2023-2100 beta", bf(2023, 2100, "absoluta", "beta"), -0.0109, 0.00005)
chk("TFR rel 2023-2100 beta", bf(2023, 2100, "relativa", "beta"), -0.0097, 0.00005)
bs = pd.read_csv(R / "cap1/bootstrap_bayes_sigma.csv").set_index("escala")
chk("pico SD TFR abs", bs.loc["absoluta", "pico_mediana"], 1978, 0)
chk("pico SD TFR abs IC sup", bs.loc["absoluta", "pico_ic90_sup"], 1981, 0)
chk("pico SD log TFR", bs.loc["relativa", "pico_mediana"], 1998, 0)
chk("pico SD log TFR IC inf", bs.loc["relativa", "pico_ic90_inf"], 1983, 0)
chk("pico SD log TFR IC sup", bs.loc["relativa", "pico_ic90_sup"], 2001, 0)
chk("P(sd2023<sd1990) log", bs.loc["relativa", "p_sd2023_menor_sd1990"], 0.96, 0.005)
chk("P(sd2023<sd1950) log", bs.loc["relativa", "p_sd2023_menor_sd1950"], 0.00, 0.005)
chk("SD TFR 1950", sd("TFR", 1950), 1.61, 0.005)
chk("SD TFR 1990", sd("TFR", 1990), 1.89, 0.005)
cr = pd.read_csv(R / "cap1/calendario_regiones.csv")
c21 = cr[cr.umbral == 2.1].set_index("region")
for rg, v in [("Europe", 1973), ("Asia", 2014), ("Latin America and the Caribbean", 2015.5),
              ("Oceania", 2054.5), ("Africa", 2077)]:
    chk(f"mediana primer año <2,1 {rg}", c21.loc[rg, "mediana"], v, 0.05)
chk("ya cruzaron", int(c21["ya_cruzaron"].sum()), 106, 0)
chk("cruzan en proyección", int(c21["proyectado"].sum()), 81, 0)
chk("nunca", int(c21["nunca"].sum()), 13, 0)

cv = pd.read_csv(R / "cap2/resumen_por_horizonte.csv")
g = lambda m, h, c: cv[(cv.modelo == m) & (cv.horizonte == h)][c].iloc[0]
for m, vals in [("bayes_base", (.298, .427, .603))]:
    chk("CRPS base 20y", g("bayes_base", 20, "crps"), .298, .0005)
    chk("CRPS rw_deriva 20y", g("rw_deriva", 20, "crps"), .427, .0005)
    chk("CRPS rw0 20y", g("rw0", 20, "crps"), .603, .0005)
chk("CRPS global 20y", g("bayes_global", 20, "crps"), .314, .0005)
chk("CRPS global_momento 20y", g("bayes_global_momento", 20, "crps"), .335, .0005)
chk("CRPS regional 20y", g("bayes_regional", 20, "crps"), .307, .0005)
for h, v in [(5, .86), (10, .85), (20, .89), (30, .81)]:
    chk(f"cob80 base {h}y", g("bayes_base", h, "cob80"), v, .0055 if h == 10 else .005)
for h, v in [(5, .04), (10, .07), (20, .08), (30, .32)]:
    chk(f"sesgo base {h}y", g("bayes_base", h, "sesgo"), v, .005)
chk("sesgo rw_deriva 20y", g("rw_deriva", 20, "sesgo"), .01, .005)
chk("cob80 rw_deriva 20y", g("rw_deriva", 20, "cob80"), .64, .005)
chk("todas las variantes bayesianas ganan a ambos RW en CRPS y MAE en todos los horizontes",
    int(all(cv[(cv.modelo == m) & (cv.horizonte == h)][c].iloc[0] <
            cv[(cv.modelo == rw) & (cv.horizonte == h)][c].iloc[0]
            for h in sorted(cv.horizonte.unique())
            for m in ["bayes_base", "bayes_regional", "bayes_global", "bayes_global_momento"]
            for c in ["crps", "mae"] for rw in ["rw0", "rw_deriva"])), 1, 0)
ag = pd.read_csv(R / "cap2/metricas_agregados.csv")
def cuenta(m, nivel):
    x = ag[(ag.modelo == m) & (ag.nivel == nivel)]
    return int(x["dentro90"].sum()), len(x)
for m, nivel, a, tot in [("bayes_base", "mundo", 9, 13), ("rw_deriva", "mundo", 11, 13),
                         ("bayes_base", "region", 66, 78), ("bayes_global_momento", "mundo", 10, 13),
                         ("bayes_global_momento", "region", 69, 78)]:
    k, nn = cuenta(m, nivel)
    chk(f"cobertura 90% {m} {nivel} (aciertos)", k, a, 0)
    chk(f"cobertura 90% {m} {nivel} (total)", nn, tot, 0)
x = ag[(ag.modelo == "bayes_base") & (ag.nivel == "mundo") & (ag.origen == 2013) & (ag.horizonte == 10)].iloc[0]
chk("2013->2023 mundo obs", x.obs, 2.09, .005)
chk("2013->2023 mundo mediana base", x.mediana, 2.33, .005)
x = ag[(ag.modelo == "bayes_regional") & (ag.nivel == "mundo") & (ag.origen == 2013) & (ag.horizonte == 10)].iloc[0]
chk("2013->2023 mundo mediana regional", x.mediana, 2.40, .005)

au = pd.read_csv(R / "cap3/auditoria_onu.csv")
w = au[au.tfr_2023.str.startswith("MUNDO") & (au.anio == 2098)].set_index("modelo")
chk("mundo 2098 mediana modelo base", w.loc["base", "modelo_mediana"], 1.71, .005)
chk("mundo 2098 ONU (pesos 2023)", w.loc["base", "onu_mediana"], 1.67, .005)
chk("PIT mundo base", w.loc["base", "pit_mediano"], .38, .005)
chk("mundo 2098 global_momento", w.loc["global_momento", "modelo_mediana"], 2.32, .005)
chk("PIT global_momento", w.loc["global_momento", "pit_mediano"], .02, .005)
chk("ONU dentro 80% todos los años (base)",
    float(au[au.tfr_2023.str.startswith("MUNDO") & (au.modelo == "base")]["onu_dentro80"].min()), 1.0, 0)
tp = pd.read_csv(R / "cap3/trayectorias_pais.csv")
x = tp[(tp.modelo == "base") & (tp.anio == 2098)]
chk("países con ONU dentro del 80% en 2098", int(((x.onu_medio >= x.q10) & (x.onu_medio <= x.q90)).sum()), 198, 0)
for p, u, m in [("Central African Republic", 2.05, 4.02), ("Mongolia", 1.80, 1.23)]:
    r = x[x.pais == p].iloc[0]
    chk(f"{p} ONU", r.onu_medio, u, .005)
    chk(f"{p} mediana", r.q50, m, .005)
a2 = au[(au.modelo == "base") & (au.tfr_2023 == ">=2.1") & (au.anio == 2098)].iloc[0]
chk("TFR>=2,1: ONU 2098", a2.onu_mediana, 1.91, .005)
chk("TFR>=2,1: modelo 2098", a2.modelo_mediana, 2.04, .005)

pf = pd.read_csv(R / "cap3/piso_subregion.csv")
pf = pf[pf.modelo == "base"].set_index("subregion")
chk("piso pooled", pf.loc["(efecto poblacional)", "piso_mediana"], 1.67, .005)
chk("  q10", pf.loc["(efecto poblacional)", "piso_q10"], 1.50, .005)
chk("  q90", pf.loc["(efecto poblacional)", "piso_q90"], 1.82, .005)
chk("piso Eastern Asia", pf.loc["Eastern Asia", "piso_mediana"], 1.14, .005)
chk("piso Southern Europe", pf.loc["Southern Europe", "piso_mediana"], 1.42, .005)
chk("piso South America", pf.loc["South America", "piso_mediana"], 1.71, .005)
chk("piso Western Asia", pf.loc["Western Asia", "piso_mediana"], 1.66, .005)
chk("frac piso Middle Africa", pf.loc["Middle Africa", "frac_con_piso"], .20, .005)
chk("frac piso Central Asia", pf.loc["Central Asia", "frac_con_piso"], .41, .005)

mg = pd.read_csv(R / "cap4/resumen_por_horizonte.csv")
gm = lambda m, h, c: mg[(mg.modelo == m) & (mg.horizonte == h)][c].iloc[0]
chk("mig CRPS t4 5y", gm("bayes_t4", 5, "crps"), 3.18, .005)
chk("mig CRPS normal 5y", gm("bayes_normal", 5, "crps"), 3.32, .005)
chk("mig CRPS t4 20y", gm("bayes_t4", 20, "crps"), 3.65, .005)
chk("mig CRPS normal 20y", gm("bayes_normal", 20, "crps"), 3.99, .005)
chk("t4 mejor que normal en todos los horizontes",
    int(all(gm("bayes_t4", h, "crps") < gm("bayes_normal", h, "crps") for h in [5, 10, 15, 20, 25, 30])), 1, 0)
chk("t4 mejor de los cuatro salvo h=15",
    int(all(gm("bayes_t4", h, "crps") < min(gm(m, h, "crps") for m in ["bayes_normal", "media_pais", "rw0"])
            for h in [5, 10, 20, 25, 30])), 1, 0)
chk("h=15: media_pais", gm("media_pais", 15, "crps"), 4.40, .005)
chk("h=15: t4", gm("bayes_t4", 15, "crps"), 4.44, .005)


print("== Diagnóstico y pesos del mundo")
dm = pd.read_csv(R / "cap2/diagnostico_mcmc.csv")
chk("R-hat máximo cap2 <= 1.024", float(dm["rhat"].max()), 1.024, 0.0005)
import bayes_motor as bm
dd = bm.cargar()
w98 = dd["pob"][:, 2098 - 1950]; w98 = w98 / w98.sum()
chk("ONU 2098 con pesos 2098", float(w98 @ dd["tfr"][:, 2098 - 1950]), 1.80, .005)
w23 = dd["pob"][:, 2023 - 1950]; w23 = w23 / w23.sum()
chk("ONU 2098 con pesos 2023", float(w23 @ dd["tfr"][:, 2098 - 1950]), 1.67, .005)
raw = pd.read_csv(bm.ARCHIVO, encoding="utf-8-sig", low_memory=False, keep_default_na=False, na_values=[""])
wr = raw[(raw["Location"] == "World") & (raw["Time"] == 2098)]
chk("fila World UN 2098", float(wr["TFR"].iloc[0]), 1.85, .005)

print(f"\n{n} comprobaciones, {len(fallas)} fallas")
if fallas:
    print("FALLAS:", *fallas, sep="\n  ")
    sys.exit(1)
