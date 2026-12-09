"""Artículo · Resultados de la edad mediana y figuras (solo Medium, semilla 2026).

Calcula, desde el archivo Medium, todo lo que el texto del artículo cita sobre
edad mediana (H1-H5, H7), los grupos de trayectorias y las cinco figuras.
Lee también resultados_bayes/cap1 y cap3 (scripts 04 y 06) para las figuras de
fecundidad. Salidas: resultados_bayes/art/*.csv y figuras/*.pdf|png

Uso:  python 08_articulo_edad_mediana.py      (después de 04 y 06)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score, silhouette_score

import bayes_motor as bm
from importlib import import_module

cap1 = import_module("04_cap1_convergencia")

SAL = Path("resultados_bayes/art")
FIG = Path("figuras")
B = 2000
AZUL, NARANJA, VERDE, AMARILLO = "#0072B2", "#D55E00", "#009E73", "#E69F00"
GRIS = "#EFEFEF"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


# ------------------------------------------------------------------ datos
def matrices():
    d = bm.cargar()
    df = pd.read_csv(bm.ARCHIVO, encoding="utf-8-sig", low_memory=False,
                     keep_default_na=False, na_values=[""])
    df = df[df["LocID"].isin(d["loc"]) & (df["Time"] <= 2100)]
    for v in ["MedianAgePop", "LEx", "LE65", "LE80", "CDR", "NatChangeRT"]:
        m = df.pivot(index="LocID", columns="Time", values=v).loc[d["loc"]]
        assert m.shape == (200, 151) and m.notna().all().all(), v
        d[v] = m.to_numpy()
    return d


def col(m, anio):
    return m[:, anio - 1950]


def sd_pond(x, w):
    m = np.average(x, weights=w, axis=0)
    return np.sqrt(np.average((x - m) ** 2, weights=w, axis=0))


# ------------------------------------------------------------ dispersión
def dispersion(d):
    anios = np.arange(1950, 2101)
    filas = []
    for v in ["MedianAgePop", "LEx", "LE65", "LE80", "TFR"]:
        X = d[v] if v != "TFR" else d["tfr"]
        sd = X.std(axis=0, ddof=1)
        sdw = sd_pond(X, d["pob"])
        iqr = np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0)
        p9010 = np.percentile(X, 90, axis=0) - np.percentile(X, 10, axis=0)
        rango = X.max(axis=0) - X.min(axis=0)
        cv = sd / X.mean(axis=0)
        for nombre, s in [("sd", sd), ("sd_pond", sdw), ("iqr", iqr),
                          ("p90_p10", p9010), ("rango", rango), ("cv", cv)]:
            filas.append(pd.DataFrame(dict(variable=v, medida=nombre,
                                           anio=anios, valor=s)))
    disp = pd.concat(filas)
    disp.to_csv(SAL / "dispersion.csv", index=False)
    # año del máximo, por variable y medida
    pico = (disp.loc[disp.groupby(["variable", "medida"])["valor"].idxmax()]
            if False else
            disp.sort_values("valor").groupby(["variable", "medida"]).tail(1))
    pico = pico[["variable", "medida", "anio", "valor"]].sort_values(
        ["variable", "medida"])
    pico.to_csv(SAL / "picos.csv", index=False)
    return disp, pico


def bootstrap_sd(X, rng):
    """Bootstrap bayesiano (Dirichlet(1,...,1) sobre países) de sigma_t."""
    W = rng.dirichlet(np.ones(X.shape[0]), size=B)
    m = W @ X
    return np.sqrt(np.maximum(W @ (X ** 2) - m ** 2, 0.0))


def bootstrap_edad(d):
    rng = np.random.default_rng(bm.SEMILLA)
    out, bandas = [], {}
    for v in ["MedianAgePop", "LEx", "LE65", "LE80"]:
        S = bootstrap_sd(d[v], rng)
        pico = 1950 + S.argmax(axis=1)
        bandas[v] = np.percentile(S, [5, 95], axis=0)
        s = lambda a: S[:, a - 1950]
        out.append(dict(
            variable=v, pico_mediana=np.median(pico),
            pico_q05=np.percentile(pico, 5), pico_q95=np.percentile(pico, 95),
            p_sd2023_menor_sd1950=np.mean(s(2023) < s(1950)),
            p_sd2100_menor_sdpico=np.mean(S[:, -1] < S.max(axis=1)),
            p_sd2100_menor_sd2023=np.mean(s(2100) < s(2023)),
            p_sd2100_menor_sd1950=np.mean(s(2100) < s(1950)),
            p_pico_despues_2023=np.mean(pico > 2023)))
    pd.DataFrame(out).to_csv(SAL / "bootstrap_edad.csv", index=False)
    return pd.DataFrame(out), bandas


# ----------------------------------------------------------------- beta
def betas_edad(d):
    filas = []
    for v in ["MedianAgePop", "LEx", "LE65"]:
        for escala in ["absoluta", "relativa"]:
            X = d[v] if escala == "absoluta" else np.log(d[v])
            for a, b in [(1950, 2023), (2023, 2100), (1950, 2100),
                         (1950, 1990), (1990, 2023)]:
                x, y = col(X, a), (col(X, b) - col(X, a)) / (b - a)
                for pond in ["no", "si"]:
                    w = col(d["pob"], a) if pond == "si" else None
                    m, lo, hi, pneg = cap1.beta_bayes(x, y, w)
                    filas.append(dict(variable=v, escala=escala, inicio=a, fin=b,
                                      ponderado=pond, beta=m, ic95_inf=lo,
                                      ic95_sup=hi, prob_beta_neg=pneg))
    t = pd.DataFrame(filas)
    t.to_csv(SAL / "beta_edad.csv", index=False)
    # ventanas móviles de 25 años (referencia: plana, sin ponderar), M absoluta
    v = []
    for escala in ["absoluta", "relativa"]:
        X = d["MedianAgePop"] if escala == "absoluta" else np.log(d["MedianAgePop"])
        for a in range(1950, 2076):
            x, y = col(X, a), (col(X, a + 25) - col(X, a)) / 25
            m, lo, hi, pneg = cap1.beta_bayes(x, y)
            v.append(dict(escala=escala, inicio=a, beta=m, ic95_inf=lo,
                          ic95_sup=hi, prob_beta_neg=pneg))
    pd.DataFrame(v).to_csv(SAL / "beta_edad_ventanas.csv", index=False)
    return t, pd.DataFrame(v)


# ------------------------------------------------- fecundidad y ritmo
def fecundidad_y_ritmo(d):
    M, F = d["MedianAgePop"], d["tfr"]
    filas = []
    for a in [1950, 1990, 2023, 2060, 2100]:
        r, p = stats.spearmanr(col(M, a), col(F, a))
        filas.append(dict(medida=f"Spearman M-TFR {a}", valor=r))
    for a, b in [(1990, 2023), (2023, 2100)]:
        r, _ = stats.spearmanr(col(M, b) - col(M, a), col(F, b) - col(F, a))
        filas.append(dict(medida=f"Spearman cambio M vs cambio TFR {a}-{b}", valor=r))
        r, _ = stats.spearmanr(col(M, b) - col(M, a), col(F, a))
        filas.append(dict(medida=f"Spearman cambio M {a}-{b} vs TFR {a}", valor=r))
    # tiempo de transición 30 -> 40
    anios = np.arange(1950, 2101)
    def primero(m, u):
        ok = m >= u
        return np.where(ok.any(), anios[np.argmax(ok)], np.nan)
    t30 = np.array([primero(f, 30) for f in M])
    t40 = np.array([primero(f, 40) for f in M])
    ini_bajo = M[:, 0] < 30
    sel = ini_bajo & ~np.isnan(t40)
    tau = (t40 - t30)[sel]
    filas += [dict(medida="N inician <30", valor=ini_bajo.sum()),
              dict(medida="N inician <30 y llegan a 40 antes de 2100", valor=sel.sum()),
              dict(medida="N inician <30 y no llegan a 40", valor=(ini_bajo & np.isnan(t40)).sum()),
              dict(medida="tau mediana", valor=np.median(tau)),
              dict(medida="tau q25", valor=np.percentile(tau, 25)),
              dict(medida="tau q75", valor=np.percentile(tau, 75)),
              dict(medida="tau min", valor=tau.min()),
              dict(medida="tau max", valor=tau.max()),
              dict(medida="Spearman tau vs año en que llegan a 30",
                   valor=stats.spearmanr(tau, t30[sel])[0])]
    # fecundidad: tiempo con TFR < 2,1 y su relación con t30 (ritmo)
    t = pd.DataFrame(filas)
    t.to_csv(SAL / "fecundidad_ritmo.csv", index=False)
    return t, dict(t30=t30, t40=t40)


# ------------------------------------------------------- persistencia
def persistencia(d):
    filas = []
    for v in ["MedianAgePop", "LE65"]:
        for a, b in [(1950, 2023), (1990, 2023), (2023, 2060), (2023, 2100)]:
            filas.append(dict(variable=v, desde=a, hasta=b,
                              spearman=stats.spearmanr(col(d[v], a), col(d[v], b))[0]))
    t = pd.DataFrame(filas)
    t.to_csv(SAL / "persistencia.csv", index=False)
    return t


# ------------------------------------------------------------- índice
def indice(d, anio, variante="base", ponderado=False, pca=True):
    M, E65, F, CDR = (col(d[k], anio) for k in
                      ["MedianAgePop", "LE65", "tfr", "CDR"])
    cols = {"MedianAgePop": M, "LE65": E65, "TFR": -F, "CDR": CDR}
    if variante == "seis":
        cols.update(LEx=col(d["LEx"], anio), NatChange=-col(d["NatChangeRT"], anio))
    if variante == "tres":
        cols.pop("MedianAgePop")
    X = np.column_stack(list(cols.values()))
    w = col(d["pob"], anio)
    w = w / w.sum()
    if not ponderado:
        mu, sd = X.mean(0), X.std(0, ddof=1)
        Z = (X - mu) / sd
        C = np.corrcoef(Z.T)
    else:
        mu = w @ X
        sd = np.sqrt(w @ (X - mu) ** 2)
        Z = (X - mu) / sd
        C = (Z * w[:, None]).T @ Z
    if not pca:
        return Z.mean(axis=1), None, list(cols)
    val, vec = np.linalg.eigh(C)
    u = vec[:, -1]
    if u.sum() < 0:
        u = -u
    return Z @ u, dict(var_expl=val[-1] / val.sum(),
                       cargas=dict(zip(cols, u))), list(cols)


def suficiencia(d):
    filas, cargas = [], []
    for anio in [2023, 2060]:
        M = col(d["MedianAgePop"], anio)
        ref, info, nom = indice(d, anio)
        cargas.append(dict(anio=anio, var_expl=info["var_expl"], **info["cargas"]))
        rM, rI = stats.rankdata(M), stats.rankdata(ref)
        r2 = np.corrcoef(M, ref)[0, 1] ** 2
        filas.append(dict(anio=anio, variante="PCA base (referencia)",
                          spearman_M_indice=stats.spearmanr(M, ref)[0],
                          r2_indice_sobre_M=r2,
                          desplaz_medio=np.abs(rM - rI).mean(),
                          desplaz_max=np.abs(rM - rI).max(),
                          pct_mas_de_10=np.mean(np.abs(rM - rI) > 10)))
        for nombre, kw in [("pesos iguales", dict(pca=False)),
                           ("PCA ponderado", dict(ponderado=True)),
                           ("PCA seis indicadores", dict(variante="seis")),
                           ("PCA tres indicadores (sin M)", dict(variante="tres"))]:
            idx, _, _ = indice(d, anio, **kw)
            rj = stats.rankdata(idx)
            filas.append(dict(anio=anio, variante=nombre,
                              spearman_M_indice=stats.spearmanr(M, idx)[0],
                              r2_indice_sobre_M=np.corrcoef(M, idx)[0, 1] ** 2,
                              spearman_con_referencia=stats.spearmanr(ref, idx)[0],
                              desplaz_medio=np.abs(rj - rI).mean(),
                              desplaz_max=np.abs(rj - rI).max(),
                              pct_mas_de_10=np.mean(np.abs(rj - rI) > 10)))
    t = pd.DataFrame(filas)
    t.to_csv(SAL / "suficiencia.csv", index=False)
    pd.DataFrame(cargas).to_csv(SAL / "indice_cargas.csv", index=False)
    # países con mayor discrepancia entre el orden por M y por el índice (2023)
    M = col(d["MedianAgePop"], 2023)
    ref, _, _ = indice(d, 2023)
    desp = stats.rankdata(M) - stats.rankdata(ref)
    disc = pd.DataFrame(dict(pais=d["nombre"], M=M, indice=ref, desplaz=desp))
    disc["abs"] = disc["desplaz"].abs()
    disc = disc.sort_values("abs", ascending=False).head(10)
    disc.drop(columns="abs").to_csv(SAL / "discrepantes_2023.csv", index=False)
    # mismo M redondeado, posiciones distintas
    z = pd.DataFrame(dict(pais=d["nombre"], M=np.round(M), indice=ref))
    pares = []
    for m, g in z.groupby("M"):
        if len(g) > 1:
            pares.append(dict(M=m, n=len(g), mejor=g.loc[g["indice"].idxmax(), "pais"],
                              peor=g.loc[g["indice"].idxmin(), "pais"],
                              rango_indice=g["indice"].max() - g["indice"].min()))
    pd.DataFrame(pares).sort_values("rango_indice", ascending=False).to_csv(
        SAL / "mismo_M_distinto_indice.csv", index=False)
    return t


# ------------------------------------------------------- trayectorias
def grupos(d, tiempos):
    M = d["MedianAgePop"]
    X = M[:, ::5]                                   # 1950, 1955, ..., 2100
    arbol = linkage(X, method="ward")
    sel = []
    for k in range(3, 7):
        et = fcluster(arbol, k, criterion="maxclust")
        sel.append(dict(k=k, silueta=silhouette_score(X, et)))
    sel = pd.DataFrame(sel)
    k = int(sel.loc[sel["silueta"].idxmax(), "k"])
    et = fcluster(arbol, k, criterion="maxclust")
    orden = pd.Series(M[:, 2020 - 1950]).groupby(et).mean().sort_values().index
    g = np.array([list(orden).index(e) + 1 for e in et])
    # segunda partición: años en que se llega a 30 y 40 (2101 si no se llega)
    T = np.column_stack([np.where(np.isnan(tiempos["t30"]), 2101, tiempos["t30"]),
                         np.where(np.isnan(tiempos["t40"]), 2101, tiempos["t40"])])
    et2 = fcluster(linkage(T, method="ward"), k, criterion="maxclust")
    ari = adjusted_rand_score(g, et2)
    filas = []
    perf = dict(TFR=col(d["tfr"], 2023), LE65=col(d["LE65"], 2023),
                CNMR=col(d["cnmr"], 2023), MedianAgePop=col(M, 2023))
    for nombre, v in perf.items():
        H, p = stats.kruskal(*[v[g == j] for j in range(1, k + 1)])
        filas.append(dict(variable=nombre, H=H, p=p, eta2_H=(H - k + 1) / (200 - k),
                          **{f"mediana_g{j}": np.median(v[g == j]) for j in range(1, k + 1)}))
    pd.DataFrame(filas).to_csv(SAL / "grupos_perfil.csv", index=False)
    sel.assign(elegido=sel["k"] == k, ari_con_tiempos=ari).to_csv(
        SAL / "grupos_seleccion.csv", index=False)
    pd.DataFrame(dict(pais=d["nombre"], region=np.array(d["regiones"])[d["region"]],
                      grupo=g)).to_csv(SAL / "grupos_paises.csv", index=False)
    return g, k, sel, ari


# ------------------------------------------------ robustez y extras
GCC = ["Bahrain", "Kuwait", "Oman", "Qatar", "Saudi Arabia",
       "United Arab Emirates"]


def pico_sd(X):
    s = X.std(axis=0, ddof=1)
    return 1950 + int(s.argmax()), s


def robustez(d):
    M = d["MedianAgePop"]
    filas = []
    p0, s0 = pico_sd(M)
    filas.append(dict(chequeo="Base (200 países)", pico=p0,
                      razon_2100_2023=s0[-1] / s0[2023 - 1950],
                      razon_pico_1950=s0.max() / s0[0]))
    # bootstrap clásico, 500 réplicas
    rng = np.random.default_rng(bm.SEMILLA)
    picos = []
    for _ in range(500):
        i = rng.integers(0, 200, 200)
        picos.append(pico_sd(M[i])[0])
    filas.append(dict(chequeo="Bootstrap clásico 500: mediana (q05-q95) del pico",
                      pico=np.median(picos), pico_q05=np.percentile(picos, 5),
                      pico_q95=np.percentile(picos, 95)))
    # dejar un país fuera
    pl = np.array([pico_sd(np.delete(M, i, axis=0))[0] for i in range(200)])
    rl = np.array([(lambda s: s[-1] / s[2023 - 1950])(pico_sd(np.delete(M, i, axis=0))[1])
                   for i in range(200)])
    filas.append(dict(chequeo="Dejar un país fuera: pico mín-máx", pico=pl.min(),
                      pico_q95=pl.max(), razon_min=rl.min(),
                      razon_max=rl.max()))
    # sin países del Golfo
    nom = np.array(d["nombre"])
    keep = ~np.isin(nom, GCC)
    p1, s1 = pico_sd(M[keep])
    filas.append(dict(chequeo=f"Sin GCC (n={keep.sum()})", pico=p1,
                      razon_2100_2023=s1[-1] / s1[2023 - 1950],
                      razon_pico_1950=s1.max() / s1[0]))
    pd.DataFrame(filas).to_csv(SAL / "robustez_edad.csv", index=False)
    # varianza entre regiones y subregiones (eta^2), desviación dentro de región
    eta = []
    for a in [1950, 2023, 2060, 2100]:
        x = col(M, a)
        tot = ((x - x.mean()) ** 2).sum()
        for nivel, cod in [("region", d["region"]), ("subregion", d["sub"])]:
            ent = sum((cod == g).sum() * (x[cod == g].mean() - x.mean()) ** 2
                      for g in np.unique(cod))
            eta.append(dict(anio=a, nivel=nivel, eta2=ent / tot))
    pd.DataFrame(eta).to_csv(SAL / "eta2_edad.csv", index=False)
    dentro = []
    for a in [1950, 2023, 2060, 2100]:
        x = col(M, a)
        for g, nombre in enumerate(d["regiones"]):
            sel = d["region"] == g
            if sel.sum() >= 5:
                dentro.append(dict(anio=a, region=nombre, n=int(sel.sum()),
                                   media=x[sel].mean(), sd=x[sel].std(ddof=1)))
    pd.DataFrame(dentro).to_csv(SAL / "sd_dentro_region.csv", index=False)
    # Gulf: efecto sobre el pico ya incluido arriba
    # ventanas móviles: primer inicio con P(beta<0)>0.975 y último con P>0.975
    return pd.DataFrame(filas), pd.DataFrame(eta), pd.DataFrame(dentro)


def extras_fecundidad(d, tiempos):
    M, F = d["MedianAgePop"], d["tfr"]
    filas = []
    r = stats.spearmanr(col(M, 2023 + 0) - col(M, 1990), col(F, 1990) - col(F, 1950))[0]
    # cambio rezagado: cuánto envejece 2023-2060 según cuánto cayó la fecundidad 1990-2023
    filas.append(dict(medida="Spearman cambio M 2023-2060 vs cambio TFR 1990-2023",
                      valor=stats.spearmanr(col(M, 2060) - col(M, 2023),
                                            col(F, 2023) - col(F, 1990))[0]))
    filas.append(dict(medida="Spearman cambio M 2023-2060 vs cambio TFR 1950-2023",
                      valor=stats.spearmanr(col(M, 2060) - col(M, 2023),
                                            col(F, 2023) - col(F, 1950))[0]))
    # calendario: año de TFR<2,1 vs año de M>=30
    anios = np.arange(1950, 2101)
    t21 = np.array([anios[np.argmax(f < 2.1)] if (f < 2.1).any() else np.nan for f in F])
    ok = ~np.isnan(t21) & ~np.isnan(tiempos["t30"])
    filas.append(dict(medida="n con ambos años (TFR<2,1 y M>=30)", valor=int(ok.sum())))
    filas.append(dict(medida="Spearman año TFR<2,1 vs año M>=30",
                      valor=stats.spearmanr(t21[ok], tiempos["t30"][ok])[0]))
    dif = tiempos["t30"][ok] - t21[ok]
    for q in [10, 25, 50, 75, 90]:
        filas.append(dict(medida=f"(año M>=30) - (año TFR<2,1): p{q}, años",
                          valor=np.percentile(dif, q)))
    # M frente a longevidad y ritmo
    for a in [2023, 2060]:
        filas.append(dict(medida=f"Spearman M-e65 {a}",
                          valor=stats.spearmanr(col(M, a), col(d["LE65"], a))[0]))
    filas.append(dict(medida="Spearman M 2023 vs cambio M 2023-2060",
                      valor=stats.spearmanr(col(M, 2023), col(M, 2060) - col(M, 2023))[0]))
    filas.append(dict(medida="Spearman e65 2023 vs cambio e65 2023-2060",
                      valor=stats.spearmanr(col(d["LE65"], 2023),
                                            col(d["LE65"], 2060) - col(d["LE65"], 2023))[0]))
    t = pd.DataFrame(filas)
    t.to_csv(SAL / "fecundidad_extras.csv", index=False)
    return t


# -------------------------------------------------------------- figuras
def guardar(fig, nombre):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{nombre}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{nombre}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_calendario():
    c = pd.read_csv("resultados_bayes/cap1/calendario_paises.csv")
    c = c[c["umbral"] == 2.1]
    orden = ["Africa", "Oceania", "Latin America and the Caribbean", "Asia", "Europe",
             "Northern America"]
    assert set(c["region"]) == set(orden), set(c["region"])
    rng = np.random.default_rng(bm.SEMILLA)
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    ax.axvspan(2023.5, 2100, color=GRIS, zorder=0)
    for i, r in enumerate(orden):
        g = c[c["region"] == r]
        cruz = g[g["estado"] != "nunca"]
        y = i + rng.uniform(-0.18, 0.18, len(cruz))
        ya = cruz["estado"].to_numpy() == "ya"
        ax.scatter(cruz["primer_anio"][ya], y[ya], s=9, color=AZUL, zorder=3)
        ax.scatter(cruz["primer_anio"][~ya], y[~ya], s=9, facecolor="white",
                   edgecolor=AZUL, linewidth=0.8, zorder=3)
        q25, q50, q75 = np.percentile(cruz["primer_anio"], [25, 50, 75])
        ax.plot([q25, q75], [i, i], color=NARANJA, lw=2.5, zorder=4)
        ax.plot([q50, q50], [i - 0.25, i + 0.25], color=NARANJA, lw=2.5, zorder=4)
    etiquetas = []
    for r in orden:
        g = c[c["region"] == r]
        n_nunca = int((g["estado"] == "nunca").sum())
        etiquetas.append(f"{r.replace(' and the ', ' & ')} (n={len(g)}; {n_nunca} never)")
    ax.set_yticks(range(len(orden)), etiquetas)
    ax.set_xlim(1948, 2102)
    ax.invert_yaxis()
    ax.set_xlabel("First year with TFR below 2.1 children per woman")
    guardar(fig, "fig_calendario21")


def fig_dispersion_tfr(disp):
    rng = np.random.default_rng(bm.SEMILLA)
    d = matrices_global
    anios = np.arange(1950, 2101)
    fig, ejes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for ax, escala, color, tit in [(ejes[0], "abs", AZUL, "(a) SD of TFR (absolute)"),
                                   (ejes[1], "log", NARANJA, "(b) SD of log TFR (relative)")]:
        X = d["tfr"] if escala == "abs" else np.log(d["tfr"])
        sd = X.std(axis=0, ddof=1)
        S = bootstrap_sd(X, rng)
        lo, hi = np.percentile(S, [5, 95], axis=0)
        ax.axvspan(2023.5, 2100, color=GRIS, zorder=0)
        ax.fill_between(anios, lo, hi, color=color, alpha=0.2, lw=0)
        ax.plot(anios, sd, color=color, lw=1.6)
        k = int(sd.argmax())
        ax.scatter([anios[k]], [sd[k]], color=color, s=14, zorder=5)
        ax.annotate(f"peak {anios[k]}", (anios[k], sd[k]), xytext=(6, 0),
                    textcoords="offset points", fontsize=7.5, va="center")
        ax.set(xlabel="Year (shaded: projection)", xlim=(1950, 2100))
        ax.set_title(tit, fontsize=8.5, loc="left")
    ejes[0].set_ylabel("Standard deviation across countries")
    fig.tight_layout()
    guardar(fig, "fig_dispersion_tfr")
    return


def fig_piso():
    t = pd.read_csv("resultados_bayes/cap3/piso_subregion.csv")
    t = t[t["modelo"] == "base"].copy()
    t["etq"] = t["subregion"].replace({"(efecto poblacional)": "Pooled effect"})
    t = t.sort_values("piso_mediana").reset_index(drop=True)
    d = matrices_global
    peso = col(d["pob"], 2023); peso = peso / peso.sum()
    onu = float(peso @ d["tfr"][:, 2098 - 1950])
    fig, ax = plt.subplots(figsize=(6.3, 4.3))
    for i, r in t.iterrows():
        debil = r["frac_con_piso"] < 0.9 and r["etq"] != "Pooled effect"
        c = "#9a9a9a" if debil else AZUL
        ax.plot([r["piso_q10"], r["piso_q90"]], [i, i], color=c,
                lw=2 if not debil else 1.8, alpha=0.9 if not debil else 0.6)
        ax.scatter([r["piso_mediana"]], [i], s=22, zorder=4,
                   facecolor="white" if debil else c, edgecolor=c, linewidth=1)
    ax.axvline(onu, color=NARANJA, ls="--", lw=0.9)
    ax.text(onu + 0.012, 0.2, f"UN medium, world TFR in 2098\n({onu:.2f}; 2023 weights)",
            color=NARANJA, fontsize=7, va="bottom")
    ax.set_yticks(range(len(t)), t["etq"], fontsize=7.5)
    ax.set_xlabel("Estimated fertility floor, children per woman\n"
                  "(median and 80% credible interval; grey: floor found in <90% of draws)")
    guardar(fig, "fig_piso")
    t.assign(un_2098=onu).to_csv(SAL / "piso_figura.csv", index=False)
    return onu, t


def fig_edad(disp, bandas):
    anios = np.arange(1950, 2101)
    fig, ejes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    ax = ejes[0]
    ax.axvspan(2023.5, 2100, color=GRIS, zorder=0)
    u = disp[(disp.variable == "MedianAgePop") & (disp.medida == "sd")]["valor"].to_numpy()
    w = disp[(disp.variable == "MedianAgePop") & (disp.medida == "sd_pond")]["valor"].to_numpy()
    ax.fill_between(anios, *bandas["MedianAgePop"], color=AZUL, alpha=0.18, lw=0)
    ax.plot(anios, u, color=AZUL, lw=1.6, label="Unweighted (90% band)")
    ax.plot(anios, w, color=AMARILLO, lw=1.6, label="Population-weighted")
    k = int(u.argmax())
    ax.scatter([anios[k]], [u[k]], color=AZUL, s=14, zorder=5)
    ax.annotate(f"peak {anios[k]}", (anios[k], u[k]), xytext=(-4, 9),
                textcoords="offset points", fontsize=7.5, ha="center")
    ax.set(xlabel="Year (shaded: projection)",
           ylabel="SD across countries (years)", xlim=(1950, 2100))
    ax.set_title("(a) Median age", fontsize=8.5, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="lower center")
    ax = ejes[1]
    ax.axvspan(2023.5, 2100, color=GRIS, zorder=0)
    for v, c, n in [("MedianAgePop", AZUL, "Median age"), ("LEx", VERDE, "$e_0$"),
                    ("LE65", NARANJA, "$e_{65}$"), ("LE80", AMARILLO, "$e_{80}$")]:
        s = disp[(disp.variable == v) & (disp.medida == "sd")]["valor"].to_numpy()
        ax.plot(anios, 100 * s / s[0], color=c, lw=1.4, label=n)
    ax.axhline(100, color="grey", lw=0.6)
    ax.set(xlabel="Year (shaded: projection)",
           ylabel="SD across countries (1950 = 100)", xlim=(1950, 2100))
    ax.set_title("(b) Median age and life expectancy", fontsize=8.5, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    guardar(fig, "fig_dispersion_edad")


def fig_grupos(d, g, k):
    anios = np.arange(1950, 2101)
    colores = [VERDE, AMARILLO, NARANJA, AZUL, "#CC79A7", "#56B4E9"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.axvspan(2023.5, 2100, color=GRIS, zorder=0)
    for j in range(1, k + 1):
        Mj = d["MedianAgePop"][g == j]
        for f in Mj:
            ax.plot(anios, f, color=colores[j - 1], lw=0.4, alpha=0.35)
        ax.plot(anios, Mj.mean(axis=0), color=colores[j - 1], lw=2.6,
                label=f"Group {j} (n={len(Mj)})")
    ax.set(xlabel="Year (shaded: projection)", ylabel="Median age (years)",
           xlim=(1950, 2100))
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    guardar(fig, "fig_grupos")


# ----------------------------------------------------------------- main
def main():
    global matrices_global
    SAL.mkdir(parents=True, exist_ok=True)
    d = matrices_global = matrices()
    disp, pico = dispersion(d)
    boot, bandas = bootstrap_edad(d)
    betas, vent = betas_edad(d)
    fec, tiempos = fecundidad_y_ritmo(d)
    pers = persistencia(d)
    suf = suficiencia(d)
    g, k, sel, ari = grupos(d, tiempos)
    rob, eta, dentro = robustez(d)
    ext = extras_fecundidad(d, tiempos)
    ven = vent
    fig_calendario()
    fig_dispersion_tfr(disp)
    onu, _ = fig_piso()
    fig_edad(disp, bandas)
    fig_grupos(d, g, k)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("PICOS\n", pico[pico["medida"].isin(["sd", "sd_pond", "cv"])].to_string())
    print("BOOT\n", boot.round(3).to_string())
    print("BETA (sin ponderar, plana)\n",
          betas[betas["ponderado"] == "no"].round(4).to_string())
    print("BETA ponderada M\n",
          betas[(betas["ponderado"] == "si") & (betas.variable == "MedianAgePop")]
          .round(4).to_string())
    print("FEC\n", fec.round(3).to_string())
    print("PERS\n", pers.round(3).to_string())
    print("SUF\n", suf.round(3).to_string())
    print("GRUPOS k=", k, np.bincount(g)[1:], "\n", sel.round(3).to_string(), "ARI", round(ari, 3))
    print(pd.read_csv(SAL / "grupos_perfil.csv").round(4).to_string())
    print("ROB\n", rob.round(3).to_string())
    print("ETA\n", eta.round(3).to_string())
    print("DENTRO\n", dentro.round(2).to_string())
    print("EXTRAS\n", ext.round(3).to_string())
    for esc in ["absoluta", "relativa"]:
        v = ven[ven["escala"] == esc]
        neg = v[v["prob_beta_neg"] > 0.975]["inicio"]
        pos = v[v["prob_beta_neg"] < 0.025]["inicio"]
        print("VENT", esc, "inicios con P(b<0)>0.975:", (neg.min(), neg.max(), len(neg)) if len(neg) else None, "| con P(b<0)<0.025:", (pos.min(), pos.max(), len(pos)) if len(pos) else None)
    print("UN 2098 (pesos 2023):", round(onu, 3))


if __name__ == "__main__":
    main()
