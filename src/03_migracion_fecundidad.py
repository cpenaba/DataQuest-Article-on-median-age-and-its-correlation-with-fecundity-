"""DataQuest 2026 · The Orphans · Migración y fecundidad (solo variante Medium).

Entrada: WPP2024_Demographic_Indicators_Medium_csv.gz en la carpeta de trabajo.
Salida : carpeta resultados_mf/ (tablas CSV y figuras PNG).
Uso    : python 03_migracion_fecundidad.py
Requiere pandas, numpy, scipy, scikit-learn y matplotlib.

Muestra: países con al menos 100.000 habitantes en 2023 (igual que el artículo).
Estimaciones hasta 2023; desde 2024 son proyecciones y no entran al ML.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import adjusted_rand_score, mean_absolute_error, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ARCHIVO = "WPP2024_Demographic_Indicators_Medium_csv.gz"
SALIDA = Path("resultados_mf")
SEMILLA = 2026
H = 5  # horizonte de predicción en años
VARS = ["TFR", "CNMR", "MedianAgePop", "LEx", "IMR", "MAC", "NatChangeRT",
        "TPopulation1July"]


# ---------------------------------------------------------------- datos
def cargar():
    df = pd.read_csv(ARCHIVO, encoding="utf-8-sig", low_memory=False,
                     keep_default_na=False, na_values=[""])
    nombres = df.drop_duplicates("LocID").set_index("LocID")
    p = df[df["ISO3_code"].notna() & (df["Time"] <= 2100)].copy()
    assert p["LocID"].nunique() == 237 and len(p) == 237 * 151
    assert not p.duplicated(["LocID", "Time"]).any()
    # Región: país -> subregión -> región (918 = América del Norte, sin fila)
    padre = nombres["ParentID"]
    p["Region"] = p["ParentID"].map(padre).map(nombres["Location"])
    p.loc[p["ParentID"] == 918, "Region"] = "Northern America"
    assert p["Region"].notna().all()
    grandes = p.loc[(p["Time"] == 2023) & (p["TPopulation1July"] >= 100), "LocID"]
    p = p[p["LocID"].isin(grandes)]
    assert p[VARS].notna().all().all()
    print("Países en la muestra:", p["LocID"].nunique())
    return p.sort_values(["LocID", "Time"]).reset_index(drop=True)


# ---------------------------------------------------------------- 1. dispersión
def dispersion(p):
    filas = []
    for var in ["TFR", "CNMR"]:
        for anio, g in p.groupby("Time"):
            x, w = g[var].to_numpy(), g["TPopulation1July"].to_numpy()
            media_w = np.average(x, weights=w)
            q10, q25, q50, q75, q90 = np.percentile(x, [10, 25, 50, 75, 90])
            filas.append(dict(
                variable=var, anio=anio, media=x.mean(), mediana=q50,
                sd=x.std(ddof=1), riq=q75 - q25, p90_p10=q90 - q10,
                media_pond=media_w,
                sd_pond=np.sqrt(np.average((x - media_w) ** 2, weights=w))))
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- 2. convergencia beta
def beta_bayes(x, y, w, escala=None):
    """Posterior de la pendiente con previa plana (impropia): t de Student.

    Coincide con mínimos cuadrados (ponderados). Sustituye a la previa
    N(0, sigma^2 * escala^2) anterior, que era informativa porque su escala se
    multiplicaba por sigma. `escala` se conserva solo por compatibilidad.
    """
    X = np.column_stack([np.ones_like(x), x])
    w = w / w.mean()                       # pesos con media 1
    Vn = np.linalg.inv(X.T @ (w[:, None] * X))
    mn = Vn @ (X.T @ (w * y))
    gl = len(y) - 2
    s2 = np.sum(w * (y - X @ mn) ** 2) / gl
    post = stats.t(df=gl, loc=mn[1], scale=np.sqrt(s2 * Vn[1, 1]))
    return post.mean(), post.ppf(0.025), post.ppf(0.975), post.cdf(0)


def convergencia_tfr(p):
    ancho = p.pivot(index="LocID", columns="Time", values="TFR")
    pob = p.pivot(index="LocID", columns="Time", values="TPopulation1July")
    filas = []
    for ini, fin in [(1950, 2023), (1950, 1990), (1990, 2023), (2023, 2100)]:
        x = ancho[ini].to_numpy()
        y = (ancho[fin].to_numpy() - x) / (fin - ini)
        for pond, w in [("no", np.ones_like(x)), ("si", pob[ini].to_numpy())]:
            for escala in [1.0, 10.0, 100.0]:       # sensibilidad a la previa
                m, lo, hi, prob = beta_bayes(x, y, w, escala)
                filas.append(dict(
                    inicio=ini, fin=fin, ponderado=pond, escala_previa=escala,
                    beta=m, ic95_inf=lo, ic95_sup=hi, prob_beta_neg=prob,
                    sd_inicio=ancho[ini].std(), sd_fin=ancho[fin].std()))
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- 3. descriptivos
def descriptivos(p):
    est = p[p["Time"] <= 2023].copy()
    est["decada"] = (est["Time"] // 10) * 10
    regiones = (est.groupby(["Region", "decada"])[["TFR", "CNMR", "NatChangeRT"]]
                .median().reset_index())

    bajo = p[p["TFR"] < 2.1].groupby(["LocID", "Location", "Region"])["Time"].min()
    bajo = bajo.rename("primer_anio_bajo_2_1").reset_index()
    bajo["proyectado"] = bajo["primer_anio_bajo_2_1"] > 2023

    asocia = pd.DataFrame([
        dict(anio=a, spearman_tfr_cnmr=g["TFR"].corr(g["CNMR"], method="spearman"))
        for a, g in est.groupby("Time")])

    # Persistencia: ¿los países conservan su posición una década después?
    persist = []
    for var in ["TFR", "CNMR"]:
        d = est.groupby(["LocID", "decada"])[var].mean().unstack()
        for a, b in zip(d.columns[:-1], d.columns[1:]):
            persist.append(dict(variable=var, decada=a, siguiente=b,
                                spearman=d[a].corr(d[b], method="spearman")))

    # Migración frente a cambio natural negativo
    t = est.groupby(["LocID", "decada"])[["NatChangeRT", "CNMR"]].mean()
    neg = t[t["NatChangeRT"] < 0]
    compensa = (neg.assign(compensa=neg["CNMR"] > -neg["NatChangeRT"])
                .groupby("decada")["compensa"].agg(["size", "sum"])
                .rename(columns={"size": "paises_cambio_natural_neg",
                                 "sum": "compensados_por_migracion"}).reset_index())
    return dict(regiones=regiones, reemplazo=bajo, asociacion=asocia,
                persistencia=pd.DataFrame(persist), compensacion=compensa)


# ---------------------------------------------------------------- 4. ML no supervisado
def trayectorias(p):
    est = p[p["Time"] <= 2023].copy()
    est["periodo"] = np.minimum((est["Time"] - 1950) // 5, 13)  # último: 2015-2023
    bloques = []
    for var in ["TFR", "CNMR"]:
        m = est.groupby(["LocID", "periodo"])[var].mean().unstack()
        if var == "CNMR":   # recorta extremos para que no dominen la distancia
            lo, hi = np.percentile(m.values, [1, 99])
            m = m.clip(lo, hi)
        # una sola media y desviación por variable: conserva la forma temporal
        bloques.append((m - m.values.mean()) / m.values.std())
    X = pd.concat(bloques, axis=1).to_numpy()
    arbol = linkage(X, method="ward")
    filas, etiquetas = [], {}
    for k in range(3, 7):
        ward = fcluster(arbol, k, criterion="maxclust")
        km = KMeans(k, n_init=50, random_state=SEMILLA).fit_predict(X)
        etiquetas[k] = ward
        filas.append(dict(k=k, silueta_ward=silhouette_score(X, ward),
                          silueta_kmeans=silhouette_score(X, km),
                          ari_ward_kmeans=adjusted_rand_score(ward, km)))
    seleccion = pd.DataFrame(filas)
    k = int(seleccion.loc[seleccion["silueta_ward"].idxmax(), "k"])
    ids = bloques[0].index
    grupos = (p[p["Time"] == 2023][["LocID", "Location", "Region", "TFR", "CNMR",
                                    "MedianAgePop"]]
              .set_index("LocID").loc[ids])
    grupos["grupo"] = etiquetas[k]
    return seleccion, grupos.reset_index()


# ---------------------------------------------------------------- 5. ML supervisado
def tabla_modelado(p):
    t = p[p["Time"] <= 2023].copy()
    g = t.groupby("LocID")
    for v in ["TFR", "MedianAgePop", "LEx"]:
        t[f"d{H}_{v}"] = t[v] - g[v].shift(H)
    t["CNMR_prom"] = g["CNMR"].transform(lambda s: s.rolling(H).mean())
    t["CNMR_sd"] = g["CNMR"].transform(lambda s: s.rolling(H).std())
    # Objetivos (todos miran H años hacia adelante)
    g = t.groupby("LocID")
    t["y_edad"] = g["MedianAgePop"].shift(-H) - t["MedianAgePop"]
    t["y_tfr"] = g["TFR"].shift(-H) - t["TFR"]
    t["y_mig"] = g["CNMR_prom"].shift(-H) - t["CNMR_prom"]
    return t


BASE_EDAD = ["MedianAgePop", f"d{H}_MedianAgePop"]
TODAS = ["TFR", f"d{H}_TFR", "CNMR", "CNMR_prom", "CNMR_sd", "MedianAgePop",
         f"d{H}_MedianAgePop", "LEx", f"d{H}_LEx", "IMR", "MAC"]
EXPERIMENTOS = {
    # nombre: (objetivo, predictores)
    "edad_solo_edad": ("y_edad", BASE_EDAD),
    "edad_mas_fec_mig": ("y_edad", BASE_EDAD + ["TFR", f"d{H}_TFR", "CNMR_prom",
                                                "CNMR_sd"]),
    "fecundidad": ("y_tfr", TODAS),
    "migracion": ("y_mig", TODAS),
}


def modelos():
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 25))),
        "bosque": RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                        max_features=0.5, random_state=SEMILLA,
                                        n_jobs=-1),
        "boosting": HistGradientBoostingRegressor(
            learning_rate=0.03, max_iter=300, max_leaf_nodes=15,
            min_samples_leaf=40, early_stopping=False, random_state=SEMILLA),
    }


def referencia(d, objetivo):
    """Predicciones simples: sin cambio y repetir el cambio anterior."""
    ref = {"sin_cambio": np.zeros(len(d))}
    if objetivo == "y_edad":
        ref["tendencia"] = d[f"d{H}_MedianAgePop"].to_numpy()
    if objetivo == "y_tfr":
        ref["tendencia"] = d[f"d{H}_TFR"].to_numpy()
    return ref


def partir(d, corte, ultimo_origen):
    """Entrena con objetivos observados hasta `corte`; evalúa desde ese año."""
    entreno = d[d["Time"] + H <= corte]
    prueba = d[(d["Time"] >= corte) & (d["Time"] <= ultimo_origen)]
    return entreno, prueba


def aprendizaje(p):
    t = tabla_modelado(p)
    rng = np.random.default_rng(SEMILLA)
    resultados, importancias, difs = [], [], []
    errores_edad = {}
    for nombre, (obj, cols) in EXPERIMENTOS.items():
        d = t.dropna(subset=TODAS + [obj])
        # Validación: elige el modelo. Prueba: se usa una sola vez.
        tr, va = partir(d, 2004, 2009)
        mae_val = {}
        for m, modelo in modelos().items():
            modelo.fit(tr[cols], tr[obj])
            mae_val[m] = mean_absolute_error(va[obj], modelo.predict(va[cols]))
        for m, pred in referencia(va, obj).items():
            mae_val[m] = mean_absolute_error(va[obj], pred)
        elegido = min(modelos(), key=mae_val.get)

        tr2, te = partir(d, 2014, 2023 - H)
        final = modelos()[elegido].fit(tr2[cols], tr2[obj])
        preds = {elegido: final.predict(te[cols]), **referencia(te, obj)}
        for m, v in mae_val.items():
            resultados.append(dict(experimento=nombre, modelo=m, mae_validacion=v,
                                   elegido=m == elegido, mae_prueba=
                                   mean_absolute_error(te[obj], preds[m])
                                   if m in preds else np.nan))
        if obj == "y_edad":
            errores_edad[nombre] = pd.Series(
                np.abs(te[obj].to_numpy() - preds[elegido]), index=te["LocID"])
        # Importancia por permutación sobre validación (modelo de entrenamiento)
        mod = modelos()[elegido].fit(tr[cols], tr[obj])
        imp = permutation_importance(mod, va[cols], va[obj], n_repeats=20,
                                     scoring="neg_mean_absolute_error",
                                     random_state=SEMILLA)
        importancias += [dict(experimento=nombre, variable=c, aumento_mae=m,
                              sd=s) for c, m, s in
                         zip(cols, imp.importances_mean, imp.importances_std)]
    # ¿Fecundidad y migración aportan sobre la edad mediana? Remuestreo por país
    a = errores_edad["edad_solo_edad"].groupby(level=0).mean()
    b = errores_edad["edad_mas_fec_mig"].groupby(level=0).mean()
    dif = (a - b).to_numpy()
    boot = rng.choice(dif, (5000, len(dif))).mean(axis=1)
    difs.append(dict(mejora_mae=dif.mean(), ic95_inf=np.percentile(boot, 2.5),
                     ic95_sup=np.percentile(boot, 97.5)))
    return pd.DataFrame(resultados), pd.DataFrame(importancias), pd.DataFrame(difs)


# ---------------------------------------------------------------- figuras
def figuras(disp):
    for var, titulo, unidad in [
            ("TFR", "Total fertility rate", "live births per woman"),
            ("CNMR", "Net migration rate", "per 1,000 population")]:
        d = disp[disp["variable"] == var]
        fig, ejes = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, cols, sub in [(ejes[0], ["mediana", "media_pond"], "Level"),
                              (ejes[1], ["sd", "sd_pond"], "Dispersion (SD)")]:
            nombres = (["Median country", "Population-weighted mean"]
                       if sub == "Level" else ["Unweighted", "Population-weighted"])
            for c, n in zip(cols, nombres):
                ax.plot(d["anio"], d[c], label=n)
            ax.axvline(2023.5, color="grey", ls=":")
            ax.set(title=f"{sub}: {titulo}", xlabel="Year (projections after 2023)",
                   ylabel=unidad)
            ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(SALIDA / f"fig_{var}.png", dpi=200)
        plt.close(fig)


def main():
    SALIDA.mkdir(exist_ok=True)
    p = cargar()
    disp = dispersion(p)
    tablas = {"dispersion": disp, "convergencia_tfr": convergencia_tfr(p),
              **descriptivos(p)}
    tablas["clusters_seleccion"], tablas["clusters_paises"] = trayectorias(p)
    (tablas["ml_resultados"], tablas["ml_importancia"],
     tablas["ml_aporte_fec_mig"]) = aprendizaje(p)
    for nombre, tabla in tablas.items():
        tabla.to_csv(SALIDA / f"{nombre}.csv", index=False)
    figuras(disp)
    for n in ["convergencia_tfr", "clusters_seleccion", "ml_resultados",
              "ml_aporte_fec_mig"]:
        print(f"\n== {n}\n{tablas[n].round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
