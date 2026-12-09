"""Motor bayesiano y utilidades compartidas (solo variante Medium de WPP 2024).

Contiene:
  * cargar(): lee el archivo Medium y arma las matrices país x año.
  * gibbs(): muestreador de Gibbs para un modelo lineal mixto con efectos
    aleatorios por bloques, varianzas residuales por grupo y, opcionalmente,
    errores t de Student (mezcla de escala normal). Solo usa numpy y scipy.
  * rhat(), crps(), cobertura(): diagnósticos y reglas de puntuación.

Todo es determinista dada la semilla (SEMILLA = 2026).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, solve_triangular

SEMILLA = 2026
ANIOS = np.arange(1953, 2024, 5)          # rejilla de 15 puntos; termina en 2023
ANIOS_PROY = np.arange(2028, 2099, 5)     # continúa la misma rejilla hasta 2098
ARCHIVO = "WPP2024_Demographic_Indicators_Medium_csv.gz"


# ------------------------------------------------------------------ datos
def cargar(ruta=ARCHIVO, minimo_miles=100):
    """Devuelve un diccionario con matrices país x año (1950-2100)."""
    df = pd.read_csv(ruta, encoding="utf-8-sig", low_memory=False,
                     keep_default_na=False, na_values=[""])
    nombres = df.drop_duplicates("LocID").set_index("LocID")
    p = df[df["ISO3_code"].notna() & (df["Time"] <= 2100)].copy()
    assert p["LocID"].nunique() == 237 and len(p) == 237 * 151
    assert not p.duplicated(["LocID", "Time"]).any()
    p["Subregion"] = p["ParentID"].map(nombres["Location"])
    p["Region"] = p["ParentID"].map(nombres["ParentID"]).map(nombres["Location"])
    n918 = p["ParentID"] == 918      # padre que no es una fila del archivo
    p.loc[n918, ["Subregion", "Region"]] = "Northern America"
    assert p[["Subregion", "Region"]].notna().all().all()
    grandes = p.loc[(p["Time"] == 2023) &
                    (p["TPopulation1July"] >= minimo_miles), "LocID"]
    p = p[p["LocID"].isin(grandes)].sort_values(["LocID", "Time"])

    def mat(v):
        return p.pivot(index="LocID", columns="Time", values=v)

    tfr = mat("TFR")
    assert tfr.shape == (200, 151) and tfr.notna().all().all()
    info = p.drop_duplicates("LocID").set_index("LocID").loc[tfr.index]
    reg = info["Region"].astype("category")
    sub = info["Subregion"].astype("category")
    return dict(
        loc=tfr.index.to_numpy(), nombre=info["Location"].to_numpy(),
        iso3=info["ISO3_code"].to_numpy(),
        region=reg.cat.codes.to_numpy(), regiones=list(reg.cat.categories),
        sub=sub.cat.codes.to_numpy(), subregiones=list(sub.cat.categories),
        sub_de_region=pd.Series(reg.cat.codes.to_numpy())
        .groupby(sub.cat.codes.to_numpy()).first().to_numpy(),
        anios=tfr.columns.to_numpy(),
        tfr=tfr.to_numpy(), cnmr=mat("CNMR").to_numpy(),
        natrt=mat("NatChangeRT").to_numpy(),
        pob=mat("TPopulation1July").to_numpy(),
    )


def en_rejilla(matriz, anios, datos):
    """Columnas de `matriz` (1950-2100) que corresponden a `anios`."""
    return matriz[:, anios - datos["anios"][0]]


# ------------------------------------------------------------------ Gibbs
def gibbs(y, X, bloque, grupo, n_iter=1600, burn=600, thin=2, semilla=0,
          nu=None, a_tau=2.0, b_tau=2e-3, a_sig=2.0, b_sig=1e-2, sd_fijo=10.0,
          guardar_pesos=False):
    """Gibbs para  y = X theta + e,  e_i ~ N(0, sigma2[g_i] / w_i).

    bloque[j] = -1  -> efecto fijo, theta_j ~ N(0, sd_fijo^2)
    bloque[j] = b>=0 -> efecto aleatorio, theta_j ~ N(0, tau2[b])
    nu=None -> errores normales (w=1); nu>0 -> t de Student con nu g.l.
    Previas: tau2 ~ IG(a_tau, b_tau); sigma2 ~ IG(a_sig, b_sig).
    """
    n, p = X.shape
    bloque = np.asarray(bloque)
    grupo = np.asarray(grupo)
    nb, ng = int(bloque.max()) + 1, int(grupo.max()) + 1
    rng = np.random.default_rng(semilla)
    fijo = bloque < 0
    b_idx = np.where(fijo, 0, bloque)
    m_b = np.bincount(bloque[~fijo], minlength=nb)
    n_g = np.bincount(grupo, minlength=ng)
    tau2 = np.full(nb, 1e-3)
    sig2 = np.full(ng, max(float(np.var(y)), 1e-6))
    w = np.ones(n)
    if nu is None:
        G = [X[grupo == g].T @ X[grupo == g] for g in range(ng)]
        B = [X[grupo == g].T @ y[grupo == g] for g in range(ng)]
    salida = dict(theta=[], tau2=[], sig2=[])
    w_med, n_w = np.zeros(n), 0
    for it in range(n_iter):
        pv = np.where(fijo, sd_fijo ** 2, tau2[b_idx])
        if nu is None:
            A = sum(G[g] / sig2[g] for g in range(ng))
            b = sum(B[g] / sig2[g] for g in range(ng))
        else:
            prec = w / sig2[grupo]
            A = (X * prec[:, None]).T @ X
            b = X.T @ (prec * y)
        A[np.diag_indices(p)] += 1.0 / pv
        L = np.linalg.cholesky(A)
        media = cho_solve((L, True), b)
        theta = media + solve_triangular(L, rng.standard_normal(p),
                                         lower=True, trans="T")
        r = y - X @ theta
        for g in range(ng):
            s = (w[grupo == g] * r[grupo == g] ** 2).sum()
            sig2[g] = 1.0 / rng.gamma(a_sig + n_g[g] / 2, 1.0 / (b_sig + s / 2))
        for k in range(nb):
            s = (theta[bloque == k] ** 2).sum()
            tau2[k] = 1.0 / rng.gamma(a_tau + m_b[k] / 2, 1.0 / (b_tau + s / 2))
        if nu is not None:
            w = rng.gamma((nu + 1) / 2, 2.0 / (nu + r ** 2 / sig2[grupo]))
        if it >= burn and (it - burn) % thin == 0:
            salida["theta"].append(theta.copy())
            salida["tau2"].append(tau2.copy())
            salida["sig2"].append(sig2.copy())
            if guardar_pesos:
                w_med += w
                n_w += 1
    out = {k: np.array(v) for k, v in salida.items()}
    if guardar_pesos:
        out["w_medio"] = w_med / max(n_w, 1)
    return out


def juntar(cadenas):
    return {k: np.concatenate([c[k] for c in cadenas]) for k in cadenas[0]
            if k != "w_medio"}


def rhat(cadenas, clave, columna):
    """R-hat dividido (split) de un parámetro escalar entre cadenas."""
    x = np.array([c[clave][:, columna] for c in cadenas])
    m = x.shape[1] // 2
    x = np.concatenate([x[:, :m], x[:, m:2 * m]])   # parte cada cadena en dos
    n = x.shape[1]
    w = x.var(axis=1, ddof=1).mean()
    b = n * x.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * w + b / n) / w))


# ------------------------------------------------------- reglas de puntuación
def crps(muestras, obs):
    """CRPS de un conjunto (D, C) de muestras frente a obs (C,)."""
    d = muestras.shape[0]
    t1 = np.abs(muestras - obs).mean(0)
    s = np.sort(muestras, axis=0)
    i = np.arange(1, d + 1)[:, None]
    t2 = (2.0 / d ** 2) * ((2 * i - d - 1) * s).sum(0)
    return t1 - 0.5 * t2


def cobertura(muestras, obs, nivel):
    a = (1 - nivel) / 2
    lo, hi = np.quantile(muestras, [a, 1 - a], axis=0)
    return (obs >= lo) & (obs <= hi), hi - lo


def ig_muestra(rng, a, b, size=None):
    return 1.0 / rng.gamma(a, 1.0 / b, size=size)
