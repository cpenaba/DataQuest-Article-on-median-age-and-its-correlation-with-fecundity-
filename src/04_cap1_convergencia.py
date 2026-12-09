"""Capítulo 1 · Convergencia absoluta frente a relativa, bootstrap bayesiano y
calendario de cruce de la fecundidad (solo Medium).

1. Beta bayesiano (normal-inversa-gamma conjugado) por ventanas de 25 años y
   periodos fijos, en escala absoluta (TFR) y relativa (log TFR).
2. Bootstrap bayesiano (Rubin 1981) de la dispersión sigma_t: posterior del año
   del máximo y de P(sigma_2023 < sigma_1950), en ambas escalas.
3. Calendario: primer año con TFR < 2,1 y < 1,5, por región.
Uso: python 04_cap1_convergencia.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import bayes_motor as bm

SALIDA = Path("resultados_bayes/cap1")
B = 2000


PRIORES_TAU = [0.001, 0.005, 0.02]   # sd a priori de la pendiente, en sus unidades


def beta_bayes(x, y, w=None):
    """Referencia: previa plana (impropia) en (alfa, beta) y p(sigma^2) ~ 1/sigma^2.

    La posterior marginal de la pendiente es una t de Student y coincide con el
    estimador de mínimos cuadrados (ponderados si hay pesos). Corrige la versión
    anterior, cuya previa N(0, sigma^2 * escala^2) era informativa: su sd efectiva
    (sigma * escala, entre 0,0013 y 0,0019 en escala relativa) encogía la pendiente.
    """
    w = np.ones_like(x) if w is None else w / w.mean()
    X = np.column_stack([np.ones_like(x), x])
    Vn = np.linalg.inv(X.T @ (w[:, None] * X))
    mn = Vn @ (X.T @ (w * y))
    gl = len(y) - 2
    s2 = np.sum(w * (y - X @ mn) ** 2) / gl
    post = stats.t(df=gl, loc=mn[1], scale=np.sqrt(s2 * Vn[1, 1]))
    return post.mean(), post.ppf(0.025), post.ppf(0.975), post.cdf(0.0)


def beta_previa_absoluta(x, y, w=None, tau=0.005, n=6000, burn=1000, semilla=0):
    """Sensibilidad: beta ~ N(0, tau^2) independiente de sigma^2 (Gibbs de dos bloques).

    tau es la desviación estándar a priori de la pendiente en las unidades de y
    por unidad de x; el intercepto tiene sd 1 y sigma^2 ~ IG(1e-3, 1e-6).
    """
    rng = np.random.default_rng(semilla)
    w = np.ones_like(x) if w is None else w / w.mean()
    X = np.column_stack([np.ones_like(x), x])
    P = np.diag([1.0, 1.0 / tau ** 2])
    s2, sal = np.var(y), []
    for it in range(n):
        A = X.T @ (w[:, None] * X) / s2 + P
        L = np.linalg.cholesky(A)
        media = np.linalg.solve(A, X.T @ (w * y) / s2)
        th = media + np.linalg.solve(L.T, rng.standard_normal(2))
        r = y - X @ th
        s2 = 1.0 / rng.gamma(1e-3 + len(y) / 2, 1.0 / (1e-6 + 0.5 * np.sum(w * r ** 2)))
        if it >= burn:
            sal.append(th[1])
    sal = np.array(sal)
    return sal.mean(), np.quantile(sal, 0.025), np.quantile(sal, 0.975), (sal < 0).mean()


def betas(datos):
    T, P = datos["tfr"], datos["pob"]
    anio = lambda a: a - datos["anios"][0]
    filas = []
    ventanas = [(1950, 1990), (1990, 2023), (1950, 2023), (2023, 2100)]
    ventanas += [(a, a + 25) for a in range(1950, 2076, 5)]
    for ini, fin in ventanas:
        x0, x1 = T[:, anio(ini)], T[:, anio(fin)]
        for esc, f in [("absoluta", lambda v: v), ("relativa", np.log)]:
            x, y = f(x0), (f(x1) - f(x0)) / (fin - ini)
            fija = (ini, fin) in ventanas[:4]
            for pond in ("no", "si"):
                w = P[:, anio(ini)] if pond == "si" else None
                previas = [("plana", beta_bayes(x, y, w))]
                if fija:                      # sensibilidad solo en periodos fijos
                    previas += [(f"tau={t}", beta_previa_absoluta(x, y, w, t))
                                for t in PRIORES_TAU]
                for nom, (m, lo, hi, pneg) in previas:
                    filas.append(dict(inicio=ini, fin=fin, escala=esc, ponderado=pond,
                                      previa=nom, beta=m, ic95_inf=lo, ic95_sup=hi,
                                      prob_beta_neg=pneg, fija=fija))
    return pd.DataFrame(filas)


def bootstrap_bayes(datos, rng):
    T = datos["tfr"]
    C = T.shape[0]
    pi = rng.dirichlet(np.ones(C), size=B)                  # (B, C)
    filas, picos = [], {}
    for esc, M in [("absoluta", T), ("relativa", np.log(T))]:
        media = pi @ M
        sd = np.sqrt(np.maximum(pi @ M ** 2 - media ** 2, 0))  # (B, 151)
        anios = datos["anios"]
        pico = anios[sd.argmax(axis=1)]
        picos[esc] = pico
        i50, i23, i90 = 0, 2023 - 1950, 1990 - 1950
        filas.append(dict(
            escala=esc, pico_mediana=np.median(pico),
            pico_ic90_inf=np.quantile(pico, 0.05), pico_ic90_sup=np.quantile(pico, 0.95),
            p_sd2023_menor_sd1950=(sd[:, i23] < sd[:, i50]).mean(),
            p_sd2023_menor_sd1990=(sd[:, i23] < sd[:, i90]).mean(),
            p_sd1990_mayor_sd1950=(sd[:, i90] > sd[:, i50]).mean(),
            p_pico_antes_2000=(pico < 2000).mean()))
    return pd.DataFrame(filas), picos


def calendario(datos):
    T, anios = datos["tfr"], datos["anios"]
    filas = []
    for umbral in (2.1, 1.5):
        bajo = T < umbral
        primero = np.where(bajo.any(axis=1), anios[bajo.argmax(axis=1)], np.nan)
        for i, nom in enumerate(datos["nombre"]):
            filas.append(dict(pais=nom, region=datos["regiones"][datos["region"][i]],
                              umbral=umbral, primer_anio=primero[i],
                              estado=("nunca" if np.isnan(primero[i]) else
                                      "proyectado" if primero[i] > 2023 else "ya")))
    cal = pd.DataFrame(filas)
    res = (cal.groupby(["umbral", "region"]).agg(
        n=("pais", "size"), nunca=("estado", lambda s: int((s == "nunca").sum())),
        proyectado=("estado", lambda s: int((s == "proyectado").sum())),
        mediana=("primer_anio", "median"),
        q25=("primer_anio", lambda s: s.quantile(0.25)),
        q75=("primer_anio", lambda s: s.quantile(0.75)),
        ya_cruzaron=("estado", lambda s: int((s == "ya").sum()))).reset_index())
    assert (res["nunca"] + res["proyectado"] + res["ya_cruzaron"] == res["n"]).all()
    return cal, res


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    datos = bm.cargar()
    rng = np.random.default_rng(bm.SEMILLA)
    b = betas(datos)
    b.to_csv(SALIDA / "beta_bayes.csv", index=False)
    boot, picos = bootstrap_bayes(datos, rng)
    boot.to_csv(SALIDA / "bootstrap_bayes_sigma.csv", index=False)
    cal, res = calendario(datos)
    cal.to_csv(SALIDA / "calendario_paises.csv", index=False)
    res.to_csv(SALIDA / "calendario_regiones.csv", index=False)
    pd.set_option("display.width", 200)
    f = b[(b.fija) & (b.ponderado == "no")].round(4)
    print(f[["inicio", "fin", "escala", "previa", "beta", "ic95_inf", "ic95_sup",
             "prob_beta_neg"]].to_string(index=False))
    print("\n", boot.round(3).to_string(index=False))
    print("\n", res.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
