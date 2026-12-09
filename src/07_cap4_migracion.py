"""Capítulo 4 · Migración neta con choques: errores t frente a normales (Medium).

Modelo para m[c,k], media de la tasa de migración neta (CNMR, por 1.000) de los
cinco años que terminan en la rejilla k:
    m[c,k] = b0 + rho * m[c,k-1] + a[c] + u[region(c), k] + e,
    e ~ N(0, sigma2[g(c)] / w),  w = 1 (normal)  o  w ~ Gamma(nu/2, nu/2) (t_nu)
g(c) = tercil de volatilidad de m[c,.] en el periodo de entrenamiento.
Validación retrospectiva con orígenes 1993, 2003, 2013 y 2018, contra una
caminata aleatoria y contra la media histórica del país. Además lista los
choques detectados (menor peso w) con todas las estimaciones hasta 2023.
Uso: python 07_cap4_migracion.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import bayes_motor as bm

SALIDA = Path("resultados_bayes/cap4")
ORIGENES = [8, 10, 12, 13]
NU = 4
N_SIM = 1000


def bloques(datos):
    """Media de CNMR de los cinco años que terminan en cada punto de la rejilla."""
    c = datos["cnmr"]
    a0 = datos["anios"][0]
    out = np.empty((c.shape[0], len(bm.ANIOS)))
    for k, a in enumerate(bm.ANIOS):
        out[:, k] = c[:, max(a - 4 - a0, 0):a - a0 + 1].mean(axis=1)
    return out


def grupos_volatilidad(m, K0):
    sd = m[:, :K0 + 1].std(axis=1)
    cortes = np.quantile(sd, [1 / 3, 2 / 3])
    return np.digitize(sd, cortes)


def ajustar(m, datos, K0, nu, semillas=(21, 22), n_iter=1600, burn=600, thin=2):
    C, R = m.shape[0], len(datos["regiones"])
    ks = np.arange(1, K0 + 1)
    cc, kk = np.meshgrid(np.arange(C), ks, indexing="ij")
    cc, kk = cc.ravel(), kk.ravel()
    y, prev = m[cc, kk], m[cc, kk - 1]
    reg = datos["region"][cc]
    gv = grupos_volatilidad(m, K0)
    cols = [np.ones_like(y), prev]
    bloque = [-1, -1]
    cols += [(cc == c).astype(float) for c in range(C)]
    bloque += [0] * C
    cols += [((reg == r) & (kk == k)).astype(float) for r in range(R) for k in ks]
    bloque += [1] * (R * len(ks))
    X = np.column_stack(cols)
    cad = [bm.gibbs(y, X, np.array(bloque), gv[cc], n_iter=n_iter, burn=burn,
                    thin=thin, semilla=s, nu=nu, guardar_pesos=nu is not None,
                    b_sig=1.0, b_tau=1.0) for s in semillas]
    return dict(cadenas=cad, post=bm.juntar(cad), gv=gv, C=C, R=R, K0=K0, nu=nu,
                filas=(cc, kk, y), w=(np.mean([c["w_medio"] for c in cad], axis=0)
                                      if nu is not None else None))


def simular(aj, datos, m, n_pasos, semilla):
    rng = np.random.default_rng(semilla)
    post = aj["post"]
    D = post["theta"].shape[0]
    th = post["theta"]
    a = th[:, 2:2 + aj["C"]]
    tau_u = np.sqrt(post["tau2"][:, 1])
    reg = datos["region"]
    sig = np.sqrt(post["sig2"])[:, aj["gv"]]                    # (D, C)
    x = np.repeat(m[None, :, aj["K0"]], D, axis=0)
    sal = np.empty((D, aj["C"], n_pasos))
    for s in range(n_pasos):
        mu = th[:, [0]] + th[:, [1]] * x + a
        mu = mu + (rng.standard_normal((D, aj["R"])) * tau_u[:, None])[:, reg]
        z = rng.standard_normal((D, aj["C"]))
        if aj["nu"] is not None:
            z = z / np.sqrt(rng.gamma(aj["nu"] / 2, 2.0 / aj["nu"], size=(D, aj["C"])))
        x = mu + sig * z
        sal[:, :, s] = x
    return sal


def bases(m, K0, n_pasos, rng):
    gv = grupos_volatilidad(m, K0)
    d = np.diff(m[:, :K0 + 1], axis=1)
    res_c = m[:, :K0 + 1] - m[:, :K0 + 1].mean(axis=1, keepdims=True)
    out = {}
    sd_rw = np.array([d[gv == g].std() for g in range(3)])[gv]
    sd_mc = np.array([res_c[gv == g].std() for g in range(3)])[gv]
    z = rng.standard_normal((N_SIM, m.shape[0], n_pasos))
    acum = np.cumsum(z, axis=2)
    out["rw0"] = m[None, :, [K0]] + sd_rw[None, :, None] * acum
    out["media_pais"] = (m[:, :K0 + 1].mean(axis=1)[None, :, None]
                         + sd_mc[None, :, None] * z)
    return out


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    datos = bm.cargar()
    m = bloques(datos)
    filas = []
    for K0 in ORIGENES:
        n_pasos = len(bm.ANIOS) - 1 - K0
        print(f"origen {bm.ANIOS[K0]}", flush=True)
        rng = np.random.default_rng(bm.SEMILLA + K0)
        pred = bases(m, K0, n_pasos, rng)
        gv = grupos_volatilidad(m, K0)
        for nombre, nu in [("bayes_normal", None), ("bayes_t4", NU)]:
            aj = ajustar(m, datos, K0, nu)
            pred[nombre] = simular(aj, datos, m, n_pasos, bm.SEMILLA + K0)
            filas.append(dict(origen=bm.ANIOS[K0], modelo=nombre, horizonte=0,
                              grupo="rho",
                              mae=aj["post"]["theta"][:, 1].mean(),
                              crps=bm.rhat(aj["cadenas"], "theta", 1),
                              cob80=np.nan, cob95=np.nan))
        for s in range(n_pasos):
            obs = m[:, K0 + 1 + s]
            for nombre, sal in pred.items():
                x = sal[:, :, s]
                err = np.abs(np.median(x, axis=0) - obs)
                c80, _ = bm.cobertura(x, obs, 0.80)
                c95, _ = bm.cobertura(x, obs, 0.95)
                cr = bm.crps(x, obs)
                for g, et in [(None, "todos")] + [(i, f"vol{i}") for i in range(3)]:
                    sel = slice(None) if g is None else gv == g
                    filas.append(dict(origen=bm.ANIOS[K0], modelo=nombre,
                                      horizonte=5 * (s + 1), grupo=et,
                                      mae=err[sel].mean(), crps=cr[sel].mean(),
                                      cob80=c80[sel].mean(), cob95=c95[sel].mean()))
    res = pd.DataFrame(filas)
    res.to_csv(SALIDA / "metricas.csv", index=False)
    t = res[(res.grupo == "todos") & (res.horizonte > 0)]
    resumen = t.groupby(["modelo", "horizonte"])[["mae", "crps", "cob80", "cob95"]].mean().round(3)
    resumen.to_csv(SALIDA / "resumen_por_horizonte.csv")
    print(resumen.to_string())
    print("\nPor volatilidad (todos los horizontes, CRPS):")
    v = res[(res.grupo.str.startswith("vol")) & (res.horizonte > 0)]
    print(v.groupby(["modelo", "grupo"])[["crps", "cob80", "cob95"]].mean().round(3).to_string())
    rho = res[res.grupo == "rho"].groupby(["modelo", "origen"])[["mae", "crps"]].mean().round(3)
    print("\nrho (media) y R-hat:\n", rho.rename(columns={"mae": "rho", "crps": "rhat"}).to_string())

    # choques detectados con todas las estimaciones (origen 2023)
    aj = ajustar(m, datos, len(bm.ANIOS) - 1, NU)
    cc, kk, y = aj["filas"]
    ch = pd.DataFrame(dict(pais=datos["nombre"][cc], periodo=bm.ANIOS[kk],
                           m_observado=y, peso_t=aj["w"]))
    ch = ch.sort_values("peso_t").head(25)
    ch["periodo"] = ch["periodo"].astype(str).radd("5 años hasta ")
    ch.to_csv(SALIDA / "choques_detectados.csv", index=False)
    print("\nChoques detectados (menor peso t):")
    print(ch.round(3).head(15).to_string(index=False))


if __name__ == "__main__":
    main()
