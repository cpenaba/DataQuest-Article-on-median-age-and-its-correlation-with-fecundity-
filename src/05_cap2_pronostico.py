"""Capítulo 2 · Pronóstico bayesiano de la fecundidad con validación retrospectiva.

Ajusta con datos hasta cada origen (1993, 2003, 2013, 2018), pronostica hasta
2023 con la rejilla quinquenal y evalúa contra las estimaciones WPP 2024.
Compara: modelo completo (con choque regional), sin choque regional, caminata
aleatoria sin deriva y caminata con deriva propia. Medidas: MAE de la mediana,
CRPS, cobertura 80/95 % y calibración de los agregados regionales y mundial.

Uso: python 05_cap2_pronostico.py   (archivo Medium en la carpeta de trabajo)
"""
from pathlib import Path

import numpy as np
import pandas as pd

import bayes_motor as bm
import modelo_fecundidad as mf

SALIDA = Path("resultados_bayes/cap2")
ORIGENES = [8, 10, 12, 13]          # años 1993, 2003, 2013, 2018
N_RW = 1000
VARIANTES = [("bayes_base", "ninguno", False),
             ("bayes_regional", "regional", False),
             ("bayes_global", "global", False),
             ("bayes_global_momento", "global", True)]


def lineas_base(ent, K0, n_pasos, rng):
    """Caminatas aleatorias en log TFR con sd por grupo estimada en entrenamiento."""
    lx = ent.lx
    d = np.diff(lx[:, :K0 + 1], axis=1)                    # cambios observados
    nivel = lx[:, :K0][:, :]                               # nivel al inicio de cada paso
    g = mf.grupo_nivel(nivel)
    deriva_c = d[:, -4:].mean(axis=1)                      # últimas 4 transiciones
    out = {}
    for nombre, deriva in [("rw0", np.zeros(ent.C)), ("rw_deriva", deriva_c)]:
        res = d - deriva[:, None]
        sd = np.array([res[g == k].std() if (g == k).sum() > 5 else res.std()
                       for k in range(3)])
        x = np.repeat(lx[None, :, K0], N_RW, axis=0)
        sal = np.empty((N_RW, ent.C, n_pasos))
        for s in range(n_pasos):
            sig = sd[mf.grupo_nivel(x)]
            x = np.clip(x + deriva + sig * rng.standard_normal(x.shape), *mf.LIM_LOG)
            sal[:, :, s] = x
        out[nombre] = sal
    return out


def agregar(tfr_c, pesos, idx_grupo, n_grupos):
    """TFR agregada por grupo = media ponderada por población. tfr_c: (D, C)."""
    num = np.stack([(tfr_c * (pesos * (idx_grupo == g))).sum(1)
                    for g in range(n_grupos)], axis=1)
    den = np.array([(pesos * (idx_grupo == g)).sum() for g in range(n_grupos)])
    return num / den


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    datos = bm.cargar()
    ent = mf.Entrada(datos)
    pob = bm.en_rejilla(datos["pob"], bm.ANIOS, datos)
    filas, agreg, diag = [], [], []
    for K0 in ORIGENES:
        n_pasos = len(bm.ANIOS) - 1 - K0
        print(f"origen {bm.ANIOS[K0]}: ajustando ...", flush=True)
        rng = np.random.default_rng(bm.SEMILLA + K0)
        pred = lineas_base(ent, K0, n_pasos, rng)
        for nombre, choque, mom in VARIANTES:
            aj = mf.ajustar(ent, K0, choque=choque, momento_global=mom)
            for j, par in enumerate(["b0", "b1", "phi"]):
                diag.append(dict(origen=bm.ANIOS[K0], modelo=nombre, parametro=par,
                                 media=aj["post"]["theta"][:, j].mean(),
                                 rhat=bm.rhat(aj["cadenas"], "theta", j)))
            ncol = aj["post"]["tau2"].shape[1]
            for j in range(3, aj["nf"]):
                diag.append(dict(origen=bm.ANIOS[K0], modelo=nombre,
                                 parametro="phi_mundo",
                                 media=aj["post"]["theta"][:, j].mean(),
                                 rhat=bm.rhat(aj["cadenas"], "theta", j)))
            for b in range(ncol):
                diag.append(dict(origen=bm.ANIOS[K0], modelo=nombre,
                                 parametro=f"sd_bloque{b}",
                                 media=np.sqrt(aj["post"]["tau2"][:, b]).mean(),
                                 rhat=bm.rhat(aj["cadenas"], "tau2", b)))
            for g in range(3):
                diag.append(dict(origen=bm.ANIOS[K0], modelo=nombre,
                                 parametro=f"sd_resid_g{g}",
                                 media=np.sqrt(aj["post"]["sig2"][:, g]).mean(),
                                 rhat=bm.rhat(aj["cadenas"], "sig2", g)))
            pred[nombre] = mf.simular(ent, aj, K0, n_pasos, semilla=bm.SEMILLA + K0)
        grupo0 = mf.grupo_nivel(ent.lx[:, K0])
        for s in range(n_pasos):
            k_obj = K0 + 1 + s
            obs = np.exp(ent.lx[:, k_obj])
            h = 5 * (s + 1)
            for nombre, sal in pred.items():
                m = np.exp(sal[:, :, s])
                err = np.abs(np.median(m, axis=0) - obs)
                sesgo = np.median(m, axis=0) - obs
                c80, a80 = bm.cobertura(m, obs, 0.80)
                c95, a95 = bm.cobertura(m, obs, 0.95)
                cr = bm.crps(m, obs)
                for g in [None, 0, 1, 2]:
                    sel = slice(None) if g is None else grupo0 == g
                    filas.append(dict(
                        origen=bm.ANIOS[K0], horizonte=h, modelo=nombre,
                        grupo=("todos" if g is None else ["alta>=4", "media", "baja<2.1"][g]),
                        n=int(np.size(obs[sel])), mae=err[sel].mean(), sesgo=sesgo[sel].mean(), crps=cr[sel].mean(),
                        cob80=c80[sel].mean(), cob95=c95[sel].mean(),
                        ancho80=a80[sel].mean()))
                # agregados: mundo y regiones (pesos = población en el origen)
                w = pob[:, K0]
                for etiqueta, idx, ng in [("mundo", np.zeros(ent.C, int), 1),
                                          ("region", datos["region"], ent.R)]:
                    ag = agregar(m, w, idx, ng)
                    ob = agregar(obs[None, :], w, idx, ng)[0]
                    lo, hi = np.quantile(ag, [0.05, 0.95], axis=0)
                    for gi in range(ng):
                        agreg.append(dict(
                            origen=bm.ANIOS[K0], horizonte=h, modelo=nombre,
                            nivel=etiqueta,
                            grupo=("mundo" if etiqueta == "mundo" else datos["regiones"][gi]),
                            obs=ob[gi], mediana=np.median(ag[:, gi]),
                            dentro90=bool(lo[gi] <= ob[gi] <= hi[gi]),
                            ancho90=hi[gi] - lo[gi]))
    res = pd.DataFrame(filas)
    ag = pd.DataFrame(agreg)
    res.to_csv(SALIDA / "metricas_pais.csv", index=False)
    ag.to_csv(SALIDA / "metricas_agregados.csv", index=False)
    pd.DataFrame(diag).to_csv(SALIDA / "diagnostico_mcmc.csv", index=False)
    t = res[res.grupo == "todos"]
    resumen = (t.groupby(["modelo", "horizonte"])
               [["mae", "sesgo", "crps", "cob80", "cob95", "ancho80"]].mean().round(3))
    resumen.to_csv(SALIDA / "resumen_por_horizonte.csv")
    print(resumen.to_string())
    print("\nCobertura 90 % de agregados regionales (todas las combinaciones):")
    print(ag.groupby(["modelo", "nivel"])["dentro90"].agg(["mean", "size"]).round(3))
    d = pd.DataFrame(diag)
    print("\nR-hat máximo:", d.rhat.max().round(3))


if __name__ == "__main__":
    main()
