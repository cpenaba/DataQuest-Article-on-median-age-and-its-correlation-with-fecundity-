"""Capítulo 3 · Piso de fecundidad y auditoría de la proyección media de la ONU.

Ajusta el modelo con todas las estimaciones (hasta 2023), simula la predictiva
posterior hasta 2098 (rejilla quinquenal) y ubica la proyección media de WPP 2024
dentro de esa distribución (PIT). También calcula, por subregión, el punto fijo
de la media del cambio (el "piso"): el nivel de TFR donde el cambio esperado pasa
de positivo (rebote) a negativo (descenso), sin choques ni deriva de país.

Advertencias que deben ir en el texto: (i) las estimaciones 1950-2023 de la ONU
son un modelo revisado con datos posteriores; (ii) la proyección media de la ONU
no es una observación; (iii) la predictiva refleja solo la incertidumbre de este
modelo y extrapola fuera de la experiencia histórica de fecundidad muy baja.
Uso: python 06_cap3_piso.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import bayes_motor as bm
import modelo_fecundidad as mf

SALIDA = Path("resultados_bayes/cap3")
K0 = len(bm.ANIOS) - 1                  # 2023
N_PASOS = len(bm.ANIOS_PROY)            # 2028 ... 2098
VARIANTES = [("base", "ninguno", False), ("global_momento", "global", True)]
CORTES = [("<1.5", 0.0, 1.5), ("1.5-2.1", 1.5, 2.1), (">=2.1", 2.1, 99.0)]


def punto_fijo(ent, aj, sub_idx):
    """Posterior del piso para cada subregión (y el efecto poblacional)."""
    th = aj["post"]["theta"]
    pos = aj["pos"]
    xs = np.linspace(np.log(0.8), np.log(2.1), 200)
    xc, xcen, hinge = mf._caracteristicas(xs, aj["lo"], aj["hi"])
    f = th[:, pos["fijo"]]
    base = f[:, [0]] + f[:, [1]] * xcen                       # (D, G)
    base = base + np.einsum("gj,dj->dg", hinge, th[:, pos["hinge"]])
    salida = []
    for s in [None] + list(range(ent.S)):
        mu = base.copy()
        if s is not None:
            mu = mu + th[:, [pos["a"].start + s]] \
                + th[:, [pos["s"].start + s]] * xcen
        filas = dict(subregion="(efecto poblacional)" if s is None
                     else ent.d["subregiones"][s])
        cruce = (mu[:, :-1] > 0) & (mu[:, 1:] <= 0)           # + a - al subir x
        tiene = cruce.any(axis=1)
        i = cruce.argmax(axis=1)
        piso = np.where(tiene, np.exp(xs[i]), np.nan)
        filas.update(
            frac_con_piso=tiene.mean(),
            frac_solo_baja=(mu <= 0).all(axis=1).mean(),
            frac_solo_sube=(mu > 0).all(axis=1).mean(),
            piso_mediana=np.nanmedian(piso) if tiene.any() else np.nan,
            piso_q10=np.nanquantile(piso, 0.10) if tiene.any() else np.nan,
            piso_q90=np.nanquantile(piso, 0.90) if tiene.any() else np.nan)
        salida.append(filas)
    return pd.DataFrame(salida)


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    datos = bm.cargar()
    ent = mf.Entrada(datos)
    un = np.log(bm.en_rejilla(datos["tfr"], bm.ANIOS_PROY, datos))   # (C, n)
    w = datos["pob"][:, 2023 - datos["anios"][0]]
    t23 = np.exp(ent.lx[:, K0])
    resumen, pisos, trayect = [], [], []
    for nombre, choque, mom in VARIANTES:
        print("ajustando", nombre, flush=True)
        aj = mf.ajustar(ent, K0, choque=choque, momento_global=mom)
        print("  R-hat máx:", round(max(bm.rhat(aj["cadenas"], "theta", j)
                                        for j in range(aj["nf"])), 3))
        sim = mf.simular(ent, aj, K0, N_PASOS, semilla=bm.SEMILLA)
        assert np.isfinite(sim).all()
        pit = (sim < un[None]).mean(axis=0)                       # (C, n)
        q = np.quantile(np.exp(sim), [0.1, 0.5, 0.9], axis=0)     # (3, C, n)
        for i, nom in enumerate(datos["nombre"]):
            for k, a in enumerate(bm.ANIOS_PROY):
                trayect.append(dict(modelo=nombre, pais=nom, anio=int(a),
                                    tfr_2023=t23[i], q10=q[0, i, k], q50=q[1, i, k],
                                    q90=q[2, i, k], onu_medio=np.exp(un[i, k]),
                                    pit=pit[i, k]))
        for etiqueta, lo, hi in CORTES:
            sel = (t23 >= lo) & (t23 < hi)
            for k in [1, 3, 7, 11, N_PASOS - 1]:                  # 2033 ... 2098
                dentro = (pit[sel, k] >= 0.1) & (pit[sel, k] <= 0.9)
                resumen.append(dict(
                    modelo=nombre, tfr_2023=etiqueta, n=int(sel.sum()),
                    anio=int(bm.ANIOS_PROY[k]),
                    onu_mediana=np.median(np.exp(un[sel, k])),
                    modelo_mediana=np.median(q[1, sel, k]),
                    onu_sobre_modelo=(un[sel, k] > np.log(q[1, sel, k])).mean(),
                    onu_dentro80=dentro.mean(), pit_mediano=np.median(pit[sel, k])))
        # agregado mundial (pesos fijos de 2023)
        mundo = (np.exp(sim) * w[None, :, None]).sum(1) / w.sum()   # (D, n)
        onu_m = (np.exp(un) * w[:, None]).sum(0) / w.sum()
        for k, a in enumerate(bm.ANIOS_PROY):
            resumen.append(dict(modelo=nombre, tfr_2023="MUNDO (pond. 2023)",
                                n=len(w), anio=int(a), onu_mediana=onu_m[k],
                                modelo_mediana=np.median(mundo[:, k]),
                                onu_sobre_modelo=np.nan,
                                onu_dentro80=float(np.quantile(mundo[:, k], 0.1)
                                                   <= onu_m[k] <= np.quantile(mundo[:, k], 0.9)),
                                pit_mediano=(mundo[:, k] < onu_m[k]).mean()))
        pf = punto_fijo(ent, aj, None)
        pf.insert(0, "modelo", nombre)
        pisos.append(pf)
    pd.DataFrame(resumen).to_csv(SALIDA / "auditoria_onu.csv", index=False)
    pd.DataFrame(trayect).to_csv(SALIDA / "trayectorias_pais.csv", index=False)
    pisos = pd.concat(pisos)
    pisos.to_csv(SALIDA / "piso_subregion.csv", index=False)
    pd.set_option("display.width", 220)
    r = pd.DataFrame(resumen)
    print(r[~r.tfr_2023.str.startswith("MUNDO")].round(3).to_string(index=False))
    print(r[r.tfr_2023.str.startswith("MUNDO") & r.anio.isin([2033, 2053, 2098])]
          .round(3).to_string(index=False))
    print(pisos.round(3).head(8).to_string(index=False))


def punto_fijo_todos(ent, aj):
    return punto_fijo(ent, aj, None)


if __name__ == "__main__":
    main()
