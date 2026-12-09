"""DataQuest 2026 · The Orphans · Puente R -> Python.

Lee datos_limpios/paises.csv (creado por 01_depuracion_v2.R) y arma tablas de
modelado sin fuga de información. Requiere pandas, numpy y scikit-learn.

Uso:  python 02_cargar_datos.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

CARPETA = Path("datos_limpios")

# Predictores iniciales: tasas e indicadores comparables entre países.
# Se dejan fuera los totales (miles de personas) y las variables redundantes.
PREDICTORES = [
    "MedianAgePop", "TFR", "MAC", "pct_nac_adolescentes", "SRB",
    "LEx", "LE65", "brecha_sexo_LEx", "IMR", "Q1560",
    "CNMR", "NatChangeRT", "PopSexRatio", "PopDensity", "log_poblacion",
    "d10_MedianAgePop", "d10_LEx", "d10_TFR",
]


def cargar(carpeta=CARPETA):
    """Carga la tabla de países y comprueba que llegó completa desde R."""
    df = pd.read_csv(
        Path(carpeta) / "paises.csv",
        encoding="utf-8",
        keep_default_na=False,   # "NA" es el código ISO2 de Namibia
        na_values=[""],
        low_memory=False,
    )
    assert len(df) == 237 * 151, f"filas inesperadas: {len(df)}"
    assert df["LocID"].nunique() == 237
    assert not df.duplicated(["LocID", "Time"]).any()
    assert df.loc[df["ISO3_code"] == "NAM", "ISO2_code"].eq("NA").all()
    return df.sort_values(["LocID", "Time"]).reset_index(drop=True)


def preparar_xy(df, objetivo="MedianAgePop", horizonte=5,
                fin_entreno=2009, fin_validacion=2019):
    """Predice `objetivo` en el año t+horizonte con información del año t.

    Solo usa estimaciones (<= 2023): las proyecciones son resultados del modelo
    de la ONU, no observaciones. La partición se define por el año objetivo.
    """
    est = df[df["Time"] <= 2023].copy()
    futuro = est[["LocID", "Time", objetivo]].rename(columns={objetivo: "y"})
    futuro["Time"] -= horizonte
    t = est.merge(futuro, on=["LocID", "Time"], how="inner", validate="1:1")
    t["anio_objetivo"] = t["Time"] + horizonte
    t = t.dropna(subset=PREDICTORES + ["y"])   # d10_* inicia en 1960
    t["particion"] = np.select(
        [t["anio_objetivo"] <= fin_entreno, t["anio_objetivo"] <= fin_validacion],
        ["entreno", "validacion"],
        default="prueba",                      # incluye los años de COVID-19
    )
    return t.reset_index(drop=True)


def linea_base(t, objetivo="MedianAgePop"):
    """Compara 'todo sigue igual' con un bosque aleatorio sobre el cambio."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error

    entreno = t[t["particion"] == "entreno"]
    valida = t[t["particion"] == "validacion"]
    modelo = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, random_state=2026, n_jobs=-1
    )
    modelo.fit(entreno[PREDICTORES], entreno["y"] - entreno[objetivo])
    pred = valida[objetivo] + modelo.predict(valida[PREDICTORES])
    return {
        "MAE_persistencia": mean_absolute_error(valida["y"], valida[objetivo]),
        "MAE_bosque": mean_absolute_error(valida["y"], pred),
    }


if __name__ == "__main__":
    paises = cargar()
    tabla = preparar_xy(paises)
    print(paises.shape)
    print(tabla.groupby("particion")["anio_objetivo"].agg(["count", "min", "max"]))
    print(linea_base(tabla))
