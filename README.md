# The Orphans · DataQuest 2026 · ¿Basta la edad mediana?

Código y evidencia del artículo *Is the Median Age Enough? Divergence in Population Ageing across Countries, 1950–2100*
(C. Peña, J. Espeleta). Datos: UN WPP 2024, **solo variante Medium** (200 países con ≥100 000 habitantes en 2023). Semilla 2026.

## Reproducir
```
# 1. colocar los datos en data/ (ver data/README.md)
pip install -r requirements.txt
./run_all.sh          # 04→10 + compilación; tarda varios minutos (05 y 06 son los lentos)
```
Salida: `resultados_bayes/` (CSV), `figuras/`, `tablas/`, `paper/articulo_v2.tex|pdf`, `docs/verificacion_numeros.txt`.

## Estructura
| Carpeta / archivo | Contenido |
|---|---|
| `src/01_depuracion_v2.R` | Depuración en R y chequeos contables. **Pendiente de ejecutar con los datos reales.** |
| `src/02_cargar_datos.py`, `03_migracion_fecundidad.py` | Puente R→Python y análisis exploratorio previo (migración/ML). No alimentan el artículo v2. |
| `src/bayes_motor.py`, `modelo_fecundidad.py` | Muestreador de Gibbs propio (efectos aleatorios, varianzas por grupo, errores t) y modelo jerárquico de fecundidad |
| `src/prueba_motor.py` | Prueba con datos sintéticos (recupera parámetros) |
| `src/04_…07_` | Bloque bayesiano: convergencia, pronóstico retrospectivo, piso de fecundidad/auditoría ONU, migración |
| `src/08_articulo_edad_mediana.py` | Resultados de edad mediana (H1–H5, H7), grupos, índice, robustez y figuras |
| `src/09_tablas_latex.py` | Tablas LaTeX generadas desde los CSV |
| `src/10_verificar_numeros.py` | ~280 comprobaciones texto ↔ CSV/WPP |
| `src/build_articulo.py` + `paper/` | Ensamblado del LaTeX (plantilla + tramos bayesianos) |
| `resultados_bayes/` | **Evidencia**: todos los CSV de resultados |
| `docs/` | Decisiones, correcciones de errores y salida de la verificación |

## Cómo se llegó a los resultados (flujo)
WPP Medium → depuración/carga (237 ubicaciones → 200 países) → 04–07 (modelos bayesianos, CSV) y 08 (edad mediana, CSV + figuras)
→ 09 (tablas) → build (LaTeX) → 10 (cada número del texto contra los CSV). Ningún número de tablas se teclea a mano.

## Limitaciones a tener presentes
Validación pseudo-tiempo-real (WPP revisa el pasado); sesgo al alza de los pronósticos de fecundidad; el muestreador es código propio
(R-hat ≤ 1,024, validado con datos sintéticos); las proyecciones posteriores a 2023 son supuestos de la ONU, no observaciones.
