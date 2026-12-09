# Registro de errores encontrados y corregidos
| Qué | Corrección |
|---|---|
| Previa del beta llamada "débil" encogía la pendiente (sd efectiva 0,0013–0,0019) | Referencia con previa plana (= MCO) + sensibilidad τ = 0,001; 0,005; 0,02. Conclusión intacta |
| `ya_cruzaron` contaba países que nunca cruzan | Columna `estado` (ya/proyectado/nunca) + aserción |
| Pico de migración de 1990 atribuido a "un país" | Eran Kuwait y Liberia |
| "El modelo bayesiano gana en todo" | Solo en CRPS/MAE/cobertura por país; la caminata con deriva sesga menos y cubre mejor el agregado mundial |
| Mediana 2,40 era de la variante con choques regionales | Base = 2,33 |
| 1,67 mundial con pesos fijos de 2023 | Con pesos de 2098: 1,80; fila World de la ONU: 1,85 |
| Pico de nacimientos 146,0 | 146,1 millones (2012) |
| Compensación con ventanas distintas | Ventanas comparables |
| Ecuaciones citadas a mano | `\eqref{eq:beta}`, `\eqref{eq:conj}` |
| Migración: "t4 gana en todos los horizontes" | A 15 años gana el promedio por país (4,40 vs 4,44) |
| Lista de choques de migración no coincidía con los datos | Reescrita desde `choques_detectados.csv` |
| Correlaciones 0,79 / −0,02 / 75 % mal redondeadas | 0,78 / −0,01 / 74 % |
