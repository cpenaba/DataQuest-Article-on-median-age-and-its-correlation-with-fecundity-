# ==============================================================================
# DataQuest 2026 · The Orphans · DEPURACIÓN v2 (R -> Python)
#
# Entradas (en la carpeta de trabajo):
#   WPP2024_Demographic_Indicators_Medium_csv.gz
#   WPP2024_Supplement_Births_and_LE60.csv
#   WPP2024_Demographic_Indicators_notes.csv
# Salidas (carpeta datos_limpios/):
#   paises / agregados / mundo  (.rds y .csv)
#   diccionario.csv, faltantes.csv, revisiones.csv
#
# Instalar una sola vez: install.packages("readr")
# Ejecutar con: source("01_depuracion_v2.R", encoding = "UTF-8")
# ==============================================================================
library(readr)

ruta       <- "WPP2024_Demographic_Indicators_Medium_csv.gz"
ruta_supl  <- "WPP2024_Supplement_Births_and_LE60.csv"
ruta_notas <- "WPP2024_Demographic_Indicators_notes.csv"
UMBRAL_SALTO_LEX <- 5    # años de cambio entre años consecutivos (ilustrativo)
UMBRAL_PEQUENO   <- 100  # población 2023 en miles
REEMPLAZO        <- 2.1  # fecundidad de reemplazo (referencia convencional)
stopifnot(file.exists(ruta), file.exists(ruta_supl), file.exists(ruta_notas))

dif_max <- function(a, b) max(abs(a - b), na.rm = TRUE)

# ---- 1. Carga ----------------------------------------------------------------
# na = "" es obligatorio: el código ISO2 de Namibia es el texto "NA"
datos <- read_csv(ruta, na = "", guess_max = 100000, show_col_types = FALSE)
stopifnot(nrow(problems(datos)) == 0)
datos <- as.data.frame(datos)

# ---- 2. Preparación ----------------------------------------------------------
datos <- datos[datos$Time <= 2100, ]
datos$Etapa <- ifelse(datos$Time <= 2023, "Estimación", "Proyección media")
datos$tipo <- ifelse(!is.na(datos$ISO3_code), "pais",
                     ifelse(datos$LocTypeName %in% "World", "mundo", "agregado"))
datos$LocTypeName[datos$tipo == "agregado" & is.na(datos$LocTypeName)] <-
  "Agrupación sin etiqueta"
sobran <- c("VarID", "Variant", "SortOrder", "SDMX_code", "LocTypeID")
datos <- datos[, !names(datos) %in% sobran]

# ---- 3. Tres tablas excluyentes y jerarquía geográfica -----------------------
paises    <- datos[datos$tipo == "pais", ]
agregados <- datos[datos$tipo == "agregado", ]
mundo     <- datos[datos$tipo == "mundo", ]

ubic <- datos[!duplicated(datos$LocID), c("LocID", "Location")]
paises$Subregion <- ubic$Location[match(paises$ParentID, ubic$LocID)]
# El padre 918 (América del Norte) no es una fila del archivo
paises$Subregion[paises$ParentID %in% 918] <- "Northern America"
subreg <- datos[datos$LocTypeName %in% "Subregion" & !duplicated(datos$LocID),
                c("Location", "ParentID")]
subreg$Region <- ubic$Location[match(subreg$ParentID, ubic$LocID)]
paises$Region <- subreg$Region[match(paises$Subregion, subreg$Location)]
paises$Region[paises$ParentID %in% 918] <- "Northern America"

# ---- 4. Suplemento: nacimientos por sexo y LE60 (NUEVO) ----------------------
supl <- as.data.frame(read_csv(ruta_supl, na = "", show_col_types = FALSE))
nuevas <- c("BirthsMale", "BirthsFemale", "LE60", "LE60Male", "LE60Female")
clave_s <- paste(supl$LocID, supl$Time)
clave_p <- paste(paises$LocID, paises$Time)
stopifnot(!anyDuplicated(clave_s), nrow(supl) == 35636,
          all(clave_s %in% clave_p), !any(nuevas %in% names(paises)))
pos <- match(clave_p, clave_s)
stopifnot(all(paises$ISO3_code[!is.na(pos)] == supl$ISO3_code[pos[!is.na(pos)]]))
paises[nuevas] <- supl[pos, nuevas]
paises$sin_suplemento <- is.na(pos)   # esperado: solo la Santa Sede (151 filas)
stopifnot(sum(paises$sin_suplemento) == 151,
          length(unique(paises$LocID[paises$sin_suplemento])) == 1,
          dif_max(paises$BirthsMale + paises$BirthsFemale, paises$Births) <= 0.002)

# ---- 5. Orden y marcas de calidad (no eliminan nada) -------------------------
paises    <- paises[order(paises$LocID, paises$Time), ]
agregados <- agregados[order(agregados$LocID, agregados$Time), ]
mundo     <- mundo[order(mundo$LocID, mundo$Time), ]

# Se calcula por país; requiere filas ordenadas y años consecutivos
rezago <- function(x, k) c(rep(NA, k), head(x, -k))
cambio <- function(v, k) v - ave(v, paises$LocID, FUN = function(x) rezago(x, k))

paises$salto_LEx   <- cambio(paises$LEx, 1)
paises$extremo_LEx <- !is.na(paises$salto_LEx) &
  abs(paises$salto_LEx) > UMBRAL_SALTO_LEX
pob2023 <- paises$TPopulation1July[paises$Time == 2023]
names(pob2023) <- paises$LocID[paises$Time == 2023]
paises$territorio_pequeno <- unname(pob2023[as.character(paises$LocID)] <
                                      UMBRAL_PEQUENO)
paises$periodo_covid <- paises$Time %in% 2020:2022

# ---- 6. Validaciones obligatorias (detienen el script) -----------------------
stopifnot(
  length(unique(paises$LocID)) == 237,
  length(unique(agregados$LocID)) == 317,
  length(unique(mundo$LocID)) == 1,
  nrow(datos) == 555 * 151,
  all(table(datos$LocID) == 151),
  !anyDuplicated(datos[, c("LocID", "Time")]),
  nrow(paises) == 237 * 151, nrow(agregados) == 317 * 151, nrow(mundo) == 151,
  !anyNA(paises$Region), !anyNA(paises$Subregion)
)

suma_paises <- tapply(paises$TPopulation1July, paises$Time, sum)
pob_mundo <- setNames(mundo$TPopulation1July, mundo$Time)
stopifnot(dif_max(suma_paises, pob_mundo[names(suma_paises)]) < 0.1)

sig <- ave(paises$TPopulation1Jan, paises$LocID, FUN = function(x) c(x[-1], NA))
identidades <- c(
  hombres_mas_mujeres = dif_max(paises$TPopulationMale1July +
    paises$TPopulationFemale1July, paises$TPopulation1July),
  cambio_natural = dif_max(paises$Births - paises$Deaths, paises$NatChange),
  muertes_por_sexo = dif_max(paises$DeathsMale + paises$DeathsFemale, paises$Deaths),
  cambio_poblacion = dif_max(paises$PopChange,
    paises$NatChange + paises$NetMigrations),
  enero_a_enero = dif_max(paises$PopChange, sig - paises$TPopulation1Jan)
)
print(identidades)
stopifnot(identidades < 0.005)

# Suma de países por región contra el agregado publicado (2023)
p23 <- paises[paises$Time == 2023, ]
comp <- aggregate(TPopulation1July ~ Region, data = p23, FUN = sum)
pub <- agregados[agregados$Time == 2023, c("Location", "TPopulation1July")]
comp$publicado <- pub$TPopulation1July[match(comp$Region, pub$Location)]
print(comp)
stopifnot(!anyNA(comp$publicado),
          dif_max(comp$TPopulation1July, comp$publicado) < 0.1)

# ---- 7. Revisiones de coherencia (informan, no detienen) (NUEVO) -------------
# Cada condición es TRUE cuando la fila es sospechosa
fuera <- function(total, h, m) total < pmin(h, m) - 1e-6 | total > pmax(h, m) + 1e-6
reglas <- list(
  LEx_fuera_de_sexos   = fuera(paises$LEx,  paises$LExMale,  paises$LExFemale),
  LE15_fuera_de_sexos  = fuera(paises$LE15, paises$LE15Male, paises$LE15Female),
  LE60_fuera_de_sexos  = fuera(paises$LE60, paises$LE60Male, paises$LE60Female),
  LE65_fuera_de_sexos  = fuera(paises$LE65, paises$LE65Male, paises$LE65Female),
  LE_orden_15_60       = paises$LE15 <= paises$LE60,
  LE_orden_60_65       = paises$LE60 <= paises$LE65,
  LE_orden_65_80       = paises$LE65 <= paises$LE80,
  LE60_LE65_mas_de_5   = paises$LE60 - paises$LE65 > 5.001,
  Q40_mayor_que_Q60    = paises$Q0040 > paises$Q0060,
  IMR_mayor_que_Q5     = paises$IMR > paises$Q5,
  nac_adol_mayor_total = paises$Births1519 > paises$Births,
  valores_negativos    = paises$TFR < 0 | paises$Births < 0 |
    paises$Deaths < 0 | paises$TPopulation1July <= 0
)
revisiones <- data.frame(
  regla = names(reglas),
  filas = sapply(reglas, sum, na.rm = TRUE),
  paises = sapply(reglas, function(r) length(unique(paises$LocID[which(r)]))),
  row.names = NULL
)
print(revisiones)

# ---- 8. Variables derivadas (NUEVO) ------------------------------------------
razon <- function(a, b) ifelse(b > 0, a / b, NA_real_)

trad <- c("Africa" = "África", "Asia" = "Asia", "Europe" = "Europa",
          "Latin America and the Caribbean" = "América Latina y el Caribe",
          "Northern America" = "América del Norte", "Oceania" = "Oceanía")
paises$RegionES <- unname(ifelse(paises$Region %in% names(trad),
                                 trad[paises$Region], paises$Region))
motores <- c("Crece por natalidad", "Crece por migración", "Decrece")
paises$motor <- factor(
  ifelse(paises$PopChange < 0, motores[3],
         ifelse(paises$NatChange >= paises$NetMigrations, motores[1], motores[2])),
  levels = motores)

# Brechas por sexo (mujeres menos hombres, en años)
paises$brecha_sexo_LEx  <- paises$LExFemale  - paises$LExMale
paises$brecha_sexo_LE60 <- paises$LE60Female - paises$LE60Male
paises$brecha_sexo_LE65 <- paises$LE65Female - paises$LE65Male
# Sobremortalidad masculina adulta (hombres / mujeres)
paises$razon_Q1560_HM <- razon(paises$Q1560Male, paises$Q1560Female)
# Porcentaje de nacimientos de madres de 15 a 19 años
paises$pct_nac_adolescentes <- 100 * razon(paises$Births1519, paises$Births)
# Peso de la migración en el movimiento demográfico (0 = nada, 1 = todo)
paises$peso_migracion <- razon(abs(paises$CNMR),
                               abs(paises$CNMR) + abs(paises$NatChangeRT))
paises$log_poblacion  <- log(paises$TPopulation1July)
paises$bajo_reemplazo <- paises$TFR < REEMPLAZO

# Cambios en los 10 años anteriores (solo usan el pasado)
for (v in c("MedianAgePop", "LEx", "LE65", "TFR", "CNMR")) {
  paises[[paste0("d10_", v)]] <- cambio(paises[[v]], 10)
}

# ---- 9. Estructura final -----------------------------------------------------
ids <- c("LocID", "ISO3_code", "ISO2_code", "Location", "LocTypeName",
         "ParentID", "Subregion", "Region", "RegionES", "Time", "Etapa", "tipo")
reordenar <- function(x) {
  primeras <- intersect(ids, names(x))
  x[, c(primeras, setdiff(names(x), primeras))]
}
niveles_etapa <- c("Estimación", "Proyección media")
cerrar <- function(x) {
  x <- reordenar(x)
  x$Etapa <- factor(x$Etapa, levels = niveles_etapa)
  x$tipo <- factor(x$tipo)
  rownames(x) <- NULL
  x
}
paises <- cerrar(paises)
agregados <- cerrar(agregados)
mundo <- cerrar(mundo)

# ---- 10. Diccionario y faltantes (NUEVO) -------------------------------------
notas <- as.data.frame(read_csv(ruta_notas, show_col_types = FALSE))
i <- match(names(paises), notas$Indicator)
diccionario <- data.frame(
  variable = names(paises),
  origen = ifelse(names(paises) %in% nuevas, "suplemento",
             ifelse(!is.na(i), "medium",
               ifelse(names(paises) %in% c(ids, "Notes"), "identificador",
                      "derivada"))),
  tema = notas$Topic[i],
  descripcion = notas$IndicatorName[i],
  unidad = notas$Unit[i]
)
na_n <- colSums(is.na(paises))
faltantes <- data.frame(variable = names(na_n), n = unname(na_n),
                        porcentaje = round(100 * unname(na_n) / nrow(paises), 2))
faltantes <- faltantes[faltantes$n > 0, ]
print(faltantes)

# ---- 11. Guardar -------------------------------------------------------------
dir.create("datos_limpios", showWarnings = FALSE)
tablas <- list(paises = paises, agregados = agregados, mundo = mundo)
for (n in names(tablas)) {
  saveRDS(tablas[[n]], file.path("datos_limpios", paste0(n, ".rds")))
  # na = "": los faltantes quedan vacíos y "NA" (Namibia) sigue siendo texto
  write_csv(tablas[[n]], file.path("datos_limpios", paste0(n, ".csv")), na = "")
}
write_csv(diccionario, "datos_limpios/diccionario.csv", na = "")
write_csv(faltantes,   "datos_limpios/faltantes.csv",   na = "")
write_csv(revisiones,  "datos_limpios/revisiones.csv",  na = "")
cat("paises:", dim(paises), "\n")
print(list.files("datos_limpios"))
