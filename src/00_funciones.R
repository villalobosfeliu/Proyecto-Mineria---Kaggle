# ==============================================================================
# 00_funciones.R - Funciones comunes del proyecto
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# No genera datos: solo define funciones. Se carga al principio de cada script
# que las necesite con:
#   source(here::here("src", "00_funciones.R"))
#
# Contenido:
#   - SEMILLA, HILOS          parámetros comunes para que todo sea reproducible
#   - rmse()                  la métrica de la competición
#   - predictores()           columnas que pueden usarse como predictores
#   - preparar_minimo()       tratamiento mínimo de NA para modelos que no los admiten
#   - leer_folds()            folds fijos de validación cruzada (06_validacion.R)
#   - evaluar_cv()            RMSE de validación cruzada de cualquier modelo
#   - rf_baseline()           el modelo de referencia (07_baseline.R), para que
#                             todas las fases evalúen sus cambios con el mismo
#   - escribir_submission()   fichero CSV con el formato exacto de Kaggle
# ==============================================================================

library(tidyverse)
library(here)

SEMILLA <- 2026
# Número de hilos fijo: ranger solo da resultados idénticos entre ordenadores
# si se usa siempre el mismo número de hilos.
HILOS <- 4

# Métrica de la competición -----------------------------------------------------
rmse <- function(real, pred) sqrt(mean((real - pred)^2))

# Columnas que NUNCA son predictores ----------------------------------------------
# set, ID y grupo_dup son identificadores; GASTOFI_TOTAL es el objetivo.
NO_PREDICTORES <- c("set", "ID", "GASTOFI_TOTAL", "grupo_dup")

predictores <- function(datos) setdiff(names(datos), NO_PREDICTORES)

# Tratamiento mínimo de valores perdidos -----------------------------------------
# Para modelos que no admiten NA (p. ej. ranger) mientras 04_missings.R no esté
# terminado: NA de los factores -> categoría "Desconocido"; NA de GRADO_SATISF
# -> -1 (fuera de la escala 0-10, así el árbol puede separarlo).
# Se aplica a train y test JUNTOS para que tengan las mismas categorías.
preparar_minimo <- function(datos) {
  datos |>
    mutate(across(where(\(x) is.factor(x) && anyNA(x)),
                  \(x) fct_na_value_to_level(x, "Desconocido")),
           GRADO_SATISF = replace_na(GRADO_SATISF, -1))
}

# Folds de validación cruzada ------------------------------------------------------
# Creados una sola vez en 06_validacion.R y compartidos por todo el equipo.
leer_folds <- function() readRDS(here("data", "processed", "folds.rds"))

# Validación cruzada -------------------------------------------------------------
# datos_train      : filas de train con ID, GASTOFI_TOTAL y los predictores.
# ajustar_predecir : función(entreno, nuevos) que entrena un modelo con
#                    `entreno` y devuelve las predicciones (en euros) para
#                    `nuevos`.
# Devuelve (invisible) una lista con el RMSE global, el RMSE de cada fold y las
# predicciones "fuera de fold" (oof) de cada viaje, útiles para comparar
# modelos y para hacer ensembles más adelante.
evaluar_cv <- function(datos_train, ajustar_predecir, nombre = "modelo",
                       folds = leer_folds()) {
  d <- datos_train |> inner_join(folds, by = "ID")
  stopifnot(nrow(d) == nrow(datos_train))  # todos los viajes tienen fold

  oof <- map(sort(unique(d$fold)), \(k) {
    entreno <- d |> filter(fold != k) |> select(-fold)
    nuevos  <- d |> filter(fold == k) |> select(-fold)
    tibble(ID = nuevos$ID, fold = k, real = nuevos$GASTOFI_TOTAL,
           pred = ajustar_predecir(entreno, nuevos))
  }) |>
    list_rbind()

  por_fold <- oof |> group_by(fold) |> summarise(rmse = rmse(real, pred))
  resultado <- list(
    nombre   = nombre,
    rmse     = rmse(oof$real, oof$pred),
    rmse_sd  = sd(por_fold$rmse),
    por_fold = por_fold,
    oof      = oof
  )
  cat(sprintf("%-30s RMSE CV = %7.2f  (sd entre folds %5.2f; folds: %s)\n",
              nombre, resultado$rmse, resultado$rmse_sd,
              paste(round(por_fold$rmse), collapse = ", ")))
  invisible(resultado)
}

# Modelo de referencia (baseline) ------------------------------------------------
# Random Forest con 500 árboles y parámetros por defecto (ver 07_baseline.R).
# Cada fase (outliers, imputación, variables nuevas) compara sus alternativas
# con este mismo modelo: evaluar_cv(train, rf_baseline, "nombre").
# Requiere datos sin NA (usar antes preparar_minimo()).
rf_baseline <- function(entreno, nuevos) {
  vars <- predictores(entreno)
  m <- ranger::ranger(x = entreno[vars], y = entreno$GASTOFI_TOTAL,
                      num.trees = 500, respect.unordered.factors = "order",
                      seed = SEMILLA, num.threads = HILOS, verbose = FALSE)
  predict(m, nuevos[vars], num.threads = HILOS)$predictions
}

# Fichero para Kaggle ------------------------------------------------------------
# Comprueba el formato antes de escribir: una fila por cada ID de test, sin NA
# y sin gastos negativos. Guarda submissions/AAAA-MM-DD_<nombre>.csv
escribir_submission <- function(ids, pred, nombre) {
  test_ids <- read_csv(here("data", "raw", "test.csv"), col_select = "ID",
                       show_col_types = FALSE)$ID
  stopifnot(
    length(ids) == length(test_ids),
    setequal(ids, test_ids),
    !anyNA(pred),
    all(pred >= 0)
  )
  ruta <- here("submissions", paste0(Sys.Date(), "_", nombre, ".csv"))
  # Mismo orden que test.csv y punto como separador decimal
  tibble(ID = ids, GASTOFI_TOTAL = round(pred, 2)) |>
    slice(match(test_ids, ids)) |>
    write_csv(ruta)
  cat("Submission guardada en:", ruta, "\n")
  invisible(ruta)
}
