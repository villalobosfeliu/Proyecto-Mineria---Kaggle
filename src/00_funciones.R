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
#   - kpis()                  ME, RMSE, MAE, MPE, MAPE y R² (accuracy() del laboratorio)
#   - predictores()           columnas que pueden usarse como predictores
#   - preparar_minimo()       tratamiento mínimo de NA para modelos que no los admiten
#   - leer_folds()            folds fijos de validación cruzada (06_validacion.R)
#   - evaluar_cv()            RMSE de validación cruzada de cualquier modelo
#   - rf_baseline()           el modelo de referencia (07_baseline.R), con el que
#                             el preprocesado evalúa sus cambios
#   - rf_ajustado()           el mismo random forest con los hiperparámetros
#                             elegidos por CV (08_modelo_rf.R), para la fase de
#                             features y modelos
#   - matriz_xgb()            datos -> matriz numérica (one-hot) para XGBoost
#   - xgb_modelo()            XGBoost con una configuración; xgb_ajustado() (Tweedie,
#                             el modelo final) y xgb_cuadratico()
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

# KPIs de regresión del laboratorio ------------------------------------------------
# Misma definición que la función accuracy() del script RF.R de la asignatura:
# error medio (ME, el sesgo), RMSE, error absoluto medio (MAE), error porcentual
# medio (MPE) y absoluto (MAPE), y R². Los porcentajes se calculan sobre el gasto
# real de cada viaje, así que los dominan los viajes baratos (50 € de error son un
# 300 % en un viaje de 15 €); el RMSE, en cambio, lo dominan los caros. Por eso se
# leen juntos y no sustituyen al RMSE, que es la métrica de la competición.
kpis <- function(real, pred, tol = sqrt(.Machine$double.eps)) {
  err  <- real - pred
  perr <- 100 * err / pmax(real, tol)
  c(me = mean(err), rmse = sqrt(mean(err^2)), mae = mean(abs(err)), mpe = mean(perr),
    mape = mean(abs(perr)), r2 = 1 - sum(err^2) / sum((real - mean(real))^2))
}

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
# Las fases de preprocesado (outliers, imputación) comparan sus alternativas
# con este mismo modelo: evaluar_cv(train, rf_baseline, "nombre").
# Requiere datos sin NA (usar antes preparar_minimo()).
# Los hiperparámetros se pueden cambiar (los usa 08_modelo_rf.R para ajustarlos);
# NULL = valor por defecto de ranger (mtry = sqrt(p), min.node.size = 5).
rf_baseline <- function(entreno, nuevos, mtry = NULL, min.node.size = NULL,
                        num.trees = 500) {
  vars <- predictores(entreno)
  m <- ranger::ranger(x = entreno[vars], y = entreno$GASTOFI_TOTAL,
                      num.trees = num.trees, mtry = mtry, min.node.size = min.node.size,
                      respect.unordered.factors = "order",
                      seed = SEMILLA, num.threads = HILOS, verbose = FALSE)
  predict(m, nuevos[vars], num.threads = HILOS)$predictions
}

# Random forest ajustado (08_modelo_rf.R) ------------------------------------------
# Mismo modelo con los hiperparámetros elegidos por validación cruzada. A partir
# de la fase de modelos es el que se usa para evaluar cualquier cambio (variables
# nuevas, etc.): con mtry = 9 el baseline "premiaba" copias de NPERNOC solo porque
# aumentaban la probabilidad de que las noches entraran en cada corte.
RF_AJUSTADO <- list(mtry = 60, min.node.size = 1, num.trees = 500)  # ver 08_modelo_rf.R
rf_ajustado <- function(entreno, nuevos) {
  rf_baseline(entreno, nuevos, mtry = RF_AJUSTADO$mtry,
              min.node.size = RF_AJUSTADO$min.node.size, num.trees = RF_AJUSTADO$num.trees)
}

# XGBoost (08_modelo_xgb.R) ----------------------------------------------------------
# XGBoost necesita una matriz numérica: cada factor se convierte en columnas 0/1
# (one-hot), una por nivel. Como los factores conservan todos sus niveles, train,
# test y cada fold producen exactamente las mismas columnas.
matriz_xgb <- function(datos) {
  vars <- predictores(datos)
  factores <- names(Filter(is.factor, datos[vars]))
  X <- Matrix::sparse.model.matrix(
    ~ . - 1, data = datos[vars],
    contrasts.arg = lapply(datos[factores], contrasts, contrasts = FALSE)
  )
  stopifnot(nrow(X) == nrow(datos))  # model.matrix no debe descartar filas con NA
  X
}

# Las dos versiones de XGBoost ajustadas por validación cruzada en 08_modelo_xgb.R:
# - XGB_TWEEDIE: la mejor en validación cruzada (xgb_ajustado). Pérdida Tweedie,
#   con restricción de monotonía en las noches ("monotonas": a igualdad del resto,
#   más noches no pueden dar menos gasto; 163,5 -> 159,9 en CV), complejidad y
#   aleatorización reajustadas con la restricción puesta (hojas sin mínimo, 60 %
#   de las variables por árbol; -> 157,5) y corrección del sesgo ("calibracion":
#   gasto medio / predicción media, estimado con las predicciones fuera de fold;
#   sin ella predice 7,7 € por debajo): 156,8 en CV. Del material de clase se
#   probaron además gamma, lambda y alpha (etapa 4a'': -0,1 €, no se adopta) y la
#   plantilla robusta log(1 + gasto) + pseudo-Huber (4c: 173-189 €, peor).
# - XGB_CUADRATICO: optimiza la métrica tal cual y no tiene sesgo (166,9 en CV).
#   En la pública de Kaggle, la Tweedie final saca 190,8 € (la mejor del equipo) y el
#   random forest 199,7 €; con ~755 viajes, diferencias así caben en el ruido.
XGB_TWEEDIE <- list(objective = "reg:tweedie", tweedie_variance_power = 1.2, eta = 0.02,
                    max_depth = 6, min_child_weight = 1, subsample = 0.8,
                    colsample_bytree = 0.6, tree_method = "hist", nrounds = 1200,
                    monotonas = c("NPERNOC", "LOG_NPERNOC"), calibracion = 1.0153)
XGB_CUADRATICO <- list(objective = "reg:squarederror", eta = 0.02,
                       max_depth = 4, min_child_weight = 1, subsample = 0.8,
                       colsample_bytree = 0.6, tree_method = "hist", nrounds = 3800)

# Entrena el XGBoost de una configuración con todos los viajes de `entreno`
xgb_entrenar <- function(config, entreno) {
  params <- config[!names(config) %in% c("nrounds", "calibracion", "monotonas")]
  X <- matriz_xgb(entreno)
  # Restricción de monotonía: la predicción no puede bajar al aumentar estas variables
  if (length(config$monotonas)) {
    params$monotone_constraints <- as.integer(colnames(X) %in% config$monotonas)
  }
  set.seed(SEMILLA)  # subsample y colsample usan el generador aleatorio de R
  xgboost::xgb.train(
    params = c(params, nthread = HILOS),
    data = xgboost::xgb.DMatrix(X, label = entreno$GASTOFI_TOTAL),
    nrounds = config$nrounds, verbose = 0
  )
}
# Predicción (en euros, con la corrección del sesgo si la configuración la tiene)
xgb_predecir <- function(m, config, nuevos) {
  pred <- pmax(predict(m, xgboost::xgb.DMatrix(matriz_xgb(nuevos))), 0)  # nunca gasto negativo
  pred * (config$calibracion %||% 1)
}
# Devuelve una función(entreno, nuevos) para evaluar_cv() con la configuración dada
xgb_modelo <- function(config) {
  function(entreno, nuevos) xgb_predecir(xgb_entrenar(config, entreno), config, nuevos)
}
xgb_ajustado   <- xgb_modelo(XGB_TWEEDIE)
xgb_cuadratico <- xgb_modelo(XGB_CUADRATICO)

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
