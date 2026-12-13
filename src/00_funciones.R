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

# Variables que solo se conocen después del viaje (lo señaló el profesor): fuera del
# modelo final y de los envíos finales (14_sin_satisfaccion.R). GRADO_SATISF_APLICA
# solo marca en qué viajes se pregunta la satisfacción (depende del motivo del viaje).
VARS_POST_VIAJE <- c("GRADO_SATISF", "GRADO_SATISF_APLICA")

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
# Con los datos actuales, que incluyen la distancia en km (05c_distancia.R):
# - XGB_TWEEDIE: la mejor en validación cruzada (xgb_ajustado). Pérdida Tweedie,
#   con restricción de monotonía en las noches ("monotonas": a igualdad del resto,
#   más noches no pueden dar menos gasto; 158,4 -> 157,2 en CV), complejidad y
#   aleatorización reajustadas con la restricción puesta (profundidad 6, hojas sin
#   mínimo, 60 % de variables y de viajes por árbol; -> 155,6) y corrección del
#   sesgo ("calibracion": gasto medio / predicción media, estimado con las
#   predicciones fuera de fold; sin ella predice 7,4 € por debajo): 154,9 en CV.
#   Del material de clase se probaron además gamma, lambda y alpha (etapa 4a'':
#   -0,3 €, no se adopta) y la plantilla robusta log(1 + gasto) + pseudo-Huber
#   (4c: 162-184 €, peor).
# - XGB_CUADRATICO: optimiza la métrica tal cual y no tiene sesgo (161,7 en CV; con
#   él, la tasa de aprendizaje 0,01 sí mejora más de 1 € a la de 0,02).
# Las versiones enviadas a Kaggle antes de la distancia están en submissions/registro.md.
XGB_TWEEDIE <- list(objective = "reg:tweedie", tweedie_variance_power = 1.2, eta = 0.02,
                    max_depth = 6, min_child_weight = 1, subsample = 0.6,
                    colsample_bytree = 0.6, tree_method = "hist", nrounds = 1100,
                    monotonas = c("NPERNOC", "LOG_NPERNOC"), calibracion = 1.0147)
XGB_CUADRATICO <- list(objective = "reg:squarederror", eta = 0.01,
                       max_depth = 4, min_child_weight = 1, subsample = 0.6,
                       colsample_bytree = 0.3, tree_method = "hist", nrounds = 6100)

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

# El modelo final que se entrega: la configuración de XGB_TWEEDIE sin las variables
# posteriores al viaje (VARS_POST_VIAJE), con el número de árboles y la corrección del
# sesgo elegidos sin ellas (14_sin_satisfaccion.R; quitarlas cuesta 0,6 € de media con
# cuatro semillas). xgb_final() las quita de los datos que recibe.
XGB_FINAL <- modifyList(XGB_TWEEDIE, list(nrounds = 1100, calibracion = 1.0153))
xgb_final <- function(entreno, nuevos) {
  xgb_modelo(XGB_FINAL)(entreno |> select(-any_of(VARS_POST_VIAJE)),
                        nuevos |> select(-any_of(VARS_POST_VIAJE)))
}

# Importancia por ganancia (cuánto reduce el error cada variable) de un XGBoost,
# agregando las columnas one-hot de cada factor en su variable original (`vars`)
importancia_xgb <- function(m, vars) {
  xgboost::xgb.importance(model = m) |> as_tibble() |>
    mutate(variable = map_chr(Feature, \(f) vars[startsWith(f, vars)][which.max(nchar(vars[startsWith(f, vars)]))])) |>
    group_by(variable) |> summarise(ganancia = sum(Gain)) |> arrange(desc(ganancia))
}

# Distancia en km entre la residencia y el destino (05c_distancia.R, 13_distancia.R) --
# Origen: el principal centro de población de la comunidad de residencia (la
# encuesta no da la provincia). Destino: la capital de la provincia de destino en
# los viajes por España; en el extranjero, un punto representativo de cada zona
# (aproximación gruesa: la zona ya la conoce el modelo por PAISDEST). Distancia de
# círculo máximo (fórmula del haversine).
COORD_PROVINCIAS <- tibble::tribble(
  ~lugar, ~lat, ~lon,
  "Álava", 42.85, -2.67, "Albacete", 38.99, -1.86, "Alicante/Alacant", 38.35, -0.48, "Almería", 36.84, -2.46,
  "Asturias", 43.36, -5.85, "Ávila", 40.66, -4.70, "Badajoz", 38.88, -6.97, "Balears (Illes)", 39.57, 2.65,
  "Barcelona", 41.39, 2.17, "Burgos", 42.34, -3.70, "Cáceres", 39.47, -6.37, "Cádiz", 36.53, -6.29,
  "Cantabria", 43.46, -3.80, "Castellón/Castelló", 39.99, -0.05, "Ceuta", 35.89, -5.32, "Ciudad Real", 38.99, -3.93,
  "Córdoba", 37.89, -4.78, "Coruña (A)", 43.36, -8.41, "Cuenca", 40.07, -2.14, "Girona", 41.98, 2.82,
  "Granada", 37.18, -3.60, "Guadalajara", 40.63, -3.17, "Guipúzcoa", 43.32, -1.98, "Huelva", 37.26, -6.94,
  "Huesca", 42.14, -0.41, "Jaén", 37.77, -3.79, "León", 42.60, -5.57, "Lleida", 41.62, 0.62,
  "Lugo", 43.01, -7.56, "Madrid", 40.42, -3.70, "Málaga", 36.72, -4.42, "Melilla", 35.29, -2.94,
  "Murcia", 37.99, -1.13, "Navarra", 42.81, -1.64, "Ourense", 42.34, -7.86, "Palencia", 42.01, -4.53,
  "Palmas (Las)", 28.12, -15.43, "Pontevedra", 42.43, -8.64, "Rioja (La)", 42.47, -2.45, "Salamanca", 40.97, -5.66,
  "Santa Cruz de Tenerife", 28.46, -16.25, "Segovia", 40.95, -4.12, "Sevilla", 37.39, -5.98, "Soria", 41.76, -2.47,
  "Tarragona", 41.12, 1.25, "Teruel", 40.34, -1.11, "Toledo", 39.86, -4.02, "Valencia/València", 39.47, -0.38,
  "Valladolid", 41.65, -4.72, "Vizcaya", 43.26, -2.93, "Zamora", 41.50, -5.75, "Zaragoza", 41.65, -0.88
)
COORD_RESIDENCIAS <- tibble::tribble(
  ~lugar, ~lat, ~lon,
  "Andalucía", 37.30, -4.90, "Aragón", 41.65, -0.88, "Asturias, Principado de", 43.36, -5.85,
  "Balears, Illes", 39.57, 2.65, "Canarias", 28.30, -15.80, "Cantabria", 43.46, -3.80,
  "Castilla - La Mancha", 39.50, -3.00, "Castilla y León", 41.65, -4.72, "Cataluña", 41.39, 2.17,
  "Ceuta", 35.89, -5.32, "Comunitat Valenciana", 39.47, -0.38, "Extremadura", 39.00, -6.30,
  "Galicia", 42.70, -8.20, "Madrid, Comunidad de", 40.42, -3.70, "Melilla", 35.29, -2.94,
  "Murcia, Región de", 37.99, -1.13, "Navarra, Comunidad Foral de", 42.81, -1.64, "País Vasco", 43.26, -2.93,
  "Rioja, La", 42.47, -2.45
)
COORD_EXTRANJERO <- tibble::tribble(
  ~lugar, ~lat, ~lon,
  "Resto de Europa", 48.86, 2.35, "África", 31.63, -8.00, "América", 20.00, -75.00, "Resto del mundo", 25.00, 75.00
)
distancia_km <- function(datos) {
  hav <- function(lat1, lon1, lat2, lon2) {
    a <- sin((lat2 - lat1) * pi / 360)^2 + cos(lat1 * pi / 180) * cos(lat2 * pi / 180) * sin((lon2 - lon1) * pi / 360)^2
    2 * 6371 * asin(sqrt(a))
  }
  o <- COORD_RESIDENCIAS[match(as.character(datos$CCAA_RESIDENCIA), COORD_RESIDENCIAS$lugar), ]
  esp <- datos$PAISDEST == "España"
  p <- COORD_PROVINCIAS[match(as.character(datos$PROVDEST), COORD_PROVINCIAS$lugar), ]
  e <- COORD_EXTRANJERO[match(as.character(datos$PAISDEST), COORD_EXTRANJERO$lugar), ]
  hav(o$lat, o$lon, ifelse(esp, p$lat, e$lat), ifelse(esp, p$lon, e$lon))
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
