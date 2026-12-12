# ==============================================================================
# 13_distancia.R - Distancia en km entre la residencia y el destino
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, folds.rds
# Salida:  data/processed/13_resultados.rds
#
# En 12_variables_xgb.R, la variable nueva que más aporta al XGBoost es MISMA_CCAA
# (si el destino es la propia comunidad: quitarla sube el RMSE 7,7 €), que en el
# fondo es una medida tosca de distancia. Aquí se prueba la distancia en km:
#   - Origen: la comunidad de residencia (es todo lo que da la encuesta), situada en
#     su principal centro de población.
#   - Destino: la capital de la provincia de destino en los viajes por España; en
#     los viajes al extranjero, un punto representativo de cada zona (París para el
#     resto de Europa, Marrakech para África, el Caribe para América y la India para
#     el resto del mundo). En el extranjero es una aproximación gruesa, pero la zona
#     ya la conoce el modelo por PAISDEST: lo nuevo está sobre todo en los viajes por
#     España.
#   - Distancia de círculo máximo (fórmula del haversine).
# Evaluación: con la variable nueva, el RMSE puede moverse unos 2 € solo porque
# cambia el sorteo de columnas de cada árbol (12_variables_xgb.R). Por eso se
# compara con y sin la distancia con tres semillas, y se adopta si la mejora media
# supera 1 € y se repite en al menos dos de las tres.
#
# Tiempo de ejecución: unos 15 minutos.
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(xgboost)

folds <- leer_folds()
dir_cache <- here("data", "processed", "cache_xgb")
PARAMS <- list(objective = "reg:tweedie", tweedie_variance_power = 1.2, eta = 0.02, max_depth = 6,
               min_child_weight = 1, subsample = 0.8, colsample_bytree = 0.6, tree_method = "hist")
RONDAS <- seq(100, 2500, 100)

matriz_na <- function(datos, vars) {
  vars <- vars[sapply(datos[vars], \(v) length(unique(na.omit(v))) > 1)]
  fac  <- names(Filter(is.factor, datos[vars]))
  op <- options(na.action = "na.pass"); on.exit(options(op))
  X <- Matrix::sparse.model.matrix(~ . - 1, data = datos[vars],
                                   contrasts.arg = lapply(datos[fac], contrasts, contrasts = FALSE))
  stopifnot(nrow(X) == nrow(datos))
  X
}
cv_datos <- function(nombre, datos, vars, semilla = SEMILLA) {
  tr <- datos |> filter(set == "train")
  X  <- matriz_na(tr, vars)
  y  <- tr$GASTOFI_TOTAL
  fold <- folds$fold[match(tr$ID, folds$ID)]
  p <- c(PARAMS, list(monotone_constraints = as.integer(colnames(X) %in% c("NPERNOC", "LOG_NPERNOC"))))
  clave <- list(colnames(X), dim(X), sum(y), sum(X, na.rm = TRUE), p, RONDAS)
  if (semilla != SEMILLA) clave <- c(clave, semilla)  # la semilla de siempre reutiliza la caché de 12
  fich <- file.path(dir_cache, paste0("prep_", rlang::hash(clave), ".rds"))
  if (file.exists(fich)) {
    res <- readRDS(fich)
  } else {
    pred <- matrix(NA_real_, length(y), length(RONDAS))
    for (k in 1:5) {
      en <- fold != k
      set.seed(semilla)
      m <- xgb.train(params = c(p, nthread = HILOS), data = xgb.DMatrix(X[en, ], label = y[en]),
                     nrounds = max(RONDAS), verbose = 0)
      for (j in seq_along(RONDAS)) pred[!en, j] <- predict(m, xgb.DMatrix(X[!en, ]), iterationrange = c(1, RONDAS[j]))
    }
    curva <- apply(pred, 2, \(q) rmse(y, q))
    b <- which.min(curva)
    res <- list(rmse = curva[b], rondas = RONDAS[b], oof = pred[, b], id = tr$ID,
                por_fold = sapply(1:5, \(k) rmse(y[fold == k], pred[fold == k, b])), n_vars = length(vars))
    saveRDS(res, fich)
  }
  cat(sprintf("%-40s semilla %4d: RMSE CV = %7.2f con %4d rondas\n", nombre, semilla, res$rmse, res$rondas))
  res
}

# 1. La distancia: distancia_km() en 00_funciones.R (las coordenadas están allí) --------------
d <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
d$DIST_KM <- distancia_km(d)   # si 05c_distancia.R ya la añadió, se recalcula igual
cat("Viajes sin distancia (origen o destino desconocidos):", sum(is.na(d$DIST_KM)), "\n")
print(d |> filter(set == "train") |> group_by(extranjero = PAISDEST != "España") |>
        summarise(viajes = n(), km_mediana = median(DIST_KM, na.rm = TRUE), km_p90 = quantile(DIST_KM, .9, na.rm = TRUE),
                  cor_gasto = cor(DIST_KM, GASTOFI_TOTAL, use = "complete.obs")))

# 2. Con y sin la distancia, con tres semillas ------------------------------------------------
semillas <- c(SEMILLA, 11, 22)
base_vars <- setdiff(predictores(d), "DIST_KM")
sin_dist <- map(semillas, \(s) cv_datos("Proceso actual", d, base_vars, s))
con_dist <- map(semillas, \(s) cv_datos("Proceso actual + DIST_KM", d, c(base_vars, "DIST_KM"), s))
tabla <- tibble(semilla = semillas, sin = map_dbl(sin_dist, "rmse"), con = map_dbl(con_dist, "rmse")) |>
  mutate(mejora = sin - con)
tabla
adoptar <- mean(tabla$mejora) > 1 && sum(tabla$mejora > 0) >= 2
cat(sprintf("Mejora media: %.2f €; mejora en %d de 3 semillas; se adopta: %s\n",
            mean(tabla$mejora), sum(tabla$mejora > 0), adoptar))

saveRDS(list(tabla = tabla, adoptar = adoptar, provincias = COORD_PROVINCIAS, residencias = COORD_RESIDENCIAS,
             extranjero = COORD_EXTRANJERO, dist = tibble(ID = d$ID, DIST_KM = d$DIST_KM)),
        here("data", "processed", "13_resultados.rds"))
