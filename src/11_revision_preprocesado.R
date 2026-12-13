# ==============================================================================
# 11_revision_preprocesado.R - ¿Cuánto aporta cada paso del preprocesado al XGBoost?
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/raw/train.csv y test.csv, data/processed/03_datos.rds, 04_datos.rds,
#          05_datos.rds, folds.rds
# Salida:  data/processed/11_resultados.rds
#
# Las decisiones del preprocesado (limpieza, imputación, variables nuevas) se
# tomaron en su momento con el random forest de referencia. Aquí se revisan con el
# modelo final: el mismo XGBoost (los hiperparámetros del modelo final, con la
# restricción de monotonía en las noches, sin la corrección del sesgo) se entrena
# con los datos en cada etapa del proceso y con algunas variantes, y se compara su
# RMSE de validación cruzada con los mismos folds. Las rondas se eligen por CV en
# cada caso (hasta 2.500).
#   Etapas: datos crudos de Kaggle -> limpieza (02-03, con los NA sin imputar)
#           -> imputación (04) -> variables nuevas (05) = proceso actual.
#   Variantes del proceso actual: sin imputar (los NA que imputó missForest vuelven
#   a ser NA y XGBoost los gestiona solo); sin las variables que se conocen después
#   del viaje (satisfacción y fidelidad); solo con las K variables más importantes.
# Los hiperparámetros se ajustaron con los datos del proceso actual, lo que le da
# una pequeña ventaja; las diferencias grandes no se explican por eso.
#
# Tiempo de ejecución: unos 30 minutos (con caché en data/processed/cache_xgb).
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(xgboost)

folds <- leer_folds()
dir_cache <- here("data", "processed", "cache_xgb")

PARAMS <- list(objective = "reg:tweedie", tweedie_variance_power = 1.2, eta = 0.02, max_depth = 6,
               min_child_weight = 1, subsample = 0.8, colsample_bytree = 0.6, tree_method = "hist")
RONDAS <- seq(100, 2500, 100)

# Matriz para XGBoost que conserva los NA (XGBoost aprende a dónde enviarlos en cada corte)
matriz_na <- function(datos, vars) {
  vars <- vars[sapply(datos[vars], \(v) length(unique(na.omit(v))) > 1)]  # fuera las constantes
  fac  <- names(Filter(is.factor, datos[vars]))
  op <- options(na.action = "na.pass"); on.exit(options(op))
  X <- Matrix::sparse.model.matrix(~ . - 1, data = datos[vars],
                                   contrasts.arg = lapply(datos[fac], contrasts, contrasts = FALSE))
  stopifnot(nrow(X) == nrow(datos))
  X
}

# Validación cruzada del XGBoost con unos datos (con caché)
cv_datos <- function(nombre, datos, vars) {
  tr <- datos |> filter(set == "train")
  X  <- matriz_na(tr, vars)
  y  <- tr$GASTOFI_TOTAL
  fold <- folds$fold[match(tr$ID, folds$ID)]
  stopifnot(!anyNA(fold))
  p <- c(PARAMS, list(monotone_constraints = as.integer(colnames(X) %in% c("NPERNOC", "LOG_NPERNOC"))))
  fich <- file.path(dir_cache, paste0("prep_", rlang::hash(list(nombre, colnames(X), dim(X), sum(y), p, RONDAS)), ".rds"))
  if (file.exists(fich)) {
    res <- readRDS(fich)
  } else {
    pred <- matrix(NA_real_, length(y), length(RONDAS))
    for (k in 1:5) {
      en <- fold != k
      set.seed(SEMILLA)
      m <- xgb.train(params = c(p, nthread = HILOS), data = xgb.DMatrix(X[en, ], label = y[en]),
                     nrounds = max(RONDAS), verbose = 0)
      for (j in seq_along(RONDAS)) pred[!en, j] <- predict(m, xgb.DMatrix(X[!en, ]), iterationrange = c(1, RONDAS[j]))
    }
    curva <- apply(pred, 2, \(q) rmse(y, q))
    b <- which.min(curva)
    res <- list(rmse = curva[b], rondas = RONDAS[b], oof = pred[, b], id = tr$ID, fold = fold,
                por_fold = sapply(1:5, \(k) rmse(y[fold == k], pred[fold == k, b])), n_vars = length(vars))
    saveRDS(res, fich)
  }
  cat(sprintf("%-58s RMSE CV = %7.2f con %4d rondas (%d variables)\n", nombre, res$rmse, res$rondas, res$n_vars))
  res
}

# 1. Etapas del proceso -------------------------------------------------------------------
# Datos crudos: lo mínimo para que XGBoost los lea (texto -> categorías; NA como categoría)
crudo <- bind_rows(read_csv(here("data", "raw", "train.csv"), show_col_types = FALSE) |> mutate(set = "train"),
                   read_csv(here("data", "raw", "test.csv"), show_col_types = FALSE) |> mutate(set = "test"))
crudo <- crudo |> mutate(across(where(is.character) & !any_of(c("ID", "set")), \(x) factor(replace_na(x, "NA"))))
d03 <- readRDS(here("data", "processed", "03_datos.rds"))
d04 <- readRDS(here("data", "processed", "04_datos.rds")) |> preparar_minimo()
d05 <- readRDS(here("data", "processed", "05_datos.rds")) |> select(-any_of("DIST_KM")) |> preparar_minimo()  # antes de añadir la distancia (05c)

etapas <- list(
  "1. Datos crudos de Kaggle"                         = cv_datos("crudo", crudo, predictores(crudo)),
  "2. Limpieza (sin imputar: XGBoost gestiona los NA)" = cv_datos("limpieza", d03, predictores(d03)),
  "3. Limpieza + imputación (missForest)"              = cv_datos("imputacion", d04, predictores(d04)),
  "4. Limpieza + imputación + variables nuevas (actual)" = cv_datos("actual", d05, predictores(d05))
)

# 2. Variantes del proceso actual ------------------------------------------------------------
# 2a. Sin imputar: los valores que imputó missForest vuelven a ser NA (también en las
# variables derivadas de las actividades)
d05_na <- readRDS(here("data", "processed", "05_datos.rds")) |> select(-any_of("DIST_KM"))
d03i   <- d03[match(d05_na$ID, d03$ID), ]
for (v in intersect(names(d03i), predictores(d05_na))) {
  imputado <- is.na(d03i[[v]]) & !is.na(d05_na[[v]])
  if (any(imputado)) d05_na[[v]][imputado] <- NA
}
d05_na$N_ACTIVIDADES[d05_na$NA_ACTIVIDADES == "Sí"] <- NA

# 2b. Sin las variables que solo se conocen después del viaje
post_viaje <- c("GRADO_SATISF", "GRADO_SATISF_APLICA", "FIDELIDAD_DEST")

# 2c. Solo las K variables con más ganancia en el XGBoost final de entonces, sin la
#     distancia: la misma configuración (PARAMS, con la restricción en las noches y
#     1.200 rondas) entrenada con todo train, como en 08_modelo_xgb.R
imp_sin_dist <- local({
  tr   <- d05 |> filter(set == "train")
  vars <- predictores(d05)
  X    <- matriz_xgb(tr)
  p    <- c(PARAMS, list(monotone_constraints = as.integer(colnames(X) %in% c("NPERNOC", "LOG_NPERNOC"))))
  set.seed(SEMILLA)
  m <- xgb.train(params = c(p, nthread = HILOS), data = xgb.DMatrix(X, label = tr$GASTOFI_TOTAL),
                 nrounds = 1200, verbose = 0)
  xgb.importance(model = m) |> as_tibble() |>
    mutate(variable = map_chr(Feature, \(f) vars[startsWith(f, vars)][which.max(nchar(vars[startsWith(f, vars)]))])) |>
    group_by(variable) |> summarise(ganancia = sum(Gain)) |> arrange(desc(ganancia))
})
orden_imp <- imp_sin_dist$variable

variantes <- list(
  "Actual sin imputar (NA nativos)"              = cv_datos("actual_sin_imputar", d05_na, predictores(d05_na)),
  "Actual sin satisfacción ni fidelidad"         = cv_datos("sin_post_viaje", d05, setdiff(predictores(d05), post_viaje)),
  "Actual con las 25 variables más importantes"  = cv_datos("top25", d05, head(orden_imp, 25)),
  "Actual con las 40 variables más importantes"  = cv_datos("top40", d05, head(orden_imp, 40))
)

tabla <- c(etapas, variantes) |>
  imap(\(r, n) tibble(version = n, rmse_cv = r$rmse, rondas = r$rondas, n_vars = r$n_vars,
                      por_fold = list(r$por_fold))) |>
  list_rbind() |>
  mutate(dif_actual = rmse_cv - etapas[[4]]$rmse,
         folds_mejora = map_int(por_fold, \(p) sum(p < etapas[[4]]$por_fold)))
tabla |> select(-por_fold)

saveRDS(list(tabla = tabla, params = PARAMS, post_viaje = post_viaje,
             oof = map(c(etapas, variantes), \(r) tibble(ID = r$id, pred = r$oof))),
        here("data", "processed", "11_resultados.rds"))
