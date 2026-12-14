# ==============================================================================
# 15_curva_modelo_final.R - Curva de aprendizaje del modelo ganador
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, folds.rds; configuración XGB_TWEEDIE
#          (00_funciones.R)
# Salida:  data/processed/15_resultados.rds
#
# Error en train y en validación cruzada (test interno) del XGBoost ganador según el
# número de árboles. Cada fold se entrena con los otros cuatro hasta 3.000 rondas, con
# la misma semilla y la misma restricción de monotonía que el ajuste
# (08_modelo_xgb.R), y se mide el RMSE cada 100 rondas en los viajes con los que se
# entrena (train) y en los del fold (test interno). Sirve para ver cómo se eligió el
# número de árboles y para comprobar el sobreajuste: con más árboles, el error en
# train sigue bajando, pero el de validación cruzada deja de hacerlo. Sin la corrección
# del sesgo (un factor que se aplica después).
#
# Tiempo de ejecución: unos 3 minutos.
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(xgboost)

d  <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
tr <- d |> filter(set == "train")
y  <- tr$GASTOFI_TOTAL
fold <- leer_folds()$fold[match(tr$ID, leer_folds()$ID)]
stopifnot(!anyNA(fold))

cfg    <- XGB_TWEEDIE
params <- cfg[!names(cfg) %in% c("nrounds", "calibracion", "monotonas")]
X <- matriz_xgb(tr)
params$monotone_constraints <- as.integer(colnames(X) %in% cfg$monotonas)
rondas <- seq(100, 3000, 100)

pred_cv <- matrix(NA_real_, length(y), length(rondas))   # predicciones fuera de fold
rmse_tr <- matrix(NA_real_, 5, length(rondas))           # error de cada modelo en sus viajes de train
for (k in 1:5) {
  en <- fold != k
  set.seed(SEMILLA)
  m <- xgb.train(params = c(params, nthread = HILOS), data = xgb.DMatrix(X[en, ], label = y[en]),
                 nrounds = max(rondas), verbose = 0)
  d_tr <- xgb.DMatrix(X[en, ]); d_te <- xgb.DMatrix(X[!en, ])
  for (j in seq_along(rondas)) {
    pred_cv[!en, j] <- predict(m, d_te, iterationrange = c(1, rondas[j]))
    rmse_tr[k, j]   <- rmse(y[en], predict(m, d_tr, iterationrange = c(1, rondas[j])))
  }
}

curva <- tibble(rondas = rondas,
                rmse_train = colMeans(rmse_tr),                  # media de los 5 modelos
                rmse_cv = apply(pred_cv, 2, \(p) rmse(y, p)))     # como en el resto del proyecto
curva
minimo <- curva$rondas[which.min(curva$rmse_cv)]
cat("Mínimo de la validación cruzada:", minimo, "rondas (configuración:", cfg$nrounds, ")\n")

saveRDS(list(curva = curva, minimo = minimo, nrounds = cfg$nrounds),
        here("data", "processed", "15_resultados.rds"))
