# ==============================================================================
# 14_sin_satisfaccion.R - Cuánto depende el modelo final de la satisfacción
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, folds.rds, 08x_resultados.rds
# Salida:  data/processed/14_resultados.rds
#          submissions/AAAA-MM-DD_xgb_final_sin_satisf.csv (preparado, no enviado)
#
# GRADO_SATISF (la satisfacción con el viaje, de 0 a 10) se pregunta al terminar el
# viaje: en el momento de predecir el gasto no se conoce, así que no tiene sentido
# lógico como predictor. El profesor permite mantenerla porque mejora la predicción
# (el test también la tiene), con la condición de señalarlo. El modelo final la
# mantiene; este script mide cuánto depende de ella, quitándola junto con
# GRADO_SATISF_APLICA, que solo marca en qué viajes se hace esa pregunta
# (VARS_POST_VIAJE en 00_funciones.R). Los hiperparámetros son los del ajuste
# (08_modelo_xgb.R) y solo el número de rondas se vuelve a elegir con la validación
# cruzada.
#   1. Coste: el XGBoost final con y sin ellas, con la semilla de siempre y otras
#      tres (como en 08c: corrección del sesgo con el factor de los otros folds).
#   2. Predicciones fuera de fold y de test sin ellas del XGBoost final, el
#      XGBoost de error cuadrático y el random forest ajustado, con la misma
#      estructura que 08x_resultados.rds, para el SuperLearner sin ellas
#      (Rscript src/10_superlearner.R sin_satisf).
#   3. Fichero de envío del XGBoost final sin ellas, por si hubiera que usar el
#      modelo sin la satisfacción (no se envía).
#
# Tiempo de ejecución: unos 20 minutos.
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(xgboost)

d  <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
xg <- readRDS(here("data", "processed", "08x_resultados.rds"))
tr <- d |> filter(set == "train")
te <- d |> filter(set == "test")
y  <- tr$GASTOFI_TOTAL
fold <- leer_folds()$fold[match(tr$ID, leer_folds()$ID)]
stopifnot(!anyNA(fold), all(VARS_POST_VIAJE %in% names(d)))
quitar <- VARS_POST_VIAJE

# Validación cruzada con la curva de rondas, como en 08_modelo_xgb.R: cada fold se
# entrena hasta max_rondas, se mide el RMSE cada 100 y se devuelven las predicciones
# fuera de fold de la mejor ronda
cv_curva <- function(params, sin, semilla = SEMILLA, max_rondas = 4000, monotonas = character(0)) {
  X <- matriz_xgb(tr |> select(-any_of(sin)))
  if (length(monotonas)) params$monotone_constraints <- as.integer(colnames(X) %in% monotonas)
  rondas <- seq(100, max_rondas, 100)
  pred <- matrix(NA_real_, length(y), length(rondas))
  for (k in 1:5) {
    en <- fold != k
    set.seed(semilla)
    m <- xgb.train(params = c(params, nthread = HILOS), data = xgb.DMatrix(X[en, ], label = y[en]),
                   nrounds = max_rondas, verbose = 0)
    for (j in seq_along(rondas)) pred[!en, j] <- predict(m, xgb.DMatrix(X[!en, ]), iterationrange = c(1, rondas[j]))
  }
  b <- which.min(apply(pred, 2, \(q) rmse(y, q)))
  list(rondas = rondas[b], oof = pred[, b])
}
# Corrección del sesgo para evaluar sin trampa: el factor de cada fold, con los otros cuatro
calibrar <- function(oof) oof * sapply(1:5, \(k) mean(y[fold != k]) / mean(oof[fold != k]))[fold]
por_fold <- function(p) sapply(1:5, \(k) rmse(y[fold == k], p[fold == k]))

p_final <- xg$params_final
monot   <- xg$monotonia$variables

# 1. Coste de quitarlas: el modelo final con y sin ellas, con cuatro semillas -------------
semillas <- map(c(SEMILLA, 11, 22, 33), \(s) {
  con <- cv_curva(p_final, character(0), s, monotonas = monot)
  sin <- cv_curva(p_final, quitar, s, monotonas = monot)
  pc <- calibrar(con$oof); ps <- calibrar(sin$oof)
  cat(sprintf("Semilla %4d: con %.2f, sin %.2f\n", s, rmse(y, pc), rmse(y, ps)))
  list(tabla = tibble(semilla = s, con = rmse(y, pc), sin = rmse(y, ps), dif = rmse(y, ps) - rmse(y, pc),
                      folds_peor = sum(por_fold(ps) > por_fold(pc))),
       sin = sin)
})
tabla_semillas <- map(semillas, "tabla") |> list_rbind()
tabla_semillas

# 2. Predicciones sin ellas para el SuperLearner ----------------------------------------
# XGBoost final: las de la semilla de siempre del punto 1
final_sin  <- semillas[[1]]$sin
factor_sin <- mean(y) / mean(final_sin$oof)   # el factor que se aplica al modelo entrenado con todo
# XGBoost de error cuadrático (tasa 0,01: hasta 8.000 rondas, como en 08_modelo_xgb.R)
cuad_sin <- cv_curva(xg$ajustes$cuadratico$params, quitar, max_rondas = 8000)
# Random forest ajustado
rf_sin <- evaluar_cv(tr |> select(-any_of(quitar)), rf_ajustado, "Random forest ajustado sin ellas")$oof
oof <- tibble(ID = tr$ID, real = y, fold = fold,
              pred_calibrado = calibrar(final_sin$oof),
              pred_cuadratico = cuad_sin$oof,
              pred_rf = rf_sin$pred[match(tr$ID, rf_sin$ID)])
stopifnot(!anyNA(oof))

# 3. Modelos con todo train, predicciones de test y envío del XGBoost final -----------------
entrenar_test <- function(params, rondas, monotonas = character(0)) {
  X  <- matriz_xgb(tr |> select(-any_of(quitar)))
  Xt <- matriz_xgb(te |> select(-any_of(quitar)))
  stopifnot(identical(colnames(X), colnames(Xt)))
  if (length(monotonas)) params$monotone_constraints <- as.integer(colnames(X) %in% monotonas)
  set.seed(SEMILLA)
  m <- xgb.train(params = c(params, nthread = HILOS), data = xgb.DMatrix(X, label = y),
                 nrounds = rondas, verbose = 0)
  pmax(predict(m, xgb.DMatrix(Xt)), 0)   # nunca gasto negativo
}
test_final <- entrenar_test(p_final, final_sin$rondas, monot) * factor_sin
test_cuad  <- entrenar_test(xg$ajustes$cuadratico$params, cuad_sin$rondas)
escribir_submission(te$ID, test_final, "xgb_final_sin_satisf")

resumen <- tibble(
  modelo  = c("XGBoost final", "XGBoost error cuadrático", "Random forest ajustado"),
  con     = c(rmse(y, xg$oof$pred_calibrado[match(tr$ID, xg$oof$ID)]),
              rmse(y, xg$oof$pred_cuadratico[match(tr$ID, xg$oof$ID)]),
              rmse(y, xg$oof$pred_rf[match(tr$ID, xg$oof$ID)])),
  sin     = c(rmse(y, oof$pred_calibrado), rmse(y, oof$pred_cuadratico), rmse(y, oof$pred_rf))
) |> mutate(dif = sin - con)
resumen

saveRDS(list(quitar = quitar, semillas = tabla_semillas, resumen = resumen,
             rondas = c(final = final_sin$rondas, cuadratico = cuad_sin$rondas),
             calibracion = factor_sin, oof = oof,
             finales = list(final = list(test = tibble(ID = te$ID, pred = test_final)),
                            cuadratico = list(test = tibble(ID = te$ID, pred = test_cuad)))),
        here("data", "processed", "14_resultados.rds"))

# La variante sin ellas se fija en 00_funciones.R (XGB_SIN_SATISF): avisar si no coincide
if (!(XGB_SIN_SATISF$nrounds == final_sin$rondas && isTRUE(all.equal(round(factor_sin, 4), XGB_SIN_SATISF$calibracion))))
  warning("XGB_SIN_SATISF (00_funciones.R) no coincide con lo calculado aquí: actualizarlo")
