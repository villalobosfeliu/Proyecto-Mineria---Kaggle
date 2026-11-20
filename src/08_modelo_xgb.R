# ==============================================================================
# 08_modelo_xgb.R - Gradient boosting (XGBoost) ajustado por validación cruzada
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, data/processed/folds.rds
# Salida:  data/processed/08x_resultados.rds
#          submissions/AAAA-MM-DD_xgb.csv (Tweedie) y _xgb_cuadratico_ajustado.csv
#
# Por qué boosting después del random forest: el bosque promedia árboles
# independientes (bagging) y su predicción tiende a la media de los viajes
# parecidos, así que se queda corto en los viajes caros, que dominan el RMSE
# (09_valoracion.R). El boosting construye los árboles en secuencia, cada uno
# corrigiendo los errores que dejan los anteriores, y puede seguir afinando
# donde el modelo falla.
#
# Mismas reglas que el resto del proyecto: mismos datos (05) y mismos folds, y
# los hiperparámetros se eligen con validación cruzada. El ajuste se hace por
# etapas, como recomienda la documentación de XGBoost:
#   1. Función de pérdida (objetivo).
#   2. Complejidad de cada árbol: max_depth x min_child_weight.
#   3. Aleatorización: colsample_bytree x subsample.
#   4. Tasa de aprendizaje (eta) más baja con más rondas.
# En cada combinación se entrena hasta MAX_RONDAS y se mide el RMSE cada 100
# rondas, así que el número de rondas también se elige por CV.
#
# Tiempo de ejecución: algo más de una hora (unas 30 validaciones cruzadas de
# hasta 4.000 rondas). Si se interrumpe, continúa donde se quedó (ver cv_xgb).
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(xgboost)

d     <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
X_all <- matriz_xgb(d)
train <- d$set == "train"
X     <- X_all[train, ]
y     <- d$GASTOFI_TOTAL[train]
ids   <- d$ID[train]
fold  <- leer_folds()$fold[match(ids, leer_folds()$ID)]
stopifnot(!anyNA(fold))
ncol(X)  # columnas tras pasar los factores a indicadores 0/1 (one-hot)

MAX_RONDAS <- 4000
rondas_eval <- seq(100, MAX_RONDAS, 100)

# Cada combinación tarda unos 3 minutos, así que su resultado se guarda en
# data/processed/cache_xgb/ (no se sube a GitHub): si el script se interrumpe,
# al volver a ejecutarlo continúa donde se quedó. Para recalcular todo desde
# cero basta borrar esa carpeta.
dir_cache <- here("data", "processed", "cache_xgb")
dir.create(dir_cache, showWarnings = FALSE)

# Validación cruzada de una combinación de parámetros: devuelve el RMSE (con
# todas las predicciones fuera de fold) para cada número de rondas evaluado.
cv_xgb <- function(params, max_rondas = MAX_RONDAS, nombre = "") {
  clave  <- rlang::hash(list(params, max_rondas, dim(X), sum(y), SEMILLA))
  fich   <- file.path(dir_cache, paste0(clave, ".rds"))
  if (file.exists(fich)) {
    res <- readRDS(fich)
    cat(sprintf("%-45s RMSE CV = %7.2f con %4d rondas (guardado)\n", nombre, res$rmse, res$rondas))
    return(res)
  }
  r_eval <- rondas_eval[rondas_eval <= max_rondas]
  pred <- matrix(NA_real_, length(y), length(r_eval))
  for (k in 1:5) {
    en <- fold != k
    set.seed(SEMILLA)
    m <- xgb.train(params = c(params, nthread = HILOS),
                   data = xgb.DMatrix(X[en, ], label = y[en]),
                   nrounds = max_rondas, verbose = 0)
    dval <- xgb.DMatrix(X[!en, ])
    for (j in seq_along(r_eval)) {
      pred[!en, j] <- predict(m, dval, iterationrange = c(1, r_eval[j]))
    }
  }
  curva <- apply(pred, 2, \(p) rmse(y, p))
  mejor <- which.min(curva)
  por_fold <- sapply(1:5, \(k) rmse(y[fold == k], pred[fold == k, mejor]))
  cat(sprintf("%-45s RMSE CV = %7.2f con %4d rondas (folds: %s)\n", nombre, curva[mejor],
              r_eval[mejor], paste(round(por_fold), collapse = ", ")))
  res <- list(rmse = curva[mejor], rondas = r_eval[mejor], rmse_sd = sd(por_fold),
              por_fold = por_fold, curva = tibble(rondas = r_eval, rmse_cv = curva),
              oof = pred[, mejor])
  saveRDS(res, fich)
  res
}
fila <- function(cv, ...) {
  tibble(..., rmse_cv = cv$rmse, rondas = cv$rondas, sd_folds = cv$rmse_sd)
}

base <- list(eta = 0.02, max_depth = 6, min_child_weight = 3, subsample = 0.8,
             colsample_bytree = 0.6, tree_method = "hist")

# 1. Función de pérdida -------------------------------------------------------------
# - reg:squarederror: minimiza directamente el error cuadrático (la métrica).
# - reg:tweedie / reg:gamma: modelan el logaritmo de la media del gasto (enlace
#   logarítmico), adecuado para un objetivo positivo y muy asimétrico. A
#   diferencia de modelar log(gasto), predicen la MEDIA y no la mediana, así que
#   no hace falta corregir al deshacer la transformación (smearing, sección 7).
objetivos <- list(
  "Error cuadrático"        = list(objective = "reg:squarederror"),
  "Tweedie (potencia 1,2)"  = list(objective = "reg:tweedie", tweedie_variance_power = 1.2),
  "Tweedie (potencia 1,5)"  = list(objective = "reg:tweedie", tweedie_variance_power = 1.5),
  "Tweedie (potencia 1,8)"  = list(objective = "reg:tweedie", tweedie_variance_power = 1.8),
  "Gamma"                   = list(objective = "reg:gamma")
)
cv_obj <- imap(objetivos, \(o, nombre) cv_xgb(c(base, o), nombre = nombre))
tabla_objetivos <- imap(cv_obj, \(cv, nombre) fila(cv, objetivo = nombre)) |> list_rbind()
tabla_objetivos
# Regla del proyecto: el mejor RMSE, salvo que una opción más simple quede a
# menos de 1 €. El error cuadrático es la opción más simple (sin parámetro extra
# y optimiza la métrica tal cual).
mejor_obj <- names(cv_obj)[which.min(map_dbl(cv_obj, "rmse"))]
if (cv_obj[["Error cuadrático"]]$rmse <= cv_obj[[mejor_obj]]$rmse + 1) mejor_obj <- "Error cuadrático"
mejor_obj

# Las etapas 2 a 4 se aplican a DOS pérdidas: la mejor de la etapa 1 por CV
# (Tweedie 1,2) y el error cuadrático. Motivo: el Tweedie ajustado ganaba en
# validación cruzada (163,5 frente a 180,7 del bosque) pero en Kaggle quedó por
# detrás del bosque (202,5 frente a 199,7), y el error cuadrático SIN ajustar
# sacó 197,4. El Tweedie predice de media 8 € por debajo del gasto real (trabaja
# en escala logarítmica) y da menos peso a los viajes caros que el RMSE; el
# error cuadrático optimiza exactamente la métrica y no tiene ese sesgo. Para
# decidir con conocimiento se ajustan los dos con el mismo procedimiento.
ajustar <- function(nombre_obj) {
  objetivo <- objetivos[[nombre_obj]]
  cat("\n===== Ajuste con", nombre_obj, "=====\n")

  # 2. Complejidad de cada árbol --------------------------------------------------
  # - max_depth: profundidad máxima; árboles más profundos captan interacciones
  #   de más variables, pero sobreajustan antes.
  # - min_child_weight: "peso" mínimo de una hoja; es el equivalente del tamaño
  #   mínimo de hoja del bosque. El peso es la suma de las segundas derivadas de
  #   la pérdida de los viajes de la hoja: con error cuadrático vale 1 por viaje
  #   (se cuentan viajes), pero con Tweedie o Gamma, que trabajan en escala
  #   logarítmica, vale del orden de la propia predicción (unos 100 por viaje con
  #   gastos de unos cientos de euros). En una primera ejecución, valores de 1 a
  #   10 no cambiaban nada con Tweedie: ningún viaje pesa tan poco. Por eso la
  #   rejilla se adapta a la escala de la pérdida: ~0, ~5 y ~20 viajes.
  pesos_hoja <- if (objetivo$objective == "reg:squarederror") c(1, 5, 20) else c(1, 500, 2000)
  rejilla_arbol <- expand_grid(max_depth = c(3, 4, 6, 8), min_child_weight = pesos_hoja)
  cv_arbol <- pmap(rejilla_arbol, \(max_depth, min_child_weight) {
    p <- modifyList(c(base, objetivo), list(max_depth = max_depth, min_child_weight = min_child_weight))
    cv_xgb(p, nombre = sprintf("profundidad %d, peso mínimo %2d", max_depth, min_child_weight))
  })
  rejilla_arbol <- rejilla_arbol |>
    mutate(rmse_cv = map_dbl(cv_arbol, "rmse"), rondas = map_dbl(cv_arbol, "rondas"),
           sd_folds = map_dbl(cv_arbol, "rmse_sd"))
  print(rejilla_arbol |> arrange(rmse_cv))
  arbol <- rejilla_arbol |> slice_min(rmse_cv, n = 1, with_ties = FALSE)

  # 3. Aleatorización ----------------------------------------------------------------
  # - colsample_bytree: fracción de variables que ve cada árbol (la idea de mtry).
  # - subsample: fracción de viajes con que se entrena cada árbol.
  # Introducen diversidad entre árboles y reducen el sobreajuste.
  rejilla_azar <- expand_grid(colsample_bytree = c(0.3, 0.6, 0.9), subsample = c(0.6, 0.8, 1))
  cv_azar <- pmap(rejilla_azar, \(colsample_bytree, subsample) {
    p <- modifyList(c(base, objetivo),
                    list(max_depth = arbol$max_depth, min_child_weight = arbol$min_child_weight,
                         colsample_bytree = colsample_bytree, subsample = subsample))
    cv_xgb(p, nombre = sprintf("columnas %.1f, filas %.1f", colsample_bytree, subsample))
  })
  rejilla_azar <- rejilla_azar |>
    mutate(rmse_cv = map_dbl(cv_azar, "rmse"), rondas = map_dbl(cv_azar, "rondas"),
           sd_folds = map_dbl(cv_azar, "rmse_sd"))
  print(rejilla_azar |> arrange(rmse_cv))
  azar <- rejilla_azar |> slice_min(rmse_cv, n = 1, with_ties = FALSE)

  params <- modifyList(c(base, objetivo),
                       list(max_depth = arbol$max_depth, min_child_weight = arbol$min_child_weight,
                            colsample_bytree = azar$colsample_bytree, subsample = azar$subsample))

  # 4. Tasa de aprendizaje -------------------------------------------------------------
  # Con eta más bajo cada árbol corrige menos y hacen falta más rondas; suele
  # mejorar algo a cambio de tiempo. Se acepta solo si la mejora supera 1 €.
  cv_eta02 <- cv_azar[[which(rejilla_azar$colsample_bytree == azar$colsample_bytree &
                               rejilla_azar$subsample == azar$subsample)]]
  cv_eta01 <- cv_xgb(modifyList(params, list(eta = 0.01)), max_rondas = 2 * MAX_RONDAS,
                     nombre = "eta 0,01")
  tabla_eta <- bind_rows(fila(cv_eta02, eta = 0.02), fila(cv_eta01, eta = 0.01))
  print(tabla_eta)
  if (cv_eta01$rmse < cv_eta02$rmse - 1) {
    params$eta <- 0.01
    cv_final <- cv_eta01
  } else {
    cv_final <- cv_eta02
  }
  list(objetivo = nombre_obj, rejilla_arbol = rejilla_arbol, rejilla_azar = rejilla_azar,
       eta = tabla_eta, params = params, rondas = cv_final$rondas, cv_final = cv_final)
}

ajustes <- list(tweedie = ajustar(mejor_obj), cuadratico = ajustar("Error cuadrático"))
map(ajustes, \(a) c(a$params[c("objective", "max_depth", "min_child_weight", "colsample_bytree",
                                 "subsample", "eta")], rondas = a$rondas, rmse_cv = a$cv_final$rmse))

# 4b. Corrección del sesgo de la Tweedie ---------------------------------------------
# La Tweedie predice de media unos 8 € por debajo del gasto real: trabaja en escala
# logarítmica y el ajuste encoge las correcciones de los árboles hacia el centro.
# Se corrige multiplicando todas las predicciones por un único factor, gasto medio
# real / predicción media. Es un hiperparámetro más y se estima con validación
# cruzada: para evaluarlo sin trampa, el factor de cada fold se calcula solo con
# las predicciones fuera de fold de los otros cuatro.
oof_tw     <- ajustes$tweedie$cv_final$oof
factor_k   <- sapply(1:5, \(k) mean(y[fold != k]) / mean(oof_tw[fold != k]))
oof_tw_cal <- oof_tw * factor_k[fold]
factor_cal <- mean(y) / mean(oof_tw)   # el que se aplica al modelo final
calibracion <- list(factor = factor_cal, factor_fold = factor_k,
                    rmse_sin = rmse(y, oof_tw), rmse_con = rmse(y, oof_tw_cal),
                    sesgo_sin = mean(y - oof_tw), sesgo_con = mean(y - oof_tw_cal))
str(calibracion)

# En 00_funciones.R: XGB_TWEEDIE (el modelo final, xgb_ajustado, con su factor de
# calibración) y XGB_CUADRATICO.
comprobar <- function(a, ref, factor = NULL) {
  ok <- isTRUE(all.equal(a$params[order(names(a$params))],
                         ref[sort(setdiff(names(ref), c("nrounds", "calibracion")))])) &&
    ref$nrounds == a$rondas &&
    (is.null(factor) || isTRUE(all.equal(round(factor, 4), ref$calibracion)))
  if (!ok) warning("La elección (", a$objetivo, ") no coincide con 00_funciones.R: actualizarlo")
}
comprobar(ajustes$tweedie, XGB_TWEEDIE, factor_cal)
comprobar(ajustes$cuadratico, XGB_CUADRATICO)

# 5. Comparación con el random forest y combinación -----------------------------------
# Mismos folds, así que la comparación es emparejada (fold a fold). Además se
# prueba la media de cada XGBoost con el bosque: si se equivocan en viajes
# distintos, la media puede mejorar a los dos.
cv_rf <- evaluar_cv(d |> filter(set == "train"), rf_ajustado, "Random forest ajustado (05)")
p_rf  <- cv_rf$oof$pred[match(ids, cv_rf$oof$ID)]
stopifnot(!anyNA(p_rf))
por_fold_rf <- sapply(1:5, \(k) rmse(y[fold == k], p_rf[fold == k]))
pesos <- seq(0, 1, 0.1)  # peso del XGBoost en la media
combinacion <- imap(ajustes, \(a, n) tibble(xgb = n, peso_xgb = pesos,
  rmse_cv = map_dbl(pesos, \(w) rmse(y, w * a$cv_final$oof + (1 - w) * p_rf)))) |> list_rbind()
combinacion
por_fold <- function(p) sapply(1:5, \(k) rmse(y[fold == k], p[fold == k]))
media <- function(a) (p_rf + a$cv_final$oof) / 2
comparacion <- tibble(
  modelo   = c("Random forest ajustado", "XGBoost Tweedie ajustado", "XGBoost Tweedie calibrado",
               "XGBoost error cuadrático ajustado",
               "Media RF + XGBoost Tweedie (50/50)", "Media RF + XGBoost error cuadrático (50/50)"),
  oof      = list(p_rf, oof_tw, oof_tw_cal, ajustes$cuadratico$cv_final$oof,
                  media(ajustes$tweedie), media(ajustes$cuadratico))
) |>
  mutate(rmse_cv  = map_dbl(oof, \(p) rmse(y, p)),
         sesgo    = map_dbl(oof, \(p) mean(y - p)),   # error medio (real - predicción)
         por_fold = map(oof, por_fold),
         sd_folds = map_dbl(por_fold, sd),
         folds_mejora_rf = map_int(por_fold, \(p) sum(p < por_fold_rf))) |>
  select(-oof)
comparacion |> select(-por_fold)

# 6. Modelos finales y envíos -----------------------------------------------------------
vars <- predictores(d)
entrenar_final <- function(a, sufijos, factores = 1) {
  set.seed(SEMILLA)
  m <- xgb.train(params = c(a$params, nthread = HILOS),
                 data = xgb.DMatrix(X, label = y), nrounds = a$rondas, verbose = 0)
  pred <- pmax(predict(m, xgb.DMatrix(X_all[!train, ])), 0)  # el error cuadrático puede dar < 0
  print(summary(pred))
  walk2(sufijos, factores, \(s, f) escribir_submission(d$ID[!train], pred * f, s))
  # Importancia por ganancia (cuánto reduce el error cada variable), agregando
  # las columnas one-hot de cada factor en su variable original.
  imp <- xgb.importance(model = m) |> as_tibble() |>
    mutate(variable = map_chr(Feature, \(f) vars[startsWith(f, vars)][which.max(nchar(vars[startsWith(f, vars)]))])) |>
    group_by(variable) |> summarise(ganancia = sum(Gain)) |> arrange(desc(ganancia))
  list(pred_test = summary(pred), media_test = mean(pred), importancia = imp)
}
# Tweedie: sin corregir (el que se envió) y calibrada (el modelo final)
finales <- list(tweedie    = entrenar_final(ajustes$tweedie, c("xgb", "xgb_tweedie_calibrado"),
                                            c(1, factor_cal)),
                cuadratico = entrenar_final(ajustes$cuadratico, "xgb_cuadratico_ajustado"))
map(finales, "media_test"); mean(y)

# Para el informe. Los campos "planos" (objetivos, rejilla_arbol, params...) son
# los del Tweedie, como en la primera versión; los del error cuadrático, en
# ajustes$cuadratico y finales$cuadratico.
quitar_oof <- function(a) { a$cv_final <- a$cv_final[c("rmse", "rmse_sd", "por_fold", "curva")]; a }
saveRDS(
  list(objetivos = tabla_objetivos, mejor_obj = mejor_obj,
       rejilla_arbol = ajustes$tweedie$rejilla_arbol, rejilla_azar = ajustes$tweedie$rejilla_azar,
       eta = ajustes$tweedie$eta, params = ajustes$tweedie$params, rondas = ajustes$tweedie$rondas,
       curva_final = ajustes$tweedie$cv_final$curva,
       cv_final = ajustes$tweedie$cv_final[c("rmse", "rmse_sd", "por_fold")],
       oof = tibble(ID = ids, real = y, fold = fold, pred = oof_tw, pred_calibrado = oof_tw_cal,
                    pred_cuadratico = ajustes$cuadratico$cv_final$oof, pred_rf = p_rf),
       ajustes = map(ajustes, quitar_oof), calibracion = calibracion,
       comparacion = comparacion, combinacion = combinacion,
       importancia = finales$tweedie$importancia, finales = finales),
  here("data", "processed", "08x_resultados.rds")
)
