# ==============================================================================
# 08_modelo_xgb.R - Gradient boosting (XGBoost) ajustado por validación cruzada
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds (con la distancia de 05c_distancia.R), folds.rds
# Salida:  data/processed/08x_resultados.rds
#          submissions/AAAA-MM-DD_xgb_tweedie_final.csv (modelo final) y
#          _xgb_cuadratico_ajustado.csv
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
# Después, para la Tweedie: restricción de monotonía en las noches (4a), reajuste
# de las etapas 2 y 3 con la restricción (4a'), regularización explícita con
# gamma, lambda y alpha (4a'', del material de clase) y corrección del sesgo con
# un factor multiplicativo (4b). Por último se evalúa la plantilla "robusta" del
# laboratorio, log(1 + gasto) con pérdida pseudo-Huber (4c).
# En cada combinación se entrena hasta MAX_RONDAS y se mide el RMSE cada 100
# rondas, así que el número de rondas también se elige por CV.
#
# Tiempo de ejecución: algo más de una hora y media (unas 50 validaciones cruzadas
# de hasta 4.000 rondas). Si se interrumpe, continúa donde se quedó (ver cv_xgb).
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
rondas_eval <- seq(100, 2 * MAX_RONDAS, 100)  # cada CV evalúa hasta su max_rondas (8.000 con eta 0,01)

# Cada combinación tarda unos 3 minutos, así que su resultado se guarda en
# data/processed/cache_xgb/ (no se sube a GitHub): si el script se interrumpe,
# al volver a ejecutarlo continúa donde se quedó. Para recalcular todo desde
# cero basta borrar esa carpeta.
dir_cache <- here("data", "processed", "cache_xgb")
dir.create(dir_cache, showWarnings = FALSE)

# Validación cruzada de una combinación de parámetros: devuelve el RMSE (con
# todas las predicciones fuera de fold) para cada número de rondas evaluado.
# log1p_objetivo = TRUE entrena con log(1 + gasto) y deshace la transformación
# con exp(x) − 1 antes de medir el RMSE en euros (plantilla del laboratorio, 4c).
cv_xgb <- function(params, max_rondas = MAX_RONDAS, nombre = "", log1p_objetivo = FALSE) {
  clave  <- rlang::hash(c(list(params, max_rondas, dim(X), sum(y), SEMILLA),
                          if (log1p_objetivo) list("log1p")))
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
    etiqueta <- if (log1p_objetivo) log1p(y[en]) else y[en]
    p_k <- params
    # Con la pérdida pseudo-Huber, XGBoost 3.2 estima mal el valor de partida
    # (base_score = 165 en escala log, donde la media es 5,8): se fija en la
    # mediana de la etiqueta de los viajes de entrenamiento del fold.
    if (log1p_objetivo && is.null(p_k$base_score)) p_k$base_score <- median(etiqueta)
    set.seed(SEMILLA)
    m <- xgb.train(params = c(p_k, nthread = HILOS),
                   data = xgb.DMatrix(X[en, ], label = etiqueta),
                   nrounds = max_rondas, verbose = 0)
    dval <- xgb.DMatrix(X[!en, ])
    for (j in seq_along(r_eval)) {
      p_j <- predict(m, dval, iterationrange = c(1, r_eval[j]))
      pred[!en, j] <- if (log1p_objetivo) expm1(p_j) else p_j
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
ajustar <- function(nombre_obj, extra = list(), con_eta = TRUE) {
  objetivo <- objetivos[[nombre_obj]]
  cat("\n===== Ajuste con", nombre_obj, if (length(extra)) "(con restricción de monotonía)", "=====\n")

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
    p <- modifyList(c(base, objetivo, extra), list(max_depth = max_depth, min_child_weight = min_child_weight))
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
    p <- modifyList(c(base, objetivo, extra),
                    list(max_depth = arbol$max_depth, min_child_weight = arbol$min_child_weight,
                         colsample_bytree = colsample_bytree, subsample = subsample))
    cv_xgb(p, nombre = sprintf("columnas %.1f, filas %.1f", colsample_bytree, subsample))
  })
  rejilla_azar <- rejilla_azar |>
    mutate(rmse_cv = map_dbl(cv_azar, "rmse"), rondas = map_dbl(cv_azar, "rondas"),
           sd_folds = map_dbl(cv_azar, "rmse_sd"))
  print(rejilla_azar |> arrange(rmse_cv))
  azar <- rejilla_azar |> slice_min(rmse_cv, n = 1, with_ties = FALSE)

  params <- modifyList(c(base, objetivo, extra),
                       list(max_depth = arbol$max_depth, min_child_weight = arbol$min_child_weight,
                            colsample_bytree = azar$colsample_bytree, subsample = azar$subsample))

  # 4. Tasa de aprendizaje -------------------------------------------------------------
  # Con eta más bajo cada árbol corrige menos y hacen falta más rondas; suele
  # mejorar algo a cambio de tiempo. Se acepta solo si la mejora supera 1 €.
  # (En el reajuste con la restricción no se repite: con la Tweedie no mejoró, ni
  # con 8.000 rondas, y duplica el tiempo. Con error cuadrático sí mejora.)
  cv_eta02 <- cv_azar[[which(rejilla_azar$colsample_bytree == azar$colsample_bytree &
                               rejilla_azar$subsample == azar$subsample)]]
  tabla_eta <- fila(cv_eta02, eta = 0.02)
  cv_final <- cv_eta02
  if (con_eta) {
    cv_eta01 <- cv_xgb(modifyList(params, list(eta = 0.01)), max_rondas = 2 * MAX_RONDAS,
                       nombre = "eta 0,01")
    tabla_eta <- bind_rows(tabla_eta, fila(cv_eta01, eta = 0.01))
    print(tabla_eta)
    if (cv_eta01$rmse < cv_eta02$rmse - 1) {
      params$eta <- 0.01
      cv_final <- cv_eta01
    }
  }
  list(objetivo = nombre_obj, rejilla_arbol = rejilla_arbol, rejilla_azar = rejilla_azar,
       eta = tabla_eta, params = params, rondas = cv_final$rondas, cv_final = cv_final)
}

ajustes <- list(tweedie = ajustar(mejor_obj), cuadratico = ajustar("Error cuadrático"))
map(ajustes, \(a) c(a$params[c("objective", "max_depth", "min_child_weight", "colsample_bytree",
                                 "subsample", "eta")], rondas = a$rondas, rmse_cv = a$cv_final$rmse))

# 4a. Restricción de monotonía en la Tweedie ----------------------------------------
# A igualdad del resto, un viaje con más noches no puede costar menos. XGBoost
# permite imponerlo: los cortes por esas variables solo pueden hacer crecer la
# predicción. Evita que el modelo, con pocos viajes largos y caros, aprenda saltos
# hacia abajo que no tienen sentido, y mejora justo la cola cara (08c_viajes_caros.R
# comprueba que la mejora se repite con otras semillas). Mismo criterio de siempre:
# se adopta si mejora el RMSE de validación cruzada en más de 1 €.
restriccion <- function(vars) as.integer(colnames(X) %in% vars)
opciones_mono <- list(
  "Sin restricción"   = character(0),
  "Noches"            = c("NPERNOC", "LOG_NPERNOC"),
  "Noches y personas" = c("NPERNOC", "LOG_NPERNOC", "MIEMV", "MIEMV_15MAS", "MIEMV_15MENOS")
)
cv_mono <- imap(opciones_mono, \(v, nombre) {
  if (length(v) == 0) return(ajustes$tweedie$cv_final)
  cv_xgb(c(ajustes$tweedie$params, list(monotone_constraints = restriccion(v))),
         nombre = paste("Monotonía:", nombre))
})
tabla_mono <- imap(cv_mono, \(cv, nombre) fila(cv, restriccion = nombre)) |> list_rbind()
tabla_mono
mejor_mono <- names(cv_mono)[which.min(map_dbl(cv_mono, "rmse"))]
if (cv_mono[[mejor_mono]]$rmse > cv_mono[["Sin restricción"]]$rmse - 1) mejor_mono <- "Sin restricción"
monotonas    <- opciones_mono[[mejor_mono]]
cv_tw_final  <- cv_mono[[mejor_mono]]
params_final <- c(ajustes$tweedie$params,
                  if (length(monotonas)) list(monotone_constraints = restriccion(monotonas)))
rondas_final <- cv_tw_final$rondas
mejor_mono; rondas_final

# 4a'. Reajuste de la complejidad y la aleatorización con la restricción puesta --------
# Los hiperparámetros se eligieron sin la restricción, y la restricción cambia el
# modelo: al frenar por sí misma parte del sobreajuste, podría admitir árboles más
# profundos u hojas más pequeñas. Se repiten las etapas 2 y 3 con la restricción
# y se adopta el resultado si mejora la validación cruzada en más de 1 €.
reajuste <- NULL
reajustado <- FALSE
if (length(monotonas)) {
  reajuste <- ajustar(mejor_obj, extra = list(monotone_constraints = restriccion(monotonas)),
                      con_eta = FALSE)
  cat(sprintf("Reajuste con la restricción: %.2f (antes %.2f)\n", reajuste$cv_final$rmse, cv_tw_final$rmse))
  if (reajuste$cv_final$rmse < cv_tw_final$rmse - 1) {
    reajustado   <- TRUE
    params_final <- reajuste$params
    rondas_final <- reajuste$rondas
    cv_tw_final  <- reajuste$cv_final
  }
}
reajustado; params_final[c("max_depth", "min_child_weight", "colsample_bytree", "subsample")]; rondas_final

# 4a''. Regularización explícita: gamma, lambda y alpha (material de clase) -----------
# Boosting-Mejorado.R (laboratorio) frena el sobreajuste con tres parámetros que
# hasta aquí estaban en su valor por defecto:
#   - gamma (min_split_loss): un corte solo se hace si reduce la pérdida al menos gamma.
#   - lambda (penalización L2): encoge el valor de cada hoja, más cuanto menos peso tiene.
#   - alpha (penalización L1): anula las hojas cuya corrección es pequeña.
# El laboratorio usa valores de 0,5 a 2, pensados para pérdidas en las que cada
# viaje aporta del orden de 1. Con Tweedie las derivadas valen del orden de cientos
# por viaje (ver min_child_weight), así que se prueban por órdenes de magnitud. Un
# parámetro cada vez, fijando el mejor de los anteriores; el conjunto se adopta si
# mejora la validación cruzada en más de 1 €, como cualquier otro cambio.
reg_valores  <- list(gamma = c(0, 1, 10, 100), lambda = c(1, 10, 100, 1000), alpha = c(0, 10, 100, 1000))
reg_defecto  <- c(gamma = 0, lambda = 1, alpha = 0)
cv_antes_reg <- cv_tw_final
params_reg   <- params_final
cv_reg       <- cv_tw_final
tabla_reg    <- tibble()
for (par in names(reg_valores)) {
  cv_par <- map(reg_valores[[par]], \(v) {
    if (v == reg_defecto[[par]]) return(cv_reg)  # el modelo actual, ya evaluado
    cv_xgb(modifyList(params_reg, setNames(list(v), par)), nombre = sprintf("Regularización: %s = %s", par, v))
  })
  t <- tibble(parametro = par, valor = reg_valores[[par]], rmse_cv = map_dbl(cv_par, "rmse"),
              rondas = map_dbl(cv_par, "rondas"), sd_folds = map_dbl(cv_par, "rmse_sd"),
              por_fold = map(cv_par, "por_fold"))
  tabla_reg <- bind_rows(tabla_reg, t)
  mejor <- which.min(t$rmse_cv)
  if (t$valor[mejor] != reg_defecto[[par]]) {
    params_reg[[par]] <- t$valor[mejor]
    cv_reg <- cv_par[[mejor]]
  }
}
tabla_reg |> select(-por_fold)
regularizado <- cv_reg$rmse < cv_antes_reg$rmse - 1
cat(sprintf("Regularización: %.2f (antes %.2f); se adopta: %s\n", cv_reg$rmse, cv_antes_reg$rmse, regularizado))
if (regularizado) {
  params_final <- params_reg
  rondas_final <- cv_reg$rondas
  cv_tw_final  <- cv_reg
}

# 4b. Corrección del sesgo de la Tweedie ---------------------------------------------
# La Tweedie predice de media algo por debajo del gasto real: trabaja en escala
# logarítmica y el ajuste encoge las correcciones de los árboles hacia el centro.
# Se corrige multiplicando todas las predicciones por un único factor, gasto medio
# real / predicción media. Es un hiperparámetro más y se estima con validación
# cruzada: para evaluarlo sin trampa, el factor de cada fold se calcula solo con
# las predicciones fuera de fold de los otros cuatro.
oof_tw     <- ajustes$tweedie$cv_final$oof    # Tweedie sin restricción ni corrección
oof_mono_solo <- cv_mono[[mejor_mono]]$oof    # solo la restricción, parámetros de antes
oof_mono   <- cv_tw_final$oof                 # modelo final antes de corregir (reajustado o no)
factor_k   <- sapply(1:5, \(k) mean(y[fold != k]) / mean(oof_mono[fold != k]))
oof_final  <- oof_mono * factor_k[fold]
factor_cal <- mean(y) / mean(oof_mono)        # el que se aplica al modelo final
calibracion <- list(factor = factor_cal, factor_fold = factor_k,
                    rmse_sin = rmse(y, oof_mono), rmse_con = rmse(y, oof_final),
                    sesgo_sin = mean(y - oof_mono), sesgo_con = mean(y - oof_final))
str(calibracion)

# 4c. La plantilla "robusta" del laboratorio: log(1 + gasto) y pérdida pseudo-Huber ---
# Para objetivos asimétricos con valores extremos, Boosting-Mejorado.R propone
# entrenar con log(1 + gasto), con la pérdida pseudo-Huber (cuadrática para errores
# pequeños y lineal para los grandes, para que los extremos no dominen el ajuste)
# y regularización L1/L2, y deshacer la transformación con exp(x) − 1. Se evalúa
# con nuestros folds en dos versiones: con los parámetros de la plantilla (centro
# de su rejilla; las rondas, por CV) y con los del modelo final. Como en escala
# logarítmica se predice algo parecido a la mediana y no a la media, también se
# mide tras corregir el sesgo con un factor fuera de fold, igual que en 4b.
plantilla_lab <- list(objective = "reg:pseudohubererror", eta = 0.05, max_depth = 3, gamma = 0.5,
                      colsample_bytree = 0.7, min_child_weight = 10, subsample = 0.7,
                      alpha = 1, lambda = 2, tree_method = "hist")
params_huber <- modifyList(params_final[names(params_final) != "tweedie_variance_power"],
                           list(objective = "reg:pseudohubererror"))
robustas <- list(
  "Plantilla del laboratorio"         = cv_xgb(plantilla_lab, nombre = "log1p + pseudo-Huber (plantilla)",
                                               log1p_objetivo = TRUE),
  "Con los parámetros del modelo final" = cv_xgb(params_huber, nombre = "log1p + pseudo-Huber (parámetros finales)",
                                                 log1p_objetivo = TRUE)
)
corregir_oof <- function(oof) {
  f <- sapply(1:5, \(k) mean(y[fold != k]) / mean(oof[fold != k]))
  oof * f[fold]
}
caros <- y > quantile(y, 0.95)
fila_robusta <- function(nombre, oof_sin, oof_con, rondas) {
  tibble(version = nombre, rondas = rondas,
         rmse_sin = rmse(y, oof_sin), sesgo_sin = mean(y - oof_sin),
         rmse_con = rmse(y, oof_con), sesgo_con = mean(y - oof_con),
         rmse_caros = rmse(y[caros], oof_con[caros]), sesgo_caros = mean(y[caros] - oof_con[caros]),
         rmse_resto = rmse(y[!caros], oof_con[!caros]))
}
tabla_robusta <- bind_rows(
  imap(robustas, \(cv, n) fila_robusta(n, cv$oof, corregir_oof(cv$oof), cv$rondas)) |> list_rbind(),
  fila_robusta("Modelo final (Tweedie)", oof_mono, oof_final, rondas_final)
)
tabla_robusta

# En 00_funciones.R: XGB_TWEEDIE (el modelo final, xgb_ajustado, con su restricción
# de monotonía y su factor de calibración) y XGB_CUADRATICO.
comprobar <- function(params, rondas, ref, monot = NULL, factor = NULL) {
  base <- params[names(params) != "monotone_constraints"]
  ok <- isTRUE(all.equal(base[order(names(base))],
                         ref[sort(setdiff(names(ref), c("nrounds", "calibracion", "monotonas")))])) &&
    ref$nrounds == rondas &&
    (is.null(monot) || identical(sort(monot), sort(ref$monotonas %||% character(0)))) &&
    (is.null(factor) || isTRUE(all.equal(round(factor, 4), ref$calibracion)))
  if (!ok) warning("La configuración elegida no coincide con 00_funciones.R: actualizarlo")
}
comprobar(params_final, rondas_final, XGB_TWEEDIE, monotonas, factor_cal)
comprobar(ajustes$cuadratico$params, ajustes$cuadratico$rondas, XGB_CUADRATICO)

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
  modelo   = c("Random forest ajustado", "XGBoost Tweedie ajustado", "XGBoost Tweedie monótono",
               if (reajustado) "XGBoost Tweedie monótono reajustado",
               if (regularizado) "XGBoost Tweedie monótono con regularización",
               "XGBoost Tweedie monótono corregido",
               "XGBoost error cuadrático ajustado",
               "Media RF + XGBoost Tweedie (50/50)", "Media RF + XGBoost error cuadrático (50/50)"),
  oof      = c(list(p_rf, oof_tw, oof_mono_solo), if (reajustado) list(reajuste$cv_final$oof),
               if (regularizado) list(cv_reg$oof),
               list(oof_final, ajustes$cuadratico$cv_final$oof,
                    media(ajustes$tweedie), media(ajustes$cuadratico)))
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
entrenar_final <- function(params, rondas, sufijos, factores = 1) {
  set.seed(SEMILLA)
  m <- xgb.train(params = c(params, nthread = HILOS),
                 data = xgb.DMatrix(X, label = y), nrounds = rondas, verbose = 0)
  pred <- pmax(predict(m, xgb.DMatrix(X_all[!train, ])), 0)  # el error cuadrático puede dar < 0
  print(summary(pred))
  walk2(sufijos, factores, \(s, f) escribir_submission(d$ID[!train], pred * f, s))
  # Importancia por ganancia (cuánto reduce el error cada variable), agregando
  # las columnas one-hot de cada factor en su variable original.
  imp <- xgb.importance(model = m) |> as_tibble() |>
    mutate(variable = map_chr(Feature, \(f) vars[startsWith(f, vars)][which.max(nchar(vars[startsWith(f, vars)]))])) |>
    group_by(variable) |> summarise(ganancia = sum(Gain)) |> arrange(desc(ganancia))
  # Predicciones de test tal como se escriben en el envío (para 10_superlearner.R)
  list(pred_test = summary(pred), media_test = mean(pred), importancia = imp,
       test = tibble(ID = d$ID[!train], pred = pred * factores[1]))
}
finales <- list(
  # La Tweedie sin restricción (la que se envió el 20/11) ya no se escribe: con los
  # datos actuales (con la distancia) no sería el mismo fichero
  tweedie    = entrenar_final(ajustes$tweedie$params, ajustes$tweedie$rondas, character(0)),
  final      = entrenar_final(params_final, rondas_final, "xgb_tweedie_final", factor_cal),
  cuadratico = entrenar_final(ajustes$cuadratico$params, ajustes$cuadratico$rondas, "xgb_cuadratico_ajustado")
)
map(finales, "media_test"); mean(y)

# Para el informe. Los campos "planos" (objetivos, rejilla_arbol, params...) son
# los del ajuste de la Tweedie; los del error cuadrático, en ajustes$cuadratico; la
# restricción de monotonía, en monotonia; el modelo final (Tweedie monótona y
# corregida), en oof$pred_calibrado, calibracion y finales$final.
quitar_oof <- function(a) { a$cv_final <- a$cv_final[c("rmse", "rmse_sd", "por_fold", "curva")]; a }
saveRDS(
  list(objetivos = tabla_objetivos, mejor_obj = mejor_obj, base = base,
       rejilla_arbol = ajustes$tweedie$rejilla_arbol, rejilla_azar = ajustes$tweedie$rejilla_azar,
       eta = ajustes$tweedie$eta, params = ajustes$tweedie$params, rondas = ajustes$tweedie$rondas,
       curva_final = ajustes$tweedie$cv_final$curva,
       cv_final = ajustes$tweedie$cv_final[c("rmse", "rmse_sd", "por_fold")],
       monotonia = list(tabla = tabla_mono, elegida = mejor_mono, variables = monotonas,
                        rondas = cv_mono[[mejor_mono]]$rondas, curva = cv_mono[[mejor_mono]]$curva),
       reajuste = if (!is.null(reajuste)) list(hecho = reajustado, rejilla_arbol = reajuste$rejilla_arbol,
                                               rejilla_azar = reajuste$rejilla_azar,
                                               rmse = reajuste$cv_final$rmse, rondas = reajuste$rondas,
                                               rmse_antes = cv_mono[[mejor_mono]]$rmse,
                                               params = reajuste$params[names(reajuste$params) != "monotone_constraints"]),
       regularizacion = list(tabla = tabla_reg, hecho = regularizado, rmse = cv_reg$rmse, rondas = cv_reg$rondas,
                             por_fold = cv_reg$por_fold, rmse_antes = cv_antes_reg$rmse,
                             por_fold_antes = cv_antes_reg$por_fold,
                             valores = params_reg[intersect(names(params_reg), names(reg_defecto))]),
       robusta = list(tabla = tabla_robusta, plantilla = plantilla_lab),
       params_final = params_final[names(params_final) != "monotone_constraints"], rondas_final = rondas_final,
       oof = tibble(ID = ids, real = y, fold = fold, pred = oof_tw, pred_monotono = oof_mono,
                    pred_calibrado = oof_final, pred_cuadratico = ajustes$cuadratico$cv_final$oof,
                    pred_rf = p_rf),
       ajustes = map(ajustes, quitar_oof), calibracion = calibracion,
       comparacion = comparacion, combinacion = combinacion,
       importancia = finales$final$importancia, finales = finales),
  here("data", "processed", "08x_resultados.rds")
)
