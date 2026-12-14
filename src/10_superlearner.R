# ==============================================================================
# 10_superlearner.R - SuperLearner: mezcla de modelos que fallan distinto
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, folds.rds, 08x_resultados.rds
# Salida:  data/processed/10_resultados.rds
#          submissions/AAAA-MM-DD_superlearner.csv (aunque no se adopte: candidato a envío final)
#
# Variante sin las variables posteriores al viaje (VARS_POST_VIAJE, la satisfacción),
# para medir cuánto depende de ellas la combinación (no se envía):
#   Rscript src/10_superlearner.R sin_satisf
# usa las predicciones sin ellas de 14_sin_satisfaccion.R (14_resultados.rds) en lugar
# de las de 08x y guarda 10_resultados_sin_satisf.rds y AAAA-MM-DD_superlearner_sin_satisf.csv.
#
# Idea (clase de métodos de ensemble; script SuperLearners.R del laboratorio): una
# media de modelos solo mejora al mejor de ellos si se equivocan en viajes
# distintos. El XGBoost, el XGBoost de error cuadrático y el random forest fallan
# casi en los mismos (sus errores tienen correlación de 0,83 a 0,89), así que se
# añaden modelos de otras familias, sin redes neuronales:
#   - GLM penalizado (Elastic Net, glmnet; SL.glmnet en el laboratorio) con enlace
#     logarítmico: una sola ecuación, gasto = exp(suma de efectos).
#   - GAM Tweedie (mgcv): curvas suaves para las variables numéricas y efectos para
#     las categóricas. Hace el papel del MARS del laboratorio (SL.earth): relaciones
#     no lineales sin los escalones de los árboles.
#   - SVR con kernel gaussiano (e1071; SL.ksvm en el laboratorio): predice por
#     parecido entre viajes en el espacio de variables.
#   - kNN: la media del gasto de los k viajes más parecidos.
# Nivel 1: cada modelo da predicciones fuera de fold con los 5 folds por grupos de
# duplicados de todo el proyecto. Nivel 2: pesos no negativos que suman 1 (NNLS,
# el método por defecto del paquete SuperLearner), elegidos con validación cruzada
# anidada: los pesos que se aplican a cada fold se calculan solo con los otros
# cuatro. El paquete SuperLearner no está instalado y su validación cruzada no
# respetaría los grupos de duplicados, así que el algoritmo se programa aquí.
# Se adopta si mejora al XGBoost final en más de 1 € y en al menos 4 de 5 folds.
#
# Tiempo de ejecución: unos 20 minutos.
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(mgcv)  # cargado (no solo mgcv::) porque la familia Tweedie usa funciones internas del paquete

SIN_SATISF <- "sin_satisf" %in% commandArgs(trailingOnly = TRUE)   # variante sin la satisfacción
sufijo     <- if (SIN_SATISF) "_sin_satisf" else ""

d  <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
if (SIN_SATISF) d <- d |> select(-any_of(VARS_POST_VIAJE))
xg <- readRDS(here("data", "processed", if (SIN_SATISF) "14_resultados.rds" else "08x_resultados.rds"))
fold_de <- leer_folds()

# 1. Datos para los modelos que no son de árboles -------------------------------------
# GAM, SVR y kNN no se llevan bien con 90 variables con muchas categorías raras y
# redundantes. Usan las principales del XGBoost por ganancia, con el destino en una
# sola variable (la comunidad si el viaje es por España; la zona del mundo si es al
# extranjero) y las categorías con menos de 30 viajes en train agrupadas en "Otros"
# (si no, un fold podría no tener ningún viaje de una categoría que luego hay que
# predecir). El GLM penalizado usa todas las variables: la penalización se ocupa.
vars_cat <- c("DESTINO", "GASTO_ALOJA", "ALOJAPRIN", "TRANSPRIN", "MOTIV", "TIPOVIAJ", "PAQUETE",
              "INGR_HOG", "MISMA_CCAA", "RESERV_ALOJA", "LOW_COST", "EXTRANJERO")
vars_num <- c("LOG_NPERNOC", "MIEMV", "EDAD", "LOG_DIST")  # LOG_DIST: log(1 + distancia en km), de 05c
dc <- d |>
  mutate(DESTINO = if_else(PAISDEST == "España", as.character(CCAADEST), as.character(PAISDEST)),
         LOG_DIST = log1p(DIST_KM)) |>
  select(set, ID, grupo_dup, GASTOFI_TOTAL, all_of(vars_num), all_of(vars_cat))
for (v in vars_cat) {
  x <- as.character(dc[[v]])
  cuenta <- table(x[dc$set == "train"])
  x[!x %in% names(cuenta)[cuenta >= 30]] <- "Otros"
  dc[[v]] <- factor(x)
}

tr  <- d |> filter(set == "train")
te  <- d |> filter(set == "test")
trc <- dc |> filter(set == "train")
tec <- dc |> filter(set == "test")
stopifnot(identical(tr$ID, trc$ID), identical(te$ID, tec$ID))
y    <- tr$GASTOFI_TOTAL
fold <- fold_de$fold[match(tr$ID, fold_de$ID)]
stopifnot(!anyNA(fold))

# Predicciones fuera de fold de un modelo f(entreno, nuevos) con los folds del proyecto
fuera_de_fold <- function(f, datos, nombre) {
  pred <- numeric(nrow(datos))
  for (k in 1:5) pred[fold == k] <- f(datos[fold != k, ], datos[fold == k, ])
  cat(sprintf("%-28s RMSE CV = %7.2f\n", nombre, rmse(y, pred)))
  pred
}

# Matriz para SVR y kNN: numéricas estandarizadas con la media y la desviación de
# los viajes de entrenamiento, y categóricas como columnas 0/1 (una por categoría)
matriz_curada <- function(entreno, nuevos) {
  f <- reformulate(c(vars_num, vars_cat), intercept = FALSE)
  contr <- lapply(entreno[vars_cat], contrasts, contrasts = FALSE)
  A <- model.matrix(f, entreno, contrasts.arg = contr)
  B <- model.matrix(f, nuevos, contrasts.arg = contr)
  m <- colMeans(A[, vars_num]); s <- apply(A[, vars_num], 2, sd)
  A[, vars_num] <- sweep(sweep(A[, vars_num], 2, m), 2, s, "/")
  B[, vars_num] <- sweep(sweep(B[, vars_num], 2, m), 2, s, "/")
  list(A = A, B = B)
}

# 2. Los modelos nuevos -------------------------------------------------------------------
# 2a. GLM penalizado (Elastic Net) con enlace logarítmico (familia de Poisson): predice
# la media del gasto como exp(suma de efectos). La penalización (lambda) se elige con
# una validación cruzada interna, también por grupos de duplicados.
glm_penalizado <- function(entreno, nuevos) {
  X <- matriz_xgb(entreno); Xn <- matriz_xgb(nuevos)
  grupos <- unique(entreno$grupo_dup)
  set.seed(SEMILLA)
  foldid <- sample(rep(1:5, length.out = length(grupos)))[match(entreno$grupo_dup, grupos)]
  m <- glmnet::cv.glmnet(X, entreno$GASTOFI_TOTAL, family = "poisson", alpha = 0.5, foldid = foldid)
  as.numeric(predict(m, Xn, s = "lambda.min", type = "response"))
}

# 2b. GAM Tweedie: curva suave de las noches (distinta en España y en el extranjero),
# de las personas y de la edad, y un efecto por categoría para el resto
formula_gam <- GASTOFI_TOTAL ~ s(LOG_NPERNOC, by = EXTRANJERO, k = 8) + s(MIEMV, k = 5) + s(EDAD, k = 6) +
  s(LOG_DIST, k = 8) +
  DESTINO + GASTO_ALOJA + ALOJAPRIN + TRANSPRIN + MOTIV + TIPOVIAJ + PAQUETE + INGR_HOG + MISMA_CCAA
conv_gam <- logical(0)  # si el ajuste convergió, fold a fold
gam_tweedie <- function(entreno, nuevos) {
  m <- gam(formula_gam, data = entreno, family = tw(), method = "REML")
  conv_gam <<- c(conv_gam, m$converged)
  as.numeric(predict(m, nuevos, type = "response"))
}

# 2c. SVR con kernel gaussiano, en escala logarítmica; al deshacer el logaritmo se
# corrige el sesgo con el cociente entre el gasto medio y la predicción media en train
svr_log <- function(entreno, nuevos, coste = 1) {
  M <- matriz_curada(entreno, nuevos)
  m <- e1071::svm(M$A, log(entreno$GASTOFI_TOTAL), type = "eps-regression", kernel = "radial",
                  cost = coste, epsilon = 0.1, scale = FALSE)
  factor <- mean(entreno$GASTOFI_TOTAL) / mean(exp(predict(m, M$A)))
  exp(predict(m, M$B)) * factor
}

# 2d. kNN: media del gasto de los k viajes de entrenamiento más cercanos
knn_reg <- function(entreno, nuevos, k = 20) {
  M <- matriz_curada(entreno, nuevos)
  d2 <- outer(rowSums(M$B^2), rowSums(M$A^2), "+") - 2 * M$B %*% t(M$A)
  apply(d2, 1, \(fila) mean(entreno$GASTOFI_TOTAL[order(fila)[1:k]]))
}

oof <- list()
oof$glm <- fuera_de_fold(glm_penalizado, tr, "GLM penalizado (log)")
oof$gam <- fuera_de_fold(gam_tweedie, trc, "GAM Tweedie")
# SVR y kNN: un hiperparámetro cada uno, elegido por validación cruzada (el coste del
# SVR: cuánto se penaliza equivocarse frente a tener una función suave; k: cuántos
# vecinos se promedian)
costes <- c(1, 5, 20, 50, 100)
svr_c <- map(costes, \(cc) fuera_de_fold(\(a, b) svr_log(a, b, cc), trc, paste("SVR, coste", cc)))
svr_coste <- costes[which.min(map_dbl(svr_c, \(p) rmse(y, p)))]
oof$svr <- svr_c[[which.min(map_dbl(svr_c, \(p) rmse(y, p)))]]
vecinos <- c(10, 20, 40)
knn_c <- map(vecinos, \(kk) fuera_de_fold(\(a, b) knn_reg(a, b, kk), trc, paste("kNN, k =", kk)))
knn_k <- vecinos[which.min(map_dbl(knn_c, \(p) rmse(y, p)))]
oof$knn <- knn_c[[which.min(map_dbl(knn_c, \(p) rmse(y, p)))]]
ajuste <- bind_rows(tibble(modelo = "svr", parametro = "coste", valor = costes, rmse_cv = map_dbl(svr_c, \(p) rmse(y, p))),
                    tibble(modelo = "knn", parametro = "k", valor = vecinos, rmse_cv = map_dbl(knn_c, \(p) rmse(y, p))))

# Los que ya existen (08_modelo_xgb.R): el XGBoost final, el de error cuadrático y el
# random forest ajustado con las variables nuevas
ox <- xg$oof[match(tr$ID, xg$oof$ID), ]
Z <- cbind(xgb = ox$pred_calibrado, xgb_cuadratico = ox$pred_cuadratico, rf = ox$pred_rf,
           glm = oof$glm, gam = oof$gam, svr = oof$svr, knn = oof$knn)

# 3. Diagnóstico: cuánto acierta cada modelo y en qué se parece su error al del XGBoost
caros <- y > quantile(y, 0.95)
diagnostico <- tibble(
  modelo = colnames(Z),
  rmse_cv = apply(Z, 2, \(p) rmse(y, p)),
  sesgo = apply(Z, 2, \(p) mean(y - p)),
  rmse_caros = apply(Z, 2, \(p) rmse(y[caros], p[caros])),
  rmse_resto = apply(Z, 2, \(p) rmse(y[!caros], p[!caros])),
  cor_error_xgb = apply(Z, 2, \(p) cor(y - p, y - Z[, "xgb"]))
)
diagnostico
cor_errores <- cor(y - Z)

# 4. Nivel 2: pesos NNLS (no negativos), normalizados para sumar 1 ------------------------
pesos_nnls <- function(Zs, ys) {
  f <- function(w) sum((ys - Zs %*% w)^2)
  g <- function(w) as.numeric(-2 * t(Zs) %*% (ys - Zs %*% w))
  w <- optim(rep(1 / ncol(Zs), ncol(Zs)), f, g, method = "L-BFGS-B", lower = 0)$par
  setNames(w / sum(w), colnames(Zs))
}
anidada <- function(cols) {
  pred <- numeric(length(y)); pesos <- list()
  for (k in 1:5) {
    w <- pesos_nnls(Z[fold != k, cols, drop = FALSE], y[fold != k])
    pred[fold == k] <- Z[fold == k, cols, drop = FALSE] %*% w
    pesos[[k]] <- w
  }
  list(rmse = rmse(y, pred), pred = pred, pesos_fold = do.call(rbind, pesos),
       pesos = pesos_nnls(Z[, cols, drop = FALSE], y),
       por_fold = sapply(1:5, \(k) rmse(y[fold == k], pred[fold == k])))
}
por_fold_xgb <- sapply(1:5, \(k) rmse(y[fold == k], Z[fold == k, "xgb"]))
mezclas <- list(
  "Árboles (XGBoost, cuadrático y RF)" = c("xgb", "xgb_cuadratico", "rf"),
  "Todos los modelos"                  = colnames(Z)
)
res_mezclas <- map(mezclas, anidada)
tabla_mezclas <- imap(res_mezclas, \(r, n) tibble(mezcla = n, rmse_cv = r$rmse,
  mejora = rmse(y, Z[, "xgb"]) - r$rmse, folds_mejora = sum(r$por_fold < por_fold_xgb))) |>
  list_rbind()
tabla_mezclas
map(res_mezclas, "pesos")

sl <- res_mezclas[["Todos los modelos"]]
adoptado <- (rmse(y, Z[, "xgb"]) - sl$rmse) > 1 && sum(sl$por_fold < por_fold_xgb) >= 4
cat("SuperLearner con todos los modelos:", round(sl$rmse, 2), "frente a", round(rmse(y, Z[, "xgb"]), 2),
    "del XGBoost; se adopta:", adoptado, "\n")

# 5. Envío ------------------------------------------------------------------------------
# Se genera aunque no se adopte: el modelo final es el que decide la regla, pero Kaggle
# deja elegir dos envíos para la clasificación final, y el SuperLearner es la mejor
# alternativa por validación cruzada.
# Los dos XGBoost, tal como los entrena y predice 08_modelo_xgb.R; el bosque, ahora
de_08 <- function(f) f$test$pred[match(te$ID, f$test$ID)]
P_test <- cbind(xgb = de_08(xg$finales$final),
                xgb_cuadratico = de_08(xg$finales$cuadratico),
                rf = rf_ajustado(tr, te),
                glm = glm_penalizado(tr, te), gam = gam_tweedie(trc, tec),
                svr = svr_log(trc, tec, svr_coste), knn = knn_reg(trc, tec, knn_k))
stopifnot(!anyNA(P_test))
escribir_submission(te$ID, pmax(as.numeric(P_test %*% sl$pesos[colnames(P_test)]), 0),
                    paste0("superlearner", sufijo))

saveRDS(list(diagnostico = diagnostico, cor_errores = cor_errores, mezclas = tabla_mezclas,
             pesos = map(res_mezclas, "pesos"), pesos_fold = map(res_mezclas, "pesos_fold"),
             por_fold = map(res_mezclas, "por_fold"), por_fold_xgb = por_fold_xgb,
             adoptado = adoptado, svr_coste = svr_coste, knn_k = knn_k, ajuste = ajuste,
             conv_gam = conv_gam, vars_cat = vars_cat, vars_num = vars_num,
             oof = as_tibble(Z) |> mutate(ID = tr$ID, real = y, fold = fold)),
        here("data", "processed", paste0("10_resultados", sufijo, ".rds")))
