# ==============================================================================
# 16_importancia_permutacion.R - Importancia por permutación del XGBoost final
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, folds.rds, 09_resultados.rds (la ganancia)
# Salida:  data/processed/16_resultados.rds
#
# La importancia por ganancia (xgb.importance, como summary(gbm.fit) en Boosting.R)
# mide cuánto ayudó cada variable al entrenar, en train y en %. La importancia por
# permutación (el %IncMSE de randomForest(importance = TRUE) en RF.R del laboratorio)
# mide cuánto depende de cada variable el modelo ya entrenado, en viajes nuevos y en
# euros: con los mismos 5 folds del proyecto, en cada fold se entrena el modelo final
# (XGB_TWEEDIE) con los otros 4, se desordenan al azar los valores de una variable en
# los viajes de validación y se mide cuánto sube el RMSE fuera de fold. Tres
# repeticiones del desorden, promediadas.
# Las variables que llevan la misma información se desordenan también juntas (con
# las mismas filas para todo el grupo): si solo se desordena NPERNOC, el modelo aún
# sabe algo de las noches por LOG_NPERNOC y TRAMO_NOCHES.
#
# Tiempo de ejecución: unos 3 minutos.
# ==============================================================================

source(here::here("src", "00_funciones.R"))

d  <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
tr <- d |> filter(set == "train")
f  <- leer_folds()
fold <- f$fold[match(tr$ID, f$ID)]
stopifnot(!anyNA(fold))
y <- tr$GASTOFI_TOTAL

vars <- predictores(tr)
grupos <- c(setNames(as.list(vars), vars), list(
  "Noches (las 3 variables juntas)" = c("NPERNOC", "LOG_NPERNOC", "TRAMO_NOCHES"),
  "Destino y distancia (juntas)"    = c("DIST_KM", "CCAADEST", "PROVDEST", "PAISDEST",
                                        "MISMA_CCAA", "EXTRANJERO", "FREC_PROVDEST")
))
stopifnot(all(unlist(grupos) %in% names(tr)))

REPETICIONES <- 3
pred_base <- numeric(nrow(tr))
pred_perm <- array(NA_real_, c(nrow(tr), length(grupos), REPETICIONES),
                   dimnames = list(NULL, names(grupos), NULL))
set.seed(SEMILLA)
for (k in 1:5) {
  m   <- xgb_entrenar(XGB_TWEEDIE, tr[fold != k, ])
  val <- tr[fold == k, ]
  pred_base[fold == k] <- xgb_predecir(m, XGB_TWEEDIE, val)
  for (r in seq_len(REPETICIONES)) for (g in names(grupos)) {
    v <- val
    filas <- sample(nrow(v))
    v[grupos[[g]]] <- val[filas, grupos[[g]]]
    pred_perm[fold == k, g, r] <- xgb_predecir(m, XGB_TWEEDIE, v)
  }
  message("Fold ", k, " listo")
}

rmse_base <- rmse(y, pred_base)  # el RMSE de validación cruzada del modelo final (154,9)
ganancia  <- readRDS(here("data", "processed", "09_resultados.rds"))$modelos$xgb$importancia
importancia <- tibble(
  variable = names(grupos),
  aumento  = sapply(names(grupos), \(g) mean(sapply(seq_len(REPETICIONES), \(r) rmse(y, pred_perm[, g, r])))) - rmse_base,
  grupo    = !variable %in% vars
) |>
  left_join(ganancia |> select(variable, parte_ganancia = parte), by = "variable") |>
  arrange(desc(aumento))

print(importancia, n = 20)
saveRDS(list(rmse_base = rmse_base, importancia = importancia, grupos = grupos[!names(grupos) %in% vars],
             repeticiones = REPETICIONES),
        here("data", "processed", "16_resultados.rds"))
