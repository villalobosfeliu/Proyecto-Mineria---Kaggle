# ==============================================================================
# 09_valoracion.R - Valoración de cada modelo con la misma batería
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/03_datos.rds, 05_datos.rds, 05_resultados.rds,
#          08x_resultados.rds, folds.rds
# Salida:  data/processed/09_resultados.rds
#
# Lo que pidió el profesor para valorar un modelo de regresión: el RMSE en
# train y en test, puesto en contexto con las estadísticas descriptivas del
# gasto en train. Como el test de Kaggle no tiene el gasto, el "test" se simula
# con la validación cruzada (mismos folds que todas las fases). Se aplica la
# misma batería a cada modelo, para poder compararlos:
#   1. Error en train (in-sample), out-of-bag (solo bosques) y en CV.
#   2. Estadísticas de los errores frente a las del gasto (R², error relativo,
#      error mediano, sesgo).
#   3. Dónde se equivoca: por tramos de gasto real y por destino, y los peores
#      viajes. (La calibración por décimos de predicción se calcula en el
#      informe a partir de las predicciones fuera de fold que se guardan.)
#   4. Qué variables usa: importancia por impureza (bosques) o por ganancia
#      (XGBoost).
# Se guardan también las predicciones en train y fuera de fold, con las que el
# informe calcula los KPIs del laboratorio (kpis(), en train y en CV) y el gráfico
# de gasto real frente a predicho.
#
# Modelos: el baseline (random forest por defecto, datos de 03 como en
# 07_baseline.R), el random forest ajustado y el XGBoost Tweedie con su
# corrección de sesgo (los dos con los datos de 05, con las variables nuevas).
#
# Tiempo de ejecución: unos 10 minutos.
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(ranger)
library(xgboost)

d05 <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
d03 <- readRDS(here("data", "processed", "03_datos.rds")) |> preparar_minimo()
tr05 <- d05 |> filter(set == "train")
tr03 <- d03 |> filter(set == "train")
stopifnot(identical(tr05$GASTOFI_TOTAL, tr03$GASTOFI_TOTAL))
y <- tr05$GASTOFI_TOTAL
# Variables creadas: las de 05_features.R y la distancia (05c_distancia.R)
nuevas <- c(readRDS(here("data", "processed", "05_resultados.rds"))$vars_finales, "DIST_KM")

estadisticas <- function(x) {
  tibble(min = min(x), Q1 = unname(quantile(x, .25)), mediana = median(x), media = mean(x),
         Q3 = unname(quantile(x, .75)), max = max(x), sd = sd(x))
}
cortes <- quantile(y, c(0, .25, .5, .75, .95, 1))
tramos <- c("25 % más baratos", "25-50 %", "50-75 %", "75-95 %", "5 % más caros")

# Batería de valoración a partir del modelo entrenado con todo train (in-sample,
# OOB e importancia) y de la validación cruzada (todo lo demás).
valorar <- function(nombre, cv, train, pred_in, rmse_oob = NA_real_, importancia) {
  err <- cv$oof$real - cv$oof$pred
  oof <- cv$oof |>
    mutate(error = real - pred) |>
    left_join(train |> select(ID, NPERNOC, MIEMV, PAISDEST, ALOJAPRIN, PAQUETE), by = "ID")
  list(
    nombre   = nombre,
    rmse     = tibble(in_sample = rmse(y, pred_in), oob = rmse_oob, sd_folds = cv$rmse_sd, cv = cv$rmse),
    por_fold = cv$por_fold$rmse,
    errores  = bind_rows(`Error (real − predicción)` = estadisticas(err),
                         `|Error|` = estadisticas(abs(err)), .id = "variable"),
    contexto = list(r2 = 1 - (cv$rmse / sd(y))^2, rmse_sd = cv$rmse / sd(y),
                    rmse_media = cv$rmse / mean(y), rmse_mediana = cv$rmse / median(y),
                    sesgo = mean(err), abs_q = quantile(abs(err), c(.5, .9, .95))),
    por_tramo = oof |>
      mutate(tramo = cut(real, cortes, include.lowest = TRUE, labels = tramos)) |>
      group_by(tramo) |>
      summarise(viajes = n(), gasto_medio = mean(real), rmse = rmse(real, pred),
                error_medio = mean(error), error_abs_mediano = median(abs(error)),
                error_cuadratico = sum(error^2)) |>
      mutate(parte_error = error_cuadratico / sum(error_cuadratico)),
    por_destino = oof |>
      mutate(destino = if_else(PAISDEST == "España", "España", "Extranjero")) |>
      group_by(destino) |>
      summarise(viajes = n(), gasto_medio = mean(real), rmse = rmse(real, pred),
                error_medio = mean(error)),
    peores = oof |> slice_max(abs(error), n = 5) |>
      select(real, pred, error, NPERNOC, MIEMV, PAISDEST, ALOJAPRIN, PAQUETE),
    oof = oof |> select(ID, real, pred),
    # Predicciones del modelo entrenado con todo train sobre esos mismos viajes, para
    # comparar los KPIs del laboratorio en train y en validación cruzada (informe)
    train = tibble(ID = train$ID, real = train$GASTOFI_TOTAL, pred = pred_in),
    importancia = importancia |>
      arrange(desc(importancia)) |>
      mutate(puesto = row_number(), parte = importancia / sum(importancia),
             acumulada = cumsum(parte), nueva = variable %in% nuevas)
  )
}

importancia_rf <- function(m) {
  tibble(variable = names(m$variable.importance), importancia = m$variable.importance)
}
rf_completo <- function(datos, mtry = NULL, hoja = NULL) {
  vars <- predictores(datos)
  m <- ranger(x = datos[vars], y = datos$GASTOFI_TOTAL, num.trees = 500, mtry = mtry,
              min.node.size = hoja, respect.unordered.factors = "order",
              importance = "impurity", seed = SEMILLA, num.threads = HILOS, verbose = FALSE)
  list(m = m, pred_in = predict(m, datos[vars], num.threads = HILOS)$predictions)
}

# 1. Baseline: random forest por defecto, datos de 03 (como en 07_baseline.R) --------
b <- rf_completo(tr03)
val_baseline <- valorar("Baseline (random forest por defecto)",
                        evaluar_cv(tr03, rf_baseline, "Baseline (03)"), tr03, b$pred_in,
                        sqrt(b$m$prediction.error), importancia_rf(b$m))

# 2. Random forest ajustado, datos de 05 ------------------------------------------------
r <- rf_completo(tr05, RF_AJUSTADO$mtry, RF_AJUSTADO$min.node.size)
val_rf <- valorar("Random forest ajustado",
                  evaluar_cv(tr05, rf_ajustado, "Random forest ajustado (05)"), tr05, r$pred_in,
                  sqrt(r$m$prediction.error), importancia_rf(r$m))

# 3. XGBoost final: Tweedie con monotonía en las noches y corrección del sesgo, datos de 05
# La importancia por ganancia es la del modelo entrenado en 08_modelo_xgb.R (la
# corrección multiplica todas las predicciones por un número y no la cambia).
imp_xgb <- readRDS(here("data", "processed", "08x_resultados.rds"))$importancia |>
  rename(importancia = ganancia)
val_xgb <- valorar("XGBoost Tweedie monótono y corregido",
                   evaluar_cv(tr05, xgb_ajustado, "XGBoost Tweedie monótono y corregido (05)"), tr05,
                   xgb_ajustado(tr05, tr05), NA_real_, imp_xgb)

# 4. Modelo final que se entrega: el XGBoost anterior sin las variables posteriores al
# viaje (la satisfacción), con su número de árboles y su corrección (14_sin_satisfaccion.R)
tr05_ss   <- tr05 |> select(-any_of(VARS_POST_VIAJE))
imp_final <- importancia_xgb(xgb_entrenar(XGB_FINAL, tr05_ss), predictores(tr05_ss)) |>
  rename(importancia = ganancia)
val_final <- valorar("XGBoost final (sin la satisfacción)",
                     evaluar_cv(tr05_ss, xgb_final, "XGBoost final sin la satisfacción (05)"), tr05_ss,
                     xgb_final(tr05_ss, tr05_ss), NA_real_, imp_final)

modelos <- list(baseline = val_baseline, rf = val_rf, xgb = val_xgb, final = val_final)
map(modelos, \(m) m$rmse) |> list_rbind(names_to = "modelo")
map_dbl(modelos, \(m) m$contexto$r2)

# 5. Guardar ---------------------------------------------------------------------------
saveRDS(list(modelos = modelos, gasto = estadisticas(y), rmse_nulo = sqrt(mean((y - mean(y))^2)),
             p95 = unname(cortes[["95%"]])),
        here("data", "processed", "09_resultados.rds"))
