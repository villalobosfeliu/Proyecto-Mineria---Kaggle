# ==============================================================================
# 09_valoracion.R - Valoración del modelo final
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, data/processed/05_resultados.rds,
#          data/processed/folds.rds
# Salida:  data/processed/09_resultados.rds
#
# Lo que pidió el profesor para valorar un modelo de regresión: el RMSE en
# train y en test, puesto en contexto con las estadísticas descriptivas (mínimo,
# máximo, media, mediana, cuartiles y desviación) del gasto en train. Como el
# test de Kaggle no tiene el gasto, el "test" se simula con la validación
# cruzada (mismos folds que todas las fases). También se describen los errores,
# porque el RMSE lo dominan los viajes caros.
#
# Se valora el modelo final, XGBoost ajustado (xgb_ajustado), y en cada apartado
# se compara con el random forest ajustado (rf_ajustado), los dos sobre los datos
# con las variables nuevas (05). Para el random forest se añade el RMSE
# out-of-bag y la importancia de las variables (diagrama de Pareto, sección 6).
#
# Tiempo de ejecución: unos 6 minutos.
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(ranger)
library(xgboost)

d     <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
train <- d |> filter(set == "train")
vars  <- predictores(d)
y     <- train$GASTOFI_TOTAL

estadisticas <- function(x) {
  tibble(min = min(x), Q1 = unname(quantile(x, .25)), mediana = median(x), media = mean(x),
         Q3 = unname(quantile(x, .75)), max = max(x), sd = sd(x))
}

# 1. RMSE en train: cada modelo entrenado con todo train y evaluado sobre esos
#    mismos viajes (in-sample). El bosque da además el error out-of-bag.
rf <- ranger(x = train[vars], y = y, num.trees = RF_AJUSTADO$num.trees,
             mtry = RF_AJUSTADO$mtry, min.node.size = RF_AJUSTADO$min.node.size,
             respect.unordered.factors = "order", importance = "impurity",
             seed = SEMILLA, num.threads = HILOS, verbose = FALSE)
rmse_train_rf  <- rmse(y, predict(rf, train[vars], num.threads = HILOS)$predictions)
rmse_oob_rf    <- sqrt(rf$prediction.error)
rmse_train_xgb <- rmse(y, xgb_ajustado(train, train))

# Importancia del bosque (reducción de impureza) y su parte acumulada, para el
# diagrama de Pareto de la sección 6.
importancia <- tibble(variable = names(rf$variable.importance),
                      importancia = rf$variable.importance) |>
  arrange(desc(importancia)) |>
  mutate(puesto = row_number(),
         parte = importancia / sum(importancia),
         acumulada = cumsum(parte),
         nueva = variable %in% readRDS(here("data", "processed", "05_resultados.rds"))$vars_finales)
cat("RF: variables necesarias para el 80 % / 90 % de la importancia:",
    which(importancia$acumulada >= 0.8)[1], "/", which(importancia$acumulada >= 0.9)[1], "\n")

# 2. RMSE en "test": validación cruzada (cada viaje predicho por un modelo que
#    no lo ha visto).
cv     <- evaluar_cv(train, xgb_ajustado, "XGBoost ajustado (05)")
cv_rf  <- evaluar_cv(train, rf_ajustado, "Random forest ajustado (05)")
err    <- cv$oof$real - cv$oof$pred
err_rf <- cv_rf$oof$real - cv_rf$oof$pred

rmse_nulo <- sqrt(mean((y - mean(y))^2))
rmses <- tibble(
  conjunto = c("Train (in-sample)", "Train (out-of-bag)", "Test simulado (CV, 5 folds)"),
  xgb      = c(rmse_train_xgb, NA, cv$rmse),
  rf       = c(rmse_train_rf, rmse_oob_rf, cv_rf$rmse)
)
rmses
rmse_nulo
# El bosque casi memoriza su train (hojas de un viaje); el boosting, con
# árboles más pequeños y un número de rondas elegido por CV, mucho menos. En los
# dos la cifra honesta es la de validación cruzada.

# 3. Estadísticas de y y de los errores ---------------------------------------------
tabla <- bind_rows(
  `Gasto (y, train)`       = estadisticas(y),
  `Error CV (real - pred)` = estadisticas(err),
  `|Error| CV`             = estadisticas(abs(err)),
  `|Error| CV del random forest` = estadisticas(abs(err_rf)),
  .id = "variable"
)
tabla

contexto <- list(
  r2_cv         = 1 - (cv$rmse / sd(y))^2,     # varianza explicada fuera de muestra
  r2_cv_rf      = 1 - (cv_rf$rmse / sd(y))^2,
  rmse_sd       = cv$rmse / sd(y),
  rmse_media    = cv$rmse / mean(y),
  rmse_mediana  = cv$rmse / median(y),
  abs_cuantiles = quantile(abs(err), c(.5, .9, .95)),
  abs_cuantiles_rf = quantile(abs(err_rf), c(.5, .9, .95))
)
contexto

# 4. ¿Dónde se equivoca? -----------------------------------------------------------------
oof <- cv$oof |>
  mutate(error = real - pred) |>
  left_join(cv_rf$oof |> transmute(ID, pred_rf = pred, error_rf = real - pred), by = "ID") |>
  left_join(train |> select(ID, NPERNOC, MIEMV, PAISDEST, ALOJAPRIN, PAQUETE, TIPOVIAJ),
            by = "ID")

# 4.1 Por tramo de gasto real: ¿qué parte del error cuadrático total aporta cada
#     tramo? (el RMSE es la raíz de la media de error^2, así que unos pocos
#     errores enormes pesan más que muchos pequeños). Con los dos modelos, para
#     ver dónde gana el boosting.
cortes <- quantile(y, c(0, .25, .5, .75, .95, 1))
por_tramo <- oof |>
  mutate(tramo = cut(real, cortes, include.lowest = TRUE,
                     labels = c("25 % más baratos", "25-50 %", "50-75 %", "75-95 %", "5 % más caros"))) |>
  group_by(tramo) |>
  summarise(viajes = n(), gasto_medio = mean(real), rmse = rmse(real, pred),
            rmse_rf = rmse(real, pred_rf), error_medio = mean(error),
            error_medio_rf = mean(error_rf), error_abs_mediano = median(abs(error)),
            error_cuadratico = sum(error^2), error_cuadratico_rf = sum(error_rf^2)) |>
  mutate(parte_error = error_cuadratico / sum(error_cuadratico),
         parte_mejora = (error_cuadratico_rf - error_cuadratico) /
           sum(error_cuadratico_rf - error_cuadratico))
por_tramo

# 4.2 Por destino: los viajes al extranjero son más caros y más variables.
por_destino <- oof |>
  mutate(destino = if_else(PAISDEST == "España", "España", "Extranjero")) |>
  group_by(destino) |>
  summarise(viajes = n(), gasto_medio = mean(real), rmse = rmse(real, pred),
            rmse_rf = rmse(real, pred_rf), error_medio = mean(error),
            error_abs_mediano = median(abs(error)))
por_destino

# 4.3 Los peores errores: viajes caros (gasto muy por encima de lo habitual para
#     sus características) que el modelo predice en la zona típica.
peores <- oof |>
  slice_max(abs(error), n = 5) |>
  select(real, pred, pred_rf, error, NPERNOC, MIEMV, PAISDEST, ALOJAPRIN, PAQUETE)
peores

contexto$p95 <- unname(cortes[["95%"]])

# 5. Guardar ---------------------------------------------------------------------------
saveRDS(list(modelo = cv$nombre, rmses = rmses, rmse_nulo = rmse_nulo,
             por_fold = cv$por_fold, por_fold_rf = cv_rf$por_fold, tabla = tabla,
             contexto = contexto, importancia = importancia,
             oof = oof |> select(ID, real, pred, error, pred_rf),
             por_tramo = por_tramo, por_destino = por_destino, peores = peores),
        here("data", "processed", "09_resultados.rds"))
