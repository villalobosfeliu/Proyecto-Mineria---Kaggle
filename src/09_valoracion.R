# ==============================================================================
# 09_valoracion.R - Valoración del modelo actual
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, data/processed/folds.rds
# Salida:  data/processed/09_resultados.rds
#
# Lo que pidió el profesor para valorar un modelo de regresión: el RMSE en
# train y en test, puesto en contexto con las estadísticas descriptivas (mínimo,
# máximo, media, mediana, cuartiles y desviación) del gasto en train. Como el
# test de Kaggle no tiene el gasto, el "test" se simula con la validación
# cruzada (mismos folds que todas las fases) y se añade el RMSE out-of-bag.
# También se describen los errores, porque el RMSE lo dominan los viajes caros.
#
# Se aplica al modelo que se enviaría ahora mismo: rf_ajustado() sobre los datos
# con las variables nuevas (05). Cuando se elija el modelo definitivo, basta
# cambiar el modelo y los datos aquí.
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(ranger)

d     <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
train <- d |> filter(set == "train")
vars  <- predictores(d)
y     <- train$GASTOFI_TOTAL

estadisticas <- function(x) {
  tibble(min = min(x), Q1 = unname(quantile(x, .25)), mediana = median(x), media = mean(x),
         Q3 = unname(quantile(x, .75)), max = max(x), sd = sd(x))
}

# 1. RMSE en train: el modelo final entrenado con todo train, evaluado sobre
#    esos mismos viajes (in-sample) y sobre los que cada árbol no vio (OOB).
modelo <- ranger(x = train[vars], y = y, num.trees = RF_AJUSTADO$num.trees,
                 mtry = RF_AJUSTADO$mtry, min.node.size = RF_AJUSTADO$min.node.size,
                 respect.unordered.factors = "order", importance = "impurity",
                 seed = SEMILLA, num.threads = HILOS, verbose = FALSE)
rmse_train <- rmse(y, predict(modelo, train[vars], num.threads = HILOS)$predictions)
rmse_oob   <- sqrt(modelo$prediction.error)

# Importancia de cada variable (reducción de impureza) y su parte acumulada,
# para el diagrama de Pareto del informe: ¿cuántas variables concentran la
# mayor parte de lo que usa el bosque?
importancia <- tibble(variable = names(modelo$variable.importance),
                      importancia = modelo$variable.importance) |>
  arrange(desc(importancia)) |>
  mutate(puesto = row_number(),
         parte = importancia / sum(importancia),
         acumulada = cumsum(parte),
         nueva = variable %in% readRDS(here("data", "processed", "05_resultados.rds"))$vars_finales)
importancia |> slice_head(n = 15)
cat("Variables necesarias para el 80 % / 90 % de la importancia:",
    which(importancia$acumulada >= 0.8)[1], "/", which(importancia$acumulada >= 0.9)[1], "\n")

# 2. RMSE en "test": validación cruzada (cada viaje predicho por un modelo que
#    no lo ha visto).
cv  <- evaluar_cv(train, rf_ajustado, "RF ajustado + variables (05)")
err <- cv$oof$real - cv$oof$pred

rmses <- tibble(
  conjunto = c("Train (in-sample)", "Train (out-of-bag)", "Test simulado (CV, 5 folds)",
               "Modelo nulo (media)"),
  rmse     = c(rmse_train, rmse_oob, cv$rmse, sqrt(mean((y - mean(y))^2)))
)
rmses
# In-sample sale muy bajo porque un random forest casi memoriza su train: la
# cifra honesta es la de CV, y el OOB la confirma.

# 3. Estadísticas de y y de los errores ---------------------------------------------
tabla <- bind_rows(
  `Gasto (y, train)`      = estadisticas(y),
  `Error CV (real - pred)` = estadisticas(err),
  `|Error| CV`             = estadisticas(abs(err)),
  .id = "variable"
)
tabla

contexto <- list(
  r2_cv         = 1 - (cv$rmse / sd(y))^2,     # varianza explicada fuera de muestra
  rmse_sd       = cv$rmse / sd(y),
  rmse_media    = cv$rmse / mean(y),
  rmse_mediana  = cv$rmse / median(y),
  abs_cuantiles = quantile(abs(err), c(.5, .9, .95))
)
contexto

# 4. ¿Dónde se equivoca? -----------------------------------------------------------------
oof <- cv$oof |>
  mutate(error = real - pred) |>
  left_join(train |> select(ID, NPERNOC, MIEMV, PAISDEST, ALOJAPRIN, PAQUETE, TIPOVIAJ),
            by = "ID")

# 4.1 Por tramo de gasto real: ¿qué parte del error cuadrático total aporta cada
#     tramo? (el RMSE es la raíz de la media de error^2, así que unos pocos
#     errores enormes pesan más que muchos pequeños).
cortes <- quantile(y, c(0, .25, .5, .75, .95, 1))
por_tramo <- oof |>
  mutate(tramo = cut(real, cortes, include.lowest = TRUE,
                     labels = c("25 % más baratos", "25-50 %", "50-75 %", "75-95 %", "5 % más caros"))) |>
  group_by(tramo) |>
  summarise(viajes = n(), gasto_medio = mean(real), rmse = rmse(real, pred),
            error_medio = mean(error), error_abs_mediano = median(abs(error)),
            error_cuadratico = sum(error^2)) |>
  mutate(parte_error = error_cuadratico / sum(error_cuadratico))
por_tramo

# 4.2 Por destino: los viajes al extranjero son más caros y más variables.
por_destino <- oof |>
  mutate(destino = if_else(PAISDEST == "España", "España", "Extranjero")) |>
  group_by(destino) |>
  summarise(viajes = n(), gasto_medio = mean(real), rmse = rmse(real, pred),
            error_medio = mean(error), error_abs_mediano = median(abs(error)))
por_destino

# 4.3 Los peores errores: viajes caros (gasto muy por encima de lo habitual para
#     sus características) que el modelo predice en la zona típica.
peores <- oof |>
  slice_max(abs(error), n = 5) |>
  select(real, pred, error, NPERNOC, MIEMV, PAISDEST, ALOJAPRIN, PAQUETE)
peores

contexto$p95 <- unname(cortes[["95%"]])

# 5. Guardar ---------------------------------------------------------------------------
saveRDS(list(modelo = cv$nombre, rmses = rmses, por_fold = cv$por_fold, tabla = tabla,
             contexto = contexto, importancia = importancia, oof = oof |> select(ID, real, pred, error),
             por_tramo = por_tramo, por_destino = por_destino, peores = peores),
        here("data", "processed", "09_resultados.rds"))
