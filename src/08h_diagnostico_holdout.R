# ==============================================================================
# 08h_diagnostico_holdout.R - Diagnóstico del XGBoost final con un test interno
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds
# Salida:  data/processed/08h_test_interno_pred.csv   (predicciones, formato Kaggle)
#          data/processed/08h_test_interno_real.csv   (gasto real, "la solución")
#          data/processed/08h_resultados.rds
#
# Consejos del profesor para entender por qué el RMSE es alto:
#   1. Controlar el RMSE con un train y un test INTERNOS: se aparta una parte de
#      train.csv, se entrena con el resto y las predicciones del test interno se
#      escriben en un fichero aparte, con el mismo formato que una submission.
#      Después se evalúan leyendo ese fichero y el de los valores reales, como
#      hace Kaggle con el test de verdad.
#   2. Comparar real y predicho no solo con el RMSE: también con la MEDIA y la
#      MEDIANA del error, en total y por tramos de gasto. Si la mediana es mucho
#      más pequeña que la media, el error lo hacen unos pocos viajes; si la
#      mediana del error con signo se aleja de 0, el modelo se equivoca siempre
#      hacia el mismo lado (sesgo sistemático), no por azar.
#   3. Qué variables hacen alto el RMSE en los viajes caros: ya está en
#      08c_viajes_caros.R.
#
# El reparto train / test interno sigue la plantilla de regresión del laboratorio
# (Boosting-Mejorado.R): 80 % / 20 % y estratificado por el gasto, como hace
# createDataPartition() (mismo reparto de viajes baratos y caros en las dos
# partes). A diferencia de la plantilla, se reparten GRUPOS de viajes duplicados
# (grupo_dup), no viajes sueltos: si una copia de un viaje cae en train y otra en
# el test interno, el modelo "conoce la respuesta" y el error sale optimista
# (mismo criterio que los folds de 06_validacion.R).
#
# Un solo reparto de ~1.200 viajes da un RMSE ruidoso (los pocos viajes caros que
# caigan en el test interno lo mueven mucho), así que se repite con 5 semillas
# para ver cuánto varía. Las tablas detalladas son las del primer reparto.
#
# El modelo es el XGBoost final del equipo (XGB_TWEEDIE de 00_funciones.R, CV
# 156,81) sin ningún cambio. Este script no cambia ningún modelo.
#
# Tiempo de ejecución: unos 5 minutos (6 XGBoost de 1.200 rondas).
# ==============================================================================

source(here::here("src", "00_funciones.R"))

datos <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
train <- datos |> filter(set == "train")

# Modelo a diagnosticar: se entrena una vez y predice train interno y test interno
ajustar  <- function(entreno) xgb_entrenar(XGB_TWEEDIE, entreno)
predecir <- function(modelo, nuevos) xgb_predecir(modelo, XGB_TWEEDIE, nuevos)
NOMBRE_MODELO <- "XGBoost final (Tweedie)"

PROP_TEST <- 0.2
SEMILLAS  <- SEMILLA + 0:4   # el primer reparto es el que se analiza en detalle

# 1. Reparto train / test interno ------------------------------------------------
# Estratificado por el gasto, repartiendo grupos de duplicados enteros: se
# ordenan los grupos por su gasto medio en 10 estratos (deciles) y en cada
# estrato se aparta al azar el 20 % de los grupos.
repartir <- function(semilla) {
  set.seed(semilla)
  grupos_test <- train |>
    group_by(grupo_dup) |>
    summarise(gasto = mean(GASTOFI_TOTAL), .groups = "drop") |>
    mutate(estrato = ntile(gasto, 10)) |>
    group_by(estrato) |>
    slice_sample(prop = PROP_TEST) |>
    pull(grupo_dup)
  train$grupo_dup %in% grupos_test
}

# 2. Métricas: RMSE, media y mediana del error ------------------------------------
# error = predicho - real (positivo: el modelo se pasa; negativo: se queda corto)
metricas <- function(real, pred) {
  error <- pred - real
  tibble(
    n                  = length(real),
    rmse               = sqrt(mean(error^2)),
    media_error_abs    = mean(abs(error)),     # MAE
    mediana_error_abs  = median(abs(error)),
    media_error        = mean(error),          # sesgo medio
    mediana_error      = median(error),        # sesgo del viaje típico
    r2                 = 1 - sum(error^2) / sum((real - mean(real))^2)
  )
}

# Tramos de gasto real (los límites se calculan con el train interno)
CORTES_TRAMOS <- c(0.5, 0.75, 0.9, 0.95, 0.99)
ETIQUETAS_TRAMOS <- c("0-50 %", "50-75 %", "75-90 %", "90-95 %", "95-99 %", "1 % más caro")
asignar_tramo <- function(gasto, limites) {
  cut(gasto, c(-Inf, limites, Inf), labels = ETIQUETAS_TRAMOS, right = FALSE)
}

# 3. Reparto principal: entrenar, predecir y escribir los ficheros aparte ----------
en_test <- repartir(SEMILLAS[1])
train_int <- train[!en_test, ]
test_int  <- train[en_test, ]
cat(sprintf("Train interno: %d viajes; test interno: %d viajes (%.1f %%)\n",
            nrow(train_int), nrow(test_int), 100 * mean(en_test)))
stopifnot(  # ningún grupo de duplicados en las dos partes
  length(intersect(train_int$grupo_dup, test_int$grupo_dup)) == 0
)
# El reparto estratificado deja una distribución del gasto parecida en las dos partes
bind_rows(
  train_int |> summarise(parte = "train interno", across(GASTOFI_TOTAL, list(
    media = mean, mediana = median, p90 = \(x) quantile(x, 0.9), p99 = \(x) quantile(x, 0.99), max = max))),
  test_int |> summarise(parte = "test interno", across(GASTOFI_TOTAL, list(
    media = mean, mediana = median, p90 = \(x) quantile(x, 0.9), p99 = \(x) quantile(x, 0.99), max = max)))
)

modelo <- ajustar(train_int)
pred_train_int <- predecir(modelo, train_int)
pred_test_int  <- predecir(modelo, test_int)

# Ficheros aparte, como una submission y la solución que guarda Kaggle
ruta_pred <- here("data", "processed", "08h_test_interno_pred.csv")
ruta_real <- here("data", "processed", "08h_test_interno_real.csv")
tibble(ID = test_int$ID, GASTOFI_TOTAL = round(pred_test_int, 2)) |> write_csv(ruta_pred)
tibble(ID = test_int$ID, GASTOFI_TOTAL = test_int$GASTOFI_TOTAL) |> write_csv(ruta_real)

# 4. Evaluación leyendo los ficheros (como hace Kaggle) ----------------------------
sub  <- read_csv(ruta_pred, show_col_types = FALSE)
sol  <- read_csv(ruta_real, show_col_types = FALSE)
evaluacion <- inner_join(sol, sub, by = "ID", suffix = c("_real", "_pred"))
stopifnot(nrow(evaluacion) == nrow(sol), !anyNA(evaluacion))
cat(sprintf("RMSE del test interno, leído de los ficheros: %.2f €\n",
            rmse(evaluacion$GASTOFI_TOTAL_real, evaluacion$GASTOFI_TOTAL_pred)))

# 4.1 Train interno frente a test interno (¿sobreajusta?), como en la plantilla
limites <- quantile(train_int$GASTOFI_TOTAL, CORTES_TRAMOS)
predicciones <- bind_rows(
  tibble(parte = "train interno", ID = train_int$ID, real = train_int$GASTOFI_TOTAL,
         pred = pred_train_int),
  tibble(parte = "test interno", ID = evaluacion$ID, real = evaluacion$GASTOFI_TOTAL_real,
         pred = evaluacion$GASTOFI_TOTAL_pred)
) |>
  mutate(parte = fct_inorder(parte), tramo = asignar_tramo(real, limites))

comparativa <- predicciones |>
  group_by(parte) |>
  summarise(metricas(real, pred))
comparativa
# En el XGBoost, el train interno siempre sale mucho mejor: el modelo ha visto
# esos viajes. Lo que importa es el error del test interno (ver 08f_sobreajuste.R:
# la configuración con menos error en validación no es la de menos diferencia).

# 4.2 Media frente a mediana del error, por tramos de gasto real (test interno)
por_tramo <- predicciones |>
  filter(parte == "test interno") |>
  group_by(tramo) |>
  summarise(gasto_medio = mean(real), metricas(real, pred)) |>
  mutate(pct_error_cuadratico = 100 * n * rmse^2 / sum(n * rmse^2))
por_tramo
# Lectura:
# - mediana_error_abs mucho menor que media_error_abs (y que el RMSE): el viaje
#   típico se predice bien y el error lo concentran unos pocos viajes.
# - mediana_error cerca de 0: los errores van hacia los dos lados (ruido).
#   mediana_error muy negativa: el modelo se queda corto en casi todos los viajes
#   del tramo (sesgo sistemático, no mala suerte).

# 4.3 ¿Cuántos viajes hacen la mitad del error cuadrático?
concentracion <- predicciones |>
  filter(parte == "test interno") |>
  mutate(error2 = (pred - real)^2) |>
  arrange(desc(error2)) |>
  mutate(acumulado = cumsum(error2) / sum(error2))
viajes_mitad_error <- which(concentracion$acumulado >= 0.5)[1]
cat(sprintf("La mitad del error cuadrático del test interno la hacen %d de %d viajes (%.1f %%)\n",
            viajes_mitad_error, nrow(concentracion),
            100 * viajes_mitad_error / nrow(concentracion)))
# Los 20 viajes con más error: ¿qué tienen en común? (variables de 08c_viajes_caros.R)
peores <- concentracion |>
  slice_head(n = 20) |>
  left_join(test_int |> select(ID, NPERNOC, N_PARTIDAS_GASTO, EXTRANJERO, ALOJAPRIN,
                               PAQUETE, MOTIV, TRANSPRIN), by = "ID") |>
  mutate(error = pred - real) |>
  select(ID, real, pred, error, tramo, NPERNOC, N_PARTIDAS_GASTO, EXTRANJERO,
         ALOJAPRIN, PAQUETE, MOTIV, TRANSPRIN)
peores

# 4.4 Real frente a predicho (gráfico de la plantilla), en escala logarítmica para
#     que se vean los viajes baratos y los caros
grafico_real_pred <- predicciones |>
  filter(parte == "test interno") |>
  ggplot(aes(real, pred)) +
  geom_point(alpha = 0.4, colour = "steelblue") +
  geom_abline(slope = 1, intercept = 0, colour = "darkorange", linewidth = 1, linetype = "dashed") +
  scale_x_log10() + scale_y_log10() +
  labs(title = sprintf("%s: test interno (RMSE = %.1f €)", NOMBRE_MODELO,
                       comparativa$rmse[comparativa$parte == "test interno"]),
       x = "Gasto real (€, escala log)", y = "Gasto predicho (€, escala log)") +
  theme_minimal()
grafico_real_pred
# Por encima de unos 1.500 € los puntos quedan por debajo de la diagonal: el
# modelo infrapredice los viajes caros.

# 5. Variabilidad: el mismo diagnóstico con 5 repartos distintos --------------------
repeticiones <- map(SEMILLAS, \(s) {
  en_t <- repartir(s)
  m <- ajustar(train[!en_t, ])
  p <- predecir(m, train[en_t, ])
  lim <- quantile(train$GASTOFI_TOTAL[!en_t], CORTES_TRAMOS)
  real <- train$GASTOFI_TOTAL[en_t]
  caros <- real >= lim[["95%"]]
  bind_cols(
    tibble(semilla = s),
    metricas(real, p) |> select(n, rmse, media_error_abs, mediana_error_abs, mediana_error),
    tibble(rmse_5pct_caros = rmse(real[caros], p[caros]),
           rmse_sin_5pct_caros = rmse(real[!caros], p[!caros]),
           gasto_max = max(real))
  )
}) |> list_rbind()
repeticiones
repeticiones |> summarise(across(c(rmse, mediana_error_abs, rmse_5pct_caros), list(media = mean, min = min, max = max)))
# El RMSE cambia mucho de un reparto a otro y la mediana del error casi nada:
# lo que mueve el RMSE es cuántos viajes muy caros caen en el test interno. Es lo
# mismo que pasa con la nota pública de Kaggle (~755 viajes).

# 6. Guardar -------------------------------------------------------------------------
saveRDS(
  list(
    modelo        = NOMBRE_MODELO,
    config        = XGB_TWEEDIE,
    limites       = limites,
    comparativa   = comparativa,
    por_tramo     = por_tramo,
    viajes_mitad_error = viajes_mitad_error,
    peores        = peores,
    repeticiones  = repeticiones,
    predicciones  = predicciones
  ),
  here("data", "processed", "08h_resultados.rds")
)
