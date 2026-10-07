# ==============================================================================
# 07_baseline.R - Modelo de referencia (baseline) y primer envío a Kaggle
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/03_datos.rds, data/processed/folds.rds
# Salida:  submissions/AAAA-MM-DD_baseline_rf.csv
#
# Un baseline es un modelo sencillo y razonable, sin optimizar. Sirve para:
#   1. tener ya una puntuación en Kaggle,
#   2. comprobar que todo el proceso funciona (formato, IDs...),
#   3. ser la vara de medir: cada decisión posterior (outliers, imputación,
#      variables nuevas, otros modelos) se compara con su RMSE de CV.
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(ranger)

# Datos: los últimos disponibles (03 = 02 sin cambios) con el tratamiento
# mínimo de NA, porque ranger no admite valores perdidos.
datos <- readRDS(here("data", "processed", "03_datos.rds")) |> preparar_minimo()
train <- datos |> filter(set == "train")
test  <- datos |> filter(set == "test")
vars  <- predictores(datos)
length(vars)  # 91 predictores

# 1. Modelo nulo: predecir siempre la media --------------------------------------
# Es el peor modelo razonable: cualquier modelo útil debe mejorarlo.
nulo <- function(entreno, nuevos) rep(mean(entreno$GASTOFI_TOTAL), nrow(nuevos))
cv_nulo <- evaluar_cv(train, nulo, "Nulo (media)")

# 2. Random Forest ----------------------------------------------------------------
# Por qué Random Forest como baseline: admite variables categóricas y numéricas,
# capta relaciones no lineales e interacciones, casi no necesita ajuste y es
# rápido. Hiperparámetros por defecto (500 árboles).
# respect.unordered.factors = "order": en cada corte ordena las categorías por
# el gasto medio, que es lo adecuado para factores con muchos niveles (PROVDEST).
ajustar_rf <- function(entreno, en_log = FALSE, importance = "none") {
  y <- entreno$GASTOFI_TOTAL
  if (en_log) y <- log(y)
  m <- ranger(x = entreno[vars], y = y, num.trees = 500,
              respect.unordered.factors = "order", importance = importance,
              seed = SEMILLA, num.threads = HILOS, verbose = FALSE)
  # Al deshacer el logaritmo, exp(predicción) estima la MEDIANA del gasto, no la
  # media, y se queda corta. El "smearing" de Duan lo corrige multiplicando por
  # la media de exp(residuos). Se usan los residuos OOB (calculados con árboles
  # que no vieron ese viaje) para no ser optimistas.
  m$correccion <- if (en_log) mean(exp(y - m$predictions)) else 1
  m$en_log <- en_log
  m
}

predecir_rf <- function(m, nuevos) {
  p <- predict(m, nuevos[vars], num.threads = HILOS)$predictions
  if (m$en_log) exp(p) * m$correccion else p
}

# rf_euros es exactamente rf_baseline() de 00_funciones.R, que usan las demás
# fases para evaluar sus cambios.
rf_euros <- rf_baseline
rf_log   <- function(entreno, nuevos) predecir_rf(ajustar_rf(entreno, en_log = TRUE), nuevos)

# 2.1 Gasto en euros
cv_rf <- evaluar_cv(train, rf_euros, "Random Forest (euros)")

# 2.2 Gasto en logaritmo (opción 3 de la clase 4: estimación robusta frente a
#     los gastos extremos). La métrica sigue siendo el RMSE en euros.
cv_rf_log <- evaluar_cv(train, rf_log, "Random Forest (log + smearing)")

# 3. ¿Cuánto importa agrupar los duplicados? ------------------------------------
# Misma validación pero con folds aleatorios por fila (sin respetar grupo_dup).
# Si el RMSE sale más bajo, es la parte "optimista" que evitan los folds por
# grupos: el modelo acierta viajes porque ya ha visto sus copias.
set.seed(SEMILLA)
folds_aleatorios <- train |> transmute(ID, fold = sample(rep(1:5, length.out = n())))
cv_rf_aleat <- evaluar_cv(train, rf_euros, "RF euros (folds sin agrupar)",
                          folds = folds_aleatorios)

# 4. Resumen -------------------------------------------------------------------
resumen <- tibble(
  modelo  = c(cv_nulo$nombre, cv_rf$nombre, cv_rf_log$nombre, cv_rf_aleat$nombre),
  rmse_cv = c(cv_nulo$rmse, cv_rf$rmse, cv_rf_log$rmse, cv_rf_aleat$rmse),
  sd_folds = c(cv_nulo$rmse_sd, cv_rf$rmse_sd, cv_rf_log$rmse_sd, cv_rf_aleat$rmse_sd)
) |>
  mutate(mejora_vs_nulo = scales::percent(1 - rmse_cv / cv_nulo$rmse, accuracy = 0.1))
resumen

# 5. Modelo final y predicción del test ------------------------------------------
# Se elige la versión (euros o log) con menor RMSE de CV y se entrena con TODO
# train. La importancia (impureza) dice qué variables usa más el bosque: es una
# primera pista para la fase de selección de variables (embedded, lab 5.2.3).
usar_log <- cv_rf_log$rmse < cv_rf$rmse
modelo_final <- ajustar_rf(train, en_log = usar_log, importance = "impurity")
pred_test <- predecir_rf(modelo_final, test)

# Comprobación: las predicciones deben parecerse a la distribución del gasto.
summary(pred_test)
summary(train$GASTOFI_TOTAL)

importancia <- tibble(variable = names(modelo_final$variable.importance),
                      importancia = modelo_final$variable.importance) |>
  arrange(desc(importancia))

importancia |>
  slice_max(importancia, n = 15) |>
  ggplot(aes(importancia, fct_reorder(variable, importancia))) +
  geom_col(fill = "steelblue") +
  labs(title = "Baseline: 15 variables más importantes (Random Forest)",
       x = "Importancia (reducción de impureza)", y = NULL) +
  theme_minimal()

# Resultados para el informe (reports/secciones/07_modelos.Rmd)
saveRDS(list(resumen = resumen, importancia = importancia, usar_log = usar_log,
             pred_test = summary(pred_test)),
        here("data", "processed", "07_resultados.rds"))

# 6. Fichero para Kaggle ---------------------------------------------------------
escribir_submission(test$ID, pred_test, "baseline_rf")

# Fila para copiar en submissions/registro.md (añadir el RMSE público al subirlo)
cat(sprintf("| %s | | %s_baseline_rf.csv | Random Forest baseline (%s, 500 árboles, NA mínimos) | %.2f | | |\n",
            Sys.Date(), Sys.Date(), if (usar_log) "log + smearing" else "euros",
            if (usar_log) cv_rf_log$rmse else cv_rf$rmse))
