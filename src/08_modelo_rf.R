# ==============================================================================
# 08_modelo_rf.R - Ajuste de hiperparámetros del random forest
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/04_datos.rds, data/processed/folds.rds
# Salida:  data/processed/08_resultados.rds
#          submissions/AAAA-MM-DD_rf_ajustado.csv
#
# El baseline (07) usa los hiperparámetros por defecto de ranger. Aquí se
# ajustan por validación cruzada (clase 4: el ajuste de hiperparámetros se hace
# con CV, nunca con el test), con los mismos folds que el resto de fases:
#   - mtry          : variables candidatas en cada corte (por defecto sqrt(88) = 9)
#   - min.node.size : tamaño mínimo de una hoja (por defecto 5 en regresión)
#   - num.trees     : número de árboles (por defecto 500)
#
# El resultado se fija en rf_ajustado() (00_funciones.R), que es el modelo con
# el que se evalúan las variables nuevas de la fase de features.
#
# Tiempo de ejecución: unos 45 minutos (24 combinaciones x 5 folds).
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(ranger)

datos <- readRDS(here("data", "processed", "04_datos.rds")) |> preparar_minimo()
train <- datos |> filter(set == "train")
test  <- datos |> filter(set == "test")
vars  <- predictores(datos)
p     <- length(vars)  # 88

# rf_baseline() con los hiperparámetros que se indiquen (NULL = valor por defecto)
rf <- function(mtry = NULL, min_node = NULL, num_trees = 500) {
  function(entreno, nuevos) {
    rf_baseline(entreno, nuevos, mtry = mtry, min.node.size = min_node, num.trees = num_trees)
  }
}
a_tabla <- function(lista) {
  tibble(modelo = map_chr(lista, "nombre"), rmse_cv = map_dbl(lista, "rmse"),
         sd_folds = map_dbl(lista, "rmse_sd"))
}

# 1. Pista: una variable derivada de NPERNOC "mejora" el baseline -----------------
# Al probar ideas para la fase de features apareció algo raro: añadir log(NPERNOC)
# baja el RMSE del baseline unos 18 €. Un árbol puede hacer esos cortes solo, así
# que la columna no aporta información nueva. Lo que cambia es la PROBABILIDAD
# de que las noches entren en el sorteo de mtry variables de cada corte: con
# mtry = 9 de 88, NPERNOC solo es candidata en 1 de cada 10 cortes. Si la
# explicación es correcta, subir mtry debe ganar más que añadir la columna.
con_log <- \(d) d |> mutate(log_noches = log(NPERNOC))
pista <- a_tabla(list(
  evaluar_cv(train, rf(),                                     "Baseline (mtry 9)"),
  evaluar_cv(train, \(e, n) rf()(con_log(e), con_log(n)),     "Baseline + log(NPERNOC)"),
  evaluar_cv(train, rf(mtry = 30),                            "mtry 30, sin columna extra")
))
pista

# 2. Rejilla mtry x min.node.size (500 árboles) ---------------------------------
# mtry: de la raíz cuadrada (9) a todas las variables (88 = bagging puro).
# min.node.size: hojas más pequeñas (1) permiten afinar más; más grandes (20)
# suavizan y pueden ayudar con los gastos extremos.
rejilla <- expand_grid(mtry = c(9, 20, 30, 45, 60, p), min_node = c(1, 5, 10, 20))
cv_rejilla <- pmap(rejilla, \(mtry, min_node) {
  evaluar_cv(train, rf(mtry, min_node), sprintf("mtry %2d, nodo %2d", mtry, min_node))
})
rejilla <- rejilla |>
  mutate(num_trees = 500,
         rmse_cv  = map_dbl(cv_rejilla, "rmse"),
         sd_folds = map_dbl(cv_rejilla, "rmse_sd"))
rejilla |> arrange(rmse_cv) |> print(n = Inf)

ggplot(rejilla, aes(mtry, rmse_cv, colour = factor(min_node))) +
  geom_line() + geom_point() +
  labs(title = "RMSE de validación cruzada según mtry y tamaño mínimo de hoja",
       x = "mtry (variables candidatas por corte)", y = "RMSE CV (€)",
       colour = "min.node.size") +
  theme_minimal()

mejor <- rejilla |> slice_min(rmse_cv, n = 1, with_ties = FALSE)
mejor

# 3. Número de árboles con la mejor combinación ----------------------------------
# Más árboles nunca empeoran un random forest, solo reducen la varianza; el
# coste es tiempo. Regla: se pasa de 500 solo si la mejora supera 1 €.
arboles <- a_tabla(list(
  cv_rejilla[[which(rejilla$mtry == mejor$mtry & rejilla$min_node == mejor$min_node)]],
  evaluar_cv(train, rf(mejor$mtry, mejor$min_node, 1000),
             sprintf("mtry %d, nodo %d, 1000 árboles", mejor$mtry, mejor$min_node)),
  evaluar_cv(train, rf(mejor$mtry, mejor$min_node, 2000),
             sprintf("mtry %d, nodo %d, 2000 árboles", mejor$mtry, mejor$min_node))
)) |>
  mutate(num_trees = c(500, 1000, 2000))
arboles
mejor_trees <- if (min(arboles$rmse_cv) < arboles$rmse_cv[1] - 1) {
  arboles$num_trees[which.min(arboles$rmse_cv)]
} else 500

elegido <- list(mtry = mejor$mtry, min_node = mejor$min_node, num_trees = mejor_trees)
elegido  # -> copiar en RF_AJUSTADO (00_funciones.R)

# 4. Modelo final ------------------------------------------------------------------
cv_final <- evaluar_cv(train, rf(elegido$mtry, elegido$min_node, elegido$num_trees),
                       "Random forest ajustado")

modelo_final <- ranger(x = train[vars], y = train$GASTOFI_TOTAL,
                       num.trees = elegido$num_trees, mtry = elegido$mtry,
                       min.node.size = elegido$min_node,
                       respect.unordered.factors = "order", importance = "impurity",
                       seed = SEMILLA, num.threads = HILOS, verbose = FALSE)
sqrt(modelo_final$prediction.error)  # RMSE out-of-bag: debe parecerse al de CV
pred_test <- predict(modelo_final, test[vars], num.threads = HILOS)$predictions
summary(pred_test)
summary(train$GASTOFI_TOTAL)

# ¿Cambia qué variables usa el bosque? Comparación con la importancia del baseline.
importancia <- tibble(variable = names(modelo_final$variable.importance),
                      importancia = modelo_final$variable.importance) |>
  arrange(desc(importancia)) |>
  mutate(puesto = row_number()) |>
  left_join(readRDS(here("data", "processed", "07_resultados.rds"))$importancia |>
              mutate(puesto_baseline = row_number()) |>
              select(variable, puesto_baseline),
            by = "variable")
importancia |> slice_head(n = 15)

# 5. Guardar -----------------------------------------------------------------------
saveRDS(
  list(
    pista       = pista,
    rejilla     = rejilla,
    arboles     = arboles,
    elegido     = elegido,
    cv_final    = cv_final[c("rmse", "rmse_sd", "por_fold")],
    oof         = cv_final$oof,          # predicciones fuera de fold, para ensembles
    rmse_oob    = sqrt(modelo_final$prediction.error),
    importancia = importancia,
    pred_test   = summary(pred_test)
  ),
  here("data", "processed", "08_resultados.rds")
)

# 6. Fichero para Kaggle -----------------------------------------------------------
escribir_submission(test$ID, pred_test, "rf_ajustado")

# Fila para submissions/registro.md (añadir el RMSE público al subirlo)
cat(sprintf("| %s | | %s_rf_ajustado.csv | RF ajustado por CV (mtry %d, hoja mín. %d, %d árboles) | %.2f | | |\n",
            Sys.Date(), Sys.Date(), elegido$mtry, elegido$min_node, elegido$num_trees,
            cv_final$rmse))
