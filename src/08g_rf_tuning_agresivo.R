# ==============================================================================
# 08g_rf_tuning_agresivo.R - Random forest con parametrización agresiva y CV de 10
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, data/processed/folds.rds
# Salida:  data/processed/folds10.rds          (10 folds agrupados; NO sustituye a folds.rds)
#          data/processed/08g_resultados.rds
#          submissions/AAAA-MM-DD_rf_agresivo_cv10.csv
#
# Adapta el script RF.R de la asignatura, como indicó el profesor:
#   - Líneas 94-119 (rejilla de ranger evaluada con el error out-of-bag) con una
#     PARAMETRIZACIÓN AGRESIVA: en lugar de 2-3 valores de un solo parámetro, se
#     recorre una rejilla amplia y con valores extremos de TODOS los
#     hiperparámetros que controlan el bosque (apuntes "Tips Bagging-Boosting"):
#       num.trees      de 50 a 5.000 árboles;
#       mtry           de 20 a p = 97 (este último es bagging puro);
#       max.depth      sin límite (0), 20 o 10 (árboles más o menos podados);
#       min.node.size  1, 3, 5 o 10 (hojas de un solo viaje hasta hojas grandes);
#       muestreo       bootstrap clásico (con reemplazo, 100 %) o submuestreo sin
#                      reemplazo del 63,2 % o del 80 % (sample.fraction, replace);
#       splitrule      "variance" (RF clásico) o "extratrees" (cortes aleatorios).
#   - Líneas 180-195 (caret::train con trainControl(method = "cv"), metric = "RMSE"
#     y tuneGrid) con VALIDACIÓN CRUZADA DE 10 FOLDS y method = "ranger" (ranger es
#     el algoritmo de referencia para RF; los apuntes indican que ranger no hace CV
#     por sí mismo y que para eso se usa caret).
#
# Dos fases, porque recorrer toda la rejilla con CV de 10 serían ~2.000 ajustes:
#   1. Cribado barato con el error OOB (cada combinación se ajusta una sola vez).
#   2. Las combinaciones prometedoras se reevalúan con caret y CV de 10 folds, que
#      es la que decide. La OOB solo sirve para descartar: con viajes duplicados es
#      optimista (una copia del viaje fuera de la bolsa suele tener otra copia
#      dentro), por eso los 10 folds se hacen AGRUPADOS por grupo_dup, igual que
#      los 5 folds del equipo (06_validacion.R).
#
# Por qué no method = "rf" (randomForest, líneas 190-195 literales): un solo bosque
# de 100 árboles tarda ~4 minutos con estos datos; con ntree = 5.000 y 10 folds
# serían días de cálculo. ranger implementa el mismo algoritmo y es el que piden
# los apuntes. Se deja la llamada preparada (apartado 5, EJECUTAR_RANDOMFOREST).
#
# Comparación con el resto del equipo: el modelo elegido se evalúa también con
# evaluar_cv() y los 5 folds de siempre (apartado 4), que es el número que va al
# registro (RF ajustado + variables: 180,72; XGBoost final: 156,81).
#
# Paquetes: caret no estaba en renv.lock. Quien lo ejecute por primera vez:
#   install.packages("caret"); renv::snapshot()   y subir renv.lock.
#
# Tiempo de ejecución: ~1 h 15 min con 4 hilos (fase 1 ~30 min, fase 2 ~45 min).
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(ranger)
library(caret)

datos <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
train <- datos |> filter(set == "train")
test  <- datos |> filter(set == "test")
vars  <- predictores(datos)
p     <- length(vars)  # 97

# Muestreo de cada árbol: bootstrap (con reemplazo) o submuestreo sin reemplazo
MUESTREOS <- tribble(
  ~muestreo,          ~replace, ~sample.fraction,
  "bootstrap 100 %",  TRUE,     1,
  "sin reemplazo 63 %", FALSE,  0.632,
  "sin reemplazo 80 %", FALSE,  0.8
)

# Ajusta un ranger con una combinación de hiperparámetros (todo en un solo sitio
# para que las fases 1, 2 y el modelo final usen exactamente la misma llamada)
ajustar_rf <- function(datos_entreno, num.trees = 500, mtry, max.depth = 0,
                       min.node.size = 1, muestreo = "bootstrap 100 %",
                       splitrule = "variance") {
  m <- MUESTREOS[MUESTREOS$muestreo == muestreo, ]
  ranger(x = datos_entreno[vars], y = datos_entreno$GASTOFI_TOTAL,
         num.trees = num.trees, mtry = mtry, max.depth = max.depth,
         min.node.size = min.node.size, replace = m$replace,
         sample.fraction = m$sample.fraction, splitrule = splitrule,
         respect.unordered.factors = "order",
         seed = SEMILLA, num.threads = HILOS, verbose = FALSE)
}

# 1. Fase 1: rejilla agresiva con el error OOB (RF.R, líneas 94-119) ---------------
# Como en el script de clase: un modelo por combinación y su RMSE out-of-bag
# (sqrt(prediction.error)). El número de árboles no cambia la forma de cada
# árbol, solo cuánto se promedia, así que se fija en 500 para la rejilla y se
# estudia aparte (apartado 1.2) con los valores del script: 50 a 5.000.
param_grid <- expand_grid(
  mtry          = c(20, 30, 45, 60, 75, p),
  max.depth     = c(0, 20, 10),          # 0 = sin límite (por defecto)
  min.node.size = c(1, 3, 5, 10),
  muestreo      = MUESTREOS$muestreo
)
nrow(param_grid)  # 216 combinaciones

oob_error <- rep(NA, nrow(param_grid))
for (i in seq_len(nrow(param_grid))) {
  modelo <- ajustar_rf(train, num.trees = 500,
                       mtry          = param_grid$mtry[i],
                       max.depth     = param_grid$max.depth[i],
                       min.node.size = param_grid$min.node.size[i],
                       muestreo      = param_grid$muestreo[i])
  oob_error[i] <- sqrt(modelo$prediction.error)
  if (i %% 20 == 0) cat("Fase 1:", i, "de", nrow(param_grid), "\n")
}

resultados_oob <- param_grid |>
  mutate(oob_error = oob_error) |>
  arrange(oob_error)
resultados_oob |> print(n = 20)

# Efecto de cada hiperparámetro (media del OOB por valor): qué zona merece la CV
efecto_oob <- map(c("mtry", "max.depth", "min.node.size", "muestreo"), \(v) {
  resultados_oob |>
    group_by(valor = as.character(.data[[v]])) |>
    summarise(oob_medio = mean(oob_error), oob_min = min(oob_error)) |>
    mutate(parametro = v, .before = 1)
}) |> list_rbind()
efecto_oob |> print(n = Inf)

# 1.2 Número de árboles (valores del script: 50, 100, 500, 1.000, 5.000) con la
#     mejor combinación de la rejilla.
mejor_oob <- resultados_oob |> slice(1)
curva_arboles <- tibble(num.trees = c(50, 100, 500, 1000, 2000, 5000)) |>
  mutate(oob_error = map_dbl(num.trees, \(nt) {
    sqrt(ajustar_rf(train, num.trees = nt, mtry = mejor_oob$mtry,
                    max.depth = mejor_oob$max.depth,
                    min.node.size = mejor_oob$min.node.size,
                    muestreo = mejor_oob$muestreo)$prediction.error)
  }))
curva_arboles
# A partir de ~500 árboles el OOB apenas cambia: más árboles solo reducen la
# varianza del promedio (nunca empeoran un random forest), a costa de tiempo.

# 2. Fase 2: caret con CV de 10 folds (RF.R, líneas 180-195) ------------------------
# 2.1 Diez folds AGRUPADOS por grupo_dup (mismo criterio que 06_validacion.R).
#     Se guardan en un fichero nuevo: folds.rds (5 folds) no se toca.
K10 <- 10
set.seed(SEMILLA)
grupos10 <- train |>
  distinct(grupo_dup) |>
  mutate(fold = sample(rep(1:K10, length.out = n())))
folds10 <- train |>
  select(ID, grupo_dup) |>
  left_join(grupos10, by = "grupo_dup") |>
  select(ID, fold)
stopifnot(  # ningún grupo de duplicados repartido entre folds
  train |> left_join(folds10, by = "ID") |> group_by(grupo_dup) |>
    summarise(n = n_distinct(fold)) |> pull(n) |> max() == 1
)
saveRDS(folds10, here("data", "processed", "folds10.rds"))

# caret recibe los folds como índices de las filas de ENTRENAMIENTO de cada fold
fold_de_fila <- folds10$fold[match(train$ID, folds10$ID)]
indices_cv10 <- map(1:K10, \(k) which(fold_de_fila != k)) |>
  set_names(sprintf("Fold%02d", 1:K10))

train_ctrl <- trainControl(
  method          = "cv",          # validación cruzada
  number          = K10,           # 10 folds
  index           = indices_cv10,  # agrupados por grupo_dup
  savePredictions = "final",       # predicciones fuera de fold de la mejor combinación
  verboseIter     = FALSE
)

# 2.2 Candidatas: lo mejor de la fase 1. caret::train(method = "ranger") solo
#     admite en tuneGrid mtry, splitrule y min.node.size; max.depth y el muestreo
#     se pasan fijos, así que se lanza un train() por cada uno de los 2 mejores
#     "escenarios" (max.depth x muestreo) de la fase 1. En la rejilla de caret se
#     añade splitrule = "extratrees" (parte de la parametrización agresiva).
#     - Escenarios: el mejor de cada tipo de muestreo (los 2 mejores). No se
#       eligen simplemente las 2 primeras filas porque max.depth = 20 y "sin
#       límite" dan árboles casi idénticos con estos datos (1ª ejecución): el
#       segundo escenario repetía el primero.
#     - mtry: el mejor de la fase 1 y sus vecinos en la rejilla; min.node.size:
#       1, 5 y 10. En la 1ª ejecución las 15 mejores filas tenían todas mtry = 30,
#       así que tomar "los distintos del top" dejaba un solo valor de mtry.
top <- resultados_oob |> slice_head(n = 15)
escenarios <- resultados_oob |>
  group_by(muestreo) |>
  slice_min(oob_error, n = 1, with_ties = FALSE) |>
  ungroup() |>
  arrange(oob_error) |>
  slice_head(n = 2) |>
  select(max.depth, muestreo)
valores_mtry <- sort(unique(param_grid$mtry))
pos_mejor    <- match(mejor_oob$mtry, valores_mtry)
grid_caret <- expand_grid(
  mtry          = valores_mtry[max(1, pos_mejor - 1):min(length(valores_mtry), pos_mejor + 1)],
  splitrule     = c("variance", "extratrees"),
  min.node.size = c(1, 5, 10)
) |> as.data.frame()
escenarios
grid_caret

x_train <- as.data.frame(train[vars])
y_train <- train$GASTOFI_TOTAL

cv10 <- pmap(escenarios, \(max.depth, muestreo) {
  m <- MUESTREOS[MUESTREOS$muestreo == muestreo, ]
  cat(sprintf("Fase 2: max.depth = %s, %s\n", max.depth, muestreo))
  modelo_cv <- train(
    x = x_train, y = y_train,
    method    = "ranger",
    metric    = "RMSE",          # métrica de la competición
    trControl = train_ctrl,
    tuneGrid  = grid_caret,
    # opciones que se pasan a ranger
    num.trees = 500, max.depth = max.depth,
    replace = m$replace, sample.fraction = m$sample.fraction,
    respect.unordered.factors = "order",
    seed = SEMILLA, num.threads = HILOS
  )
  list(max.depth = max.depth, muestreo = muestreo, modelo = modelo_cv)
})

# Tabla de resultados de caret (RMSE medio de los 10 folds y su desviación)
resultados_cv10 <- map(cv10, \(r) {
  r$modelo$results |>
    as_tibble() |>
    transmute(max.depth = r$max.depth, muestreo = r$muestreo, mtry, splitrule,
              min.node.size, rmse_cv10 = RMSE, sd_folds = RMSESD, r2 = Rsquared)
}) |>
  list_rbind() |>
  arrange(rmse_cv10)
resultados_cv10 |> print(n = Inf)

# Gráfico de la rejilla (como plot(model_cv_grid) en el script de clase)
ggplot(resultados_cv10, aes(mtry, rmse_cv10, colour = splitrule,
                            linetype = factor(min.node.size))) +
  geom_line() + geom_point() +
  facet_wrap(~ paste0("max.depth = ", max.depth, ", ", muestreo)) +
  labs(title = "Random forest: RMSE de CV de 10 folds (caret + ranger)",
       x = "mtry", y = "RMSE CV-10 (€)", linetype = "min.node.size") +
  theme_minimal()

# 2.3 OOB frente a CV agrupada: cuánto se equivoca la OOB con los duplicados
oob_vs_cv <- resultados_cv10 |>
  filter(splitrule == "variance") |>
  left_join(resultados_oob, by = c("max.depth", "muestreo", "mtry", "min.node.size")) |>
  mutate(optimismo_oob = rmse_cv10 - oob_error) |>
  select(max.depth, muestreo, mtry, min.node.size, oob_error, rmse_cv10, optimismo_oob)
oob_vs_cv

# 2.4 Número de árboles con la mejor combinación de la CV (misma CV de 10 folds).
#     Regla del equipo (08_modelo_rf.R): solo se sube de 500 si mejora más de 1 €.
elegido <- resultados_cv10 |> slice(1)
cv10_arboles <- map(c(500, 1000, 2000), \(nt) {
  m <- MUESTREOS[MUESTREOS$muestreo == elegido$muestreo, ]
  modelo_cv <- train(
    x = x_train, y = y_train, method = "ranger", metric = "RMSE",
    trControl = train_ctrl,
    tuneGrid = data.frame(mtry = elegido$mtry, splitrule = elegido$splitrule,
                          min.node.size = elegido$min.node.size),
    num.trees = nt, max.depth = elegido$max.depth,
    replace = m$replace, sample.fraction = m$sample.fraction,
    respect.unordered.factors = "order", seed = SEMILLA, num.threads = HILOS
  )
  tibble(num.trees = nt, rmse_cv10 = modelo_cv$results$RMSE,
         sd_folds = modelo_cv$results$RMSESD)
}) |> list_rbind()
cv10_arboles
num_trees_final <- if (min(cv10_arboles$rmse_cv10) < cv10_arboles$rmse_cv10[1] - 1) {
  cv10_arboles$num.trees[which.min(cv10_arboles$rmse_cv10)]
} else 500

elegido <- elegido |> mutate(num.trees = num_trees_final)
elegido

# 3. Modelo final con todos los viajes de train --------------------------------------
rf_agresivo <- function(entreno, nuevos) {
  m <- ajustar_rf(entreno, num.trees = elegido$num.trees, mtry = elegido$mtry,
                  max.depth = elegido$max.depth, min.node.size = elegido$min.node.size,
                  muestreo = elegido$muestreo, splitrule = elegido$splitrule)
  predict(m, nuevos[vars], num.threads = HILOS)$predictions
}

# 4. Comparación con el resto del equipo: mismos 5 folds de siempre -------------------
cv5_agresivo   <- evaluar_cv(train, rf_agresivo, "RF agresivo (elegido con CV-10)")
cv5_referencia <- evaluar_cv(train, rf_ajustado, "RF ajustado (referencia)")
comparacion <- tibble(
  modelo  = c(cv5_referencia$nombre, cv5_agresivo$nombre),
  rmse_cv5 = c(cv5_referencia$rmse, cv5_agresivo$rmse),
  sd_folds = c(cv5_referencia$rmse_sd, cv5_agresivo$rmse_sd)
) |>
  mutate(diferencia = rmse_cv5 - rmse_cv5[1])
comparacion
# ¿Mejora en cada fold o solo en promedio?
left_join(cv5_referencia$por_fold, cv5_agresivo$por_fold, by = "fold",
          suffix = c("_referencia", "_agresivo"))

modelo_final <- ajustar_rf(train, num.trees = elegido$num.trees, mtry = elegido$mtry,
                           max.depth = elegido$max.depth,
                           min.node.size = elegido$min.node.size,
                           muestreo = elegido$muestreo, splitrule = elegido$splitrule)
pred_test <- predict(modelo_final, test[vars], num.threads = HILOS)$predictions
summary(pred_test)

# 5. (Opcional) caret con method = "rf" (randomForest), como RF.R líneas 184-195 ----
# Desactivado por defecto: ~20 minutos por bosque de 500 árboles con estos datos
# (con 10 folds y 3 valores de mtry, unas 10 horas). Se deja para quien quiera
# reproducir literalmente el script de clase.
EJECUTAR_RANDOMFOREST <- FALSE
if (EJECUTAR_RANDOMFOREST) {
  modelo_rf_caret <- train(
    x = x_train, y = y_train,
    method = "rf", metric = "RMSE", trControl = train_ctrl,
    tuneGrid = data.frame(mtry = c(30, 60, p)),
    ntree = 500, importance = TRUE
  )
  modelo_rf_caret
  plot(modelo_rf_caret)
}

# 6. Guardar --------------------------------------------------------------------------
saveRDS(
  list(
    rejilla_oob    = resultados_oob,
    efecto_oob     = efecto_oob,
    curva_arboles  = curva_arboles,
    escenarios     = escenarios,
    grid_caret     = grid_caret,
    rejilla_cv10   = resultados_cv10,
    oob_vs_cv      = oob_vs_cv,
    cv10_arboles   = cv10_arboles,
    elegido        = elegido,
    comparacion    = comparacion,
    cv5_agresivo   = cv5_agresivo[c("rmse", "rmse_sd", "por_fold")],
    oof            = cv5_agresivo$oof,   # predicciones fuera de fold, para ensembles
    pred_test      = summary(pred_test)
  ),
  here("data", "processed", "08g_resultados.rds")
)

# 7. Fichero para Kaggle ----------------------------------------------------------------
escribir_submission(test$ID, pred_test, "rf_agresivo_cv10")

# Fila para submissions/registro.md (añadir el RMSE público si se envía)
cat(sprintf(
  "| — | — | %s_rf_agresivo_cv10.csv | RF parametrización agresiva + CV-10 agrupada (src/08g): mtry %d, max.depth %d, hoja mín. %d, %s, %s, %d árboles | %.2f | sin enviar | CV-10: %.2f |\n",
  Sys.Date(), elegido$mtry, elegido$max.depth, elegido$min.node.size, elegido$muestreo,
  elegido$splitrule, elegido$num.trees, cv5_agresivo$rmse, elegido$rmse_cv10
))
