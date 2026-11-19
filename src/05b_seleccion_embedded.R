# ==============================================================================
# 05b_seleccion_embedded.R - Selección de variables por importancia (embedded)
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, data/processed/05_resultados.rds, folds.rds
# Salida:  data/processed/05b_resultados.rds
#
# Pregunta: ¿mejora el random forest si se entrena solo con sus variables más
# importantes? Es la selección "embedded" del lab 5.2.3: la importancia que
# calcula el propio modelo sirve de criterio para quedarse con las mejores.
#
# Para que la comparación sea honesta, la importancia se calcula DENTRO de cada
# fold, solo con los viajes de entrenamiento de ese fold: si se calculara con
# todo train, la elección de variables habría visto los viajes que después se
# evalúan (fuga de información en la selección).
#
# Con menos variables, mtry se escala en la misma proporción que en el modelo
# ajustado (60 de 98), para que la comparación no mezcle dos efectos.
#
# Tiempo de ejecución: unos 15 minutos.
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(ranger)

d     <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
train <- d |> filter(set == "train")
p     <- length(predictores(d))
ratio <- RF_AJUSTADO$mtry / p
fea   <- readRDS(here("data", "processed", "05_resultados.rds"))

# Importancia por fold (se calcula una vez por fold y se reutiliza para cada tamaño)
cache_importancia <- new.env()
importancia_fold <- function(entreno) {
  clave <- rlang::hash(entreno$ID)
  if (is.null(cache_importancia[[clave]])) {
    vars <- predictores(entreno)
    m <- ranger(x = entreno[vars], y = entreno$GASTOFI_TOTAL, num.trees = RF_AJUSTADO$num.trees,
                mtry = RF_AJUSTADO$mtry, min.node.size = RF_AJUSTADO$min.node.size,
                respect.unordered.factors = "order", importance = "impurity",
                seed = SEMILLA, num.threads = HILOS, verbose = FALSE)
    cache_importancia[[clave]] <- names(sort(m$variable.importance, decreasing = TRUE))
  }
  cache_importancia[[clave]]
}

rf_top <- function(k) {
  function(entreno, nuevos) {
    v <- head(importancia_fold(entreno), k)
    rf_baseline(entreno |> select(ID, GASTOFI_TOTAL, all_of(v)),
                nuevos  |> select(ID, all_of(v)),
                mtry = max(1, round(ratio * k)), min.node.size = RF_AJUSTADO$min.node.size,
                num.trees = RF_AJUSTADO$num.trees)
  }
}

tamanos <- c(10, 20, 30, 50)
cv_top  <- map(tamanos, \(k) evaluar_cv(train, rf_top(k), sprintf("Las %d más importantes", k)))

# Referencia: el modelo con todas las variables (05_features.R, mismos folds y
# semilla). fea$por_fold tiene una columna por opción y una fila por fold.
ref_fold <- fea$por_fold[[fea$elegida]]
embedded <- bind_rows(
  tibble(modelo = sprintf("Todas (%d variables)", p), variables = p, rmse_cv = fea$rmse_final,
         sd_folds = fea$sd_final, diferencia = 0, folds_mejora = NA_integer_),
  map2(cv_top, tamanos, \(cv, k) tibble(
    modelo = cv$nombre, variables = k, rmse_cv = cv$rmse, sd_folds = cv$rmse_sd,
    diferencia = cv$rmse - fea$rmse_final,
    folds_mejora = sum(cv$por_fold$rmse < ref_fold)
  )) |> list_rbind()
)
embedded
# Las variables que más se repiten en el top 10 de los cinco folds:
top10_folds <- map(mget(ls(cache_importancia), envir = cache_importancia), head, 10) |>
  unlist() |> table() |> sort(decreasing = TRUE)
top10_folds

saveRDS(list(embedded = embedded, top10_folds = top10_folds),
        here("data", "processed", "05b_resultados.rds"))
