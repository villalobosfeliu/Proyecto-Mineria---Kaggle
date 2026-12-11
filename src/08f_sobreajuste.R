# ==============================================================================
# 08f_sobreajuste.R - ¿Sobreajusta el XGBoost? Error en train frente a CV
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, 08x_resultados.rds
# Salida:  data/processed/08f_resultados.rds
#
# En el laboratorio (Boosting-Mejorado.R), una diferencia grande entre el error en
# train y en test se lee como sobreajuste ("HAY OVERFITTING") y se corrige
# regularizando: árboles poco profundos, hojas grandes, gamma y penalizaciones
# L1/L2. Aquí se comprueba qué pasa con nuestros datos. Para cada configuración
# que se evaluó en el ajuste del XGBoost con la restricción de monotonía
# (08_modelo_xgb.R): la rejilla de profundidad x peso mínimo de hoja (etapa 4a') y
# los valores de gamma, lambda y alpha (etapa 4a''), se entrena el modelo con todo
# train, con sus rondas elegidas por CV, y se calcula el RMSE sobre esos mismos
# viajes. El RMSE de validación cruzada ya está calculado. Si la configuración con
# menos error de CV es la de mayor diferencia entre train y CV, esa diferencia no
# es el problema: lo que se quiere minimizar es el error en viajes nuevos.
# (Sin la corrección del sesgo, que multiplica todo por un número y no cambia nada.)
#
# Tiempo de ejecución: unos 10 minutos.
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(xgboost)

d  <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
tr <- d |> filter(set == "train")
xg <- readRDS(here("data", "processed", "08x_resultados.rds"))
X  <- matriz_xgb(tr)
y  <- tr$GASTOFI_TOTAL
# Parámetros del reajuste con la restricción (punto de partida de la etapa 4a'')
base_p <- c(xg$reajuste$params, list(monotone_constraints = as.integer(colnames(X) %in% xg$monotonia$variables)))

rmse_train <- function(p, rondas) {
  set.seed(SEMILLA)
  m <- xgb.train(params = c(p, nthread = HILOS), data = xgb.DMatrix(X, label = y), nrounds = rondas, verbose = 0)
  rmse(y, predict(m, xgb.DMatrix(X)))
}

# 1. Complejidad de los árboles (etapa 4a') -------------------------------------------------
complejidad <- xg$reajuste$rejilla_arbol |>
  mutate(tipo = "Profundidad y peso mínimo de hoja",
         config = sprintf("prof. %d, peso %s", max_depth, format(min_child_weight, big.mark = ".")),
         rmse_train = pmap_dbl(list(max_depth, min_child_weight, rondas), \(pr, w, r)
                               rmse_train(modifyList(base_p, list(max_depth = pr, min_child_weight = w)), r)),
         elegido_etapa = max_depth == xg$reajuste$params$max_depth &
           min_child_weight == xg$reajuste$params$min_child_weight) |>
  select(tipo, config, rmse_train, rmse_cv, rondas, elegido_etapa)
complejidad

# 2. Regularización explícita (etapa 4a''), reconstruyendo cada configuración ------------
# Un parámetro cada vez, con el mejor valor de los anteriores ya puesto
tr_reg <- xg$regularizacion$tabla
defecto <- c(gamma = 0, lambda = 1, alpha = 0)
elegidos <- list()
filas <- list()
for (par in unique(tr_reg$parametro)) {
  t <- tr_reg |> filter(parametro == par)
  for (i in seq_len(nrow(t))) {
    p <- modifyList(base_p, c(elegidos, setNames(list(t$valor[i]), par)))
    filas[[length(filas) + 1]] <- tibble(
      tipo = "Regularización (gamma, lambda, alpha)",
      config = sprintf("%s = %s", par, format(t$valor[i], big.mark = ".")),
      rmse_train = rmse_train(p, t$rondas[i]), rmse_cv = t$rmse_cv[i], rondas = t$rondas[i],
      elegido_etapa = FALSE)
  }
  mejor <- t$valor[which.min(t$rmse_cv)]
  if (mejor != defecto[[par]]) elegidos[[par]] <- mejor
}
regularizacion <- list_rbind(filas)
regularizacion

saveRDS(list(configs = bind_rows(complejidad, regularizacion),
             final = list(params = xg$params_final, rondas = xg$rondas_final,
                          regularizado = xg$regularizacion$hecho)),
        here("data", "processed", "08f_resultados.rds"))
