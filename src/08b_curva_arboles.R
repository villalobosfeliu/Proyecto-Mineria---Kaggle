# ==============================================================================
# 08b_curva_arboles.R - Error out-of-bag según el número de árboles
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/04_datos.rds (los mismos datos que 08_modelo_rf.R)
# Salida:  data/processed/08b_resultados.rds
#
# Complementa la comparación de 500, 1.000 y 2.000 árboles de 08_modelo_rf.R
# con la curva completa: se entrena UN bosque de 2.000 árboles con los
# hiperparámetros elegidos y, para cada número de árboles k, se calcula el RMSE
# out-of-bag usando solo los k primeros árboles. Como cada árbol se entrena con
# una muestra bootstrap, cada viaje queda fuera de un tercio de ellos, y con esos
# árboles se obtiene una predicción que no lo ha visto.
#
# La curva muestra a partir de cuántos árboles el error deja de bajar. El OOB no
# agrupa los duplicados (sale algo más bajo que la validación cruzada), pero lo
# que interesa aquí es la forma de la curva, no su nivel.
#
# Tiempo de ejecución: unos 4 minutos.
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(ranger)

train <- readRDS(here("data", "processed", "04_datos.rds")) |> preparar_minimo() |>
  filter(set == "train")
vars <- predictores(train)
y    <- train$GASTOFI_TOTAL
max_arboles <- 2000

m <- ranger(x = train[vars], y = y, num.trees = max_arboles,
            mtry = RF_AJUSTADO$mtry, min.node.size = RF_AJUSTADO$min.node.size,
            respect.unordered.factors = "order", keep.inbag = TRUE,
            seed = SEMILLA, num.threads = HILOS, verbose = FALSE)

# Predicción de cada árbol para cada viaje (n x 2.000) y si el viaje quedó fuera
pred_arbol <- predict(m, train[vars], predict.all = TRUE, num.threads = HILOS)$predictions
fuera      <- sapply(m$inbag.counts, \(cuenta) cuenta == 0)

# Sumas acumuladas por viaje: predicciones OOB con los k primeros árboles
suma_oob <- t(apply(pred_arbol * fuera, 1, cumsum))
n_oob    <- t(apply(fuera, 1, cumsum))

k <- unique(c(1:20, seq(25, 100, 5), seq(110, 500, 10), seq(525, max_arboles, 25)))
curva <- tibble(
  arboles  = k,
  rmse_oob = map_dbl(k, \(j) {
    ok <- n_oob[, j] > 0  # con muy pocos árboles, algún viaje no queda fuera de ninguno
    rmse(y[ok], suma_oob[ok, j] / n_oob[ok, j])
  })
)
curva |> filter(arboles %in% c(10, 50, 100, 200, 300, 500, 1000, 2000))
cat("RMSE OOB con 2.000 árboles:", round(sqrt(m$prediction.error), 2), "\n")

saveRDS(list(curva = curva, mtry = RF_AJUSTADO$mtry, min_node = RF_AJUSTADO$min.node.size),
        here("data", "processed", "08b_resultados.rds"))
