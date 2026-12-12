# ==============================================================================
# 05c_distancia.R - Añade la distancia en km entre la residencia y el destino
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds
# Salida:  data/processed/05_datos.rds (el mismo fichero, con la columna DIST_KM)
#
# Las variables de 05_features.R se eligieron con el random forest. La distancia
# se añadió después, al revisar las variables con el modelo final (XGBoost): la
# variable nueva que más le aporta es MISMA_CCAA, una medida tosca de distancia,
# y la distancia en km mejora la validación cruzada 1,2 € de media con tres
# semillas (13_distancia.R). Se calcula con distancia_km() (00_funciones.R).
# Hay que ejecutarlo después de 05_features.R y antes de los modelos.
#
# Tiempo de ejecución: unos segundos.
# ==============================================================================

source(here::here("src", "00_funciones.R"))

d <- readRDS(here("data", "processed", "05_datos.rds"))
d$DIST_KM <- distancia_km(d)
stopifnot(!anyNA(d$DIST_KM))
d |> group_by(set, extranjero = PAISDEST != "España") |>
  summarise(viajes = n(), km_mediana = median(DIST_KM), km_max = max(DIST_KM), .groups = "drop")
saveRDS(d, here("data", "processed", "05_datos.rds"))
