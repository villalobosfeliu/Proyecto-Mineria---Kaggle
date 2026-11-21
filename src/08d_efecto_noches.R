# ==============================================================================
# 08d_efecto_noches.R - Qué cambia la restricción de monotonía en las noches
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, 08x_resultados.rds
# Salida:  data/processed/08d_resultados.rds
#
# Se entrenan con todo train el XGBoost Tweedie sin restricción y con la
# restricción de monotonía en las noches (08_modelo_xgb.R) y, para cada viaje,
# se predice su gasto cambiando solo el número de noches (de 1 a 45), con el resto
# de sus características igual. Promediar esas curvas da la dependencia parcial
# del gasto respecto a las noches; cada curva por separado (ICE) muestra lo que el
# modelo predice para un viaje concreto.
#
# Tiempo de ejecución: unos 2 minutos.
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(xgboost)

d  <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
tr <- d |> filter(set == "train")
xg <- readRDS(here("data", "processed", "08x_resultados.rds"))
X  <- matriz_xgb(tr)

entrenar <- function(monotonas, rondas) {
  p <- xg$params
  if (length(monotonas)) p$monotone_constraints <- as.integer(colnames(X) %in% monotonas)
  set.seed(SEMILLA)
  xgb.train(params = c(p, nthread = HILOS), data = xgb.DMatrix(X, label = tr$GASTOFI_TOTAL),
            nrounds = rondas, verbose = 0)
}
modelos <- list(
  "Sin restricción"           = entrenar(character(0), xg$rondas),
  "Con monotonía en noches"   = entrenar(xg$monotonia$variables, xg$monotonia$rondas)
)

# Mismo viaje con otro número de noches: hay que cambiar a la vez las tres
# variables que llevan las noches (05_features.R)
con_noches <- function(df, n) {
  df |> mutate(NPERNOC = n, LOG_NPERNOC = log(n),
               TRAMO_NOCHES = factor(cut(n, c(0, 3, 7, 14, Inf), labels = levels(df$TRAMO_NOCHES)),
                                     levels = levels(df$TRAMO_NOCHES)))
}
noches <- 1:45
curvas <- map(noches, \(n) {
  Xn <- matriz_xgb(con_noches(tr, n))
  imap(modelos, \(m, nombre) tibble(ID = tr$ID, noches = n, modelo = nombre,
                                    pred = predict(m, xgb.DMatrix(Xn)))) |> list_rbind()
}) |> list_rbind()

# Dependencia parcial: media de las curvas, para todos los viajes y para los de
# más gasto previsto (donde hay pocos datos y aparecen los saltos)
caros <- tr$ID[tr$GASTOFI_TOTAL > quantile(tr$GASTOFI_TOTAL, .95)]
parcial <- bind_rows(
  curvas |> group_by(modelo, noches) |> summarise(pred = mean(pred), .groups = "drop") |> mutate(grupo = "Todos los viajes"),
  curvas |> filter(ID %in% caros) |> group_by(modelo, noches) |> summarise(pred = mean(pred), .groups = "drop") |>
    mutate(grupo = "5 % más caros")
)
# ¿Cuántos viajes tienen alguna bajada al aumentar las noches, y de cuánto?
bajadas <- curvas |>
  arrange(modelo, ID, noches) |>
  group_by(modelo, ID) |>
  summarise(bajada_max = max(0, -diff(pred)), .groups = "drop") |>
  group_by(modelo) |>
  summarise(viajes_con_bajada = mean(bajada_max > 1), bajada_mediana = median(bajada_max[bajada_max > 1]),
            bajada_max = max(bajada_max))
bajadas
# Tres viajes caros como ejemplo (los de mayor bajada sin restricción)
ejemplos <- curvas |>
  filter(modelo == "Sin restricción", ID %in% caros) |>
  arrange(ID, noches) |> group_by(ID) |>
  summarise(bajada = max(-diff(pred))) |> slice_max(bajada, n = 3) |> pull(ID)
ice <- curvas |> filter(ID %in% ejemplos) |>
  left_join(tr |> select(ID, NPERNOC_real = NPERNOC, PAISDEST, ALOJAPRIN), by = "ID")

saveRDS(list(parcial = parcial, bajadas = bajadas, ice = ice),
        here("data", "processed", "08d_resultados.rds"))
