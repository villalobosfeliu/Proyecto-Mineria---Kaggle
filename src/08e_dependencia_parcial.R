# ==============================================================================
# 08e_dependencia_parcial.R - Cómo usa el XGBoost final sus variables principales
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, 08d_resultados.rds (los tres viajes de ejemplo);
#          el modelo final se fija en 00_funciones.R (XGB_FINAL, de 14_sin_satisfaccion.R)
# Salida:  data/processed/08e_resultados.rds
#
# Gráficos de dependencia parcial, como plot(gbm.fit, i = ...) en el script
# Boosting.R del laboratorio. Se entrena el modelo final que se entrega (XGB_FINAL:
# XGB_TWEEDIE sin la satisfacción, 00_funciones.R) con todo train y, para cada viaje, se predice
# su gasto cambiando SOLO una variable y dejando el resto como está:
#   - cada viaje con cada valor de la variable da una curva individual (ICE);
#   - la media de todos los viajes para cada valor es la dependencia parcial.
# Variables: las principales por ganancia (08_modelo_xgb.R):
#   - las noches (NPERNOC), de 1 a 45;
#   - si el viaje tuvo gasto en alojamiento (GASTO_ALOJA), sí o no;
#   - el destino: la comunidad (CCAADEST) en los viajes por España y la zona del
#     mundo (PAISDEST) en los viajes al extranjero.
# Las variables que llevan la misma información se cambian juntas, para no crear
# viajes imposibles: las noches con LOG_NPERNOC y TRAMO_NOCHES; el gasto en
# alojamiento con N_PARTIDAS_GASTO; la comunidad con la provincia (la más visitada
# de cada comunidad), FREC_PROVDEST y MISMA_CCAA; y, con cualquier cambio de destino,
# la distancia en km (DIST_KM, 05c_distancia.R), que se recalcula desde la comunidad
# de residencia de cada viaje hasta el destino nuevo. El destino se trata por separado
# en España y en el extranjero porque cambiar un viaje de Andalucía a América
# obligaría a cambiar también el transporte, la provincia, etc.
#
# Tiempo de ejecución: unos 2 minutos.
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(xgboost)

# El modelo final que se entrega: sin las variables posteriores al viaje (XGB_FINAL)
d  <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo() |>
  select(-any_of(VARS_POST_VIAJE))
tr <- d |> filter(set == "train")
m  <- xgb_entrenar(XGB_FINAL, tr)
predecir <- function(df) xgb_predecir(m, XGB_FINAL, df)

# Predicción de cada viaje de `datos` con la variable cambiada a cada valor
curvas <- function(datos, valores, cambiar) {
  map(valores, \(v) tibble(ID = datos$ID, valor = v, pred = predecir(cambiar(datos, v)))) |> list_rbind()
}
media_por_valor <- function(cv) cv |> group_by(valor) |> summarise(pred = mean(pred), .groups = "drop")

# 1. Noches ---------------------------------------------------------------------------
con_noches <- function(df, n) {
  df |> mutate(NPERNOC = n, LOG_NPERNOC = log(n),
               TRAMO_NOCHES = factor(cut(n, c(0, 3, 7, 14, Inf), labels = levels(df$TRAMO_NOCHES)),
                                     levels = levels(df$TRAMO_NOCHES)))
}
cv_noches <- curvas(tr, 1:45, con_noches)
caros <- tr$ID[tr$GASTOFI_TOTAL > quantile(tr$GASTOFI_TOTAL, .95)]
noches <- list(
  parcial = bind_rows(media_por_valor(cv_noches) |> mutate(grupo = "Todos los viajes"),
                      media_por_valor(cv_noches |> filter(ID %in% caros)) |> mutate(grupo = "5 % más caros")),
  # Los mismos tres viajes que en 08d_efecto_noches.R, para poder compararlos
  ice = cv_noches |> filter(ID %in% unique(readRDS(here("data", "processed", "08d_resultados.rds"))$ice$ID)) |>
    left_join(tr |> select(ID, NPERNOC_real = NPERNOC, PAISDEST, ALOJAPRIN), by = "ID"),
  # ¿Hay algún viaje cuya predicción baje al añadir noches?
  bajadas = cv_noches |> arrange(ID, valor) |> group_by(ID) |>
    summarise(bajada_max = max(0, -diff(pred)), .groups = "drop") |>
    summarise(viajes_con_bajada = mean(bajada_max > 1), bajada_max = max(bajada_max))
)
noches$parcial |> filter(valor %in% c(1, 7, 14, 30, 45))

# 2. Gasto en alojamiento -----------------------------------------------------------------
con_gasto_aloja <- function(df, v) {
  tenia <- as.integer(df$GASTO_ALOJA == "Sí")
  df |> mutate(GASTO_ALOJA = factor(v, levels = levels(GASTO_ALOJA)),
               N_PARTIDAS_GASTO = N_PARTIDAS_GASTO - tenia + as.integer(v == "Sí"))
}
cv_aloja <- curvas(tr, c("No", "Sí"), con_gasto_aloja)
dif_aloja <- cv_aloja |>
  pivot_wider(names_from = valor, values_from = pred) |>
  mutate(diferencia = Sí - No) |>
  left_join(tr |> select(ID, NPERNOC, TRAMO_NOCHES, ALOJAPRIN, GASTO_ALOJA_real = GASTO_ALOJA), by = "ID")
aloja <- list(
  parcial = media_por_valor(cv_aloja),
  diferencias = dif_aloja |> select(ID, diferencia, NPERNOC, GASTO_ALOJA_real),
  por_tramo = dif_aloja |> group_by(TRAMO_NOCHES) |>
    summarise(viajes = n(), no = mean(No), si = mean(Sí), diferencia = mean(diferencia), .groups = "drop")
)
aloja$parcial; aloja$por_tramo

# 3. Destino --------------------------------------------------------------------------------
# 3a. Comunidad, en los viajes por España (sin Ceuta y Melilla: 4 viajes)
esp <- tr |> filter(PAISDEST == "España")
prov_tipica <- esp |> count(CCAADEST, PROVDEST) |> group_by(CCAADEST) |>
  slice_max(n, n = 1, with_ties = FALSE) |> ungroup() |> filter(!CCAADEST %in% c("Ceuta", "Melilla"))
frec_prov <- d |> distinct(PROVDEST, FREC_PROVDEST)
con_region <- function(df, r) {
  p <- as.character(prov_tipica$PROVDEST[prov_tipica$CCAADEST == r])
  df <- df |> mutate(CCAADEST = factor(r, levels = levels(CCAADEST)),
                     PROVDEST = factor(p, levels = levels(PROVDEST)),
                     FREC_PROVDEST = frec_prov$FREC_PROVDEST[frec_prov$PROVDEST == p][1],
                     MISMA_CCAA = factor(if_else(as.character(CCAA_RESIDENCIA) == r, "Sí", "No"),
                                         levels = levels(MISMA_CCAA)))
  df$DIST_KM <- distancia_km(df)   # desde la residencia de cada viaje hasta el destino nuevo
  df
}
regiones <- as.character(prov_tipica$CCAADEST)
region <- media_por_valor(curvas(esp, regiones, con_region)) |>
  left_join(prov_tipica |> transmute(valor = as.character(CCAADEST), provincia = as.character(PROVDEST),
                                     viajes = n), by = "valor") |>
  left_join(esp |> group_by(valor = as.character(CCAADEST)) |>
              summarise(viajes_reales = n(), gasto_medio_real = mean(GASTOFI_TOTAL)), by = "valor") |>
  arrange(desc(pred))
region

# 3b. Zona del mundo, en los viajes al extranjero
ext <- tr |> filter(PAISDEST != "España")
zonas <- setdiff(levels(tr$PAISDEST), c("España", "Desconocido"))
con_zona <- function(df, z) {
  df <- df |> mutate(PAISDEST = factor(z, levels = levels(PAISDEST)))
  df$DIST_KM <- distancia_km(df)
  df
}
zona <- media_por_valor(curvas(ext, zonas, con_zona)) |>
  left_join(ext |> group_by(valor = as.character(PAISDEST)) |>
              summarise(viajes_reales = n(), gasto_medio_real = mean(GASTOFI_TOTAL)), by = "valor") |>
  arrange(desc(pred))
zona

# 3c. ¿Qué parte del efecto del destino lleva la distancia? El mismo experimento, pero
# dejando la distancia de cada viaje como estaba (un viaje imposible a propósito: solo
# sirve para separar lo que el modelo atribuye a la distancia de lo que atribuye al resto
# de variables del destino)
sin_dist <- function(cambiar) \(df, v) { d2 <- cambiar(df, v); d2$DIST_KM <- df$DIST_KM; d2 }
region <- region |>
  left_join(media_por_valor(curvas(esp, regiones, sin_dist(con_region))) |> rename(pred_sin_dist = pred),
            by = "valor")
zona <- zona |>
  left_join(media_por_valor(curvas(ext, zonas, sin_dist(con_zona))) |> rename(pred_sin_dist = pred),
            by = "valor")
region |> select(valor, pred, pred_sin_dist); zona |> select(valor, pred, pred_sin_dist)

saveRDS(list(noches = noches, aloja = aloja, region = region, zona = zona,
             n_esp = nrow(esp), n_ext = nrow(ext), pred_media = mean(predecir(tr))),
        here("data", "processed", "08e_resultados.rds"))
