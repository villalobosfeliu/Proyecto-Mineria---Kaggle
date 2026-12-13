# ==============================================================================
# 08c_viajes_caros.R - ¿Se puede predecir mejor los viajes caros?
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, folds.rds, 08x_resultados.rds
# Salida:  data/processed/08c_resultados.rds
#
# En todos los modelos, el 5 % de viajes más caros concentra en torno al 60 % del
# error cuadrático. Este script estudia por qué y prueba tres ideas para
# reducirlo, todas con el XGBoost Tweedie ajustado (08_modelo_xgb.R), los mismos
# folds y la corrección del sesgo de siempre:
#   1. Diagnóstico: cómo son los viajes caros y qué variables explican los
#      residuos fuera de fold que deja el modelo (si una variable los explica, el
#      modelo no está aprovechando esa información).
#   2. Intentos:
#      a) Offset de escala: la predicción parte de persona-noches (o noches) ×
#         tarifa media y los árboles solo aprenden la desviación.
#      b) Variables de tarifa: gasto medio por persona y noche de cada categoría
#         (codificación por el objetivo, suavizada y calculada fuera de fold) y un
#         "coste esperado" del viaje.
#      c) Restricción de monotonía: a igualdad del resto, más noches (o más
#         personas) no pueden dar menos gasto.
#   3. Robustez: la mejora de la monotonía, repetida con otras tres semillas, con
#      la Tweedie ajustada (árboles de profundidad 3) y con la configuración final
#      (reajustada con la restricción puesta: árboles de profundidad 6).
#
# Tiempo de ejecución: unos 30 minutos.
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(xgboost)

d  <- readRDS(here("data", "processed", "05_datos.rds")) |> preparar_minimo()
tr <- d |> filter(set == "train") |> mutate(.fila = row_number())
y  <- tr$GASTOFI_TOTAL
fold <- leer_folds()$fold[match(tr$ID, leer_folds()$ID)]
pn <- tr$NPERNOC * tr$MIEMV                      # persona-noches
tr$lr <- log(y / pn)                             # log del gasto por persona y noche
caros <- y > quantile(y, .95)
params <- readRDS(here("data", "processed", "08x_resultados.rds"))$params  # Tweedie ajustada, sin restricción

# 1. Diagnóstico ----------------------------------------------------------------------
oof0 <- readRDS(here("data", "processed", "08x_resultados.rds"))$oof
res0 <- y - oof0$pred[match(tr$ID, oof0$ID)]     # residuos fuera de fold de la Tweedie ajustada

perfil <- tibble(caro = caros, gasto = y, noches = tr$NPERNOC, personas = tr$MIEMV, pn = pn,
                 tarifa = y / pn, extranjero = tr$PAISDEST != "España",
                 hotel = str_detect(tr$ALOJAPRIN, "Hotel"), paquete = tr$PAQUETE == "Sí") |>
  group_by(caro) |>
  summarise(viajes = n(), gasto = median(gasto), noches = median(noches), personas = median(personas),
            persona_noches = median(pn), tarifa = median(tarifa), extranjero = mean(extranjero),
            hotel = mean(hotel), paquete = mean(paquete))
perfil

# eta² = parte de la varianza del residuo explicada por las categorías de una variable.
# Con residuos fuera de fold, un eta² alto indica información que el modelo no usa.
eta2 <- function(f, r) {
  if (is.numeric(f) && n_distinct(f) > 12) f <- cut(f, unique(quantile(f, seq(0, 1, .1))), include.lowest = TRUE)
  f <- addNA(as.factor(f), ifany = TRUE)
  m <- ave(r, f)
  sum((m - mean(r))^2) / sum((r - mean(r))^2)
}
vars <- predictores(d)
set.seed(SEMILLA)
explicacion <- map(vars, \(v) {
  tibble(variable = v, niveles = n_distinct(tr[[v]]), eta2 = eta2(tr[[v]], res0),
         eta2_azar = quantile(replicate(100, eta2(sample(tr[[v]]), res0)), .95))
}) |> list_rbind() |> arrange(desc(eta2))
explicacion |> head(10)

categorias <- map(c("TRANSPRIN", "ALOJAPRIN", "MOTIV"), \(v) {
  tibble(variable = v, categoria = as.character(tr[[v]]), real = y, pred = y - res0) |>
    group_by(variable, categoria) |>
    summarise(viajes = n(), gasto_medio = mean(real), prediccion_media = mean(pred), .groups = "drop") |>
    mutate(cociente = gasto_medio / prediccion_media)
}) |> list_rbind() |> filter(viajes >= 5) |> arrange(desc(abs(gasto_medio - prediccion_media) * sqrt(viajes)))
categorias |> head(10)

# 2. Intentos ----------------------------------------------------------------------------
vars_te <- c("TRANSPRIN", "ALOJAPRIN", "MOTIV", "PAISDEST", "PROVDEST", "TIPOVIAJ", "NESTR_PPAL", "PAQUETE")
M <- 20  # suavizado: una categoría con n viajes pesa n / (n + 20) frente a la media general
te_fit <- function(df) {
  prior <- mean(df$lr)
  tablas <- map(set_names(vars_te), \(v) df |> group_by(cat = as.character(.data[[v]])) |>
                  summarise(te = (sum(lr) + M * prior) / (n() + M), .groups = "drop"))
  tp <- tablas$PAISDEST
  combo <- df |>
    mutate(k = paste(PAISDEST, ALOJAPRIN, TRANSPRIN, sep = "|"), p = as.character(PAISDEST)) |>
    group_by(k, p) |> summarise(s = sum(lr), n = n(), .groups = "drop") |>
    left_join(tp, by = c(p = "cat")) |>
    transmute(k, te_k = (s + M * te) / (n + M))     # suavizada hacia la tarifa del destino
  list(prior = prior, tablas = tablas, combo = combo, tp = tp)
}
te_apply <- function(df, f) {
  for (v in vars_te) {
    t <- f$tablas[[v]]
    df[[paste0("TE_", v)]] <- coalesce(t$te[match(as.character(df[[v]]), t$cat)], f$prior)
  }
  k <- paste(df$PAISDEST, df$ALOJAPRIN, df$TRANSPRIN, sep = "|")
  tek <- coalesce(f$combo$te_k[match(k, f$combo$k)],
                  f$tp$te[match(as.character(df$PAISDEST), f$tp$cat)], f$prior)
  df$COSTE_ESPERADO <- exp(tek) * df$NPERNOC * df$MIEMV
  df
}
te_oof <- function(df, f_df) {   # filas de entrenamiento: codificación fuera de fold
  map(unique(f_df), \(j) te_apply(df[f_df == j, ], te_fit(df[f_df != j, ]))) |>
    bind_rows() |> arrange(.fila)
}
quitar <- \(df) df |> select(-lr, -.fila)
offsets <- list(
  persona_noches = \(df, ref) log(df$NPERNOC * df$MIEMV) + log(sum(ref$GASTOFI_TOTAL) / sum(ref$NPERNOC * ref$MIEMV)),
  noches         = \(df, ref) log(df$NPERNOC) + log(sum(ref$GASTOFI_TOTAL) / sum(ref$NPERNOC))
)
monot <- list(noches = c("NPERNOC", "LOG_NPERNOC"),
              noches_personas = c("NPERNOC", "LOG_NPERNOC", "MIEMV", "MIEMV_15MAS", "MIEMV_15MENOS"))

rondas <- seq(200, 4000, 100)   # hasta 4.000, como en 08_modelo_xgb.R
correr <- function(nombre, tarifa = FALSE, offset = NULL, monotonia = NULL, semilla = SEMILLA,
                   p_base = params) {
  pred <- matrix(NA_real_, length(y), length(rondas))
  for (k in 1:5) {
    en <- fold != k
    dtr <- tr[en, ]; dva <- tr[!en, ]
    if (tarifa) { f <- te_fit(dtr); dtr <- te_oof(dtr, fold[en]); dva <- te_apply(dva, f) }
    Xtr <- matriz_xgb(quitar(dtr)); Xva <- matriz_xgb(quitar(dva))
    of <- if (is.null(offset)) NULL else offsets[[offset]]
    dtrain <- xgb.DMatrix(Xtr, label = y[en], base_margin = if (is.null(of)) NULL else of(dtr, dtr))
    dval   <- xgb.DMatrix(Xva, base_margin = if (is.null(of)) NULL else of(dva, dtr))
    p <- p_base
    if (!is.null(monotonia)) p$monotone_constraints <- as.integer(colnames(Xtr) %in% monot[[monotonia]])
    set.seed(semilla)
    m <- xgb.train(params = c(p, nthread = HILOS), data = dtrain, nrounds = max(rondas), verbose = 0)
    for (j in seq_along(rondas)) pred[!en, j] <- predict(m, dval, iterationrange = c(1, rondas[j]))
  }
  curva <- apply(pred, 2, \(q) rmse(y, q)); b <- which.min(curva); p <- pred[, b]
  # corrección del sesgo como en el modelo final: factor estimado con los otros folds
  pc <- p * sapply(1:5, \(k) mean(y[fold != k]) / mean(p[fold != k]))[fold]
  r <- tibble(intento = nombre, semilla = semilla, rondas = rondas[b], rmse_cv = rmse(y, pc),
              rmse_caros = rmse(y[caros], pc[caros]), rmse_resto = rmse(y[!caros], pc[!caros]),
              por_fold = list(sapply(1:5, \(k) rmse(y[fold == k], pc[fold == k]))))
  cat(sprintf("%-36s semilla %4d | RMSE %.2f | caros %.1f | resto %.1f | folds %s\n", nombre, semilla,
              r$rmse_cv, r$rmse_caros, r$rmse_resto, paste(round(r$por_fold[[1]]), collapse = " · ")))
  r
}

intentos <- list(
  correr("Referencia (Tweedie ajustada)"),
  correr("Offset de persona-noches", offset = "persona_noches"),
  correr("Offset de noches", offset = "noches"),
  correr("Variables de tarifa", tarifa = TRUE),
  correr("Tarifa + offset de persona-noches", tarifa = TRUE, offset = "persona_noches"),
  correr("Tarifa + offset de noches", tarifa = TRUE, offset = "noches"),
  correr("Monotonía en noches", monotonia = "noches"),
  correr("Monotonía en noches y personas", monotonia = "noches_personas")
) |> list_rbind()
intentos |> select(-por_fold)

# 3. Robustez: ¿se repite la mejora de la monotonía con otras semillas? ----------------------
# Misma configuración con y sin la restricción en las noches, para cada semilla
con_y_sin <- function(semillas, p_base) {
  expand_grid(semilla = semillas, monotonia = c(FALSE, TRUE)) |>
    pmap(\(semilla, monotonia) correr(if (monotonia) "Con restricción" else "Sin restricción",
                                      monotonia = if (monotonia) "noches" else NULL,
                                      semilla = semilla, p_base = p_base)) |>
    list_rbind() |>
    select(intento, semilla, rmse_cv, rmse_caros, rmse_resto, por_fold) |>
    mutate(version = if_else(intento == "Con restricción", "mono", "ref")) |>
    select(-intento) |>
    pivot_wider(names_from = version, values_from = c(rmse_cv, rmse_caros, rmse_resto, por_fold)) |>
    transmute(semilla, rmse_ref = rmse_cv_ref, rmse_mono = rmse_cv_mono,
              mejora = rmse_cv_ref - rmse_cv_mono, mejora_caros = rmse_caros_ref - rmse_caros_mono,
              cambio_resto = rmse_resto_mono - rmse_resto_ref,
              folds_mejora = map2_int(por_fold_ref, por_fold_mono, \(a, b) sum(b < a)))
}
# a) Con la Tweedie ajustada (la referencia de los intentos), con otras tres semillas
robustez <- con_y_sin(c(11, 22, 33), params)
robustez
# b) Con la configuración final, reajustada con la restricción puesta (árboles más
#    profundos): ¿le sigue haciendo falta la restricción? Con la semilla de siempre y otras tres.
p_final <- readRDS(here("data", "processed", "08x_resultados.rds"))$reajuste$params
robustez_final <- con_y_sin(c(SEMILLA, 11, 22, 33), p_final)
robustez_final

saveRDS(list(perfil = perfil, explicacion = explicacion, categorias = categorias,
             intentos = intentos, robustez = robustez, robustez_final = robustez_final),
        here("data", "processed", "08c_resultados.rds"))
