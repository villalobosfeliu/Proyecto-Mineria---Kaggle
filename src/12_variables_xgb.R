# ==============================================================================
# 12_variables_xgb.R - Variables nuevas pensadas para el XGBoost
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/05_datos.rds, folds.rds
# Salida:  data/processed/12_resultados.rds
#
# La revisión del preprocesado (11_revision_preprocesado.R) mostró que, para el
# XGBoost, la limpieza y la imputación no cambian nada y que toda la mejora del
# preprocesado (9,7 €) viene de las 10 variables nuevas de 05_features.R. Esas
# variables se eligieron con el random forest; aquí se revisan con el XGBoost:
#   A. Cuáles aportan: se quitan de una en una.
#   B. Candidatas nuevas, añadidas de una en una al proceso actual:
#      - LOG_PERSONA_NOCHES: log(personas x noches), el tamaño del viaje.
#      - ISLAS, LARGA_DISTANCIA (América o resto del mundo), AVION y ALOJA_MERCADO
#        (alojamiento de pago): indicadores que resumen en una columna lo que el
#        XGBoost solo ve repartido en varias categorías.
#      - Ordinales: las categóricas con orden (ingresos, estudios, tamaño del
#        municipio, urbanización, antelación de las reservas, estrellas del hotel)
#        también como números, para que un corte pueda separar "ingresos altos" de
#        una vez en lugar de categoría a categoría.
#   C. Las candidatas que mejoran, juntas. Regla de siempre: se adopta si mejora
#      la validación cruzada en más de 1 €.
# Mismo XGBoost que 11_revision_preprocesado.R (hiperparámetros del modelo final,
# monotonía en las noches, sin corregir el sesgo; rondas por CV hasta 2.500).
#
# Tiempo de ejecución: alrededor de una hora (con caché en data/processed/cache_xgb).
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(xgboost)

folds <- leer_folds()
dir_cache <- here("data", "processed", "cache_xgb")
PARAMS <- list(objective = "reg:tweedie", tweedie_variance_power = 1.2, eta = 0.02, max_depth = 6,
               min_child_weight = 1, subsample = 0.8, colsample_bytree = 0.6, tree_method = "hist")
RONDAS <- seq(100, 2500, 100)

matriz_na <- function(datos, vars) {
  vars <- vars[sapply(datos[vars], \(v) length(unique(na.omit(v))) > 1)]
  fac  <- names(Filter(is.factor, datos[vars]))
  op <- options(na.action = "na.pass"); on.exit(options(op))
  X <- Matrix::sparse.model.matrix(~ . - 1, data = datos[vars],
                                   contrasts.arg = lapply(datos[fac], contrasts, contrasts = FALSE))
  stopifnot(nrow(X) == nrow(datos))
  X
}
cv_datos <- function(nombre, datos, vars, monotonas = c("NPERNOC", "LOG_NPERNOC")) {
  tr <- datos |> filter(set == "train")
  X  <- matriz_na(tr, vars)
  y  <- tr$GASTOFI_TOTAL
  fold <- folds$fold[match(tr$ID, folds$ID)]
  p <- c(PARAMS, list(monotone_constraints = as.integer(colnames(X) %in% monotonas)))
  fich <- file.path(dir_cache, paste0("prep_", rlang::hash(list(colnames(X), dim(X), sum(y), sum(X, na.rm = TRUE), p, RONDAS)), ".rds"))
  if (file.exists(fich)) {
    res <- readRDS(fich)
  } else {
    pred <- matrix(NA_real_, length(y), length(RONDAS))
    for (k in 1:5) {
      en <- fold != k
      set.seed(SEMILLA)
      m <- xgb.train(params = c(p, nthread = HILOS), data = xgb.DMatrix(X[en, ], label = y[en]),
                     nrounds = max(RONDAS), verbose = 0)
      for (j in seq_along(RONDAS)) pred[!en, j] <- predict(m, xgb.DMatrix(X[!en, ]), iterationrange = c(1, RONDAS[j]))
    }
    curva <- apply(pred, 2, \(q) rmse(y, q))
    b <- which.min(curva)
    res <- list(rmse = curva[b], rondas = RONDAS[b], oof = pred[, b], id = tr$ID,
                por_fold = sapply(1:5, \(k) rmse(y[fold == k], pred[fold == k, b])), n_vars = length(vars))
    saveRDS(res, fich)
  }
  cat(sprintf("%-45s RMSE CV = %7.2f con %4d rondas\n", nombre, res$rmse, res$rondas))
  res
}

d <- readRDS(here("data", "processed", "05_datos.rds")) |> select(-any_of("DIST_KM")) |> preparar_minimo()  # antes de añadir la distancia (05c)
actuales <- readRDS(here("data", "processed", "05_resultados.rds"))$vars_finales
base_vars <- predictores(d)
ref <- cv_datos("Proceso actual (referencia)", d, base_vars)

# A. Cada variable nueva actual, quitada de una en una ---------------------------------------
quitar <- map(actuales, \(v) cv_datos(paste("Sin", v), d, setdiff(base_vars, v)))
names(quitar) <- actuales

# B. Candidatas nuevas ---------------------------------------------------------------------------
ordinal <- function(x, niveles) { r <- match(as.character(x), niveles); as.numeric(r) }  # fuera de la lista -> NA
antelacion <- c("En el mismo día", "de 2 a 7 días", "de 8 a 15 días", "de 16 a 30 días", "de 31 a 90 días", "Más de 3 meses")
mercado <- c("Albergue", "Alojamiento turismo rural", "Camping", "Crucero", "Habitación en alquiler en vivienda particular",
             "Hotel o apartahotel", "Otros alojamientos de mercado", "Pensión, hostal, motel, fonda, casa de huéspedes",
             "Vivienda completa en alquiler (incluye apartamentos turísticos)")
d <- d |> mutate(
  LOG_PERSONA_NOCHES = log(MIEMV * NPERNOC),
  ISLAS           = factor(if_else(CCAADEST %in% c("Balears, Illes", "Canarias"), "Sí", "No")),
  LARGA_DISTANCIA = factor(if_else(PAISDEST %in% c("América", "Resto del mundo"), "Sí", "No")),
  AVION           = factor(if_else(TRANSPRIN == "Transporte aéreo", "Sí", "No")),
  ALOJA_MERCADO   = factor(if_else(ALOJAPRIN %in% mercado, "Sí", "No")),
  INGR_HOG_N   = ordinal(INGR_HOG, c("Hasta 999 euros", "De 1000 a 1499 euros", "De 1500 a 2499 euros",
                                     "De 2500 a 3499 euros", "De 3500 a 4999 euros", "5000 euros o más")),
  NIVELEST_N   = ordinal(NIVELEST, c("Educación primaria o inferior", "Educación secundaria, primera etapa",
                                     "Educación secundaria, segunda etapa", "Educación superior")),
  TAMAMU_N     = ordinal(TAMAMU, c("Menos de 10.000 habitantes", "De 10.000 a 19.999 habitantes",
                                   "De 20.000 a 49.999 habitantes", "De 50.000 a 99.999 habitantes",
                                   "100.000 o más habitantes")),
  URBA_N       = ordinal(URBA, c("Zona escasamente poblada", "Zona media", "Zona muy poblada")),
  ANT_ALOJA_N  = ordinal(ANT_ALOJA, antelacion),
  ANT_TRANSP_N = ordinal(ANT_TRANSP, antelacion),
  ANT_PAQ_N    = ordinal(ANT_PAQ, antelacion),
  NESTR_PPAL_N = ordinal(NESTR_PPAL, paste(1:5, c("estrella", rep("estrellas", 4))))
)
candidatas <- list(
  "LOG_PERSONA_NOCHES" = "LOG_PERSONA_NOCHES", "ISLAS" = "ISLAS", "LARGA_DISTANCIA" = "LARGA_DISTANCIA",
  "AVION" = "AVION", "ALOJA_MERCADO" = "ALOJA_MERCADO",
  "Ordinales" = c("INGR_HOG_N", "NIVELEST_N", "TAMAMU_N", "URBA_N", "ANT_ALOJA_N", "ANT_TRANSP_N",
                  "ANT_PAQ_N", "NESTR_PPAL_N")
)
anadir <- imap(candidatas, \(v, n) cv_datos(paste("Con", n), d, c(base_vars, v)))

# C. Las que mejoran, juntas (y sin las actuales cuya retirada mejora) ---------------------------
mejoran   <- names(anadir)[map_dbl(anadir, "rmse") < ref$rmse]
sobran    <- names(quitar)[map_dbl(quitar, "rmse") < ref$rmse]
vars_comb <- c(setdiff(base_vars, sobran), unlist(candidatas[mejoran]))
comb <- if (length(mejoran) + length(sobran) > 1) cv_datos("Combinación", d, vars_comb) else NULL

fila <- function(r, n, tipo) tibble(tipo = tipo, version = n, rmse_cv = r$rmse, rondas = r$rondas,
  dif = r$rmse - ref$rmse, folds_mejora = sum(r$por_fold < ref$por_fold), por_fold = list(r$por_fold))
tabla <- bind_rows(
  fila(ref, "Proceso actual", "Referencia"),
  imap(quitar, \(r, n) fila(r, paste("Sin", n), "Quitar una variable actual")) |> list_rbind(),
  imap(anadir, \(r, n) fila(r, paste("Con", n), "Añadir una candidata")) |> list_rbind(),
  if (!is.null(comb)) fila(comb, "Combinación", "Combinación")
)
tabla |> select(-por_fold) |> print(n = Inf)
adoptar <- !is.null(comb) && comb$rmse < ref$rmse - 1
cat("Combinación:", if (!is.null(comb)) round(comb$rmse, 2) else "—", " se adopta:", adoptar, "\n")

saveRDS(list(tabla = tabla, mejoran = mejoran, sobran = sobran, vars_comb = vars_comb, adoptar = adoptar,
             candidatas = candidatas),
        here("data", "processed", "12_resultados.rds"))
