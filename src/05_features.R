# ==============================================================================
# 05_features.R - Creación y selección de variables
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/04_datos.rds, data/processed/03_datos.rds (NA originales),
#          data/processed/folds.rds
# Salida:  data/processed/05_datos.rds      (04_datos + las variables que mejoran)
#          data/processed/05_resultados.rds
#
# Las variables candidatas vienen del borrador de Lluc (05_creacion_variables.R)
# más tres del equipo. Ninguna usa el gasto: se calculan igual en train y test.
#
# Cómo se decide (lab 5, selección "wrapper": se evalúa con el propio modelo):
#   1. Cada variable se añade POR SEPARADO a los datos de 04 y se mide el RMSE de
#      validación cruzada con el random forest ajustado (rf_ajustado, mismos folds).
#   2. Las que mejoran individualmente se prueban juntas, y también todas juntas.
#   3. Se queda la combinación con menor RMSE de CV, si mejora la referencia.
#
# Por qué rf_ajustado y no el baseline: con mtry = 9, cualquier copia de NPERNOC
# (logaritmo, tramos) "mejoraba" 12-18 € solo porque aumentaba la probabilidad
# de que las noches entraran en cada corte (08_modelo_rf.R). Con mtry = 60 ese
# efecto desaparece y lo que se mide es la información que aporta la variable.
#
# Tiempo de ejecución: unos 45 minutos (14 validaciones cruzadas con mtry = 60).
# ==============================================================================

source(here::here("src", "00_funciones.R"))

base  <- readRDS(here("data", "processed", "04_datos.rds"))
d03   <- readRDS(here("data", "processed", "03_datos.rds"))  # para los NA originales
stopifnot(identical(base$ID, d03$ID))

# 1. Variables candidatas -----------------------------------------------------------
contar_si <- function(d) as.integer(rowSums(d == "Sí"))
frecuencia_prov <- base |> count(PROVDEST, name = "FREC_PROVDEST")

crear_features <- function(d) {
  d |>
    left_join(frecuencia_prov, by = "PROVDEST") |>
    mutate(
      # --- de Lluc ---
      LOG_NPERNOC       = log(NPERNOC),
      TRAMO_NOCHES      = cut(NPERNOC, c(0, 3, 7, 14, Inf),
                              labels = c("1-3", "4-7", "8-14", "15 o más")),
      N_ACTIVIDADES     = contar_si(pick(starts_with("ACTI_"))),
      MISMA_CCAA        = factor(if_else(as.character(CCAADEST) == as.character(CCAA_RESIDENCIA),
                                         "Sí", "No")),
      VIAJA_CON_MENORES = factor(if_else(MIEMV_15MENOS > 0, "Sí", "No")),
      PROP_MENORES      = MIEMV_15MENOS / MIEMV,
      N_PARTIDAS_GASTO  = contar_si(pick(starts_with("GASTO_"))),  # indicadores Sí/No, no importes
      # --- del equipo ---
      PERSONA_NOCHES    = MIEMV * NPERNOC,
      EXTRANJERO        = factor(if_else(PAISDEST == "España", "No", "Sí")),
      NA_ACTIVIDADES    = factor(if_else(is.na(d03$ACTI_PLAYA), "Sí", "No"))  # faltaba la sección
    )
}

candidatas <- c("LOG_NPERNOC", "TRAMO_NOCHES", "N_ACTIVIDADES", "MISMA_CCAA",
                "VIAJA_CON_MENORES", "PROP_MENORES", "N_PARTIDAS_GASTO",
                "PERSONA_NOCHES", "EXTRANJERO", "NA_ACTIVIDADES", "FREC_PROVDEST")
todas <- crear_features(base)
stopifnot(!anyNA(todas[candidatas]))
todas |> select(all_of(candidatas)) |> summary()

# 2. Evaluación una a una -------------------------------------------------------------
preparar <- function(d) preparar_minimo(d) |> filter(set == "train")
con <- function(vars) base |> bind_cols(todas[vars])

ref <- evaluar_cv(preparar(base), rf_ajustado, "Referencia (sin variables nuevas)")

cv_individual <- map(candidatas, \(v) evaluar_cv(preparar(con(v)), rf_ajustado, v))
names(cv_individual) <- candidatas

comparar <- function(cv) {
  tibble(
    variables     = cv$nombre,
    rmse_cv       = cv$rmse,
    sd_folds      = cv$rmse_sd,
    diferencia    = cv$rmse - ref$rmse,
    folds_mejora  = sum(cv$por_fold$rmse < ref$por_fold$rmse)  # de 5, emparejado
  )
}
individual <- map(cv_individual, comparar) |> list_rbind() |> arrange(diferencia)
individual

# 3. Conjuntos ----------------------------------------------------------------------------
# Con una desviación de ~17 € entre folds, una diferencia media de 0,3 € no
# distingue nada; que una variable mejore en los 5 folds (comparación emparejada,
# mismos folds) sí es una señal. Se prueban tres conjuntos:
mejoran  <- individual$variables[individual$diferencia < 0]
robustas <- individual$variables[individual$diferencia < 0 & individual$folds_mejora == 5]
conjuntos <- list(
  "Robustas (mejoran en los 5 folds)" = robustas,
  "Las que mejoran en media"          = mejoran,
  "Todas las candidatas"              = candidatas
) |>
  keep(\(v) length(v) > 1)
conjuntos <- conjuntos[!duplicated(map(conjuntos, sort))]  # por si coinciden

cv_conjuntos <- imap(conjuntos, \(v, nombre) evaluar_cv(preparar(con(v)), rf_ajustado, nombre))

resumen <- bind_rows(comparar(ref), individual, map(cv_conjuntos, comparar) |> list_rbind())
resumen

# 4. Decisión -----------------------------------------------------------------------------
# Regla: el menor RMSE de CV marca el mejor valor, y se elige la opción MÁS
# PEQUEÑA (menos variables) que quede a menos de 1 € de ese mejor valor. Es la
# misma tolerancia que en 08 para el número de árboles: por debajo de 1 € las
# opciones no se distinguen, y entre indistinguibles se prefiere la más simple.
opciones <- c(list("Referencia (sin variables nuevas)" = ref), cv_individual, cv_conjuntos)
vars_de  <- c(list("Referencia (sin variables nuevas)" = character(0)),
              set_names(as.list(candidatas), candidatas), conjuntos)
rmses      <- map_dbl(opciones, "rmse")
admisibles <- names(opciones)[rmses <= min(rmses) + 1]
elegida    <- admisibles[which.min(map_int(vars_de[admisibles], length))]
vars_finales <- vars_de[[elegida]]
cat("\nMejor RMSE:", round(min(rmses), 2), "| admisibles:", paste(admisibles, collapse = "; "),
    "\nElegida:", elegida, "->",
    if (length(vars_finales)) paste(vars_finales, collapse = ", ") else "ninguna", "\n")

datos_final <- con(vars_finales)
stopifnot(nrow(datos_final) == nrow(base),
          !anyNA(datos_final |> select(-GASTOFI_TOTAL, -GRADO_SATISF)))

# 5. Guardar -------------------------------------------------------------------------------
saveRDS(datos_final, here("data", "processed", "05_datos.rds"))
saveRDS(
  list(
    candidatas   = candidatas,
    resumen      = resumen,
    conjuntos    = conjuntos,
    por_fold     = map(opciones, \(cv) cv$por_fold$rmse) |> bind_rows(.id = "opcion"),
    admisibles   = admisibles,
    elegida      = elegida,
    vars_finales = vars_finales,
    rmse_ref     = ref$rmse,
    rmse_final   = opciones[[elegida]]$rmse,
    sd_final     = opciones[[elegida]]$rmse_sd
  ),
  here("data", "processed", "05_resultados.rds")
)

# 6. Envío a Kaggle con las variables nuevas ------------------------------------------------
# El random forest ajustado, entrenado con todo train (datos de 05).
d_final   <- preparar_minimo(datos_final)
pred_test <- rf_ajustado(d_final |> filter(set == "train"), d_final |> filter(set == "test"))
summary(pred_test)
escribir_submission(d_final$ID[d_final$set == "test"], pred_test, "rf_ajustado_features")
cat(sprintf("| %s | | %s_rf_ajustado_features.csv | RF ajustado + %d variables nuevas (%s) | %.2f | | |\n",
            Sys.Date(), Sys.Date(), length(vars_finales), paste(vars_finales, collapse = ", "),
            opciones[[elegida]]$rmse))
