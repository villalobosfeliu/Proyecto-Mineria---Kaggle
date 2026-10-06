# ==============================================================================
# 04_missings.R - Diagnóstico e imputación de valores perdidos
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/03_datos.rds, data/processed/folds.rds
# Salida:  data/processed/04_datos.rds
#
# Basado en la clase 3 (Preprocessing I) y en el lab "Advanced Preprocessing",
# apartado 4 (4.2 test de Little, 4.3 patrones, 4.4 imputación básica, 4.7 MICE,
# 4.8 kNN, 4.9 missForest, 4.10 MIMMI) y los scripts 0-kNN-Completo.R,
# 1 - MIMMIK.R y 2 - ImputationMethods.R.
#
#   1. Qué se imputa: solo los NA REALES.
#   2. Diagnóstico: cantidad, patrones y mecanismo (MCAR / MAR / MNAR).
#   3. Seis métodos de imputación.
#   4. Comparación: precisión con datos enmascarados, distribuciones antes /
#      después y efecto en el RMSE de validación cruzada.
#   5. Decisión y guardado.
#
# Tiempo de ejecución: unos minutos (cada método se ejecuta dos veces).
# ==============================================================================

source(here::here("src", "00_funciones.R"))
library(naniar)      # diagnóstico de NA
library(VIM)         # kNN y gráfico aggr
library(mice)        # MICE
library(missForest)  # missForest
library(cluster)     # daisy (distancia de Gower) para MIMMI

datos <- readRDS(here("data", "processed", "03_datos.rds"))

# 1. Qué se imputa -------------------------------------------------------------------
# En 02_limpieza.R los NA estructurales (preguntas que no se hacen en ese viaje)
# pasaron a "No aplica". La única excepción es GRADO_SATISF: al ser numérica
# conserva sus NA estructurales, marcados con GRADO_SATISF_APLICA = "No". Esos
# NO se imputan: los métodos de abajo los rellenan, pero se restauran a NA al
# final (restaurar_estructurales()).
X <- datos |> select(all_of(predictores(datos)))
estructural <- datos$GRADO_SATISF_APLICA == "No"

restaurar_estructurales <- function(Xi) {
  Xi$GRADO_SATISF[estructural] <- NA
  Xi
}

# Matriz de NA reales (para el diagnóstico)
na_reales <- is.na(X)
na_reales[estructural, "GRADO_SATISF"] <- FALSE
vars_na <- colnames(na_reales)[colSums(na_reales) > 0]

# 2. Diagnóstico ------------------------------------------------------------------
# 2.1 Cantidad de NA por variable, ordenada (clase 3, actividad 1: "count the
#     number of missings per variable and rank them").
tibble(variable = colnames(na_reales), n_na = colSums(na_reales)) |>
  filter(n_na > 0) |>
  mutate(pct = round(100 * n_na / nrow(X), 2)) |>
  arrange(desc(n_na)) |>
  print(n = Inf)
# 29 variables: las 26 ACTI_* (234 viajes), GRADO_SATISF y FIDELIDAD_DEST (147),
# ANT_PAQ y RESERV_PAQ (18) y PPAL_ALOJA_PAQ (6).

# 2.2 NA por viaje (clase 3: "create a new variable counting the number of
#     missings per individual").
n_na <- rowSums(na_reales)
table(n_na)
mean(n_na > 0)  # solo un 3,4 % de los viajes tiene algún NA real

# 2.3 Patrones (lab 4.3 / 4.7: VIM::aggr). Las 26 ACTI_* faltan siempre a la
# vez, así que se muestra una como representante.
X_patron <- X |>
  mutate(GRADO_SATISF = if_else(estructural, 0, GRADO_SATISF)) |>
  select(ACTI_PLAYA, GRADO_SATISF, FIDELIDAD_DEST, ANT_PAQ, RESERV_PAQ, PPAL_ALOJA_PAQ)
aggr(X_patron, col = c("navyblue", "yellow"), numbers = TRUE, sortVars = TRUE,
     cex.axis = 0.7, gap = 3, ylab = c("Proporción de NA", "Patrón"))
# Dos bloques independientes:
#   a) 234 viajes sin las preguntas de actividades; 147 de ellos tampoco tienen
#      la valoración (GRADO_SATISF y FIDELIDAD_DEST).
#   b) 18 viajes con paquete sin antelación ni forma de reserva del paquete.

# 2.4 Mecanismo de los NA (clase 3: MCAR, MAR, MNAR).
falta_acti <- is.na(X$ACTI_PLAYA)

# a) Test de Little (lab 4.2): H0 = los NA son MCAR. Si p < 0,05 se rechaza que
#    sean completamente aleatorios. Solo admite variables numéricas, así que se
#    codifican las binarias como 0/1. Se usan los viajes en los que se hacen
#    estas preguntas (GRADO_SATISF_APLICA = "Sí").
datos_little <- X |>
  filter(!estructural) |>
  transmute(NPERNOC, EDAD, MH, MIEMV, GRADO_SATISF,
            ACTI_PLAYA     = as.numeric(ACTI_PLAYA == "Sí"),
            ACTI_CIUDADES  = as.numeric(ACTI_CIUDADES == "Sí"),
            FIDELIDAD_DEST = as.numeric(FIDELIDAD_DEST == "Sí"))
mcar_test(datos_little)

# b) ¿De qué depende que falte? (lab 4.3.1, "explorar las relaciones de NA")
#    Depende del motivo del viaje (variable observada) -> compatible con MAR.
X |>
  mutate(falta_acti) |>
  group_by(MOTIV) |>
  summarise(n = n(), pct_na = round(100 * mean(falta_acti), 1)) |>
  arrange(desc(pct_na))

# c) ¿Gastan distinto los viajes con NA? (matriz sombra, lab 4.3.1)
#    Sí: gastan bastante menos. Que falte la información ya dice algo del viaje,
#    por eso se añadirá un indicador NA_ACTIVIDADES como predictor.
sombra <- datos |>
  mutate(falta_acti = if_else(falta_acti, "Sin actividades (NA)", "Con actividades")) |>
  filter(set == "train")
sombra |>
  group_by(falta_acti) |>
  summarise(n = n(), media = mean(GASTOFI_TOTAL), mediana = median(GASTOFI_TOTAL))
wilcox.test(GASTOFI_TOTAL ~ falta_acti, data = sombra)

ggplot(sombra, aes(falta_acti, GASTOFI_TOTAL)) +
  geom_boxplot(fill = "skyblue") +
  scale_y_log10() +
  labs(title = "Gasto según si faltan las actividades", x = NULL,
       y = "GASTOFI_TOTAL (escala log)") +
  theme_minimal()

# Conclusión: no son MCAR. Dependen de variables observadas (motivo) -> MAR,
# que según la clase 3 se trata con imputación ("MCAR and MAR -> imputation").
# No hay motivo para pensar que sean MNAR (no responder a las actividades no
# depende del valor de las actividades).

# 3. Métodos de imputación ----------------------------------------------------------
# Todos se aplican a train + test juntos SIN el gasto (el test no lo tiene).
moda <- function(x) {
  t <- table(x)
  if (sum(t) == 0) return(NA)
  names(t)[which.max(t)]
}

# M0. NA como categoría propia ("Desconocido") y GRADO_SATISF = -1.
#     Opción de la clase 3 para categóricas; es lo que hace el baseline.
imputar_desconocido <- function(X) preparar_minimo(X)

# M1. Imputación básica (lab 4.4): moda en categóricas, mediana en numéricas.
imputar_moda <- function(X) {
  X |> mutate(across(all_of(vars_na), \(x) {
    relleno <- if (is.numeric(x)) median(x, na.rm = TRUE) else moda(x)
    replace(x, is.na(x), relleno)
  }))
}

# M2. kNN (clase 3, método 1; script 0-kNN-Completo.R): copia la información de
#     los 5 viajes más parecidos (distancia de Gower, que admite categóricas).
imputar_knn <- function(X) {
  as_tibble(kNN(as.data.frame(X), variable = vars_na, k = 5, imp_var = FALSE))
}

# M3. MIMMI (clase 3, método 4; función MiMMi() de 1 - MIMMIK.R, adaptada para
#     no pedir k por teclado ni dibujar el dendrograma):
#     a) clustering jerárquico (Ward, distancia de Gower al cuadrado) con las
#        variables completas;
#     b) cada NA se rellena con la media (numéricas) o la moda (categóricas) de
#        su cluster.
imputar_mimmi <- function(X, k = 8) {
  completas <- names(X)[colSums(is.na(X)) == 0]
  disimilitud <- daisy(X[completas], metric = "gower")
  cluster <- cutree(hclust(disimilitud^2, method = "ward.D2"), k = k)
  X |>
    mutate(.cluster = cluster) |>
    group_by(.cluster) |>
    mutate(across(all_of(vars_na), \(x) {
      relleno <- if (is.numeric(x)) mean(x, na.rm = TRUE) else moda(x)
      replace(x, is.na(x), relleno)
    })) |>
    ungroup() |>
    select(-.cluster) |>
    imputar_moda()  # por si algún cluster no tenía ningún valor observado
}

# M4. missForest (clase 3, método 5; lab 4.9): imputa cada variable con un
#     Random Forest que usa todas las demás, e itera hasta converger.
imputar_missforest <- function(X) {
  set.seed(SEMILLA)
  mf <- missForest(as.data.frame(X), ntree = 100, maxiter = 5)
  print(mf$OOBerror)  # NRMSE (numéricas) y PFC (categóricas), error estimado
  as_tibble(mf$ximp)
}

# M5. MICE (clase 3, método 2; lab 4.7): ecuaciones encadenadas con "predictive
#     mean matching" (pmm), m = 5 imputaciones. Diferencias con el lab:
#     - el lab quita las variables categóricas; aquí casi todo es categórico, así
#       que se mantienen (mice >= 3.16 aplica pmm también a factores);
#     - con 90 variables se limitan los predictores de cada ecuación a los más
#       relacionados con quickpred(), si no sería lentísimo;
#     - para obtener UN solo conjunto de datos se combinan las 5 imputaciones:
#       moda (categóricas) o media (numéricas).
imputar_mice <- function(X, m = 5) {
  X <- as.data.frame(X)
  pm <- quickpred(X, mincor = 0.1)
  imp <- mice(X, m = m, maxit = 5, predictorMatrix = pm, seed = SEMILLA,
              printFlag = FALSE)
  for (v in names(imp$imp)) {
    valores <- imp$imp[[v]]
    if (nrow(valores) == 0) next
    filas <- as.integer(rownames(valores))
    X[[v]][filas] <- if (is.numeric(X[[v]])) rowMeans(valores) else apply(valores, 1, moda)
  }
  as_tibble(X)
}

metodos <- list(
  "M1 Moda / mediana" = imputar_moda,
  "M2 kNN (k = 5)"    = imputar_knn,
  "M3 MIMMI (k = 8)"  = imputar_mimmi,
  "M4 missForest"     = imputar_missforest,
  "M5 MICE (m = 5)"   = imputar_mice
)

# 4. Comparación -------------------------------------------------------------------
# 4.1 Precisión con datos enmascarados (idea del lab 4.9 con prodNA y mixError).
# No sabemos el valor real de los NA, así que se "esconden" valores conocidos
# con el mismo patrón que los NA reales (234 viajes sin actividades, 147 de
# ellos también sin valoración), se imputan y se compara con la verdad:
#   - ACTI_* y FIDELIDAD_DEST: % de valores mal imputados (PFC).
#   - GRADO_SATISF: RMSE en la escala 0-10.
set.seed(SEMILLA)
candidatas <- which(rowSums(na_reales) == 0 & !estructural)
enmascaradas <- sample(candidatas, sum(falta_acti))
con_valoracion <- enmascaradas[seq_len(sum(is.na(X$FIDELIDAD_DEST)))]
vars_acti <- names(X)[startsWith(names(X), "ACTI_")]

X_mask <- X
X_mask[enmascaradas, vars_acti] <- NA
X_mask[con_valoracion, c("GRADO_SATISF", "FIDELIDAD_DEST")] <- NA

precision <- map(names(metodos), \(nombre) {
  Xi <- metodos[[nombre]](X_mask)
  verdad_acti <- as.matrix(X[enmascaradas, vars_acti])
  imput_acti  <- as.matrix(Xi[enmascaradas, vars_acti])
  tibble(
    metodo         = nombre,
    error_acti     = mean(verdad_acti != imput_acti),
    error_fidelid  = mean(X$FIDELIDAD_DEST[con_valoracion] != Xi$FIDELIDAD_DEST[con_valoracion]),
    rmse_satisf    = rmse(X$GRADO_SATISF[con_valoracion], Xi$GRADO_SATISF[con_valoracion])
  )
}) |>
  list_rbind()
precision

# 4.2 Imputación de los NA reales con cada método
imputados <- map(metodos, \(f) restaurar_estructurales(f(X)))
stopifnot(all(map_lgl(imputados, \(Xi) sum(is.na(Xi)) == sum(estructural))))

# 4.3 Distribuciones antes / después (clase 3, actividad 2 "comparison before vs
# after"): ¿se parecen los valores imputados a los observados?
map(names(imputados), \(nombre) {
  Xi <- imputados[[nombre]]
  tibble(
    metodo            = nombre,
    pct_playa_imput   = round(100 * mean(Xi$ACTI_PLAYA[falta_acti] == "Sí"), 1),
    pct_familia_imput = round(100 * mean(Xi$ACTI_FAMILIA[falta_acti] == "Sí"), 1),
    satisf_media_imp  = round(mean(Xi$GRADO_SATISF[is.na(X$GRADO_SATISF) & !estructural]), 2)
  )
}) |>
  list_rbind() |>
  add_row(metodo = "Observados (referencia)",
          pct_playa_imput = round(100 * mean(X$ACTI_PLAYA[!falta_acti] == "Sí"), 1),
          pct_familia_imput = round(100 * mean(X$ACTI_FAMILIA[!falta_acti] == "Sí"), 1),
          satisf_media_imp = round(mean(X$GRADO_SATISF, na.rm = TRUE), 2))

# 4.4 Efecto en el modelo: RMSE de CV con el baseline (rf_baseline) para cada
# imputación. Con solo un 3,4 % de viajes afectados, las diferencias serán
# pequeñas: el criterio principal es la precisión de 4.1.
con_imputacion <- function(Xi) {
  d <- datos
  d[names(Xi)] <- Xi
  preparar_minimo(d) |> filter(set == "train")  # GRADO_SATISF estructural -> -1
}

cv_metodos <- c(
  list("M0 NA como categoría" = evaluar_cv(con_imputacion(imputar_desconocido(X)),
                                           rf_baseline, "M0 NA como categoría")),
  imap(imputados, \(Xi, nombre) evaluar_cv(con_imputacion(Xi), rf_baseline, nombre))
)

# 5. Decisión ---------------------------------------------------------------------
resumen <- precision |>
  left_join(tibble(metodo = names(cv_metodos),
                   rmse_cv = map_dbl(cv_metodos, "rmse")), by = "metodo") |>
  arrange(error_acti)
resumen

# Se elige el método con menor error al imputar las actividades (la mayoría de
# los NA). Además se añade el indicador NA_ACTIVIDADES ("faltaban las
# actividades"), porque esos viajes gastan menos (apartado 2.4) y el modelo
# puede aprovecharlo. No usa el gasto, así que es un predictor legítimo.
mejor <- resumen$metodo[1]
mejor

datos_final <- datos
datos_final[names(X)] <- imputados[[mejor]]
datos_final <- datos_final |>
  mutate(NA_ACTIVIDADES = factor(if_else(falta_acti, "Sí", "No")))

cv_final <- evaluar_cv(preparar_minimo(datos_final) |> filter(set == "train"),
                       rf_baseline, paste(mejor, "+ indicador"))

# Comprobación: los únicos NA que quedan son los estructurales de GRADO_SATISF
stopifnot(sum(is.na(datos_final |> select(-GASTOFI_TOTAL))) == sum(estructural))

# 6. Guardar ------------------------------------------------------------------
saveRDS(datos_final, here("data", "processed", "04_datos.rds"))
