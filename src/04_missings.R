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
#      después, coherencia y efecto en el RMSE de validación cruzada.
#   5. Decisión y comprobaciones posteriores (valores observados intactos,
#      distribución de la satisfacción, outliers con los datos imputados).
#   6. Guardado.
#
# Tiempo de ejecución: unos 7 minutos (cada método se ejecuta dos veces: con los
# datos enmascarados y con los reales; missForest y MICE son los más lentos).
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
# p = 0,0004 < 0,05 -> se rechaza que los NA sean MCAR.

# b) ¿De qué depende que falte? (lab 4.3.1, "explorar las relaciones de NA")
#    Depende del motivo del viaje (variable observada) -> compatible con MAR.
X |>
  mutate(falta_acti) |>
  group_by(MOTIV) |>
  summarise(n = n(), pct_na = round(100 * mean(falta_acti), 1)) |>
  arrange(desc(pct_na))
# Del 0 % (compras, gastronomía, termal...) al 15 % (otros motivos profesionales).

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
  oob_missforest <<- mf$OOBerror  # se guarda para el informe (la última llamada)
  as_tibble(mf$ximp)
}

# M5. MICE (clase 3, método 2; lab 4.7): ecuaciones encadenadas con "predictive
#     mean matching" (pmm, como en el lab), m = 5 imputaciones. Ajustes:
#     - el lab quita las variables categóricas; aquí casi todo es categórico, así
#       que se mantienen y se imputan también con pmm (mice >= 3.16 lo admite).
#       Con la regresión multinomial por defecto (polyreg) tardaba 9 minutos;
#       con pmm, unos 90 segundos;
#     - los predictores de cada ecuación se limitan a los más relacionados
#       (quickpred) y sin factores de más de 10 niveles (PROVDEST, MOTIV...),
#       que multiplican el tamaño de los modelos. GRADO_SATISF no se usa como
#       predictor porque el 37 % de sus NA son estructurales;
#     - para obtener UN solo conjunto de datos se combinan las 5 imputaciones:
#       moda (categóricas) o media (numéricas).
imputar_mice <- function(X, m = 5) {
  X <- as.data.frame(X)
  niveles <- map_int(X, \(x) if (is.factor(x)) nlevels(x) else 1L)
  pm <- quickpred(X, mincor = 0.1)
  pm[, niveles > 10] <- 0
  pm[, "GRADO_SATISF"] <- 0
  metodo <- make.method(X)
  metodo[metodo != ""] <- "pmm"
  imp <- mice(X, m = m, maxit = 5, method = metodo, predictorMatrix = pm,
              seed = SEMILLA, printFlag = FALSE)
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
#   - ACTI_* y FIDELIDAD_DEST: % de valores mal imputados (PFC, como missForest)
#     y ERROR EQUILIBRADO. Las actividades son casi siempre "No": poner siempre
#     "No" (la moda) acierta muchísimo pero no recupera ningún "Sí", igual que
#     imputar con la media reduce artificialmente la varianza (clase 3). El
#     error equilibrado da el mismo peso a los "Sí" y a los "No": la moda saca
#     0,5, como tirar una moneda.
#   - GRADO_SATISF: RMSE en la escala 0-10.
error_equilibrado <- function(verdad, imputado) {
  1 - (mean(imputado[verdad == "Sí"] == "Sí") + mean(imputado[verdad == "No"] == "No")) / 2
}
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
  verdad_acti <- as.character(as.matrix(X[enmascaradas, vars_acti]))
  imput_acti  <- as.character(as.matrix(Xi[enmascaradas, vars_acti]))
  verdad_fid  <- as.character(X$FIDELIDAD_DEST[con_valoracion])
  imput_fid   <- as.character(Xi$FIDELIDAD_DEST[con_valoracion])
  tibble(
    metodo           = nombre,
    error_acti       = mean(verdad_acti != imput_acti),
    error_eq_acti    = error_equilibrado(verdad_acti, imput_acti),
    acierto_si_acti  = mean(imput_acti[verdad_acti == "Sí"] == "Sí"),
    error_eq_fidelid = error_equilibrado(verdad_fid, imput_fid),
    rmse_satisf      = rmse(X$GRADO_SATISF[con_valoracion], Xi$GRADO_SATISF[con_valoracion])
  )
}) |>
  list_rbind()
precision
# - missForest es el mejor en todo: error en actividades del 7,4 % (error
#   equilibrado 0,32), valoración (0,31) y satisfacción (RMSE 1,22 sobre 10).
# - kNN queda muy cerca en actividades; MIMMI y MICE, bastante peor.
# - La moda acierta el 90 % de las actividades... pero no recupera ningún "Sí"
#   (error equilibrado 0,5): por eso no se usa el % de aciertos como criterio.

# 4.2 Imputación de los NA reales con cada método
imputados <- map(metodos, \(f) restaurar_estructurales(f(X)))
stopifnot(all(map_lgl(imputados, \(Xi) sum(is.na(Xi)) == sum(estructural))))

# Comprobación (propuesta por Lluc): ningún valor OBSERVADO cambia al imputar.
# Los métodos devuelven la tabla completa, así que un error al reconstruir los
# NA estructurales podría pisar datos reales sin que nadie lo notara.
observados <- !is.na(X)
for (nombre in names(imputados)) {
  for (v in names(X)) {
    if (!identical(as.character(X[[v]][observados[, v]]),
                   as.character(imputados[[nombre]][[v]][observados[, v]]))) {
      stop("La imputación ", nombre, " alteró valores observados de ", v)
    }
  }
}

# 4.3 Distribuciones antes / después (clase 3, actividad 2 "comparison before vs
# after"): ¿se parecen los valores imputados a los observados? Y coherencia:
# imputar "No aplica" en una pregunta que sí aplica a ese viaje es imposible.
# Referencia: viajes con actividades observadas del mismo tipo (que no son
# desplazamientos al trabajo ni tratamientos de salud).
aplican <- !falta_acti & X$ACTI_PLAYA != "No aplica"
distribucion <- map(names(imputados), \(nombre) {
  Xi <- imputados[[nombre]]
  acti_imp <- as.character(as.matrix(Xi[falta_acti, vars_acti]))
  tibble(
    metodo           = nombre,
    pct_si_acti      = round(100 * mean(acti_imp == "Sí"), 1),
    imposibles       = sum(acti_imp == "No aplica") +
                       sum(Xi$FIDELIDAD_DEST[is.na(X$FIDELIDAD_DEST)] == "No aplica"),
    satisf_media_imp = round(mean(Xi$GRADO_SATISF[is.na(X$GRADO_SATISF) & !estructural]), 2)
  )
}) |>
  list_rbind() |>
  add_row(metodo           = "Observados (referencia)",
          pct_si_acti      = round(100 * mean(as.matrix(X[aplican, vars_acti]) == "Sí"), 1),
          imposibles       = 0L,
          satisf_media_imp = round(mean(X$GRADO_SATISF, na.rm = TRUE), 2))
distribucion
# - Solo missForest y la moda no imputan nada imposible; MIMMI imputa 85
#   "No aplica" en preguntas que sí aplicaban (el cluster está dominado por
#   viajes de trabajo o salud), kNN 14 y MICE 15.
# - Los métodos imputan menos "Sí" (4-10 %) que en los observados (10 %). Puede
#   ser correcto: los viajes sin actividades gastan menos y probablemente
#   hicieron menos actividades.

# 4.4 Efecto en el modelo: RMSE de CV con el baseline (rf_baseline) para cada
# imputación. Con solo un 3,4 % de viajes afectados, las diferencias serán
# pequeñas: el criterio principal es la precisión de 4.1.
# Nota: se imputa una vez con todos los datos y después se valida por folds. No
# hay fuga del objetivo (la imputación no usa el gasto); lo único que pasa de un
# fold a otro son predictores, que en el test también se conocen (imputación
# "transductiva"). Lo estricto sería imputar dentro de cada fold; con un 3,4 %
# de viajes afectados y diferencias de 1 € entre métodos no cambiaría nada.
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
# Todos entre 222,1 y 223,2: diferencias muy por debajo de la variabilidad
# entre folds (sd ~ 24). Con solo el 3,4 % de viajes afectados, el método de
# imputación no cambia la capacidad predictiva; se elige por su calidad.

# 5. Decisión ---------------------------------------------------------------------
resumen <- precision |>
  left_join(distribucion |> select(metodo, pct_si_acti, imposibles), by = "metodo") |>
  left_join(tibble(metodo = names(cv_metodos),
                   rmse_cv = map_dbl(cv_metodos, "rmse")), by = "metodo") |>
  arrange(error_eq_acti)
resumen

# Criterio en dos pasos:
#   a) Coherencia (criterio eliminatorio, propuesto por Lluc): se descartan los
#      métodos que imputan alguna categoría imposible ("No aplica" en una
#      pregunta que sí se hizo).
#   b) Entre los coherentes, menor ERROR EQUILIBRADO al imputar las actividades,
#      que son la gran mayoría de los NA (234 viajes x 26 variables). El resto
#      de columnas sirven para comprobar que el elegido también es razonable en
#      la valoración, la distribución y el RMSE de CV.
coherentes <- resumen |> filter(imposibles == 0)
stopifnot(nrow(coherentes) > 0)
mejor <- coherentes$metodo[1]
mejor  # missForest

datos_final <- datos
datos_final[names(X)] <- imputados[[mejor]]

# ¿Añadir un indicador NA_ACTIVIDADES ("faltaban las actividades")? La clase 3
# propone crear variables que describan la ausencia, y esos viajes gastan
# menos (apartado 2.4). No usa el gasto, así que sería un predictor legítimo.
# Regla del equipo: un cambio solo se queda si baja el RMSE de CV.
con_indicador <- datos_final |>
  mutate(NA_ACTIVIDADES = factor(if_else(falta_acti, "Sí", "No")))
cv_indicador <- evaluar_cv(preparar_minimo(con_indicador) |> filter(set == "train"),
                           rf_baseline, paste(mejor, "+ indicador"))
if (cv_indicador$rmse < cv_metodos[[mejor]]$rmse) datos_final <- con_indicador
# Resultado: no mejora (222,9 frente a 222,5), así que no se añade. Se puede
# volver a probar con el modelo final en la fase de modelos.

# Comprobación: los únicos NA que quedan son los estructurales de GRADO_SATISF
stopifnot(sum(is.na(datos_final |> select(-GASTOFI_TOTAL))) == sum(estructural))

# 5.1 Después de imputar: la satisfacción y los outliers ------------------------
# a) Distribución de GRADO_SATISF, valores observados frente a los imputados
#    (clase 3, "comparison before vs after"). Se guardan para el informe.
satisf <- list(
  observados = X$GRADO_SATISF[!is.na(X$GRADO_SATISF)],
  imputados  = datos_final$GRADO_SATISF[na_reales[, "GRADO_SATISF"]]
)
map(satisf, summary)

# b) ¿Cambia la detección de outliers con los datos imputados? (sugerencia del
#    profesor: hacer los outliers después de imputar). Los recuentos
#    univariantes y Mahalanobis de 03 no pueden cambiar: usan variables numéricas
#    que no se imputan (la única numérica imputada, GRADO_SATISF, es una escala
#    acotada que no se revisa). El único método que ve las variables imputadas es
#    el Isolation Forest, así que se repite con la misma configuración que en 03
#    y se compara qué viajes quedan en el 1 % más anómalo.
library(solitude)
X_iso <- preparar_minimo(datos_final) |> select(all_of(predictores(datos_final)))
iso <- isolationForest$new(sample_size = 256, num_trees = 500, seed = 2026,
                           respect_unordered_factors = "order")
suppressWarnings(iso$fit(X_iso[datos_final$set == "train", ]))
score_post <- iso$predict(X_iso)$anomaly_score
corte_post <- quantile(score_post[datos_final$set == "train"], 0.99)
out_03 <- readRDS(here("data", "processed", "03_outliers.rds"))
out_03 <- out_03[match(datos_final$ID, out_03$ID), ]
post_imputacion <- tibble(
  antes       = sum(out_03$out_iforest),
  despues     = sum(score_post >= corte_post),
  comunes     = sum(out_03$out_iforest & score_post >= corte_post),
  con_na_real = sum(rowSums(na_reales) > 0 & score_post >= corte_post),
  max_antes   = max(out_03$out_iforest_score),
  max_despues = max(score_post)
)
post_imputacion
# La mayoría de los viajes marcados coinciden (los que entran o salen están en
# el borde del 1 % y el método es aleatorio) y casi ninguno de los marcados
# tenía NA reales: imputar no es lo que hace raro a un viaje. La decisión de 03
# (mantener todo) se sostiene con los datos imputados.

# 6. Guardar ------------------------------------------------------------------
saveRDS(datos_final, here("data", "processed", "04_datos.rds"))

# Resultados para el informe (reports/secciones/05_missings.Rmd), para no tener
# que repetir las imputaciones (varios minutos) cada vez que se compila.
saveRDS(
  list(
    little       = mcar_test(datos_little),
    precision    = precision,
    distribucion = distribucion,
    cv           = tibble(metodo = c(names(cv_metodos), cv_indicador$nombre),
                          rmse_cv = c(map_dbl(cv_metodos, "rmse"), cv_indicador$rmse),
                          sd_folds = c(map_dbl(cv_metodos, "rmse_sd"), cv_indicador$rmse_sd)),
    mejor        = mejor,
    coherentes   = coherentes$metodo,
    oob_missforest = oob_missforest,
    satisf       = satisf,
    post_imputacion = post_imputacion
  ),
  here("data", "processed", "04_resultados.rds")
)
