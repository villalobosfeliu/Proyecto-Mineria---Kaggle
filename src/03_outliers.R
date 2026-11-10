# ==============================================================================
# 03_outliers.R - Detección y tratamiento de valores atípicos
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/02_datos.rds, data/processed/folds.rds (apartado 7)
# Salida:  data/processed/03_datos.rds     (mismos datos: no se modifica ningún valor)
#          data/processed/03_outliers.rds  (indicadores y pesos por ID)
#
# Basado en la clase 4 (Preprocessing II) y en el lab "Advanced Preprocessing",
# apartado 3 (02_deteccioOutliers.R):
#   1. Variables a revisar y rangos (mínimo / máximo).
#   2. Detección univariante: Tukey (leves y extremos), Hampel, z-score, Rosner.
#   3. Detección multivariante: Mahalanobis + chi-cuadrado e Isolation Forest.
#   4. Outliers del gasto condicionados a las características (residuos).
#   5. Diagnóstico de la causa y decisión de tratamiento.
#   6. Indicadores por viaje (para filtrar o ponderar el entrenamiento).
#   7. ¿Mejora el modelo si se tratan los outliers del gasto? Comparación por CV.
#
# Definición (Hawkins, clase 4): un outlier es una observación tan distinta del
# resto que hace sospechar que la ha generado otro mecanismo. Antes de tratar un
# outlier hay que saber POR QUÉ lo es (informe técnico, fase IV): un error se
# corrige o se pasa a NA; un suceso raro pero real se mantiene y se documenta.
#
# Tiempo de ejecución: unos 7 minutos (el apartado 7 entrena 35 random forests).
# ==============================================================================

source(here::here("src", "00_funciones.R"))  # tidyverse, here, evaluar_cv, rf_baseline
library(EnvStats)  # rosnerTest()
library(solitude)  # Isolation Forest

datos <- readRDS(here("data", "processed", "02_datos.rds"))
train <- datos |> filter(set == "train")

# 1. Variables a revisar --------------------------------------------------------
# Los outliers numéricos solo tienen sentido en variables numéricas. Casi todas
# las variables son categóricas; las numéricas son las de abajo y el gasto.
# GRADO_SATISF no se revisa: es una escala acotada de 0 a 10.
var_num <- c("NPERNOC", "EDAD", "MH", "MIEMV", "MIEMV_15MAS", "MIEMV_15MENOS")

# Mínimo y máximo (lab 3.1.1): primera comprobación de rangos imposibles.
datos |>
  select(all_of(var_num)) |>
  pivot_longer(everything(), names_to = "variable") |>
  group_by(variable) |>
  summarise(min = min(value), mediana = median(value), max = max(value))
range(train$GASTOFI_TOTAL)
# Ningún valor imposible: edades de 15 a 85, entre 1 y 174 noches, gasto entre
# 13,95 y 6.058 euros.

# 2. Detección univariante ------------------------------------------------------
# 2.1 Tukey, Hampel y z-score en una sola tabla.
# - Tukey (clase 4): leve fuera de [Q1 - 1,5 IQR, Q3 + 1,5 IQR] y extremo fuera
#   de [Q1 - 3 IQR, Q3 + 3 IQR].
# - Hampel (lab 3.1.5): fuera de mediana +- 3 MAD (con constant = 1, como en el
#   lab; es un criterio más estricto que con la constante habitual 1,4826).
# - z-score (lab 3.1.4): |z| > 3. Supone normalidad, así que con variables tan
#   asimétricas como el gasto sobrestima los outliers.
outliers_univariante <- function(x, variable) {
  q <- quantile(x, c(0.25, 0.75), na.rm = TRUE)
  iqr <- q[2] - q[1]
  med <- median(x, na.rm = TRUE)
  mad1 <- mad(x, constant = 1, na.rm = TRUE)
  z <- as.numeric(scale(x))
  tibble(
    variable   = variable,
    n          = sum(!is.na(x)),
    lim_leve   = q[2] + 1.5 * iqr,
    lim_ext    = q[2] + 3 * iqr,
    tukey_leve = sum(x < q[1] - 1.5 * iqr | x > q[2] + 1.5 * iqr, na.rm = TRUE),
    tukey_ext  = sum(x < q[1] - 3 * iqr | x > q[2] + 3 * iqr, na.rm = TRUE),
    hampel     = sum(x < med - 3 * mad1 | x > med + 3 * mad1, na.rm = TRUE),
    z_score    = sum(abs(z) > 3, na.rm = TRUE)
  )
}

tabla_univariante <- bind_rows(
  map(var_num, \(v) outliers_univariante(datos[[v]], v)),
  outliers_univariante(train$GASTOFI_TOTAL, "GASTOFI_TOTAL"),
  outliers_univariante(log(train$GASTOFI_TOTAL), "log(GASTOFI_TOTAL)")
) |>
  mutate(pct_tukey_leve = round(100 * tukey_leve / n, 1))
tabla_univariante
# - NPERNOC: 8,5 % de outliers leves y 3 % extremos (más de 30 noches).
# - GASTOFI_TOTAL: 5,4 % leves y 2 % extremos; en escala logarítmica casi
#   desaparecen (3 leves, 0 extremos).

# 2.2 Boxplots (Tukey, 1977): los puntos son los outliers leves.
bind_rows(
  tibble(variable = "NPERNOC (noches)", valor = datos$NPERNOC),
  tibble(variable = "GASTOFI_TOTAL (euros)", valor = train$GASTOFI_TOTAL),
  tibble(variable = "log(GASTOFI_TOTAL)", valor = log(train$GASTOFI_TOTAL))
) |>
  ggplot(aes(x = "", y = valor)) +
  geom_boxplot(fill = "skyblue", outlier.colour = "red", outlier.alpha = 0.4) +
  facet_wrap(~ variable, scales = "free_y") +
  labs(title = "Outliers univariantes (criterio de Tukey)", x = NULL, y = NULL) +
  theme_minimal()

# 2.3 ¿Son errores? Comprobación con la lógica del viaje.
# Las noches cuadran SIEMPRE con el tipo de viaje: fin de semana <= 3, puente
# <= 4, vacaciones de verano >= 5. Las estancias largas son vacaciones de verano,
# visitas a familiares u "otros viajes" (p. ej. pasar el verano en una segunda
# residencia), con muy poco gasto por noche.
noches_por_tipo <- datos |>
  group_by(TIPOVIAJ) |>
  summarise(n = n(), min = min(NPERNOC), mediana = median(NPERNOC),
            max = max(NPERNOC))
noches_por_tipo

estancias_largas <- train |>
  mutate(larga = NPERNOC > 60) |>
  group_by(larga) |>
  summarise(n = n(), gasto_por_noche = median(GASTOFI_TOTAL / NPERNOC))
estancias_largas

# Gasto por noche: de 4,7 a 768 euros. Los gastos más altos son viajes largos al
# extranjero, en avión y hotel (a menudo con paquete): caros, pero reales.
quantile(train$GASTOFI_TOTAL / train$NPERNOC, c(0, 0.01, 0.5, 0.99, 1))
train |>
  slice_max(GASTOFI_TOTAL, n = 10) |>
  select(GASTOFI_TOTAL, NPERNOC, MIEMV, PAISDEST, ALOJAPRIN, TRANSPRIN, PAQUETE)

# 2.4 Test de Rosner (lab 3.1.6.3) sobre log(gasto).
# Detecta varios outliers a la vez y evita el enmascaramiento. Supone
# normalidad, por eso se aplica en escala logarítmica (casi simétrica).
# No se usan Grubbs (un outlier cada vez) ni Dixon (solo para n entre 3 y 30).
rosner <- rosnerTest(log(train$GASTOFI_TOTAL), k = 10)
rosner$all.stats |> select(i, Value, `R.i+1`, `lambda.i+1`, Outlier)
# Resultado: ningún valor es outlier según el test (Outlier = FALSE en los 10).

# 3. Detección multivariante ----------------------------------------------------
# Clase 4: "la detección univariante no implica la multivariante". Un viaje
# puede ser normal en cada variable y raro en la combinación.
# Los dos métodos se AJUSTAN SOLO CON TRAIN y se aplican después a todos los
# viajes (sugerencia de Lluc): lo que se considera "normal" no debe depender del
# test, igual que ocurrirá con el modelo.

# 3.1 Distancia de Mahalanobis con umbral chi-cuadrado(0,99; p) (clase 4).
# NPERNOC en logaritmo, porque la distancia supone datos aproximadamente
# normales. MIEMV no entra: es la suma de MIEMV_15MAS y MIEMV_15MENOS, y con
# las tres la matriz de covarianzas no se puede invertir.
X_num <- datos |>
  transmute(log_NPERNOC = log(NPERNOC), EDAD, MH, MIEMV_15MAS, MIEMV_15MENOS) |>
  as.matrix()
X_num_train <- X_num[datos$set == "train", ]
d_mahal <- mahalanobis(X_num, colMeans(X_num_train), cov(X_num_train))
corte_mahal <- qchisq(0.99, df = ncol(X_num))
sum(d_mahal > corte_mahal)

tibble(distancia = d_mahal) |>
  ggplot(aes(distancia)) +
  geom_histogram(bins = 60, fill = "skyblue", colour = "white") +
  geom_vline(xintercept = corte_mahal, colour = "red", linetype = "dashed") +
  labs(title = "Distancia de Mahalanobis (umbral chi-cuadrado 0,99)",
       x = "Distancia al cuadrado", y = "Frecuencia") +
  theme_minimal()

# ¿Quiénes son? Sobre todo hogares numerosos (5-6 miembros) que viajan juntos:
# combinaciones poco frecuentes, pero perfectamente posibles.
datos |>
  filter(d_mahal > corte_mahal) |>
  count(MH, MIEMV_15MAS, MIEMV_15MENOS, sort = TRUE) |>
  head(8)

# 3.2 Isolation Forest (lab 3.2.8 y clase 4) con TODOS los predictores.
# Admite variables categóricas, que son casi todas. Las anomalías se aíslan con
# menos cortes. Se ajusta con train SIN el gasto (no hay fuga de información) y
# se puntúan train y test. Para poder ajustarlo, los NA se marcan
# provisionalmente como "Desconocido" (factores) o -1 (GRADO_SATISF); solo para
# este análisis.
X_iso <- datos |>
  select(-set, -ID, -GASTOFI_TOTAL, -grupo_dup) |>
  mutate(across(where(\(x) is.factor(x) && anyNA(x)),
                \(x) fct_na_value_to_level(x, "Desconocido")),
         GRADO_SATISF = replace_na(GRADO_SATISF, -1))

# respect_unordered_factors = "order": evita el límite de niveles de ranger en
# los factores grandes (PROVDEST) y el aviso de que no puede mostrar sus cortes.
iso <- isolationForest$new(sample_size = 256, num_trees = 500, seed = 2026,
                           respect_unordered_factors = "order")
suppressWarnings(iso$fit(X_iso[datos$set == "train", ]))
pred_iso <- iso$predict(X_iso)

# Puntuación de anomalía entre 0 y 1: por encima de ~0,7 sería una anomalía
# clara. Aquí el máximo queda lejos, así que no hay viajes claramente anómalos.
quantile(pred_iso$anomaly_score, c(0, 0.5, 0.9, 0.99, 1))
# Corte: percentil 99 de train, aplicado a todos los viajes.
corte_iso <- quantile(pred_iso$anomaly_score[datos$set == "train"], 0.99)

tibble(score = pred_iso$anomaly_score) |>
  ggplot(aes(score)) +
  geom_histogram(bins = 60, fill = "skyblue", colour = "white") +
  geom_vline(xintercept = corte_iso, colour = "red", linetype = "dashed") +
  labs(title = "Isolation Forest: puntuación de anomalía (corte en el 1 % superior)",
       x = "Puntuación", y = "Frecuencia") +
  theme_minimal()

# Perfil del 1 % más anómalo: casi la mitad son viajes al extranjero, unos 4 de
# cada 10 con paquete turístico y 3 de cada 10 de trabajo. Gastan casi el triple
# que la media, pero son perfiles poco frecuentes, no errores.
top_iso <- datos |> filter(pred_iso$anomaly_score >= corte_iso)
top_iso |> count(TIPOVIAJ, sort = TRUE)
top_iso |> count(PAISDEST)
top_iso |> count(PAQUETE)
mean(top_iso$GASTOFI_TOTAL, na.rm = TRUE)

# 3.3 LOF (Local Outlier Factor): NO se aplica.
# LOF compara la densidad local de cada punto con la de sus vecinos. Con filas
# exactamente repetidas (423 duplicados en train) la distancia a los vecinos es
# 0 y la densidad local es infinita, así que el LOF no está bien definido.

# 4. Outliers del gasto condicionados (residuos) --------------------------------
# Un gasto de 3.000 euros no es raro en 20 noches en Asia, pero sí en 1 noche en
# casa de un familiar. Para detectarlo se ajusta una regresión del log(gasto)
# con las variables principales y se miran los residuos estandarizados y la
# distancia de Cook (lab 3.2.4 y 3.2.5; es la idea del método ALSO de la clase 4).
# Solo es posible en train (es el único con gasto).
# Las GASTO_* son indicadores Sí/No de si hubo gasto en cada partida (no
# importes): están en el test y son predictores legítimos, no hay circularidad.
modelo_res <- lm(
  log(GASTOFI_TOTAL) ~ log(NPERNOC) + MIEMV + PAISDEST + ALOJAPRIN + TRANSPRIN +
    MOTIV + GASTO_ALOJA + GASTO_TRANS + GASTO_BAREST + GASTO_ACT +
    GASTO_BIENDUR + GASTO_RESTO,
  data = train
)
summary(modelo_res)$r.squared  # ~0,91: el modelo explica bien el gasto

residuos <- rstandard(modelo_res)
cook <- cooks.distance(modelo_res)
stopifnot(length(residuos) == nrow(train))  # ninguna fila descartada por NA
sum(abs(residuos) > 3)  # 53 viajes con residuo grande
sum(cook > 1)           # 0: ningún viaje influye demasiado (criterio del lab)

residuos_extremos <- train |>
  mutate(residuo = residuos) |>
  filter(abs(residuo) > 4) |>
  select(residuo, GASTOFI_TOTAL, NPERNOC, MIEMV, ALOJAPRIN, MOTIV) |>
  arrange(residuo)
residuos_extremos
# Los casos más extremos son gastos muy bajos en viajes de trabajo de 1 noche
# sin pagar alojamiento, o gastos altos en estancias en casa de familiares.
# Inusuales, pero posibles: no hay ninguno imposible.

# 5. Diagnóstico y decisión de tratamiento --------------------------------------
# Tabla causa -> acción (informe técnico, fase IV):
#   - Error de medición          -> corregir o pasar a NA.
#   - Suceso raro e informativo  -> mantener y documentar.
#   - Miembro de otra población  -> eliminar.
decision <- tribble(
  ~metodo,                         ~detectados, ~causa,                                      ~accion,
  "Tukey extremo: NPERNOC",        sum(datos$NPERNOC > 30), "Estancias largas reales (verano, 2ª residencia)", "Mantener",
  "Tukey extremo: gasto",          sum(train$GASTOFI_TOTAL > quantile(train$GASTOFI_TOTAL, 0.75) + 3 * IQR(train$GASTOFI_TOTAL)), "Viajes largos al extranjero, avión, hotel",      "Mantener (ver apartado 7)",
  "Rosner: log(gasto)",            sum(rosner$all.stats$Outlier), "-",                         "-",
  "Mahalanobis",                   sum(d_mahal > corte_mahal), "Hogares numerosos que viajan juntos",       "Mantener",
  "Isolation Forest (1 %)",        nrow(top_iso), "Perfiles poco frecuentes",                   "Mantener",
  "Residuo |r| > 3",               sum(abs(residuos) > 3), "Gastos inusuales pero posibles",            "Mantener (ver apartado 7)"
)
decision

# Conclusión: NO se ha encontrado ningún error. Todos los outliers son sucesos
# raros pero reales, así que NO se modifica ni se elimina ningún valor.

# 6. Indicadores por viaje ---------------------------------------------------------
# Se guardan APARTE, por ID. Los que usan el gasto (out_gasto_extremo,
# out_residuo, peso_huber) NO pueden usarse como predictores: sería fuga de
# información. Solo sirven para filtrar o ponderar el entrenamiento.
lim_ext_gasto <- quantile(train$GASTOFI_TOTAL, 0.75) + 3 * IQR(train$GASTOFI_TOTAL)

outliers <- datos |>
  select(ID, set, GASTOFI_TOTAL) |>
  mutate(
    out_mahal         = d_mahal > corte_mahal,
    out_iforest_score = pred_iso$anomaly_score,
    out_iforest       = pred_iso$anomaly_score >= corte_iso,
    out_gasto_extremo = GASTOFI_TOTAL > lim_ext_gasto,  # NA en test
    out_residuo       = NA,
    peso_huber        = 1
  )
# Pesos de Huber: los viajes con |residuo| <= 3 pesan 1 y el resto, menos.
outliers$out_residuo[outliers$set == "train"] <- abs(residuos) > 3
outliers$peso_huber[outliers$set == "train"] <- pmin(1, 3 / abs(residuos))
outliers <- outliers |> select(-set, -GASTOFI_TOTAL)

outliers |> summarise(across(where(is.logical), \(x) sum(x, na.rm = TRUE)),
                      peso_min = min(peso_huber))

# 7. ¿Mejora el modelo si se tratan los outliers del gasto? ------------------------
# La clase 4 da cuatro opciones: eliminar, ponderar, estimación robusta o
# declararlos NA (esta última no aplica: no hay errores). Como el RMSE castiga
# mucho fallar en los viajes caros y el test también los tiene, se decide con la
# regla del equipo: un cambio solo se queda si baja el RMSE de validación cruzada
# del modelo de referencia (rf_baseline, mismos folds que todas las fases).
# Cada opción modifica SOLO el train de cada fold; las filas que se evalúan y el
# test no se tocan nunca. (El logaritmo del gasto, la otra estimación robusta
# de la clase 4, se compara en 07_baseline.R.)
train_cv  <- preparar_minimo(datos) |> filter(set == "train")
indicador <- function(ids, col) outliers[[col]][match(ids, outliers$ID)]

# 1. Eliminar: entrenar sin los viajes marcados por un método
rf_sin <- function(col) {
  function(entreno, nuevos) {
    rf_baseline(entreno[!(indicador(entreno$ID, col) %in% TRUE), ], nuevos)
  }
}
# 2. Ponderar: pesos de Huber en el muestreo de cada árbol
rf_huber <- function(entreno, nuevos) {
  vars <- predictores(entreno)
  m <- ranger::ranger(x = entreno[vars], y = entreno$GASTOFI_TOTAL, num.trees = 500,
                      respect.unordered.factors = "order", seed = SEMILLA,
                      num.threads = HILOS, verbose = FALSE,
                      case.weights = indicador(entreno$ID, "peso_huber"))
  predict(m, nuevos[vars], num.threads = HILOS)$predictions
}
# 3. Estimación robusta: recortar el gasto al límite extremo de Tukey (winsorizar)
rf_winsor <- function(entreno, nuevos) {
  lim <- quantile(entreno$GASTOFI_TOTAL, 0.75) + 3 * IQR(entreno$GASTOFI_TOTAL)
  entreno$GASTOFI_TOTAL <- pmin(entreno$GASTOFI_TOTAL, lim)
  rf_baseline(entreno, nuevos)
}
# 3. Estimación robusta: modelar el gasto POR NOCHE y multiplicar al predecir
rf_por_noche <- function(entreno, nuevos) {
  entreno$GASTOFI_TOTAL <- entreno$GASTOFI_TOTAL / entreno$NPERNOC
  rf_baseline(entreno, nuevos) * nuevos$NPERNOC
}

cv_opciones <- list(
  evaluar_cv(train_cv, rf_baseline,                 "Mantener todo (referencia)"),
  evaluar_cv(train_cv, rf_sin("out_gasto_extremo"), "Eliminar: gastos extremos (Tukey)"),
  evaluar_cv(train_cv, rf_sin("out_residuo"),       "Eliminar: residuo |r| > 3"),
  evaluar_cv(train_cv, rf_sin("out_iforest"),       "Eliminar: 1 % Isolation Forest"),
  evaluar_cv(train_cv, rf_huber,                    "Ponderar: pesos de Huber"),
  evaluar_cv(train_cv, rf_winsor,                   "Robusta: gasto winsorizado"),
  evaluar_cv(train_cv, rf_por_noche,                "Robusta: gasto por noche")
)
opciones <- tibble(
  opcion   = map_chr(cv_opciones, "nombre"),
  rmse_cv  = map_dbl(cv_opciones, "rmse"),
  sd_folds = map_dbl(cv_opciones, "rmse_sd")
) |>
  mutate(diferencia = rmse_cv - rmse_cv[1])
opciones
# Ninguna opción mejora la referencia. Eliminar o recortar los gastos extremos
# empeora mucho el modelo: deja de ver viajes caros reales y, como el test
# también los tiene, los predice muy por debajo. Los pesos de Huber quedan dentro
# del ruido entre folds. Decisión: mantener todos los viajes tal cual.

# 8. Guardar ------------------------------------------------------------------
saveRDS(datos, here("data", "processed", "03_datos.rds"))  # sin cambios
saveRDS(outliers, here("data", "processed", "03_outliers.rds"))

# Resultados para el informe (reports/secciones/04_outliers.Rmd)
saveRDS(
  list(
    univariante      = tabla_univariante,
    noches_por_tipo  = noches_por_tipo,
    estancias_largas = estancias_largas,
    gasto_noche      = quantile(train$GASTOFI_TOTAL / train$NPERNOC, c(0, 0.5, 1)),
    rosner           = rosner$all.stats,
    mahal            = list(n = sum(d_mahal > corte_mahal), corte = corte_mahal,
                            perfil = datos |> filter(d_mahal > corte_mahal) |>
                              count(MH, MIEMV_15MAS, MIEMV_15MENOS, sort = TRUE)),
    iforest          = list(cuantiles = quantile(pred_iso$anomaly_score, c(0, 0.5, 0.99, 1)),
                            n_top = nrow(top_iso),
                            pct_extranjero = mean(top_iso$PAISDEST != "España"),
                            pct_paquete = mean(top_iso$PAQUETE %in% "Sí"),
                            pct_trabajo = mean(top_iso$TIPOVIAJ %in% c("Desplazamiento al centro de trabajo", "Trabajo")),
                            gasto_medio_top = mean(top_iso$GASTOFI_TOTAL, na.rm = TRUE)),
    residuos         = list(r2 = summary(modelo_res)$r.squared,
                            n_r3 = sum(abs(residuos) > 3), n_cook1 = sum(cook > 1),
                            extremos = residuos_extremos,
                            peso_min = min(pmin(1, 3 / abs(residuos)))),
    decision         = decision,
    opciones         = opciones
  ),
  here("data", "processed", "03_resultados.rds")
)
