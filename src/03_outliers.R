# ==============================================================================
# 03_outliers.R - Detección y tratamiento de valores atípicos
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/02_datos.rds
# Salida:  data/processed/03_datos.rds     (mismos datos: no se modifica ningún valor)
#          data/processed/03_outliers.rds  (indicadores y pesos por ID para la fase
#                                           de modelos)
#
# Basado en la clase 4 (Preprocessing II) y en el lab "Advanced Preprocessing",
# apartado 3 (02_deteccioOutliers.R):
#   1. Variables a revisar y rangos (mínimo / máximo).
#   2. Detección univariante: Tukey (leves y extremos), Hampel, z-score, Rosner.
#   3. Detección multivariante: Mahalanobis + chi-cuadrado e Isolation Forest.
#   4. Outliers del gasto condicionados a las características (residuos).
#   5. Diagnóstico de la causa y decisión de tratamiento.
#
# Definición (Hawkins, clase 4): un outlier es una observación tan distinta del
# resto que hace sospechar que la ha generado otro mecanismo. Antes de tratar un
# outlier hay que saber POR QUÉ lo es (informe técnico, fase IV): un error se
# corrige o se pasa a NA; un suceso raro pero real se mantiene y se documenta.
# ==============================================================================

library(tidyverse)
library(here)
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

# 3.1 Distancia de Mahalanobis con umbral chi-cuadrado(0,99; p) (clase 4).
# NPERNOC en logaritmo, porque la distancia supone datos aproximadamente
# normales. MIEMV no entra: es la suma de MIEMV_15MAS y MIEMV_15MENOS, y con
# las tres la matriz de covarianzas no se puede invertir.
X_num <- datos |>
  transmute(log_NPERNOC = log(NPERNOC), EDAD, MH, MIEMV_15MAS, MIEMV_15MENOS) |>
  as.matrix()
d_mahal <- mahalanobis(X_num, colMeans(X_num), cov(X_num))
corte_mahal <- qchisq(0.99, df = ncol(X_num))
sum(d_mahal > corte_mahal)  # 178 viajes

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
# menos cortes. Se aplica a train + test SIN el gasto (no hay fuga de
# información). Para poder ajustarlo, los NA se marcan provisionalmente como
# "Desconocido" (factores) o -1 (GRADO_SATISF); solo para este análisis.
X_iso <- datos |>
  select(-set, -ID, -GASTOFI_TOTAL, -grupo_dup) |>
  mutate(across(where(\(x) is.factor(x) && anyNA(x)),
                \(x) fct_na_value_to_level(x, "Desconocido")),
         GRADO_SATISF = replace_na(GRADO_SATISF, -1))

iso <- isolationForest$new(sample_size = 256, num_trees = 500, seed = 2026)
# ranger avisa de que no puede *mostrar* los cortes de los factores con más de
# 31 niveles (PROVDEST). Es solo un aviso de visualización: no afecta al cálculo.
suppressWarnings(iso$fit(X_iso))
pred_iso <- iso$predict(X_iso)

# Puntuación de anomalía entre 0 y 1: por encima de ~0,7 sería una anomalía
# clara. Aquí el máximo es ~0,65, así que no hay viajes claramente anómalos.
quantile(pred_iso$anomaly_score, c(0, 0.5, 0.9, 0.99, 1))
corte_iso <- quantile(pred_iso$anomaly_score, 0.99)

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
  "Tukey extremo: gasto",          sum(train$GASTOFI_TOTAL > quantile(train$GASTOFI_TOTAL, 0.75) + 3 * IQR(train$GASTOFI_TOTAL)), "Viajes largos al extranjero, avión, hotel",      "Mantener (ver opciones)",
  "Rosner: log(gasto)",            sum(rosner$all.stats$Outlier), "-",                         "-",
  "Mahalanobis",                   sum(d_mahal > corte_mahal), "Hogares numerosos que viajan juntos",       "Mantener",
  "Isolation Forest (1 %)",        nrow(top_iso), "Perfiles poco frecuentes",                   "Mantener",
  "Residuo |r| > 3",               sum(abs(residuos) > 3), "Gastos inusuales pero posibles",            "Mantener (ver opciones)"
)
decision

# Conclusión: NO se ha encontrado ningún error. Todos los outliers son sucesos
# raros pero reales, así que NO se modifica ni se elimina ningún valor.
#
# Opciones de la clase 4 para el GASTO, que se compararán con validación
# cruzada en la fase de modelos (porque el RMSE castiga mucho fallar en los
# viajes caros, y test también los tiene):
#   1. Eliminar   -> quitar de TRAIN los gastos extremos (out_gasto_extremo).
#                    Las filas de test no se eliminan nunca.
#   2. Ponderar   -> pesos de Huber: peso = min(1, 3 / |residuo|). Los viajes
#                    con residuo |r| <= 3 pesan 1 y el resto, menos (mínimo 0,58).
#   3. Robusta    -> modelar log(gasto) o usar una pérdida robusta (Huber).
#   4. Como NA    -> no aplica: no hay errores.

# 6. Guardar ------------------------------------------------------------------
# Los indicadores se guardan APARTE, por ID. Los que usan el gasto
# (out_gasto_extremo, out_residuo, peso_huber) NO pueden usarse como
# predictores: sería fuga de información. Solo sirven para filtrar o ponderar
# el entrenamiento en la fase de modelos.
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
outliers$out_residuo[outliers$set == "train"] <- abs(residuos) > 3
outliers$peso_huber[outliers$set == "train"] <- pmin(1, 3 / abs(residuos))
outliers <- outliers |> select(-set, -GASTOFI_TOTAL)

outliers |> summarise(across(where(is.logical), \(x) sum(x, na.rm = TRUE)),
                      peso_min = min(peso_huber))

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
    decision         = decision
  ),
  here("data", "processed", "03_resultados.rds")
)
