# ==============================================================================
# 01_carga.R - Carga de los datos y diagnóstico inicial
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/raw/train.csv, data/raw/test.csv
# Salida:  data/processed/01_datos.rds (train + test juntos, columna `set`)
#
# Sigue el lab "Advanced Preprocessing" (apartado 2, diagnóstico con dlookr) y
# 01_automaticEDA.R (skimr, inspectdf). Este script NO modifica los datos:
# solo los carga, los junta y describe los problemas que se tratarán en
# 02_limpieza.R, 03_outliers.R y 04_missings.R.
# ==============================================================================

library(tidyverse)
library(here)
library(dlookr)
library(skimr)
library(inspectdf)
library(psych)

# 1. Carga ---------------------------------------------------------------------
# Las celdas vacías se leen como NA. Los textos "No sabe", "No contesta" y
# "No procede" se dejan tal cual: decidir qué hacer con ellos es parte de la
# limpieza, no de la carga.
train <- read_csv(here("data", "raw", "train.csv"), na = c("", "NA"),
                  show_col_types = FALSE)
test  <- read_csv(here("data", "raw", "test.csv"),  na = c("", "NA"),
                  show_col_types = FALSE)

# Comprobaciones básicas: test tiene las mismas columnas que train menos el
# target, y los ID son únicos.
stopifnot(
  setequal(setdiff(names(train), "GASTOFI_TOTAL"), names(test)),
  !anyDuplicated(c(train$ID, test$ID))
)

# Juntamos train y test para diagnosticar y preprocesar igual los dos.
# En las filas de test, GASTOFI_TOTAL queda como NA.
datos <- bind_rows(train = train, test = test, .id = "set") |>
  relocate(set, ID)

dim(train)  # 6034 x 94
dim(test)   # 1509 x 93

predictores <- setdiff(names(test), "ID")

# 2. Diagnóstico general (dlookr) ----------------------------------------------
# Tipo, % de NA y número de valores distintos de cada variable.
diagnostico <- diagnose(datos |> select(-set, -ID, -GASTOFI_TOTAL))
diagnostico |> arrange(desc(missing_percent)) |> print(n = Inf)

# Variables constantes: no aportan información (varianza nula).
# MES y ANYO valen siempre "Agosto" y 2025 -> la partición train/test NO es
# temporal, es aleatoria, y se puede usar validación cruzada normal.
diagnostico |> filter(unique_count == 1) |> select(variables, unique_count)

# 3. Tipos de variable ---------------------------------------------------------
# readr lee como numéricas las columnas que solo contienen números, pero no
# todas son cantidades:
#   - MH: no aparece en la documentación de Kaggle; valores 1-11 y no coincide
#     con MIEMV en ~30% de las filas. Hay que averiguar qué es.
#   - GRADO_SATISF: escala 0-10, ordinal.
# Y al revés: CCAA_RESIDENCIA son códigos "01"-"19" (comunidad autónoma sin
# etiqueta). readr la lee como texto por los ceros iniciales, que es lo
# correcto porque es categórica.
# NPERNOC llega a 174 noches: candidato a outlier (03_outliers.R).
datos |> select(where(is.numeric), -GASTOFI_TOTAL) |> diagnose_numeric()

# Variables categóricas: número de categorías de cada una.
diagnostico |>
  filter(types == "character") |>
  arrange(desc(unique_count)) |>
  select(variables, unique_count, missing_percent) |>
  print(n = Inf)

# Resumen tipo skimr, separado por tipo de variable (como en el lab).
skim(datos |> select(-ID)) |> yank("numeric")
skim(datos |> select(-ID)) |> yank("character")

# 4. Duplicados ----------------------------------------------------------------
# El lab pide eliminar observaciones duplicadas, pero aquí hay que pensarlo:
# pueden ser viajes repetidos de la misma persona (mismo perfil y mismo gasto),
# y test también contiene filas idénticas a otras de train.
# La decisión se toma en 02_limpieza.R.
overview(train |> select(-ID))  # fila "duplicate observation"

dup_train <- duplicated(train[predictores])
sum(dup_train)  # filas de train que repiten los predictores de otra anterior

clave_train <- do.call(paste, c(train[predictores], sep = "|"))
clave_test  <- do.call(paste, c(test[predictores],  sep = "|"))
sum(clave_test %in% clave_train)  # filas de test idénticas a alguna de train

# 5. Valores perdidos: NA estructurales vs NA reales -----------------------------
# Muchos NA no son "falta de respuesta" sino preguntas que no aplican
# (missing estructural, como en el informe técnico de la clase 3). Ejemplos:
datos |> count(PAQUETE, na_PAQ_ALOJA = is.na(PAQ_ALOJA))  # solo si PAQUETE = Sí
datos |> count(hotel = ALOJAPRIN == "Hotel o apartahotel",
               na_NESTR = is.na(NESTR_PPAL))              # solo si es hotel
datos |> count(RELAECON, na_SITPROF = is.na(SITPROF))    # solo si Ocupado

# En cambio, hay un bloque de 134 filas con NA a la vez en VIAJA_*, PAQUETE,
# GASTO_PAQ y ACTI_*: eso parece falta de respuesta real (imputable).
datos |> count(na_VIAJA = is.na(VIAJA_SOLO), na_PAQUETE = is.na(PAQUETE),
               na_ACTI = is.na(ACTI_GOLF))

# 6. Códigos de valor perdido que no son NA -----------------------------------
# Primer paso del temario: "estandarizar los códigos de missing".
codigos_falta <- c("No sabe", "No contesta", "No procede")

datos |>
  select(all_of(predictores)) |>
  select(where(is.character)) |>
  pivot_longer(everything(), names_to = "variable", values_to = "valor") |>
  filter(valor %in% codigos_falta) |>
  count(variable, valor) |>
  arrange(desc(n))

# 7. Categorías poco frecuentes (< 1 %) ----------------------------------------
# Candidatas a agruparse en la fase de feature engineering.
datos |>
  select(all_of(predictores)) |>
  select(where(is.character)) |>
  pivot_longer(everything(), names_to = "variable", values_to = "valor") |>
  filter(!is.na(valor)) |>
  count(variable, valor) |>
  group_by(variable) |>
  mutate(pct = 100 * n / sum(n)) |>
  filter(pct < 1) |>
  arrange(variable, pct) |>
  print(n = 50)

# 8. Comparación train vs test (inspectdf) -------------------------------------
# Si alguna variable se distribuyera muy distinto en train y en test, el
# modelo generalizaría peor. jsd = divergencia de Jensen-Shannon (0 = igual).
comp_cat <- inspect_cat(train |> select(all_of(predictores)),
                        test  |> select(all_of(predictores)))
comp_cat |> arrange(desc(jsd)) |> select(col_name, jsd, pval) |> print(n = 15)
show_plot(comp_cat)

comp_num <- inspect_num(train |> select(all_of(predictores)),
                        test  |> select(all_of(predictores)))
comp_num |> select(col_name, jsd, pval)

# 9. Variable objetivo: GASTOFI_TOTAL ------------------------------------------
psych::describe(train$GASTOFI_TOTAL)  # dlookr también tiene describe()
quantile(train$GASTOFI_TOTAL, c(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999))

# Muy asimétrica a la derecha (media > mediana, cola larga hasta ~6000 euros).
# El logaritmo la vuelve casi simétrica. Como la métrica es RMSE en euros,
# modelar log(gasto) es una decisión a validar en la fase de modelos.
train |>
  transmute(`Gasto (euros)` = GASTOFI_TOTAL,
            `log(Gasto)` = log(GASTOFI_TOTAL)) |>
  pivot_longer(everything(), names_to = "escala", values_to = "valor") |>
  ggplot(aes(valor)) +
  geom_histogram(bins = 50, fill = "steelblue", colour = "white") +
  facet_wrap(~ escala, scales = "free") +
  labs(title = "Distribución de GASTOFI_TOTAL", x = NULL, y = "Frecuencia") +
  theme_minimal()

# 10. Guardar ------------------------------------------------------------------
saveRDS(datos, here("data", "processed", "01_datos.rds"))
