# ==============================================================================
# 06_validacion.R - Folds fijos de validación cruzada
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/02_datos.rds
# Salida:  data/processed/folds.rds  (ID -> fold, solo filas de train)
#
# Por qué: el test no tiene el gasto, así que para saber cómo predice un modelo
# viajes que no ha visto se simula el test con train (validación cruzada,
# "honest estimates of the prediction error" en la clase 3). Los folds se crean
# UNA vez y los usa todo el equipo: así las diferencias de RMSE entre dos
# decisiones se deben a la decisión y no al azar del reparto.
#
# Solo depende de 02_datos.rds (necesita grupo_dup), por eso se puede ejecutar
# antes que 03, 04 y 05.
# ==============================================================================

source(here::here("src", "00_funciones.R"))

datos <- readRDS(here("data", "processed", "02_datos.rds"))
train <- datos |> filter(set == "train")

K <- 5

# 1. Folds por grupos --------------------------------------------------------------
# Hay viajes repetidos (mismos predictores y casi siempre mismo gasto). Si una
# copia cae en entrenamiento y otra en validación, el modelo "acierta" porque
# ya ha visto ese viaje y el RMSE sale demasiado optimista. Por eso se reparten
# GRUPOS (grupo_dup) y no filas: todas las copias de un viaje van al mismo fold.
set.seed(SEMILLA)
grupos <- train |>
  distinct(grupo_dup) |>
  mutate(fold = sample(rep(1:K, length.out = n())))

folds <- train |>
  select(ID, grupo_dup) |>
  left_join(grupos, by = "grupo_dup") |>
  select(ID, fold)

# 2. Comprobaciones --------------------------------------------------------------
# a) Ningún grupo de duplicados queda repartido entre varios folds.
train |>
  left_join(folds, by = "ID") |>
  group_by(grupo_dup) |>
  summarise(n_folds = n_distinct(fold)) |>
  count(n_folds)  # debe salir solo n_folds = 1

# b) Folds de tamaño parecido y con una distribución del gasto parecida.
train |>
  left_join(folds, by = "ID") |>
  group_by(fold) |>
  summarise(n = n(), media = mean(GASTOFI_TOTAL),
            mediana = median(GASTOFI_TOTAL), p95 = quantile(GASTOFI_TOTAL, 0.95),
            maximo = max(GASTOFI_TOTAL))

# 3. Guardar ---------------------------------------------------------------------
saveRDS(folds, here("data", "processed", "folds.rds"))
