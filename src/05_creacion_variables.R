# 05_features.R ------------------------------------------------------------
# ETR Travel Spending Prediction - Grupo 4
# Creacion de variables predictoras (train y test)
# No se utiliza GASTOFI_TOTAL ni se eliminan observaciones.

library(tidyverse)
library(here)

# 1. Carga ---------------------------------------------------------------
# Ajustar solo esta ruta cuando se confirme el fichero final de missings.
ruta_entrada <- here('data', 'processed', '04_datos.rds')
ruta_salida  <- here('data', 'processed', '05_datos.rds')

if (!file.exists(ruta_entrada)) {
  stop('No existe 04_datos.rds. Revisar la salida de 04_missings.R antes de continuar.')
}

datos <- readRDS(ruta_entrada)
if (!is.data.frame(datos)) stop('El archivo de entrada debe contener un data.frame/tibble.')

requeridas <- c('NPERNOC', 'MIEMV', 'MIEMV_15MENOS',
                'CCAADEST', 'CCAA_RESIDENCIA')
faltantes <- setdiff(requeridas, names(datos))
if (length(faltantes)) stop('Faltan columnas: ', paste(faltantes, collapse = ', '))

# 2. Funciones auxiliares ------------------------------------------------
# Devuelve NA cuando no hay ninguna respuesta observada en el bloque.
#Cuenta cuantas respuestas afirmativas tiene cada observacion dentro del conjunto 
#de variables
contar_si <- function(df) {
  if (ncol(df) == 0L) return(rep(NA_integer_, nrow(df)))
  si <- as.data.frame(lapply(df, function(z) {
    valor <- trimws(tolower(as.character(z)))
    ifelse(is.na(valor), NA, valor %in% c('sí', 'si'))
  }))
#Contar las respuestas observadas, es decir, contamos cuantas actividades tiene 
#una respuesta conocida, no cuantas actividades se han realizado
  n_observados <- rowSums(!is.na(si))
  n_si <- rowSums(si, na.rm = TRUE)
  as.integer(ifelse(n_observados == 0L, NA, n_si))
}

# 3. Creacion de variables -----------------------------------------------
vars_actividades <- grep('^ACTI_', names(datos), value = TRUE)
vars_gasto <- grep('^GASTO_', names(datos), value = TRUE)

# Excluir cualquier variable que represente un importe o una
# reconstruccion del gasto total. Revisar manualmente vars_gasto.
# Queremos revisar estas columnas porque pueden contener informacion que permite
# reconstruir el gasto total sin estar autorizada como predictora.
print(vars_gasto)

n_actividades <- contar_si(datos[vars_actividades])
# La variable se calcula solo si los indicadores GASTO_* son admisibles.
# Desactivada por defecto hasta verificar las reglas de la competicion.
incluir_partidas_gasto <- FALSE

if (incluir_partidas_gasto) {
  if (!length(vars_gasto)) stop('No se encontraron indicadores GASTO_*.')
  n_partidas <- contar_si(datos[vars_gasto])
}

normalizar_ccaa <- function(x) {
  x <- trimws(tolower(as.character(x)))
  x[x == ""] <- NA_character_
  x
}

datos_features <- datos |>
  mutate(
    LOG_NPERNOC = if_else(!is.na(NPERNOC) & NPERNOC > 0,
                           log(pmax(NPERNOC, 1)), NA_real_),
    TRAMO_NOCHES = case_when(
      is.na(NPERNOC) ~ NA_character_,
      NPERNOC <= 3 ~ '1-3 noches',
      NPERNOC <= 7 ~ '4-7 noches',
      NPERNOC <= 14 ~ '8-14 noches',
      TRUE ~ '15 o mas noches'
    ),
    TRAMO_NOCHES = case_when(
      is.na(NPERNOC) ~ NA_character_,
      NPERNOC <= 0 ~ NA_character_,
      NPERNOC <= 3 ~ '1-3 noches',
      NPERNOC <= 7 ~ '4-7 noches',
      NPERNOC <= 14 ~ '8-14 noches',
      TRUE ~ '15 o mas noches'
    ),,
    N_ACTIVIDADES = n_actividades,
    MISMA_CCAA = case_when(
      is.na(CCAADEST) | is.na(CCAA_RESIDENCIA) ~ NA_character_,
      normalizar_ccaa(CCAADEST) == normalizar_ccaa(CCAA_RESIDENCIA) ~ 'Si',
      TRUE ~ 'No'
    ),,
    MISMA_CCAA = factor(MISMA_CCAA, levels = c('No', 'Si')),
    VIAJA_CON_MENORES = case_when(
      is.na(MIEMV_15MENOS) ~ NA_character_,
      MIEMV_15MENOS > 0 ~ 'Si',
      TRUE ~ 'No'
    ),
    VIAJA_CON_MENORES = factor(VIAJA_CON_MENORES, levels = c('No', 'Si')),
    PROP_MENORES = if_else(!is.na(MIEMV) & MIEMV > 0,
                           MIEMV_15MENOS / pmax(MIEMV, 1), NA_real_)
  )

if (incluir_partidas_gasto) {
  datos_features <- datos_features |>
    mutate(N_PARTIDAS_GASTO = n_partidas)
}

# ALOJAMIENTO_PAGO queda pendiente de definir a partir de los niveles
# exactos de ALOJAPRIN: no se infiere automaticamente por texto.

# 4. Comprobaciones ------------------------------------------------------
stopifnot(nrow(datos_features) == nrow(datos))
stopifnot(identical(names(datos), head(names(datos_features), ncol(datos))))
stopifnot(isTRUE(all.equal(as.data.frame(datos_features[names(datos)]),
                           as.data.frame(datos), check.attributes = FALSE)))

nuevas <- setdiff(names(datos_features), names(datos))
cat('\nVariables creadas:\n')
print(nuevas)
cat('\nNA por variable nueva:\n')
print(colSums(is.na(datos_features[nuevas])))
cat('\nDimensiones: ', nrow(datos_features), ' filas y ',
    ncol(datos_features), ' columnas\n', sep = '')

#-------------------------------------------------------------------------
#NUEVAS VARIABLES CREADAS:
#LOG_NPERNOC --> Logaritmo natural del número de noches del viaje. Permite 
#representar relaciones no lineales entre duración y gasto.

#TRAMO_NOCHES --> Clasifica los viajes según su duración: 1–3, 4–7, 8–14 y 15 
#o más noches.

#N_ACTIVIDADES --> Cuenta cuántas actividades diferentes se han realizado 
#durante el viaje, según las respuestas afirmativas.

#MISMA_CCAA --> Indica si el destino del viaje coincide con la comunidad 
#autónoma de residencia.

#VIAJA_CON_MENORES --> Indica si entre los miembros del hogar que viajan hay 
#algún menor de 15 años.

#PROP_MENORES --> Calcula qué proporción de los miembros del hogar que viajan 
#son menores de 15 años.

# 5. Guardado ------------------------------------------------------------
# Se crea un archivo nuevo; no se sobrescribe la salida de missings.
saveRDS(datos_features, ruta_salida)
cat('Guardado en: ', ruta_salida, '\n', sep = '')
