# ==============================================================================
# 02_limpieza.R - Limpieza de los datos
# Proyecto: ETR Travel Spending Prediction (Grupo 4)
#
# Entrada: data/processed/01_datos.rds
# Salida:  data/processed/02_datos.rds
#
# Pasos (lab "Advanced Preprocessing", apartados 2 y 7, e informe técnico de la
# clase 3, fases V y VI):
#   1. Eliminar variables constantes.
#   2. Normalización terminológica (erratas y espacios).
#   3. Recodificar CCAA_RESIDENCIA (códigos INE -> nombres).
#   4. Códigos de valor perdido: "No procede" -> "No aplica".
#   5. NA estructurales -> categoría "No aplica".
#   6. Tipos: texto -> factor, con orden lógico en las ordinales.
#   7. Reglas de negocio (paquete validate).
#   8. Eliminar copias exactas (variables que se deducen por completo de otra).
#   9. Duplicados: se mantienen y se identifican para la validación cruzada.
#
# Criterio para eliminar variables: si para decidirlo NO hace falta un modelo
# (constantes, copias exactas), se hace aquí; si hace falta comparar con
# validación cruzada (agrupar categorías, quitar variables parecidas pero no
# idénticas), se hace en 05_features.R.
#
# Lo que queda como NA después de este script son valores perdidos REALES,
# que se imputarán en 04_missings.R.
# ==============================================================================

library(tidyverse)
library(here)
library(validate)

datos <- readRDS(here("data", "processed", "01_datos.rds"))
na_antes <- colSums(is.na(datos))

# 1. Variables constantes ------------------------------------------------------
# MES y ANYO valen siempre "Agosto" y 2025: varianza nula (lab, apartado 5.1.1).
datos <- datos |> select(-MES, -ANYO)

# 2. Normalización terminológica -----------------------------------------------
# Erratas en las etiquetas y espacios dobles. Corregirlo evita categorías
# "fantasma" (caso Hipparcos del informe técnico).
erratas <- c(
  "presencialemnte|presencialemente" = "presencialmente",
  "travñes"                          = "través",
  "Autubús"                          = "Autobús"
)
datos <- datos |>
  mutate(across(where(is.character),
                \(x) x |> str_squish() |> str_replace_all(erratas)))

# 3. CCAA_RESIDENCIA: códigos INE -> nombres ------------------------------------
# Los códigos "01"-"19" siguen la lista oficial de comunidades autónomas del INE
# (información pública; la regla 7 permite datos externos para enriquecer los
# predictores). Usamos los mismos nombres que CCAADEST para poder comparar
# origen y destino en la fase de feature engineering.
# Comprobación (tabla de abajo): en 14 de las 19 comunidades el destino más
# frecuente de sus residentes es la propia comunidad, y las 5 excepciones son
# lógicas (Madrid y País Vasco -> Castilla y León; Extremadura, Ceuta y
# Melilla -> Andalucía). Con otro orden de códigos esto no pasaría.
ccaa_ine <- c(
  "01" = "Andalucía",               "02" = "Aragón",
  "03" = "Asturias, Principado de", "04" = "Balears, Illes",
  "05" = "Canarias",                "06" = "Cantabria",
  "07" = "Castilla y León",         "08" = "Castilla - La Mancha",
  "09" = "Cataluña",                "10" = "Comunitat Valenciana",
  "11" = "Extremadura",             "12" = "Galicia",
  "13" = "Madrid, Comunidad de",    "14" = "Murcia, Región de",
  "15" = "Navarra, Comunidad Foral de", "16" = "País Vasco",
  "17" = "Rioja, La",               "18" = "Ceuta",
  "19" = "Melilla"
)
datos <- datos |> mutate(CCAA_RESIDENCIA = unname(ccaa_ine[CCAA_RESIDENCIA]))
stopifnot(!anyNA(datos$CCAA_RESIDENCIA))

comprobacion_ccaa <- datos |>
  count(CCAA_RESIDENCIA, CCAADEST) |>
  slice_max(n, n = 1, by = CCAA_RESIDENCIA) |>
  mutate(coincide = CCAA_RESIDENCIA == CCAADEST)
comprobacion_ccaa

# 4. Códigos de valor perdido que no son NA ------------------------------------
# - "No procede" (ANT_TRANSP, ANT_ALOJA, ANT_PAQ): la pregunta no aplica ->
#   se une a la categoría "No aplica" del paso 5.
# - "No sabe" y "No contesta" se mantienen como categorías propias: no saber si
#   el vuelo era low cost también es información. INGR_HOG = "No contesta" es
#   el ejemplo típico de MNAR del temario (los ingresos altos tienden a no
#   declararse), así que NO se imputa.
datos <- datos |>
  mutate(across(where(is.character), \(x) if_else(x == "No procede", "No aplica", x)))

# 5. NA estructurales -> "No aplica" --------------------------------------------
# Muchas preguntas de la encuesta solo se hacen en ciertos viajes. Ese NA no es
# falta de respuesta: es un NA estructural (informe técnico, fase VI) y no se
# imputa. Cada regla se ha comprobado en 01_carga.R: la variable es NA en el
# 100 % de los viajes que cumplen la condición.
# Si la condición es NA (p. ej. no se sabe si hubo paquete), el valor se deja
# como NA: ese sí es un valor perdido real.
no_aplica <- function(x, no_se_pregunta) {
  if_else(is.na(x) & no_se_pregunta, "No aplica", x)
}

datos <- datos |>
  mutate(
    # Desplazamientos al centro de trabajo (134 viajes): no se les pregunta con
    # quién viajan, ni por el paquete, ni por la antelación/reserva. Detectado
    # en el diagnóstico de 04_missings.R: el "bloque de 134 viajes sin
    # respuesta" coincide exactamente con estos viajes.
    desplazamiento = str_detect(MOTIV, "^Desplazamiento al centro"),
    # Menores de 16 años (37 personas, todas de 15): no se les pregunta por
    # estudios, actividad económica ni situación profesional.
    menor = EDAD < 16,
    sin_paquete = PAQUETE %in% c("No", "No sabe") | desplazamiento,
    coche_propio = TRANSPRIN == "Automóvil u otros vehículos particulares propios o cedidos",
    no_mercado = ALOJAPRIN %in% c(
      "Vivienda en propiedad",
      "Viviendas de familiares, amigos o empresa cedidas gratuitamente",
      "Otros alojamientos no de mercado",
      "Viviendas de uso compartido (multipropiedad)",
      "Crucero"
    ),
    negocio = str_detect(MOTIV, "^(Congresos|Desplazamiento al centro|Otros motivos profesionales)"),
    sin_valoracion = str_detect(MOTIV, paste0(
      "^(Visitas a familiares|Tratamiento de salud|Desplazamiento al centro|",
      "Otros motivos personales|Otros motivos de educación)"
    )),
    sin_actividades = str_detect(MOTIV, "^(Desplazamiento al centro|Tratamiento de salud)"),

    # Acompañantes y paquete: no se preguntan en desplazamientos al trabajo
    across(c(starts_with("VIAJA_"), PAQUETE, GASTO_PAQ),
           \(x) no_aplica(x, desplazamiento)),

    # Paquete turístico: solo si PAQUETE = "Sí"
    PPAL_TRANSP_PAQ = no_aplica(PPAL_TRANSP_PAQ, sin_paquete | PAQ_TRANSP %in% "No"),
    PPAL_ALOJA_PAQ  = no_aplica(PPAL_ALOJA_PAQ,  sin_paquete | PAQ_ALOJA %in% "No"),
    across(c(PAQ_TRANSP, PAQ_ALOJA, PAQ_COMBEB, PAQ_ACT, ANT_PAQ, RESERV_PAQ),
           \(x) no_aplica(x, sin_paquete)),

    # Transporte: LOW_COST solo en avión, AVE solo en tren; la antelación y la
    # reserva del transporte no se preguntan con coche propio, si el
    # transporte va incluido en el paquete ni en desplazamientos al trabajo.
    LOW_COST = no_aplica(LOW_COST, TRANSPRIN != "Transporte aéreo"),
    AVE      = no_aplica(AVE,      TRANSPRIN != "Tren"),
    across(c(ANT_TRANSP, RESERV_TRANSP),
           \(x) no_aplica(x, coche_propio | PAQ_TRANSP %in% "Sí" | desplazamiento)),

    # Alojamiento: estrellas solo en hoteles; antelación y reserva solo en
    # alojamiento de mercado no incluido en un paquete (y no en desplazamientos
    # al trabajo).
    NESTR_PPAL = no_aplica(NESTR_PPAL, ALOJAPRIN != "Hotel o apartahotel"),
    across(c(ANT_ALOJA, RESERV_ALOJA),
           \(x) no_aplica(x, no_mercado | PAQ_ALOJA %in% "Sí" | desplazamiento)),

    # Quién paga: solo en viajes de trabajo (y el alojamiento, si es de mercado)
    across(c(PAGO_TRANS, PAGO_MANUT), \(x) no_aplica(x, !negocio)),
    PAGO_ALOJA = no_aplica(PAGO_ALOJA, !negocio | no_mercado),

    # Estudios y actividad: no se preguntan a menores de 16 años.
    # Situación profesional: solo si la persona está ocupada.
    across(c(NIVELEST, RELAECON), \(x) no_aplica(x, menor)),
    SITPROF = no_aplica(SITPROF, RELAECON != "Ocupado" | menor),

    # Valoración del destino y actividades: no se preguntan en ciertos motivos
    FIDELIDAD_DEST = no_aplica(FIDELIDAD_DEST, sin_valoracion),
    across(starts_with("ACTI_"), \(x) no_aplica(x, sin_actividades)),

    # GRADO_SATISF es numérica (0-10) y no admite la categoría "No aplica".
    # Se deja el NA y se añade un indicador; en 04_missings.R solo se imputan
    # los NA de los viajes en los que la pregunta sí aplica.
    GRADO_SATISF_APLICA = if_else(sin_valoracion, "No", "Sí")
  ) |>
  select(-desplazamiento, -menor, -sin_paquete, -coche_propio, -no_mercado,
         -negocio, -sin_valoracion, -sin_actividades)

# 6. Tipos de variable -----------------------------------------------------------
# Texto -> factor. En las ordinales fijamos el orden lógico de las categorías
# (útil para tablas, gráficos y para crear versiones numéricas más adelante).
# Las categorías "No sabe", "No contesta" y "No aplica" van al final.
factor_con_orden <- function(x, niveles) {
  stopifnot(all(na.omit(x) %in% niveles))  # ninguna categoría se pierde
  factor(x, levels = niveles)
}

antelacion <- c("En el mismo día", "de 2 a 7 días", "de 8 a 15 días",
                "de 16 a 30 días", "de 31 a 90 días", "Más de 3 meses",
                "No aplica")

datos <- datos |>
  mutate(
    across(c(ANT_TRANSP, ANT_ALOJA, ANT_PAQ), \(x) factor_con_orden(x, antelacion)),
    NIVELEST = factor_con_orden(NIVELEST, c(
      "Educación primaria o inferior", "Educación secundaria, primera etapa",
      "Educación secundaria, segunda etapa", "Educación superior", "No aplica")),
    INGR_HOG = factor_con_orden(INGR_HOG, c(
      "Hasta 999 euros", "De 1000 a 1499 euros", "De 1500 a 2499 euros",
      "De 2500 a 3499 euros", "De 3500 a 4999 euros", "5000 euros o más",
      "No contesta")),
    TAMAMU = factor_con_orden(TAMAMU, c(
      "Menos de 10.000 habitantes", "De 10.000 a 19.999 habitantes",
      "De 20.000 a 49.999 habitantes", "De 50.000 a 99.999 habitantes",
      "100.000 o más habitantes")),
    NESTR_PPAL = factor_con_orden(NESTR_PPAL, c(
      "1 estrella", "2 estrellas", "3 estrellas", "4 estrellas", "5 estrellas",
      "No sabe", "No aplica")),
    # El resto de variables de texto (salvo set e ID) -> factor sin orden
    across(where(is.character) & !c(set, ID), as.factor)
  )

glimpse(datos)

# 7. Reglas de negocio (validate) ------------------------------------------------
# Lab, apartado 7 "Validación y control de calidad". Si alguna regla falla, los
# registros afectados se revisan antes de seguir.
reglas <- validator(
  miembros      = MIEMV == MIEMV_15MAS + MIEMV_15MENOS,
  # MH >= MIEMV siempre: MH parece el tamaño del hogar y MIEMV los miembros
  # del hogar que viajan (la documentación de Kaggle no lo deja claro).
  hogar         = MH >= MIEMV,
  viaja_solo    = if (VIAJA_SOLO == "Sí") MIEMV == 1,
  noches        = NPERNOC >= 1,
  edad          = EDAD >= 15 & EDAD <= 100,
  satisf_rango  = GRADO_SATISF >= 0 & GRADO_SATISF <= 10,
  destino       = (CCAADEST == "Extranjero") == (PAISDEST != "España"),
  # Copias exactas (se eliminan en el paso 8):
  # DESTESP se deduce de PAISDEST
  destesp       = (DESTESP == "Sí") == (PAISDEST == "España"),
  # GASTO_PAQ se deduce de PAQUETE
  gasto_paquete = (GASTO_PAQ == "Sí") == (PAQUETE == "Sí"),
  # PAISNACIO se deduce de NACION ("Española y extranjera" -> Extranjero)
  nacionalidad  = (PAISNACIO == "España") == (NACION == "Sólo española"),
  hotel         = if (ALOJAPRIN == "Hotel o apartahotel") NESTR_PPAL != "No aplica",
  avion         = if (TRANSPRIN == "Transporte aéreo") LOW_COST != "No aplica",
  paquete       = if (PAQUETE == "Sí") PAQ_ALOJA != "No aplica",
  # TIPOVIAJ y MOTIV identifican los mismos desplazamientos al trabajo
  desplazamiento = if (TIPOVIAJ == "Desplazamiento al centro de trabajo") PAQUETE == "No aplica",
  menores       = if (EDAD < 16) NIVELEST == "No aplica"
)

validacion <- confront(datos, reglas)
summary(validacion) |> select(name, items, passes, fails, nNA)

# 8. Copias exactas -----------------------------------------------------------------
# Las reglas destesp, gasto_paquete y nacionalidad se cumplen en el 100 % de los
# viajes: DESTESP, GASTO_PAQ y PAISNACIO se deducen por completo de PAISDEST,
# PAQUETE y NACION. Se elimina siempre la que se deduce de la otra, porque la
# otra tiene más información ("No sabe" en PAQUETE, "Española y extranjera" en
# NACION). Mismo criterio que MES y ANYO en el paso 1: no aportan nada nuevo y no
# hace falta un modelo para saberlo (lab, apartado 5.1, preselección).
# Se guardan aparte para el EDA (sección 2 del informe), que describe todas las
# variables originales.
copias <- c("DESTESP", "GASTO_PAQ", "PAISNACIO")
stopifnot(
  summary(validacion) |>
    filter(name %in% c("destesp", "gasto_paquete", "nacionalidad")) |>
    pull(fails) |>
    sum() == 0
)
saveRDS(datos |> select(ID, all_of(copias)), here("data", "processed", "02_copias.rds"))
datos <- datos |> select(-all_of(copias))

# 9. Duplicados --------------------------------------------------------------------
# Se MANTIENEN: parecen viajes repetidos de la misma persona (mismo perfil y
# mismo gasto) y test contiene filas del mismo tipo, así que forman parte de la
# población que hay que predecir. Eliminarlos cambiaría esa distribución.
# Pero si dos copias caen una en entrenamiento y otra en validación, el RMSE de
# la validación cruzada sale demasiado optimista. Por eso se identifica cada
# grupo de filas idénticas (en los predictores) para hacer CV por grupos.
predictores <- setdiff(names(datos), c("set", "ID", "GASTOFI_TOTAL"))

datos <- datos |>
  mutate(grupo_dup = vctrs::vec_group_id(pick(all_of(predictores))))

datos |>
  count(grupo_dup, name = "filas") |>
  count(filas, name = "grupos")  # grupos de 1, 2, 3... filas idénticas

# 10. Resumen: valores perdidos antes y después --------------------------------
na_despues <- colSums(is.na(datos))
tibble(variable = names(na_antes), na_antes = na_antes) |>
  inner_join(tibble(variable = names(na_despues), na_despues = na_despues),
             by = "variable") |>
  filter(na_antes > 0, variable != "GASTOFI_TOTAL") |>
  mutate(pct_real = round(100 * na_despues / nrow(datos), 2)) |>
  arrange(desc(na_despues)) |>
  print(n = Inf)

# En GRADO_SATISF la mayoría de NA son estructurales; los reales son solo los
# de los viajes en los que la pregunta aplica:
sum(is.na(datos$GRADO_SATISF) & datos$GRADO_SATISF_APLICA == "Sí")  # 147

# 11. Guardar ------------------------------------------------------------------
saveRDS(datos, here("data", "processed", "02_datos.rds"))

# Resultados para el informe (reports/secciones/03_limpieza.Rmd)
saveRDS(
  list(
    validacion = summary(validacion) |> select(name, items, passes, fails, nNA),
    na = tibble(variable = names(na_antes), na_antes = na_antes) |>
      left_join(tibble(variable = names(na_despues), na_despues = na_despues),
                by = "variable"),
    ccaa = comprobacion_ccaa,
    grupos_dup = datos |> count(grupo_dup, name = "filas") |> count(filas, name = "grupos")
  ),
  here("data", "processed", "02_resultados.rds")
)
