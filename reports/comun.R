# ==============================================================================
# reports/comun.R - Configuración común del informe
#
# La cargan informe.Rmd y CADA sección de reports/secciones/ al empezar, para
# que una sección se pueda compilar sola (botón Knit) mientras se escribe, y
# también dentro del informe completo.
#
# Antes de compilar hay que haber ejecutado los scripts de src/ (generan los
# ficheros de data/processed/ que leen las secciones).
# ==============================================================================

# El código está en src/; el informe solo muestra resultados.
knitr::opts_chunk$set(echo = FALSE, message = FALSE, warning = FALSE,
                      fig.align = "center", out.width = "85%")
options(knitr.kable.NA = "—")

library(tidyverse)
library(here)
library(knitr)
source(here("src", "00_funciones.R"))

# Números en formato español (coma decimal, punto de miles)
num <- function(x, d = 1) formatC(x, format = "f", digits = d, big.mark = ".",
                                  decimal.mark = ",")
pct <- function(x, d = 1) paste0(num(100 * x, d), " %")
