# ==============================================================================
# reports/valoracion.R - Batería de valoración de los modelos
#
# Las mismas tablas y gráficos para cada modelo, a partir de 09_resultados.rds
# (09_valoracion.R). La usan la sección 7 del informe completo y el informe final.
# Necesita el objeto `val` (09_resultados.rds) en el entorno del documento:
#   val <- readRDS(here("data", "processed", "09_resultados.rds"))
#   source(here("reports", "valoracion.R"), local = knitr::knit_global())
# ==============================================================================

# Batería de valoración: las mismas tablas y gráficos para cada modelo
v_ficha <- function(m) {
  c <- m$contexto; r <- m$rmse
  tibble(
    Medida = c("RMSE en train (in-sample)", "RMSE out-of-bag", "RMSE de validación cruzada (test simulado)",
               "RMSE según el fold (mínimo – máximo)", "R² de validación cruzada",
               "RMSE / gasto medio", "Error absoluto mediano",
               "El 90 % de los viajes, con un error menor que", "Error medio (real − predicción)"),
    Valor = c(paste(num(r$in_sample, 1), "€"),
              if (is.na(r$oob)) "—" else paste(num(r$oob, 1), "€"),
              paste(num(r$cv, 1), "€"),
              paste(num(min(m$por_fold), 0), "–", num(max(m$por_fold), 0), "€"),
              pct(c$r2, 1), pct(c$rmse_media, 0),
              paste(num(c$abs_q[["50%"]], 0), "€"), paste(num(c$abs_q[["90%"]], 0), "€"),
              paste(num(c$sesgo, 1), "€"))
  ) |>
    kable(caption = paste0(m$nombre, ": el error en train y en el test simulado"), align = "lr")
}
v_errores <- function(m) {
  bind_rows(bind_cols(tibble(variable = "Gasto real (referencia)"), val$gasto), m$errores) |>
    transmute(` ` = variable, Mínimo = num(min, 1), Q1 = num(Q1, 1), Mediana = num(mediana, 1),
              Media = num(media, 1), Q3 = num(Q3, 1), Máximo = num(max, 1), `Desv. típica` = num(sd, 1)) |>
    kable(caption = paste0(m$nombre, ": estadísticas de los errores de validación cruzada, frente a las del gasto (euros)"),
          align = "lrrrrrrr")
}
v_tramos <- function(m) {
  m$por_tramo |>
    transmute(`Tramo de gasto real` = as.character(tramo), Viajes = num(viajes, 0),
              `Gasto medio (€)` = num(gasto_medio, 0), `RMSE (€)` = num(rmse, 0),
              `Error medio (€)` = num(error_medio, 0), `Error mediano |e| (€)` = num(error_abs_mediano, 0),
              `Parte del error cuadrático` = pct(parte_error, 0)) |>
    kable(caption = paste0(m$nombre, ": error de validación cruzada según el gasto real del viaje"),
          align = "lrrrrrr")
}
v_tramos_fig <- function(m) {
  t <- m$por_tramo |>
    mutate(tramo = factor(tramo, levels = levels(tramo)), parte_viajes = viajes / sum(viajes))
  etiquetas_x <- scale_x_discrete(labels = \(x) str_wrap(x, 9))
  p1 <- t |>
    select(tramo, `Parte de los viajes` = parte_viajes, `Parte del error cuadrático` = parte_error) |>
    pivot_longer(-tramo, names_to = "medida", values_to = "parte") |>
    mutate(medida = fct_inorder(medida)) |>
    ggplot(aes(tramo, parte, fill = medida)) +
    geom_col(position = position_dodge(width = 0.8), width = 0.75) +
    geom_text(aes(label = pct(parte, 0)), position = position_dodge(width = 0.8), vjust = -0.3, size = 2.7) +
    scale_y_continuous(labels = \(x) pct(x, 0), expand = expansion(mult = c(0, 0.12))) +
    scale_fill_manual(values = c("grey70", "firebrick")) + etiquetas_x +
    labs(x = "Tramo de gasto real", y = NULL, fill = NULL) +
    theme_minimal() + theme(legend.position = "top")
  p2 <- t |>
    mutate(sentido = if_else(error_medio > 0, "Se queda corto", "Se pasa")) |>
    ggplot(aes(tramo, error_medio, fill = sentido)) +
    geom_col(width = 0.6) +
    geom_hline(yintercept = 0, colour = "grey40") +
    geom_text(aes(label = paste(num(error_medio, 0), "€"),
                  vjust = if_else(error_medio > 0, -0.3, 1.3)), size = 2.7) +
    scale_y_continuous(expand = expansion(mult = 0.15)) +
    scale_fill_manual(values = c("Se queda corto" = "steelblue", "Se pasa" = "darkorange")) + etiquetas_x +
    labs(x = "Tramo de gasto real", y = "Error medio, real − predicción (€)", fill = NULL) +
    theme_minimal() + theme(legend.position = "top")
  gridExtra::grid.arrange(p1, p2, ncol = 2, widths = c(1.15, 1))
}
v_deciles <- function(m) {
  tibble(real = m$oof$real, pred = m$oof$pred) |>
    mutate(decil = ntile(pred, 10)) |>
    group_by(decil) |>
    summarise(pred = mean(pred), real = mean(real)) |>
    mutate(cociente = real / pred)
}
v_calibracion <- function(m) {
  ggplot(v_deciles(m), aes(decil, cociente)) +
    geom_hline(yintercept = 1, linetype = "dashed") +
    geom_line(colour = "steelblue") + geom_point(colour = "steelblue") +
    geom_text(aes(label = num(pred, 0)), vjust = -0.9, size = 2.6, colour = "grey30") +
    scale_x_continuous(breaks = 1:10, labels = c("Más baratos", 2:9, "Más caros")) +
    scale_y_continuous(labels = \(x) pct(x, 0)) +
    coord_cartesian(ylim = range(c(0.9, 1.1, v_deciles(m)$cociente)) + c(-0.02, 0.03)) +
    labs(x = "Décimo de los viajes según su predicción (etiqueta: predicción media, €)",
         y = "Gasto real / predicción") +
    theme_minimal()
}
v_importancia <- function(m, medida) {
  m$importancia |>
    slice_head(n = 15) |>
    mutate(tipo = if_else(nueva, "Creada en el proyecto", "Original")) |>
    ggplot(aes(parte, fct_reorder(variable, parte), fill = tipo)) +
    geom_col() +
    scale_x_continuous(labels = \(x) pct(x, 0)) +
    scale_fill_manual(values = c("Original" = "steelblue", "Creada en el proyecto" = "darkorange")) +
    labs(x = paste0("Parte de la importancia total (", medida, ")"), y = NULL, fill = NULL) +
    theme_minimal() + theme(legend.position = "top")
}
v_n80 <- function(m) which(m$importancia$acumulada >= 0.8)[1]
v_parte <- function(m, v) m$importancia$parte[m$importancia$variable == v]
v_r   <- function(m, campo) m$rmse[[campo]]

# KPIs del laboratorio (kpis() en 00_funciones.R = accuracy() de RF.R), en train y en CV
v_k <- function(m, donde = "oof") kpis(m[[donde]]$real, m[[donde]]$pred)
v_kpis <- function(m) {
  tr <- v_k(m, "train"); cv <- v_k(m, "oof")
  f <- function(k) c(paste(num(k[["me"]], 1), "€"), paste(num(k[["rmse"]], 1), "€"), paste(num(k[["mae"]], 1), "€"),
                     paste(num(k[["mpe"]], 1), "%"), paste(num(k[["mape"]], 1), "%"), num(k[["r2"]], 3))
  tibble(KPI = c("ME: error medio (real − predicción)", "RMSE: raíz del error cuadrático medio",
                 "MAE: error absoluto medio", "MPE: error porcentual medio",
                 "MAPE: error porcentual absoluto medio", "R²"),
         `Train (in-sample)` = f(tr), `Validación cruzada` = f(cv)) |>
    kable(caption = paste0(m$nombre, ": KPIs del laboratorio en train y en validación cruzada"), align = "lrr")
}
# Gasto real frente a predicho (como en Boosting-Mejorado.R y SuperLearners.R), en escala
# logarítmica para que se vean todos los tramos; la línea roja es la predicción media de
# los viajes agrupados por su gasto real (20 grupos de igual tamaño)
v_real_pred <- function(m) {
  d <- tibble(real = m$oof$real, pred = m$oof$pred)
  medias <- d |> mutate(g = ntile(real, 20)) |> group_by(g) |> summarise(real = mean(real), pred = mean(pred))
  ejes <- c(20, 50, 100, 200, 500, 1000, 2000, 5000)
  ggplot(d, aes(real, pred)) +
    geom_point(alpha = 0.15, size = 0.6, colour = "steelblue") +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey30") +
    geom_line(data = medias, colour = "firebrick", linewidth = 0.9) +
    geom_point(data = medias, colour = "firebrick", size = 1.6) +
    scale_x_log10(breaks = ejes, labels = \(x) num(x, 0)) + scale_y_log10(breaks = ejes, labels = \(x) num(x, 0)) +
    coord_cartesian(xlim = range(d$real), ylim = range(d$real)) +
    labs(x = "Gasto real (€, escala logarítmica)", y = "Predicción fuera de fold (€)") +
    theme_minimal() + theme(panel.grid.minor = element_blank())
}
