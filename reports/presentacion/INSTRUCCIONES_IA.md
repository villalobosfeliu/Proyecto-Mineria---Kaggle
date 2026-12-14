# Cómo editar tus diapositivas (y qué decirle a tu IA)

La presentación de la defensa es `reports/presentacion.Rmd` (R Markdown → Beamer, tema
*metropolis*). Está dividida en un fichero por sección, en esta carpeta, para que cada
uno pueda cambiar sus diapositivas sin tocar las de los demás ni romper el estilo.

| Fichero | Sección | Diapositivas |
|---|---|---|
| `00_portada.Rmd` | Portada y equipo | 1 |
| `01_negocio.Rmd` | 1 · Entendimiento del negocio | 1 |
| `02_framework.Rmd` | 2 · Framework metodológico (CRISP-DM) | 1 |
| `03_preprocesado.Rmd` | 3 · Preprocesado e ingeniería de variables | 4 |
| `04_preparacion.Rmd` | 4 · Preparación para el modelado | 1 |
| `05_modelos.Rmd` | 5 · Todos los modelos y el 5 % de viajes más caros | 2 |
| `06_modelo_ganador.Rmd` | 6 · XGBoost ganador y SuperLearner | 8 |
| `07_conclusiones.Rmd` | Conclusiones | 1 |
| `08_referencias_ia.Rmd` | Referencias y uso de la IA | 1 |
| `09_anexo.Rmd` | Anexo (apoyo para las preguntas) | 12 |

`presentacion.Rmd` solo contiene la cabecera, la carga de resultados (el bloque `setup`)
y la lista de ficheros. `presentacion_estilo.tex` es el estilo común (colores, letra,
recuadros). El guion de la defensa está en `reports/guion_defensa.md`.

## Flujo de trabajo

1. Crea tu rama desde `main`: `git switch main`, `git pull`, `git switch -c presentacion-<tu-nombre>`.
2. Edita **solo tus ficheros** de esta carpeta (tú o tu IA).
3. Compila y revisa el PDF (abajo).
4. `git add` de tus ficheros, `git commit`, `git push -u origin presentacion-<tu-nombre>` y abre
   un Pull Request. Otro miembro lo revisa antes del merge.

## Compilar

Hacen falta los resultados de todos los scripts en `data/processed/` (no están en GitHub).
Quien no los tenga puede ejecutar `src/` en orden o pedir a quien los tenga una copia de esa
carpeta. Después, en la consola de R:

```r
rmarkdown::render(here::here("reports", "presentacion.Rmd"))
```

Sale `reports/presentacion.pdf`. Si falla, el mensaje dice el fichero y la línea.

## Reglas para tu IA (copia este bloque en tu conversación)

> Vas a editar diapositivas de una presentación R Markdown → Beamer (tema metropolis) de un
> proyecto de grupo. Edita únicamente el fichero que te paso
> (`reports/presentacion/<fichero>.Rmd`) y respeta estas reglas:
>
> 1. **No cambies el estilo.** No añadas paquetes, colores, temas ni `\usepackage`; no toques
>    `presentacion.Rmd`, `presentacion_estilo.tex`, `comun.R` ni los ficheros de otras secciones.
>    Si algo necesita cambiar ahí, dímelo y no lo hagas.
> 2. **Cada diapositiva empieza con `## Título`** (nivel 2). No uses `#` salvo el `# Anexo` existente.
> 3. **Mensaje clave en un recuadro:** `\bclave` y `\eclave`, cada uno en su propia línea, con el
>    texto en markdown entre ellos.
> 4. **No escribas números a mano** si salen de los resultados: usa código en línea,
>    `` `r num(x, 1)` `` para números (coma decimal) y `` `r pct(x, 0)` `` para porcentajes. Las
>    variables con los resultados ya están cargadas en el bloque `setup` de `presentacion.Rmd`
>    (por ejemplo `vx`, `xg`, `sl_r`, `pub`) y en las secciones anteriores.
> 5. **Tablas** con la función `tabla(d, align = ..., size = 8)`, no con `kable` directamente.
> 6. **Gráficos** con ggplot2, `theme_minimal(base_size = 9.5)` o `10`, colores `"steelblue"`
>    (principal), `"grey45"`/`"grey80"` (secundarios) y `"darkorange"` (resaltar). Tamaño del
>    bloque: `fig.width` entre 7 y 7.6, `fig.height` de 3.2 como máximo, para que quepa en la
>    diapositiva.
> 7. **Nombres de los bloques de código únicos** en toda la presentación: empiézalos con el
>    número de la sección (por ejemplo `{r s03-ejemplo}`).
> 8. **No renombres ni borres variables** que creen los bloques existentes: las secciones
>    siguientes pueden usarlas (por ejemplo, `05_modelos.Rmd` crea `modelos`, `base` y `corte`).
> 9. **Una idea por diapositiva y poco texto:** la defensa dura 10 minutos en total. Frases
>    cortas, en español, sin emojis.
> 10. Cuando termines, dime qué has cambiado y recuérdame compilar para revisar el PDF.
