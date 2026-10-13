# ETR Travel Spending Prediction — Grupo 4

Proyecto de la asignatura de Minería de Datos (UB/UPC). Competición privada de Kaggle
[ETR Travel Spending Prediction Challenge](https://www.kaggle.com/competitions/etr-travel-spending-prediction):
predecir el gasto total de un viaje (`GASTOFI_TOTAL`, en euros) a partir de las características
del viaje y del viajero. Métrica: **RMSE** (menor es mejor).

## Estructura

```
data/raw/            train.csv y test.csv de Kaggle (NO se suben a GitHub)
data/processed/      .rds intermedios generados por src/ (NO se suben)
src/                 pipeline reproducible, un script por paso:
                       01_carga.R, 02_limpieza.R, 03_outliers.R, 04_missings.R, 05_features.R, ...
notebooks/           pruebas y exploración libre de cada uno
reports/informe.Rmd  documento final; solo incluye las secciones de reports/secciones/
reports/secciones/   un .Rmd por sección (cada persona edita el suyo; se puede compilar sola)
reports/comun.R      configuración común que carga cada sección (paquetes, formato de números)
submissions/         CSV enviados a Kaggle + registro.md
```

Cada script de `src/` lee el `.rds` del paso anterior en `data/processed/` y guarda el suyo,
de modo que todo el pipeline se reproduce desde `data/raw/` hasta el fichero de submission.

## Puesta en marcha (una vez)

1. Aceptar la invitación al repositorio y clonarlo desde RStudio:
   *File → New Project → Version Control → Git* y pegar la URL del repo.
2. Abrir `Proyecto-Mineria---Kaggle.Rproj` e instalar los paquetes del proyecto:
   ```r
   renv::restore()
   ```
3. Unirse a la competición en Kaggle, aceptar la invitación al equipo **Grupo 4** y
   descargar los datos (*Data → Download All → Download as zip*). Descomprimir
   `train.csv` y `test.csv` en `data/raw/`.

## Flujo de trabajo

`main` debe funcionar siempre (el informe tiene que poder compilarse). Se trabaja en ramas:

```bash
git switch main
git pull
git switch -c nombre-de-la-tarea      # p. ej. missings-imputacion
# ... trabajar, commits pequeños con mensajes claros ...
git push -u origin nombre-de-la-tarea
```

Después se abre un **Pull Request** en GitHub y **otro miembro del equipo lo revisa** antes de
hacer merge. Así todos conocemos todo el código (el profesorado puede pedir explicarlo).

## Cómo evaluar un cambio (validación cruzada)

Todas las decisiones se comparan con el mismo procedimiento: 5 folds fijos agrupados por
`grupo_dup` (`src/06_validacion.R`) y la función `evaluar_cv()` de `src/00_funciones.R`.

```r
source(here::here("src", "00_funciones.R"))
datos <- readRDS(here("data", "processed", "03_datos.rds")) |> preparar_minimo()
train <- datos |> filter(set == "train")

mi_modelo <- function(entreno, nuevos) {
  # entrenar con `entreno` y devolver las predicciones (en euros) para `nuevos`
}
evaluar_cv(train, mi_modelo, "nombre del modelo")
```

Referencias actuales (RMSE de CV): modelo nulo (media) **558.07** · baseline Random Forest
(`rf_baseline()`, `src/07_baseline.R`) **222.77**. Un cambio solo se queda si baja el RMSE del
baseline. (El primer envío, del 06/10, se hizo con una versión anterior de la limpieza: 223.25.)

## Normas del equipo

- **Rutas:** usar siempre `here::here("data", "raw", "train.csv")`, nunca rutas absolutas ni
  `setwd()`. El informe se compila desde `reports/` y en el ordenador de otra persona.
- **Paquetes:** quien instale un paquete nuevo ejecuta `renv::snapshot()` y sube `renv.lock`.
  Los demás, tras hacer pull, ejecutan `renv::restore()`.
- **Test sin target:** nada de lo que se aplique a train puede usar `GASTOFI_TOTAL` si también
  hay que aplicarlo a test. Nunca se eliminan filas de test (hay que predecir las 1509).
- **Semillas:** fijar `set.seed()` en todo lo aleatorio (imputación, CV, modelos).
- **Envíos a Kaggle:** el límite de **5 envíos/día es del equipo**. Antes de enviar, mirar
  `submissions/registro.md`; después de enviar, añadir una fila con el resultado.
- **Datos:** no subir `train.csv`/`test.csv` ni compartirlos fuera del ámbito de la asignatura.

## Reglas clave de la competición

- 5 envíos al día por equipo; se eligen 2 envíos finales.
- El leaderboard público usa ~50% del test; la clasificación final es la del privado.
  Hay que fiarse de la validación cruzada, no del leaderboard público.
- Prohibido intentar recuperar el gasto real del test (microdatos originales, record linkage...).
- La solución debe ser reproducible: cargar datos → preprocesar → entrenar → predecir → submission.
