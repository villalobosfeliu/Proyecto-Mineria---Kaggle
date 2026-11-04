# Registro de envíos a Kaggle

Límite: 5 envíos/día **por equipo**. Añadir una fila por cada envío.

El RMSE público se calcula con ~50 % del test; la clasificación final usa el otro 50 % (privado).
Al final se eligen hasta 2 envíos: escoger por RMSE CV, no por el público.

| Fecha | Quién | Fichero | Modelo / cambios | RMSE CV | RMSE público | Notas |
|-------|-------|---------|------------------|---------|--------------|-------|
| 2026-10-19 | Diego | 2026-10-13_baseline_rf.csv | Random Forest baseline (euros, 500 árboles, NA mínimos) | 222.77 | 243.98 | Primer envío. Modelo nulo (media): 558.07. Desv. entre folds: 24.3 |
