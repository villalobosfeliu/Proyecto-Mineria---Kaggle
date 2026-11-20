# Registro de envíos a Kaggle

Límite: 5 envíos/día **por equipo**. Añadir una fila por cada envío.

El RMSE público se calcula con ~50 % del test; la clasificación final usa el otro 50 % (privado).
Al final se eligen hasta 2 envíos: escoger por RMSE CV, no por el público.

| Fecha | Quién | Fichero | Modelo / cambios | RMSE CV | RMSE público | Notas |
|-------|-------|---------|------------------|---------|--------------|-------|
| 2026-10-19 | Diego | 2026-10-13_baseline_rf.csv | Random Forest baseline (euros, 500 árboles, NA mínimos) | 222.77 | 243.98 | Primer envío. Modelo nulo (media): 558.07. Desv. entre folds: 24.3 |
| 2026-11-10 | Diego | 2026-11-10_rf_ajustado.csv | RF ajustado por CV (mtry 60, hoja mín. 1, 500 árboles; datos imputados con missForest) | 187.29 | 199.67 | Rejilla 6 mtry × 4 hojas (src/08_modelo_rf.R). Desv. entre folds: 17.0. OOB: 182.4. Pública −44.3 vs baseline. 2º de 5 equipos el 19/11 (1º Grup 6: 188.04) |
| — | — | 2026-11-10_rf_ajustado_features.csv | RF ajustado + 10 variables nuevas (src/05_features.R): MISMA_CCAA, LOG_NPERNOC, TRAMO_NOCHES y 7 menores | 180.72 | sin enviar | Wrapper con rf_ajustado; mejora en los 5 folds. Desv. entre folds: 18.2. Superado por el XGBoost: no hace falta enviarlo |
| — | Diego | 2026-11-20_xgb.csv | XGBoost ajustado (src/08_modelo_xgb.R): Tweedie 1.2, profundidad 6, peso mín. 500, 90 % variables, 80 % viajes, eta 0.02, 1.000 rondas; datos 05 | 163.48 | pendiente | Mejora al RF en los 5 folds (−17.2). Desv. entre folds: 18.9. Media con el RF no compensa (163.08 con 90 % XGB) |
