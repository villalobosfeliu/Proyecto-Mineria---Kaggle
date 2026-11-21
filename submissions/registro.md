# Registro de envíos a Kaggle

Límite: 5 envíos/día **por equipo**. Añadir una fila por cada envío.

El RMSE público se calcula con ~50 % del test; la clasificación final usa el otro 50 % (privado).
Al final se eligen hasta 2 envíos: escoger por RMSE CV, no por el público.

| Fecha | Quién | Fichero | Modelo / cambios | RMSE CV | RMSE público | Notas |
|-------|-------|---------|------------------|---------|--------------|-------|
| 2026-10-19 | Diego | 2026-10-13_baseline_rf.csv | Random Forest baseline (euros, 500 árboles, NA mínimos) | 222.77 | 243.98 | Primer envío. Modelo nulo (media): 558.07. Desv. entre folds: 24.3 |
| 2026-11-10 | Diego | 2026-11-10_rf_ajustado.csv | RF ajustado por CV (mtry 60, hoja mín. 1, 500 árboles; datos imputados con missForest) | 187.29 | 199.67 | Rejilla 6 mtry × 4 hojas (src/08_modelo_rf.R). Desv. entre folds: 17.0. OOB: 182.4. Pública −44.3 vs baseline. 2º de 5 equipos el 19/11 (1º Grup 6: 188.04) |
| — | — | 2026-11-10_rf_ajustado_features.csv | RF ajustado + 10 variables nuevas (src/05_features.R): MISMA_CCAA, LOG_NPERNOC, TRAMO_NOCHES y 7 menores | 180.72 | sin enviar | Wrapper con rf_ajustado; mejora en los 5 folds. Desv. entre folds: 18.2. Superado por el XGBoost: no hace falta enviarlo |
| 2026-11-20 | Diego | 2026-11-20_xgb.csv | XGBoost ajustado (src/08_modelo_xgb.R): Tweedie 1.2, profundidad 6, peso mín. 500, 90 % variables, 80 % viajes, eta 0.02, 1.000 rondas; datos 05 | 163.48 | 202.52 | **Peor que el RF en la pública (+2.9) pese a −17.2 en CV.** Fichero correcto; train y test indistinguibles (AUC adversaria 0.51); por azar ~0,1 % de probabilidad (simulación con el RF que se envió). Predice 8 € por debajo de media (Tweedie) |
| 2026-11-20 | Diego | 2026-11-20_xgb_cuadratico.csv | XGBoost con error cuadrático (sin escala log; profundidad 6, 1.600 rondas, parámetros de la etapa 1) | 168.12 | 197.41 | Diagnóstico: ¿el problema es la pérdida Tweedie? Mejor nota pública hasta ahora pese a peor CV que el Tweedie: ruido |
| 2026-11-20 | Diego | 2026-11-20_xgb_cuadratico_ajustado.csv | XGBoost error cuadrático ajustado (profundidad 4, peso mín. 1, 60 % variables, 80 % viajes, eta 0.02, 3.800 rondas) | 166.92 | 200.86 | Peor en la pública que el cuadrático sin ajustar (197.41) pese a mejor CV: las diferencias de 3-5 € entre modelos en la pública son ruido (sd ~9 € con 755 viajes) |
| — | — | 2026-11-20_xgb_tweedie_calibrado.csv | XGBoost Tweedie ajustado × 1.0171 (corrección del sesgo, factor estimado fuera de fold) | 162.60 | sin enviar | Sesgo 0 (antes +8.6). Superado por el de la fila siguiente |
| 2026-11-21 | Diego | 2026-11-21_xgb_tweedie_final.csv | **Mejor por CV**: XGBoost Tweedie con monotonía en las noches, reajustado con la restricción (profundidad 6, peso mín. 1, 60 % variables, 80 % viajes, 1.200 rondas) × 1.0153 (corrección del sesgo) | 156.81 | 190.81 | Monotonía: −3,6 € (sobre todo en el 5 % más caro; se repite con 3 semillas, src/08c_viajes_caros.R); reajuste: −2,4 € más, mejora en los 5 folds. Candidato a envío final. **Mejor nota pública del equipo** (−11.7 vs el Tweedie enviado, −8.9 vs el RF): coherente con la CV, pero dentro del ruido. 3º de 5 equipos el 21/11 (1º Grupo 7: 188.01; 2º Grup 6: 188.04) |
| — | — | 2026-11-20_media_rf_xgb.csv | Media 50/50 de RF ajustado + variables y XGBoost Tweedie | 166.38 | sin enviar | Diagnóstico y cobertura entre modelos |
