---
title: "Guion de la defensa"
subtitle: "Grupo 4 · Predicción del gasto de los viajes de la ETR · 17 de diciembre, 10 minutos"
output:
  pdf_document:
    latex_engine: pdflatex
geometry: margin=2.2cm
fontsize: 11pt
header-includes:
  - \usepackage[spanish,es-noshorthands]{babel}
  - \usepackage[sfdefault,lining]{FiraSans}
  - \usepackage{booktabs}
  - \DeclareUnicodeCharacter{2212}{\ensuremath{-}}
---

# Cómo usar este guion

- **Tiempo total previsto: 9 min 20 s** para las 21 diapositivas, con 40 s de margen sobre los 10
  minutos. Si os pasáis, el profesor corta la presentación y penaliza.
- El texto de cada diapositiva es una propuesta para decirla con vuestras palabras, no para leerla.
  Casi todas tienen un **recuadro azul**: es lo importante. Si vais justos de tiempo, decid solo eso.
- **No leáis las tablas**: señalad la fila o el número que importa (lo indica «Señalar»). En voz alta,
  redondead los números que no sean clave (155 en lugar de 154,9), salvo el RMSE del modelo ganador.
- Si presentáis varios, lo natural es que cada uno cuente su parte del CRISP-DM: las diapositivas 4–8
  (datos y preparación), Lluc y Mario; las 9–19 (modelos), Diego y Ferran. Cortes naturales, con el
  tiempo acumulado: tras la 3 (1:10), la 8 (3:30), la 14 (6:25) y la 19 (8:40). Cada cambio de persona
  cuesta unos segundos: mejor no más de tres o cuatro.
- Ensayad con cronómetro al menos dos veces, y una con alguien que no conozca el proyecto.

# Reparto del tiempo

| Bloque | Diapositivas | Tiempo | Acumulado |
|---|---|---:|---:|
| Portada, negocio y metodología | 1–3 | 1:10 | 1:10 |
| Preprocesado | 4–7 | 1:50 | 3:00 |
| Preparación para el modelado | 8 | 0:30 | 3:30 |
| Todos los modelos | 9–10 | 1:00 | 4:30 |
| XGBoost ganador | 11–17 | 3:15 | 7:45 |
| SuperLearner | 18–19 | 0:55 | 8:40 |
| Conclusiones, referencias e IA | 20–21 | 0:40 | 9:20 |

# Guion, diapositiva a diapositiva

## 1 · Portada (15 s)

> Buenos días. Somos el grupo 4: Diego, Lluc, Ferran y Mario. Presentamos nuestro modelo para predecir
> el gasto de los viajes de la Encuesta de Turismo de Residentes. Todo el código está en el GitHub de
> la portada.

## 2 · Entendimiento del negocio (30 s)

> Queremos predecir el gasto de cada viaje según cómo es el viaje y el viajero: sirve para estimar el
> gasto turístico cuando falta la respuesta o anticiparlo según el tipo de viaje. El objetivo es el
> menor RMSE en viajes nuevos, la métrica de Kaggle, y vigilamos también MAE, MAPE, R² y sesgo. Como
> KPI de negocio, el error en el 5 % de viajes más caros, que son los que deciden el RMSE.

**Señalar**: los KPIs de la derecha.

## 3 · Framework metodológico: CRISP-DM (25 s)

> Seguimos CRISP-DM, con responsables en cada fase: los datos y su preparación, Lluc y Mario; el
> modelado y la evaluación, Diego y Ferran; el negocio y el despliegue, todos. No fue lineal: la flecha
> discontinua es la iteración clave, cuando al evaluar el XGBoost volvimos a la preparación y creamos la
> distancia en kilómetros.

**Señalar**: los responsables y la flecha discontinua.

## 4 · Preprocesado: valores perdidos y duplicados (30 s)

> Primero separamos los datos que faltan de las preguntas que no aplican: 14 reglas convierten esos NA
> en «No aplica». Quedan perdidos reales en el 3,4 % de los viajes; no son al azar, dependen del
> motivo: son MAR y se imputan. kNN, MIMMI y MICE imputaban valores imposibles; missForest no, y es el
> más preciso. Los duplicados se quedan, porque el test también los tiene, pero los folds se hacen por
> grupos.

**Señalar**: la columna «Imposibles» y la fila de missForest.

## 5 · Preprocesado: atípicos y análisis exploratorio (30 s)

> Los atípicos se buscaron con métodos univariantes y multivariantes y se revisaron caso a caso: son
> raros, pero reales. Eliminarlos o recortarlos empeora el error hasta 88 euros, porque el test también
> los tiene: se quedan todos. Del exploratorio: el gasto es muy asimétrico, con la media muy por encima
> de la mediana; lo que más se relaciona con él son las noches, y después el destino: los viajes al
> extranjero gastan más.

**Señalar**: la columna «Causa» de la tabla y el gráfico de noches.

## 6 · Ingeniería de variables (35 s)

> Creamos variables con la lógica del gasto: logaritmo y tramos de las noches, indicadores, recuentos
> y la frecuencia de la provincia. Cada una se evaluó con un wrapper, el random forest ajustado, con
> validación cruzada, y juntas bajan el error más de seis euros. La más útil, si el destino está en la
> propia comunidad, es una distancia muy tosca, así que añadimos la real: los kilómetros en línea recta
> entre la ciudad principal de la comunidad de residencia y la capital de la provincia de destino.

**Señalar**: MISMA_CCAA arriba y DIST_KM abajo.

## 7 · Base de datos preprocesada (15 s)

> La base final: unos 6.000 viajes de train y 1.500 de test, con 99 predictores. No queda ningún valor
> perdido y el objetivo se deja en euros, sin transformar.

## 8 · Preparación para el modelado (30 s)

> Validamos con cinco folds por grupos de duplicados, los mismos para todo: se entrena con cuatro y se
> evalúa en el quinto, nuestro test interno. Con esas predicciones elegimos hiperparámetros, variables y
> modelo, y un cambio solo se adopta si baja el RMSE más de un euro. La nota pública no decide: con 755
> viajes tiene unos diez euros de ruido. No hay balanceo, porque es una regresión; la asimetría la trata
> la Tweedie.

**Señalar**: el recorrido del diagrama, de train a Kaggle.

## 9 · Todos los modelos probados, con sus KPI (35 s)

> Aquí están todos los modelos, con los mismos folds. Partimos del random forest por defecto, 223
> euros; ajustado, baja a 179. GLM, GAM, SVR y kNN quedan por detrás de los XGBoost. El ganador baja a
> 154,9 euros, con un R² de 0,92 y la mejor nota de Kaggle, 177. En azul, el SuperLearner, con la mejor
> puntuación interna, 152; luego vemos por qué no es el final.

**Señalar**: la fila en negrita y la azul.

## 10 · Cómo mejoró cada modelo en el 5 % más caro (25 s)

> El RMSE lo deciden los viajes caros, así que miramos el 5 % más caro. Del baseline al ganador, el
> error en esos viajes baja de 796 a 528 euros. Pero los demás tramos también mejoran, así que ese 5 %
> sigue concentrando el 58 % del error: ahí está el límite.

**Señalar**: las barras del 5 % más caro, a la izquierda.

## 11 · XGBoost ganador: estrategia, predictores y parámetros (35 s)

> El ganador es un XGBoost con pérdida Tweedie, que trabaja en escala multiplicativa, como se forma el
> gasto: noches por personas por precio. Árboles de seis niveles, el 60 % de variables y de viajes en
> cada árbol, 1.100 árboles, monotonía en las noches y corrección del sesgo. Un aviso: la satisfacción
> no tiene sentido lógico como predictor, porque se conoce después del viaje. La mantenemos porque
> mejora algo la predicción y el test la tiene.

**Señalar**: la tabla de parámetros, el enlace al GitHub y el recuadro de la satisfacción (**decirlo
siempre**: lo pidió el profesor).

## 12 · XGBoost ganador: la distancia en km, un cambio clave (30 s)

> El cambio clave fue la distancia entre la residencia y el destino: pasó a ser la variable más
> importante, con el 30 % de la ganancia. Bajó el error 1,9 euros en validación cruzada, en cuatro de
> los cinco folds, y 13,5 en Kaggle, aunque la pública es ruidosa. Ayuda sobre todo en los viajes a las
> islas y a otras comunidades; en el extranjero, con un punto por zona, no.

**Señalar**: las dos flechas de la izquierda y la barra de DIST_KM.

## 13 · XGBoost ganador: ajuste por etapas (30 s)

> Lo ajustamos por etapas, con validación cruzada. Primero la pérdida: la Tweedie gana al error
> cuadrático por más de cinco euros. Después, el tamaño de los árboles, la aleatorización y la tasa de
> aprendizaje. El giro fue la monotonía: impide que el modelo aprenda que más noches abaratan un viaje,
> y con ella los árboles profundos dejan de sobreajustar, de tres a seis niveles. Con la corrección del
> sesgo, 154,9 euros.

**Señalar**: las etapas 5 y 6.

## 14 · XGBoost ganador: número de árboles y estabilidad (20 s)

> El número de árboles sale de esta curva: el error en train sigue bajando, pero el de validación
> cruzada tiene su mínimo en 1.100 árboles y luego sube, porque el modelo empezaría a ajustar ruido. Y
> es estable: con cuatro semillas varía menos de dos euros.

**Señalar**: la línea naranja del gráfico de la derecha.

## 15 · XGBoost ganador: resultados y sobreajuste (35 s)

> En el test interno, RMSE de 154,9 euros, MAE de 80, MAPE del 18 % y R² de 0,92, sin sesgo; en Kaggle,
> 177. En train el error es mucho menor, 52 euros, como en todos los modelos flexibles: parte del gasto
> es ruido impredecible. Pero no está sobreajustado: en el gráfico, con menos complejidad o con más, el
> error en test interno sube. Está en el punto óptimo.

**Señalar**: la columna de test interno y el círculo naranja del gráfico.

## 16 · XGBoost ganador: dónde acierta y dónde falla (20 s)

> Acierta bien los viajes normales: la mitad, con menos de 39 euros de error. El límite está en el 5 %
> más caro, que concentra el 58 % del error: dos viajes iguales en la encuesta pueden gastar mil o
> cuatro mil euros.

**Señalar**: la barra roja del 5 % más caro.

## 17 · XGBoost ganador: qué ha aprendido (25 s)

> Para interpretarlo usamos la importancia y la dependencia parcial. Lo que más pesa es la escala del
> viaje: distancia, noches y alojamiento, y tres de las diez primeras variables son nuestras. El gasto
> previsto sube deprisa la primera semana y nunca baja con más noches, gracias a la restricción; y las
> islas son el destino más caro, sobre todo por la distancia.

## 18 · La alternativa: el SuperLearner (25 s)

> También probamos un SuperLearner, que combina siete modelos. Un modelo solo suma si es bastante
> preciso y se equivoca en viajes distintos: por eso pesan el SVR y el GLM, y no el random forest, que
> tiene el mismo RMSE que el GLM pero falla como el XGBoost. Consigue la mejor puntuación interna: 152
> euros.

**Señalar**: las filas del GLM y del random forest (mismo RMSE, distinto peso) y la del SuperLearner.

## 19 · XGBoost ganador frente al SuperLearner (30 s)

> ¿Por qué no es el modelo final? Mejora 2,5 euros de media, pero solo en tres de los cinco folds, y en
> el bootstrap su intervalo incluye el cero: no cumple la regla que fijamos antes de verlo. Además
> pierde la garantía de monotonía, se interpreta peor y en la pública saca peor nota. Por eso el
> XGBoost es el modelo final, y el SuperLearner, nuestro segundo envío.

**Señalar**: las filas «Folds en que gana» y «Bootstrap».

**Nota privada**: si ya se conoce, rellenadla antes en la presentación y añadid una frase: «En la
privada, el XGBoost saca … y el SuperLearner …». Si aún sale «pendiente»: «La privada se publica al
cerrar la competición; elegimos con la validación cruzada, no con Kaggle».

## 20 · Conclusiones (25 s)

> El ganador es un XGBoost Tweedie monótono y corregido, con 154,9 euros en validación cruzada. Lo que
> más lo mejoró fue entender el gasto, no complicar el algoritmo; el límite está en los viajes caros;
> la validación cruzada por grupos permite defender cada paso; y no todo lo que mejora es consistente o
> tiene sentido, como la satisfacción.

## 21 · Referencias y declaración del uso de la IA (15 s)

> Aquí están las referencias y la declaración del uso de la IA: usamos Claude como apoyo para programar
> y redactar, y cada decisión se validó con los criterios que hemos explicado. Muchas gracias.

# Si vais justos de tiempo

- **Diapositiva 10** (5 % más caro): solo el recuadro, 10 s.
- **Diapositiva 13** (etapas): solo la monotonía, 15 s.
- **Diapositivas 14, 16 y 17**: solo la primera frase, 10 s cada una.
- **No recortéis nunca** la 9, la 11 (con la satisfacción), la 15 ni la 19: la tabla de todos los
  modelos con sus KPI, el modelo ganador con sus parámetros, los resultados en train y test interno
  con el sobreajuste, y el porqué del modelo final son lo que la pauta pide expresamente.

# Preguntas probables

**Train 52 € y test interno 155 €: ¿no es sobreajuste?** Hay diferencia, como en todos los modelos
flexibles (el random forest ajustado: 64 frente a 179 €), porque parte del gasto es ruido: el modelo
se acerca a esos gastos concretos en train, y en viajes nuevos eso es imposible. Pero sobreajustar es
que más complejidad empeore el error en viajes nuevos, y aquí no pasa: las versiones más simples (muy
regularizadas) predicen peor, las más complejas (8 niveles) también, y con más árboles la validación
cruzada sube. El modelo está en el punto óptimo. *Diapositivas 14 y 15.*

**¿Por qué no el SuperLearner, si tiene mejor validación cruzada?** Mejora 2,5 € de media, pero solo en
3 de 5 folds, y el intervalo bootstrap (de −6,1 a +1,5 €) incluye el cero. La regla para combinaciones
se fijó antes de verlo: más de 1 € y al menos 4 folds. Además pierde la monotonía y la interpretación.
Queda como segundo envío final. *Anexo: «SuperLearner: ¿es una mejora de verdad?».*

**¿Cómo se reparten los pesos del SuperLearner? ¿Por qué no pesan los que se equivocan más distinto?**
Un modelo solo suma si es bastante preciso y se equivoca en viajes distintos. En una media con el
XGBoost, la regla es que la correlación de sus errores sea menor que el RMSE del XGBoost dividido por
el suyo. El GLM y el random forest tienen el mismo RMSE (umbral 0,86): el GLM queda por debajo (0,76)
y pesa un 11 %; el random forest, justo por encima (0,87), y pesa 0. El kNN es el más distinto
(0,65), pero falla tanto que su umbral baja a 0,64. El GAM se parece poco al XGBoost, pero mucho al GLM
y al SVR (0,82): sin ellos pesaría un 10 %. Y el SVR, algo peor que el XGBoost cuadrático pero más
distinto (0,80 frente a 0,92), pesa más (25 % frente a 10 %). *Diapositiva 18 y anexo: «SuperLearner:
precisión frente a diversidad».*

**¿Por qué usáis la satisfacción si no tiene sentido?** Porque el test la tiene y mejora algo la
predicción, con la conformidad del profesor. Pero el modelo apenas depende de ella: pesa un 0,1 % de la
ganancia y quitarla cuesta 0,6 € de media con cuatro semillas. En un uso real habría que quitarla.
*Anexo: «La satisfacción con el viaje».*

**¿Dónde está el código?** En el GitHub de la portada. La primera diapositiva del anexo tiene el mapa de
los 24 scripts, con un enlace a cada uno; las funciones comunes y el modelo final están en
`00_funciones.R`. *Anexo: «El código en GitHub».*

**¿Cómo se calcula la distancia?** Es la distancia en línea recta sobre la Tierra (fórmula del
haversine) entre el principal centro de población de la comunidad de residencia (la encuesta no da la
provincia) y la capital de la provincia de destino; en el extranjero, un punto representativo de cada
zona. Las coordenadas son información pública, y la regla 7 de la competición permite datos externos
para enriquecer los predictores. En el extranjero no ayuda porque el modelo ya conoce la zona. ¿Y por
qué en línea recta? Se calcula igual para todos los destinos, islas y extranjero incluidos, solo con
coordenadas públicas; para el gasto importa la escala del viaje, no el kilómetro exacto. *Diapositivas
6 y 12; código: `distancia_km()` en `00_funciones.R` y `05c_distancia.R`.*

**¿Qué significa el asterisco de las notas de Kaggle?** Son notas de versiones anteriores, enviadas
antes de añadir la distancia: no corresponden al RMSE de validación cruzada de esa fila (aquellas
versiones tenían 187,3 € el random forest, 166,9 € el XGBoost cuadrático y 163,5 € el Tweedie).
*Diapositiva 9.*

**¿Por qué folds por grupos?** Hay viajes idénticos; si sus copias caen en folds distintos, el modelo
se evalúa con viajes que ya ha visto. Con folds al azar el RMSE sale 2,4 € más optimista.

**¿Por qué la nota pública es peor que la validación cruzada?** La mitad pública tiene unos 755 viajes y
el RMSE lo deciden unos pocos viajes caros: el 1 % peor predicho aporta casi la mitad del error. En
muestras de 755 viajes, la diferencia entre dos modelos varía unos 10 € solo por azar. *Anexo: «Por qué
la nota pública no sirve para decidir».*

**¿Por qué no eliminasteis los atípicos?** No son errores, son viajes reales, y el test también los
tiene: eliminarlos o recortarlos empeora el RMSE en 88 y 53 €. *Anexo: «Tratamientos de los gastos
extremos».*

**¿Por qué la pérdida Tweedie y no el logaritmo del gasto?** Modelar el logaritmo predice algo parecido
a la mediana, y el RMSE mide la media: en el random forest empeoraba 20 €. La Tweedie multiplica, como
el log, pero sigue dando peso a los errores en euros. *Anexo: «Lo que se probó y no se adoptó».*

**¿Qué es la corrección del sesgo? ¿No es combinar modelos?** No: es multiplicar todas las predicciones
del mismo modelo por un único factor (1,0147), estimado fuera de fold, porque la Tweedie predice de
media 7,4 € por debajo. *Anexo: «La corrección del sesgo».*

**¿Por qué la restricción de monotonía?** Sin ella, todos los viajes tienen alguna bajada absurda del
gasto al añadir noches (de hasta 310 €). Con ella, el modelo final mejora entre 5,4 y 5,9 € con cuatro
semillas. *Anexo: «La restricción de monotonía en las noches».*

**¿Y el random forest?** Con mtry = 9, las noches solo entraban en 1 de cada 10 cortes; con mtry = 60 y
hojas de un viaje, el error bajó de 222,8 a 187,3 €. *Anexo: «Random forest: baseline y ajustado».*

**¿Por qué no redes neuronales?** No se han estudiado en la asignatura y las pautas no las aceptan:
todos nuestros modelos son del temario.

**¿Qué haríais con más tiempo o más datos?** Lo que falta para los viajes caros no está en la encuesta:
la provincia de origen o el precio del alojamiento ayudarían más que otro algoritmo.

**¿Cómo habéis usado la IA?** Como apoyo para programar, revisar los análisis y redactar. Cada decisión
se tomó con la validación cruzada y las reglas explicadas, y todo es reproducible desde el GitHub.

# Antes del 17 de diciembre

- Fusionar las ramas de la presentación en `main` y dar acceso al profesor al GitHub: es privado.
- Marcar los dos envíos finales en Kaggle antes de las 14:00 del 17/12: el XGBoost ganador y el
  SuperLearner.
- Si la nota privada se publica antes de la defensa, rellenarla en `reports/presentacion.Rmd` (`priv`)
  y volver a compilar; si no, sale «pendiente» en rojo.
- Ensayar con cronómetro y llevar el PDF de la presentación en el portátil y en un USB.
