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

- **Tiempo total previsto: 9 min 25 s** para las 19 diapositivas, con 35 s de margen sobre los 10
  minutos. Si os pasáis, el profesor corta la presentación y penaliza.
- El texto de cada diapositiva es una propuesta para decirla con vuestras palabras, no para leerla.
  En cada diapositiva, lo importante es el **recuadro azul**: si vais justos de tiempo, decid solo eso.
- **No leáis las tablas**: señalad la fila o el número que importa (lo indica «Señalar»).
- Si presentáis varios, cortes naturales: diapositivas 1–3, 4–8, 9–15 y 16–19. Cada cambio de
  persona cuesta unos segundos: mejor no más de tres.
- Ensayad con cronómetro al menos dos veces, y una con alguien que no conozca el proyecto.

# Reparto del tiempo

| Bloque | Diapositivas | Tiempo | Acumulado |
|---|---|---:|---:|
| Portada, negocio y metodología | 1–3 | 1:15 | 1:15 |
| Preprocesado | 4–7 | 2:05 | 3:20 |
| Preparación para el modelado | 8 | 0:35 | 3:55 |
| Todos los modelos | 9 | 0:40 | 4:35 |
| XGBoost ganador | 10–15 | 3:10 | 7:45 |
| SuperLearner | 16–17 | 1:00 | 8:45 |
| Conclusiones, referencias e IA | 18–19 | 0:40 | 9:25 |

# Guion, diapositiva a diapositiva

## 1 · Portada (10 s)

> Buenos días. Somos el grupo 4: [nombres]. Presentamos nuestro modelo para predecir el gasto de los
> viajes de la Encuesta de Turismo de Residentes. Todo el código está en el GitHub de la portada.

## 2 · Entendimiento del negocio (35 s)

> El problema es predecir el gasto total de cada viaje a partir de cómo es el viaje y el viajero. En la
> práctica sirve para estimar el gasto turístico cuando falta la respuesta, o para anticiparlo según el
> tipo de viaje. El objetivo principal es el menor RMSE en viajes nuevos, la métrica de Kaggle. Además
> controlamos el MAE, el MAPE, el R² y el sesgo, y como KPI de negocio, el error en el 5 % de viajes
> más caros, que son los que deciden el RMSE.

**Señalar**: los KPIs de la derecha.

## 3 · Framework metodológico: CRISP-DM (30 s)

> Seguimos CRISP-DM, y cada fase corresponde a una parte del código: la comprensión y limpieza de los
> datos en los scripts 01 y 02, la preparación del 02 al 05, el modelado del 06 al 10 y la evaluación
> con validación cruzada. No fue lineal: la flecha discontinua es la iteración más importante, cuando
> al evaluar el XGBoost volvimos a la preparación y creamos la distancia en kilómetros.

**Señalar**: la flecha discontinua y los responsables de cada fase.

## 4 · Preprocesado: valores perdidos y duplicados (35 s)

> Lo primero fue separar lo que falta de verdad de las preguntas que no aplican: 14 reglas convierten
> esos NA en «No aplica». Quedan datos perdidos reales en solo el 3,4 % de los viajes. Little rechaza
> que sean completamente aleatorios y dependen del motivo del viaje: son MAR, así que se imputan. kNN,
> MIMMI y MICE imputaban valores imposibles; missForest es coherente y el más preciso. Los 349 grupos de
> viajes duplicados se quedan, porque el test también los tiene, pero los folds se hacen por grupos.

**Señalar**: la columna «Imposibles» y la fila de missForest.

## 5 · Preprocesado: atípicos y análisis exploratorio (35 s)

> Los atípicos se buscaron con métodos univariantes y multivariantes y se revisaron uno a uno: son
> raros, pero reales, como estancias largas o viajes caros al extranjero. Eliminarlos o recortarlos
> empeora mucho el error, hasta 88 euros, porque el test también los tiene: se quedan todos. Del
> exploratorio: el gasto es muy asimétrico, con media de 509 euros y mediana de 346, y lo que más se
> relaciona con él son las noches, aunque crece menos que proporcionalmente.

**Señalar**: la tabla de detección y el gráfico de noches.

## 6 · Ingeniería de variables (35 s)

> Creamos variables con la lógica del gasto: logaritmo y tramos de las noches, indicadores como si el
> destino está en la propia comunidad, recuentos y la frecuencia de la provincia. Cada una se evaluó con
> un wrapper: se añade al random forest ajustado y se mide con validación cruzada. Juntas bajan el error
> de 187,3 a 180,7 euros, en los cinco folds. La más útil, MISMA_CCAA, es una distancia muy tosca, así
> que añadimos la distancia real en kilómetros, que acabó siendo la variable más importante.

**Señalar**: MISMA_CCAA arriba y DIST_KM abajo.

## 7 · Base de datos preprocesada (20 s)

> La base final tiene 6.034 viajes de train y 1.509 de test, y 99 predictores, que en el XGBoost son
> 431 columnas one-hot. Eliminamos cinco variables sin información, añadimos doce y no queda ningún
> valor perdido. El objetivo se deja en euros.

## 8 · Preparación para el modelado (35 s)

> Validamos con cinco folds por grupos de duplicados, los mismos para todo el proyecto: en cada vuelta
> se entrena con cuatro y se evalúa en el quinto, nuestro test interno. Con esas predicciones elegimos
> hiperparámetros, variables y modelo, y un cambio solo se adopta si baja el RMSE más de un euro. La
> nota pública no decide nada: con 755 viajes tiene unos diez euros de ruido. No hay balanceo, porque
> es una regresión.

**Señalar**: el recorrido del diagrama, de train a Kaggle.

## 9 · Todos los modelos probados (40 s)

> Esta tabla resume todos los modelos, evaluados con los mismos folds. Partimos del modelo nulo, 558
> euros, y del random forest por defecto, 223. El random forest ajustado baja a 179; el GLM, el GAM, el
> SVR y el kNN quedan por detrás de los árboles. Los mejores son los XGBoost: el ganador baja a 154,9
> euros, con un R² de 0,92 y la mejor nota de Kaggle del equipo, 177,31. En azul, el SuperLearner, que
> combina varios modelos y tiene la mejor puntuación interna, 152,4; al final explicamos por qué no es
> el modelo final.

**Señalar**: la fila en negrita y la azul.

## 10 · XGBoost ganador: estrategia, predictores y parámetros (40 s)

> El ganador es un XGBoost con pérdida Tweedie, que trabaja en escala multiplicativa, como se forma el
> gasto: noches por personas por precio. Árboles de seis niveles, el 60 % de variables y de viajes en
> cada árbol, 1.100 árboles, una restricción de monotonía en las noches y una corrección del sesgo. Lo
> que más pesa es la distancia, las noches y el alojamiento. Un aviso: la satisfacción con el viaje no
> tiene sentido lógico como predictor, porque se conoce después del viaje. La mantenemos porque el test
> la tiene, y quitarla solo cuesta 0,6 euros.

**Señalar**: la tabla de parámetros y el recuadro de la satisfacción (**decirlo siempre**: lo pidió el
profesor).

## 11 · XGBoost ganador: ajuste por etapas (35 s)

> Lo ajustamos por etapas, siempre con validación cruzada. Primero la pérdida: la Tweedie gana al error
> cuadrático por más de cinco euros. Después el tamaño de los árboles, la aleatorización y la tasa de
> aprendizaje. El giro fue la restricción de monotonía: impide que el modelo aprenda que más noches
> abaratan un viaje, y con ella los árboles profundos dejan de sobreajustar, de tres a seis niveles.
> Con la corrección del sesgo, el error final es de 154,9 euros.

**Señalar**: las etapas 5 y 6.

## 12 · XGBoost ganador: número de árboles y estabilidad (30 s)

> El número de árboles se eligió con esta curva. Con más árboles, el error en train sigue bajando, pero
> el de validación cruzada tiene su mínimo en 1.100 y después sube: a partir de ahí el modelo ajustaría
> ruido. Y es estable: con cuatro semillas, el error está entre 154,9 y 156,5 euros, y la restricción de
> monotonía mejora con todas.

**Señalar**: la línea naranja del gráfico de la derecha.

## 13 · XGBoost ganador: resultados y sobreajuste (35 s)

> En el test interno: RMSE de 154,9 euros, MAE de 80, MAPE del 18 % y R² de 0,92, sin sesgo; el 57 %
> de los viajes, con un error menor de 50 euros. En train el error es mucho menor, 52 euros, pero no es
> un sobreajuste dañino: en el gráfico, las configuraciones con menos diferencia entre train y test
> predicen peor. Elegimos el mínimo del error en test interno. En Kaggle, 177,31: segundos de cinco.

**Señalar**: la columna de test interno y el círculo naranja del gráfico.

## 14 · XGBoost ganador: dónde acierta y dónde falla (25 s)

> Acierta bien los viajes normales: la mitad, con menos de 39 euros de error. El límite está en el 5 %
> más caro, que concentra el 58 % del error y se predice unos 190 euros por debajo. En su mayor parte no
> lo explica ninguna variable: dos viajes iguales en la encuesta pueden gastar mil y cuatro mil euros.

**Señalar**: la barra roja del 5 % más caro.

## 15 · XGBoost ganador: qué ha aprendido (25 s)

> Para interpretarlo usamos la importancia y la dependencia parcial. Lo que más pesa es la escala del
> viaje: distancia, noches y alojamiento, y tres de las diez primeras variables son nuestras. El gasto
> previsto sube deprisa la primera semana y nunca baja con más noches, gracias a la restricción; y las
> islas son el destino más caro, sobre todo por la distancia.

## 16 · La alternativa: el SuperLearner (30 s)

> También combinamos modelos con un SuperLearner, como en el laboratorio. Una media solo mejora al mejor
> modelo si se equivocan en viajes distintos, así que añadimos otras familias del temario: un GLM
> penalizado, un GAM, un SVR y un kNN. Con validación cruzada anidada, la combinación da un 54 % al
> XGBoost y un 25 % al SVR, y consigue la mejor puntuación interna: 152,4 euros.

**Señalar**: la fila del SuperLearner.

## 17 · XGBoost ganador frente al SuperLearner (30 s)

> ¿Por qué no es el modelo final? Mejora 2,5 euros de media, pero solo en tres de los cinco folds, y en
> el bootstrap su intervalo incluye el cero: no cumple la regla que fijamos antes de verlo. Además
> pierde la garantía de monotonía, es más difícil de interpretar y en Kaggle sacó 184 frente a 177. Por
> eso el XGBoost es el modelo final, y el SuperLearner, nuestro segundo envío.

**Señalar**: las filas «Folds en que gana» y «Bootstrap».

## 18 · Conclusiones (30 s)

> Para terminar: lo que más mejoró el modelo fue entender el gasto, con la distancia, la pérdida Tweedie
> y la monotonía, más que complicar el algoritmo. El límite está en los viajes caros, que la encuesta no
> explica. La validación cruzada por grupos nos permitió decidir y defender cada paso. Y no todo lo
> razonable mejora, ni todo lo que mejora es consistente o tiene sentido, como la satisfacción.

## 19 · Referencias y declaración del uso de la IA (10 s)

> Aquí están las referencias y la declaración del uso de la IA: usamos Claude como apoyo en la
> programación y la redacción, y cada decisión se validó con los criterios que hemos explicado. Muchas
> gracias.

# Si vais justos de tiempo

- **Diapositiva 7** (metadatos): una frase, 10 s («99 predictores, ningún valor perdido, el objetivo en
  euros»).
- **Diapositiva 11** (etapas): solo la monotonía, 20 s.
- **Diapositivas 14 y 15**: solo el recuadro o la primera frase, 15 s cada una.
- **No recortéis nunca** la 9, la 10 (con la satisfacción), la 13 ni la 17: el modelo, sus parámetros,
  los resultados en train y test interno y el sobreajuste son lo que la pauta pide expresamente.

# Preguntas probables

**¿Por qué no el SuperLearner, si tiene mejor validación cruzada?** Mejora 2,5 € de media, pero solo en
3 de 5 folds, y el intervalo bootstrap (de −6,1 a +1,5 €) incluye el cero. La regla para combinaciones
se fijó antes de verlo: más de 1 € y al menos 4 folds. Además pierde la monotonía y la interpretación.
Queda como segundo envío final. *Anexo: «SuperLearner: ¿es una mejora de verdad?».*

**¿Por qué usáis la satisfacción si no tiene sentido?** Porque el test la tiene y mejora algo la
predicción, con la conformidad del profesor. Pero el modelo apenas depende de ella: pesa un 0,1 % de la
ganancia y quitarla cuesta 0,6 € de media con cuatro semillas. En un uso real habría que quitarla.
*Anexo: «La satisfacción con el viaje».*

**Train 52 € y test interno 155 €: ¿no es sobreajuste?** La diferencia por sí sola no lo demuestra: las
configuraciones más regularizadas, con menos diferencia, predicen peor viajes nuevos (infraajuste). Lo
que se vigila es el error de validación cruzada, y la curva muestra que con más árboles empezaría a
subir. *Diapositivas 12 y 13.*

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

**¿Cómo se calcula la distancia?** Fórmula del haversine entre el principal centro de población de la
comunidad de residencia y la capital de la provincia de destino; en el extranjero, un punto por zona.

**¿Y el random forest?** Con mtry = 9, las noches solo entraban en 1 de cada 10 cortes; con mtry = 60 y
hojas de un viaje, el error bajó de 222,8 a 187,3 €. *Anexo: «Random forest: baseline y ajustado».*

**¿Por qué no redes neuronales?** No se han estudiado en la asignatura y las pautas no las aceptan:
todos nuestros modelos son del temario.

**¿Qué haríais con más tiempo o más datos?** Lo que falta para los viajes caros no está en la encuesta:
la provincia de origen o el precio del alojamiento ayudarían más que otro algoritmo.

**¿Cómo habéis usado la IA?** Como apoyo para programar, revisar los análisis y redactar. Cada decisión
se tomó con la validación cruzada y las reglas explicadas, y todo es reproducible desde el GitHub.

# Antes del 17 de diciembre

- Completar lo que sale en rojo en la portada y en CRISP-DM (integrantes y responsables).
- Fusionar las ramas en `main` y dar acceso al profesor al GitHub: es privado.
- Marcar los dos envíos finales en Kaggle antes de las 14:00 del 17/12.
- Ensayar con cronómetro.
