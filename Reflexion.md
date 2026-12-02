# Reflexión pedagógica

1. **¿Por qué puede predecir sin escribir reglas `if/else`?**  
   El algoritmo ajusta un conjunto de árboles a ejemplos etiquetados. Cada árbol aprende divisiones de las variables que ayudan a separar las clases. La predicción combina esas divisiones aprendidas. No significa que haya descubierto causas ni reglas universales.

2. **¿Para qué sirve `dropna()`?**  
   Quita filas que tienen valores ausentes en las variables usadas para entrenar. Muchos estimadores de scikit-learn no aceptan valores faltantes directamente. También es importante revisar cuántas filas se eliminan, porque descartar muchos registros puede sesgar el conjunto.

3. **¿Por qué no se vuelve a entrenar al presionar el botón?**  
   El entrenamiento se hace una vez en `entrenar.py` y se guarda en `modelo_riesgo.pkl`. La app carga ese objeto persistido y llama a `predict` y `predict_proba`; no recalcula el ajuste del modelo en cada interacción.

4. **¿Qué hace ML y qué hace Groq?**  
   El clasificador estima la clase y su probabilidad a partir de los valores numéricos. Groq redacta sugerencias en lenguaje natural a partir de los valores y la clasificación. La respuesta de Groq no verifica ni mejora la validez estadística del modelo.
