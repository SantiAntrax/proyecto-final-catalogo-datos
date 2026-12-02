# Evaluador Académico (demostración)

Proyecto educativo que carga `alumnos.csv`, entrena un `RandomForestClassifier`, guarda `modelo_riesgo.pkl` y ofrece un panel Streamlit con asesoría opcional de Groq.

> **Uso didáctico únicamente.** El dataset tiene 20 filas sintéticas y no sirve para evaluar ni tomar decisiones sobre estudiantes reales. La probabilidad es una estimación de un clasificador pequeño, no una medida validada de riesgo.

## Preparación local en Windows

Abre PowerShell en esta carpeta y ejecuta:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python entrenar.py
python -m streamlit run app.py
```

El entrenamiento imprime accuracy, matriz de confusión y reporte por clase. Con solo 4 registros de prueba, las métricas cambian mucho según la partición; no interpretes un resultado alto como evidencia de validez real.

## Configurar Groq localmente

1. Crea una API key desde [Groq Console](https://console.groq.com/keys).
2. Crea `.streamlit/secrets.toml` en esta carpeta y guarda allí:

   ```toml
   GROQ_API_KEY = "tu_clave"
   ```

3. No subas `secrets.toml` a GitHub. `.gitignore` ya lo excluye.
4. En la app, primero pulsa **Evaluar** y luego **Generar orientación con Groq**.

La app envía a Groq solo los tres valores numéricos ingresados y la clasificación estimada, cuando el usuario pulsa el botón de orientación. No ingreses datos identificables.

## Despliegue en Streamlit Community Cloud

Sube `alumnos.csv`, `entrenar.py`, `app.py`, `requirements.txt`, `.gitignore`, `README.md` y `modelo_riesgo.pkl` al repositorio. En la configuración de la app en Streamlit Cloud, agrega el secreto:

```toml
GROQ_API_KEY = "tu_clave"
```

`modelo_riesgo.pkl` se genera al ejecutar `python entrenar.py`. Se fija la versión de scikit-learn en requirements para mantener compatibilidad de serialización entre entrenamiento y despliegue.
