"""Dashboard demostrativo de clasificación académica y orientación con Groq."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "modelo_riesgo.pkl"
FEATURES = ["asistencia", "promedio", "horas_estudio"]

st.set_page_config(page_title="Evaluador Académico (demo)", page_icon="📘", layout="centered")
st.title("📘 Evaluador Académico · Demostración")
st.write("Clasificador de ejemplo con Random Forest y orientación opcional con Groq.")
st.warning(
    "Este proyecto usa solo 20 registros didácticos. No es una evaluación validada y no debe "
    "usarse para decidir sobre estudiantes reales. La probabilidad es una estimación del modelo, no una garantía."
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as exc:
    st.error(f"No se pudo cargar el modelo. Desde esta carpeta ejecuta `python entrenar.py`. Detalle: {exc}")
    st.stop()

with st.form("student_form"):
    st.subheader("Datos de demostración")
    attendance = st.slider("Asistencia (%)", 0, 100, 80)
    average = st.number_input("Promedio (0–10)", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
    study_hours = st.slider("Horas de estudio por semana", 0, 30, 8)
    submitted = st.form_submit_button("Evaluar")

if submitted:
    values = {"asistencia": attendance, "promedio": average, "horas_estudio": study_hours}
    st.session_state["evaluated_values"] = values
    row = pd.DataFrame([values], columns=FEATURES)
    st.session_state["predicted_risk"] = int(model.predict(row)[0])
    probs = model.predict_proba(row)[0]
    risk_index = list(model.classes_).index(1)
    st.session_state["risk_probability"] = float(probs[risk_index])

if "predicted_risk" in st.session_state:
    risk = st.session_state["predicted_risk"]
    p_risk = st.session_state["risk_probability"]
    if risk == 1:
        st.error(f"Riesgo alto según el modelo · probabilidad estimada: {p_risk:.1%}")
        status = "clasificado como riesgo alto por el modelo"
    else:
        st.success(f"Riesgo bajo según el modelo · probabilidad estimada de riesgo alto: {p_risk:.1%}")
        status = "clasificado como riesgo bajo por el modelo"

    if st.button("Generar orientación con Groq"):
        try:
            api_key = st.secrets["GROQ_API_KEY"]
            from groq import Groq

            client = Groq(api_key=api_key)
            available = [item.id for item in client.models.list().data]
            excluded = ("whisper", "guard", "tts", "playai", "embed", "orpheus", "canopylabs", "audio", "speech", "safeguard")
            chat_candidates = [name for name in available if not any(term in name.lower() for term in excluded)]
            if not chat_candidates:
                raise RuntimeError("No se encontraron modelos de chat elegibles para esta cuenta.")

            preferred = (
                "openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b",
                "llama-3.3-70b-versatile", "llama-3.1-8b-instant",
            )
            chat_model = next((name for name in preferred if name in chat_candidates), None)
            if chat_model is None:
                chat_model = next(
                    (name for name in chat_candidates if any(tag in name.lower() for tag in ("instruct", "-it", "chat", "versatile", "instant"))),
                    None,
                )
            if chat_model is None:
                raise RuntimeError("Groq listó modelos, pero no se identificó uno de chat compatible. Revisa los modelos activos de tu cuenta.")

            values = st.session_state["evaluated_values"]
            system_prompt = (
                "Eres un tutor académico empático. Ofrece orientación general, concreta y respetuosa. "
                "No hagas diagnósticos, no atribuyas causalidad ni presentes el resultado como una decisión real. "
                "Aclara que la clasificación proviene de una demostración con pocos datos."
            )
            user_prompt = (
                "Usa estos datos sintéticos de una demostración académica para redactar una orientación breve en español.\n"
                f"Asistencia: {values['asistencia']}%; promedio: {values['promedio']}/10; "
                f"horas de estudio: {values['horas_estudio']} por semana.\n"
                f"Clasificación del modelo: {status}.\n"
                "Incluye un resumen prudente y tres sugerencias prácticas de apoyo. Evita etiquetar a la persona."
            )
            with st.spinner("Generando sugerencias con Groq…"):
                response = client.chat.completions.create(
                    model=chat_model,
                    messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                    temperature=0.4,
                    max_tokens=700,
                )
            st.caption(f"Modelo: `{chat_model}`")
            st.markdown(response.choices[0].message.content)
        except Exception as exc:
            st.info(f"La predicción de ML está disponible; no se pudo generar orientación con Groq: {exc}")
