"""Entrena el clasificador de demostración para el dataset académico."""
from __future__ import annotations

import io
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
CSV_PATH = BASE / "alumnos.csv"
MODEL_PATH = BASE / "modelo_riesgo.pkl"
FEATURES = ["asistencia", "promedio", "horas_estudio"]
TARGET = "riesgo"


def load_dataset(path: Path) -> pd.DataFrame:
    """Lee CSV normal y recupera el caso de filas completas entre comillas."""
    try:
        df = pd.read_csv(path, sep=",")
        if len(df.columns) == 1 and "," in str(df.columns[0]):
            cleaned = "\n".join(line.strip().strip('"') for line in path.read_text(encoding="utf-8-sig").splitlines())
            df = pd.read_csv(io.StringIO(cleaned), sep=",")
        return df
    except pd.errors.ParserError:
        cleaned = "\n".join(line.strip().strip('"') for line in path.read_text(encoding="utf-8-sig").splitlines())
        return pd.read_csv(io.StringIO(cleaned), sep=",")


def main() -> None:
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"No se encontró el dataset: {CSV_PATH}")

    df = load_dataset(CSV_PATH)
    df.columns = df.columns.astype(str).str.strip().str.lower()
    print(f"Registros leidos: {len(df)}")
    print(f"Columnas detectadas: {df.columns.tolist()}")

    missing = [name for name in FEATURES + [TARGET] if name not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")

    df = df[FEATURES + [TARGET]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(df) < 10:
        raise ValueError(f"Se requieren al menos 10 filas completas; quedaron {len(df)}.")
    df[TARGET] = df[TARGET].astype(int)
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("La columna 'riesgo' debe contener las dos clases: 0 y 1.")
    if (not bool(df["asistencia"].between(0, 100).all()) or
            not bool(df["promedio"].between(0, 10).all()) or
            not bool(df["horas_estudio"].between(0, 30).all())):
        raise ValueError("Hay valores fuera de rango en asistencia, promedio u horas_estudio.")

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"Filas completas usadas: {len(df)}")
    print(f"Accuracy de prueba: {accuracy:.2%} ({len(y_test)} casos de prueba)")
    print("Matriz de confusión [clase 0, clase 1]:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))
    print(classification_report(y_test, predictions, labels=[0, 1], target_names=["Bajo riesgo", "Riesgo alto"], zero_division=0))
    print("Nota: con 20 filas, estas métricas son inestables y solo ilustrativas.")

    joblib.dump(model, MODEL_PATH)
    print(f"Modelo guardado: {MODEL_PATH}")
    print(f"Versión de scikit-learn: {sklearn.__version__}")


if __name__ == "__main__":
    main()
