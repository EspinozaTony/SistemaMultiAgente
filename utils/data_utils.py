"""
Utilidades compartidas para el sistema multiagente de análisis de ventas.
"""
import pandas as pd
import numpy as np
import chardet
import io
from typing import Optional


# ─────────────────────────────────────────────
# Palabras clave para detectar columna objetivo
# ─────────────────────────────────────────────
TARGET_KEYWORDS = [
    "sales", "venta", "ventas", "revenue", "ingreso", "ingresos",
    "price", "precio", "amount", "monto", "total", "value", "valor",
    "quantity", "cantidad", "profit", "ganancia", "income",
]

NUMERIC_THRESHOLD = 0.8  # 80% de valores deben ser numéricos


def load_dataframe(file_obj, filename: str) -> pd.DataFrame:
    """
    Carga un DataFrame desde un archivo CSV o Excel con detección
    automática de encoding y separador. Robusto a distintos formatos.
    """
    ext = filename.rsplit(".", 1)[-1].lower()

    if ext in ("xlsx", "xls"):
        try:
            df = pd.read_excel(file_obj, engine="openpyxl" if ext == "xlsx" else "xlrd")
        except Exception:
            df = pd.read_excel(file_obj)
        return df

    # CSV – detección de encoding
    raw = file_obj.read()
    detected = chardet.detect(raw)
    encoding = detected.get("encoding") or "utf-8"

    separators = [",", ";", "\t", "|"]
    last_error = None

    for sep in separators:
        for enc in [encoding, "utf-8", "latin-1", "cp1252"]:
            try:
                df = pd.read_csv(
                    io.BytesIO(raw),
                    sep=sep,
                    encoding=enc,
                    on_bad_lines="skip",
                    low_memory=False,
                )
                # Verificar que tiene más de una columna o al menos datos
                if df.shape[1] > 0 and df.shape[0] > 0:
                    return df
            except Exception as e:
                last_error = e
                continue

    raise ValueError(f"No se pudo leer el archivo. Último error: {last_error}")


def detect_target_column(df: pd.DataFrame) -> Optional[str]:
    """
    Detecta automáticamente la columna objetivo (ventas/precio).
    Prioridad: nombre coincidente > última columna numérica.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        return None

    # Buscar por nombre
    lower_cols = {c.lower(): c for c in numeric_cols}
    for kw in TARGET_KEYWORDS:
        for col_lower, col_orig in lower_cols.items():
            if kw in col_lower:
                return col_orig

    # Fallback: última columna numérica
    return numeric_cols[-1]


def detect_categorical_columns(df: pd.DataFrame, target_col: Optional[str] = None) -> list:
    """Devuelve columnas categóricas (object/category) excluyendo el target."""
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if target_col and target_col in cat_cols:
        cat_cols.remove(target_col)
    return cat_cols


def detect_numeric_columns(df: pd.DataFrame, target_col: Optional[str] = None) -> list:
    """Devuelve columnas numéricas excluyendo el target."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col and target_col in num_cols:
        num_cols.remove(target_col)
    return num_cols


def safe_sample(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Muestra segura de filas."""
    return df.head(min(n, len(df)))
