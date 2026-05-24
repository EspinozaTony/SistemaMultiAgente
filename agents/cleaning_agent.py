"""
Agente 2 – Limpieza de Datos

Responsabilidades:
  - Imputar valores nulos:
      · Columnas numéricas → mediana (robusta a outliers)
      · Columnas categóricas → moda
  - Eliminar filas duplicadas.
  - Codificar variables categóricas (LabelEncoder para columnas de alta
    cardinalidad, One-Hot para columnas con ≤ max_ohe_cardinality categorías).
  - Convertir columnas de fecha a características numéricas (año, mes, día).
  - Generar un reporte detallado de todos los cambios realizados.

El agente es tolerante a errores y emite advertencias sin detener el pipeline.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from utils.data_utils import (
    detect_categorical_columns,
    detect_numeric_columns,
    detect_target_column,
)

warnings.filterwarnings("ignore")

# Máximo de categorías para aplicar One-Hot Encoding
MAX_OHE_CARDINALITY = 10
# Máximo de columnas One-Hot generadas (para no explotar el dataset)
MAX_OHE_TOTAL_COLS = 50


def _try_parse_dates(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Detecta columnas que parecen fechas (object) y las convierte a
    características numéricas: año, mes, día del mes.
    Retorna el DataFrame modificado y la lista de columnas convertidas.
    """
    converted = []
    for col in df.select_dtypes(include=["object"]).columns:
        sample = df[col].dropna().head(100)
        if sample.empty:
            continue
        try:
            parsed = pd.to_datetime(sample, infer_datetime_format=True, errors="coerce")
            if parsed.notna().mean() >= 0.8:  # ≥80% parseable → es fecha
                df[col] = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
                df[f"{col}_year"]  = df[col].dt.year.astype("Int64")
                df[f"{col}_month"] = df[col].dt.month.astype("Int64")
                df[f"{col}_day"]   = df[col].dt.day.astype("Int64")
                df.drop(columns=[col], inplace=True)
                converted.append(col)
        except Exception:
            continue
    return df, converted


def run_cleaning_agent(
    df: pd.DataFrame,
    target_col: str | None = None,
) -> dict[str, Any]:
    """
    Ejecuta la limpieza completa del DataFrame.

    Parámetros
    ----------
    df         : DataFrame original (o resultado de EDA).
    target_col : Nombre de la columna objetivo. Si es None, se detecta.

    Retorna
    -------
    dict con claves:
        - df_clean      : pd.DataFrame limpio
        - report        : dict con estadísticas de limpieza
        - messages      : lista de mensajes explicativos
        - encodings     : dict columna → método de encoding aplicado
        - target_col    : columna objetivo confirmada
    """
    messages: list[str] = []
    report: dict[str, Any] = {}
    encodings: dict[str, str] = {}
    feature_meta: dict[str, Any] = {}  # Metadata para el predictor manual

    # ── Copia de trabajo ──────────────────────────────────────────────────────
    df = df.copy()
    initial_shape = df.shape

    # ── Detectar columna objetivo ─────────────────────────────────────────────
    if target_col is None:
        target_col = detect_target_column(df)
    report["target_col"] = target_col

    # ── 1. Eliminar columnas completamente vacías ─────────────────────────────
    all_null_cols = df.columns[df.isnull().all()].tolist()
    if all_null_cols:
        df.drop(columns=all_null_cols, inplace=True)
        messages.append(
            f"🗑️ Se eliminaron {len(all_null_cols)} columnas completamente vacías: "
            f"{', '.join(all_null_cols)}"
        )
    report["cols_eliminadas_vacias"] = all_null_cols

    # ── 2. Detectar y convertir fechas ───────────────────────────────────────
    df, date_cols = _try_parse_dates(df)
    if date_cols:
        messages.append(
            f"📅 Columnas de fecha convertidas a año/mes/día: {', '.join(date_cols)}"
        )
    report["columnas_fecha_convertidas"] = date_cols

    # ── 3. Eliminar duplicados ────────────────────────────────────────────────
    n_dup = df.duplicated().sum()
    if n_dup > 0:
        df.drop_duplicates(inplace=True)
        df.reset_index(drop=True, inplace=True)
        messages.append(f"🗑️ Se eliminaron **{n_dup}** filas duplicadas.")
    else:
        messages.append("✅ No se encontraron duplicados.")
    report["duplicados_eliminados"] = int(n_dup)

    # ── 3b. Capturar rangos de columnas numéricas (para predictor manual) ──────
    for _col in df.select_dtypes(include=[np.number]).columns:
        if _col != target_col:
            _s = df[_col].dropna()
            if len(_s) > 0:
                feature_meta[_col] = {
                    "type":   "numeric",
                    "min":    round(float(_s.min()), 4),
                    "max":    round(float(_s.max()), 4),
                    "median": round(float(_s.median()), 4),
                    "mean":   round(float(_s.mean()), 4),
                }

    # ── 4. Imputación de valores nulos ────────────────────────────────────────
    null_before = df.isnull().sum()
    imputed: dict[str, dict] = {}

    # 4a. Columnas numéricas → mediana
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        n_null = df[col].isnull().sum()
        if n_null > 0:
            fill_val = df[col].median()
            if pd.isna(fill_val):
                fill_val = 0.0
            df[col].fillna(fill_val, inplace=True)
            imputed[col] = {"tipo": "mediana", "valor": round(float(fill_val), 4),
                            "nulos_imputados": int(n_null)}

    # 4b. Columnas categóricas → moda
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        n_null = df[col].isnull().sum()
        if n_null > 0:
            mode_vals = df[col].mode()
            fill_val = mode_vals[0] if len(mode_vals) > 0 else "UNKNOWN"
            df[col].fillna(fill_val, inplace=True)
            imputed[col] = {"tipo": "moda", "valor": str(fill_val),
                            "nulos_imputados": int(n_null)}

    null_after = df.isnull().sum().sum()
    report["imputacion"] = imputed
    if imputed:
        messages.append(
            f"🔧 Se imputaron valores nulos en **{len(imputed)}** columnas "
            f"({int(null_before.sum())} nulos → {null_after} nulos)."
        )
    else:
        messages.append("✅ No había valores nulos que imputar.")

    # ── 5. Encoding de variables categóricas ──────────────────────────────────
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    # No codificar target si fuera string
    if target_col and target_col in cat_cols:
        cat_cols.remove(target_col)

    ohe_total_new_cols = 0
    for col in cat_cols:
        n_unique = df[col].nunique()
        col_str = df[col].astype(str)

        # OHE para baja cardinalidad (siempre que no explote el dataset)
        if n_unique <= MAX_OHE_CARDINALITY and ohe_total_new_cols + n_unique <= MAX_OHE_TOTAL_COLS:
            dummies = pd.get_dummies(col_str, prefix=col, dtype=float)
            feature_meta[col] = {
                "type":       "ohe",
                "categories": sorted(col_str.dropna().unique().tolist()),
                "ohe_cols":   list(dummies.columns),
                "prefix":     col,
            }
            df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
            encodings[col] = f"One-Hot ({n_unique} categorías)"
            ohe_total_new_cols += n_unique
        else:
            # Label Encoding para alta cardinalidad
            le = LabelEncoder()
            _unique_vals = sorted(col_str.unique().tolist())
            _le_map = {v: int(i) for i, v in enumerate(_unique_vals)}
            feature_meta[col] = {
                "type":       "label",
                "categories": _unique_vals,
                "le_mapping": _le_map,
            }
            df[col] = le.fit_transform(col_str)
            encodings[col] = f"Label ({n_unique} categorías únicas)"

    if encodings:
        messages.append(
            f"🔡 Se codificaron **{len(encodings)}** columnas categóricas."
        )
    else:
        messages.append("ℹ️ No había columnas categóricas para codificar.")

    # ── 6. Asegurar que todas las columnas sean numéricas (excepto posibles IDs) ──
    remaining_obj = df.select_dtypes(include=["object"]).columns.tolist()
    for col in remaining_obj:
        # Intentar conversión numérica
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().mean() >= 0.5:
            df[col] = converted
            df[col].fillna(df[col].median(), inplace=True)
            _s = df[col].dropna()
            feature_meta[col] = {
                "type":   "numeric",
                "min":    round(float(_s.min()), 4),
                "max":    round(float(_s.max()), 4),
                "median": round(float(_s.median()), 4),
                "mean":   round(float(_s.mean()), 4),
            }
        else:
            # Último recurso: Label Encoding
            _col_str = df[col].astype(str)
            _unique_vals = sorted(_col_str.unique().tolist())
            _le_map = {v: int(i) for i, v in enumerate(_unique_vals)}
            feature_meta[col] = {
                "type":       "label",
                "categories": _unique_vals,
                "le_mapping": _le_map,
            }
            le = LabelEncoder()
            df[col] = le.fit_transform(_col_str)
            encodings[col] = "Label (fallback)"

    # ── 7. Reporte final ──────────────────────────────────────────────────────
    report.update({
        "shape_inicial":  list(initial_shape),
        "shape_final":    list(df.shape),
        "filas_finales":  int(df.shape[0]),
        "cols_finales":   int(df.shape[1]),
        "encodings":      encodings,
        "nulos_restantes": int(df.isnull().sum().sum()),
    })

    messages.append(
        f"✅ Limpieza completada: {initial_shape[0]}×{initial_shape[1]} → "
        f"{df.shape[0]}×{df.shape[1]}"
    )

    return {
        "df_clean":        df,
        "report":          report,
        "messages":        messages,
        "encodings":       encodings,
        "target_col":      target_col,
        "feature_metadata": feature_meta,
    }
