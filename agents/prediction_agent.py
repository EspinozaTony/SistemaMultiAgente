"""
Agente 3 – Modelo Predictivo

Responsabilidades:
  - Separar features (X) y objetivo (y) del dataset limpio.
  - Escalar features con StandardScaler.
  - Entrenar dos modelos: Regresión Lineal y Árbol de Decisión.
  - Evaluar ambos modelos con RMSE y R² (validación cruzada 5-fold).
  - Seleccionar el mejor modelo (menor RMSE).
  - Generar predicciones y construir visualizaciones:
      · Comparación de RMSE/R² entre modelos.
      · Predicciones vs. valores reales (scatter).
      · Top-10 características más importantes (si aplica).
      · Predicciones interpretables por categoría (si existe).

Todas las imágenes se retornan en base64 para Streamlit.
"""

from __future__ import annotations

import io
import base64
import warnings
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ── Paleta ───────────────────────────────────────────────────────────────────
PALETTE = {
    "primary":   "#6C63FF",
    "secondary": "#48CFB2",
    "accent":    "#FF6B6B",
    "gold":      "#FFD93D",
    "bg":        "#1E1E2E",
    "surface":   "#2A2A3E",
    "text":      "#E0E0F0",
    "grid":      "#3A3A5C",
}

# ── Helpers ──────────────────────────────────────────────────────────────────

def _fig_to_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    enc = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return enc


def _dark_ax(ax: plt.Axes, fig: plt.Figure) -> None:
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])
    ax.tick_params(colors=PALETTE["text"], labelsize=9)
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])
    ax.title.set_color(PALETTE["text"])
    for sp in ax.spines.values():
        sp.set_edgecolor(PALETTE["grid"])
    ax.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.5, alpha=0.6)


# ── Visualizaciones ──────────────────────────────────────────────────────────

def _plot_model_comparison(results: dict) -> str:
    """Gráfico de barras: RMSE y R² para ambos modelos."""
    models = list(results.keys())
    rmse_vals = [results[m]["rmse"] for m in models]
    r2_vals   = [results[m]["r2"]   for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.patch.set_facecolor(PALETTE["bg"])

    colors = [PALETTE["primary"], PALETTE["secondary"]]

    # RMSE
    bars1 = ax1.bar(x, rmse_vals, width=0.5, color=colors, edgecolor=PALETTE["bg"], linewidth=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels(models, fontsize=9)
    ax1.set_title("RMSE (menor = mejor)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("RMSE", fontsize=9)
    _dark_ax(ax1, fig)
    for bar, val in zip(bars1, rmse_vals):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(rmse_vals)*0.01,
                 f"{val:.4f}", ha="center", va="bottom", color=PALETTE["text"], fontsize=9)

    # R²
    bars2 = ax2.bar(x, r2_vals, width=0.5, color=colors, edgecolor=PALETTE["bg"], linewidth=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels(models, fontsize=9)
    ax2.set_title("R² (mayor = mejor)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("R²", fontsize=9)
    _dark_ax(ax2, fig)
    for bar, val in zip(bars2, r2_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, max(bar.get_height() + max(r2_vals)*0.01, 0),
                 f"{val:.4f}", ha="center", va="bottom", color=PALETTE["text"], fontsize=9)

    fig.suptitle("Comparación de Modelos", fontsize=14, fontweight="bold",
                 color=PALETTE["text"], y=1.02)
    fig.tight_layout()
    return _fig_to_b64(fig)


def _plot_predictions_vs_actual(y_test: np.ndarray, y_pred: np.ndarray,
                                 model_name: str) -> str:
    """Scatter: predicciones vs valores reales con línea ideal."""
    fig, ax = plt.subplots(figsize=(7, 5))
    _dark_ax(ax, fig)

    ax.scatter(y_test, y_pred, alpha=0.55, color=PALETTE["primary"],
               edgecolors=PALETTE["bg"], linewidth=0.4, s=35, label="Predicciones")

    lims = [
        min(y_test.min(), y_pred.min()),
        max(y_test.max(), y_pred.max()),
    ]
    ax.plot(lims, lims, color=PALETTE["accent"], linewidth=2, linestyle="--", label="Ideal")

    ax.set_xlabel("Valores Reales", fontsize=10)
    ax.set_ylabel("Predicciones", fontsize=10)
    ax.set_title(f"Predicciones vs Reales — {model_name}", fontsize=13, fontweight="bold")
    ax.legend(facecolor=PALETTE["surface"], edgecolor=PALETTE["grid"],
              labelcolor=PALETTE["text"], fontsize=8)
    fig.tight_layout()
    return _fig_to_b64(fig)


def _plot_feature_importance(model, feature_names: list[str], model_name: str) -> str | None:
    """Top-10 importancia de características (solo para Árbol de Decisión)."""
    try:
        importances = model.feature_importances_
    except AttributeError:
        # Regresión Lineal: usar |coeficientes| normalizados
        try:
            coefs = np.abs(model.coef_)
            importances = coefs / (coefs.sum() + 1e-10)
        except Exception:
            return None

    if importances is None or len(importances) == 0:
        return None

    idx = np.argsort(importances)[::-1][:10]
    top_features = [feature_names[i] for i in idx]
    top_values   = [importances[i]   for i in idx]

    fig, ax = plt.subplots(figsize=(8, 4))
    _dark_ax(ax, fig)

    bars = ax.barh(range(len(top_features)), top_values[::-1],
                   color=PALETTE["secondary"], edgecolor=PALETTE["bg"], linewidth=0.6)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features[::-1], fontsize=8)
    ax.set_xlabel("Importancia", fontsize=9)
    ax.set_title(f"Top-10 Features — {model_name}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _fig_to_b64(fig)


def _plot_category_predictions(df_original: pd.DataFrame, target_col: str,
                                model, scaler: StandardScaler,
                                feature_cols: list[str]) -> str | None:
    """
    Predicciones promedio por categoría de producto/grupo.
    Busca columnas que puedan ser categóricas de origen.
    """
    # Buscar columnas con '_' que suenen a OHE o columnas de ID bajo cardinalidad
    category_candidates = [
        c for c in df_original.columns
        if df_original[c].dtype == object or (
            pd.api.types.is_integer_dtype(df_original[c]) and
            df_original[c].nunique() <= 30 and
            c != target_col
        )
    ]

    if not category_candidates:
        return None

    cat_col = category_candidates[0]
    try:
        groups = df_original.groupby(cat_col)[target_col].mean().reset_index()
        groups = groups.sort_values(target_col, ascending=False).head(15)
        labels = groups[cat_col].astype(str).tolist()
        values = groups[target_col].tolist()

        fig, ax = plt.subplots(figsize=(9, 4))
        _dark_ax(ax, fig)

        gradient_colors = [
            f"#{int(108 + i*(255-108)/max(len(labels)-1,1)):02X}"
            f"{int(99  + i*(72 -99 )/max(len(labels)-1,1)):02X}"
            f"{int(255 + i*(100-255)/max(len(labels)-1,1)):02X}"
            for i in range(len(labels))
        ]

        bars = ax.bar(range(len(labels)), values, color=gradient_colors,
                      edgecolor=PALETTE["bg"], linewidth=0.6)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel(f"Promedio de {target_col}", fontsize=9)
        ax.set_title(f"Ventas promedio por '{cat_col}'", fontsize=13, fontweight="bold")

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(values)*0.01,
                    f"{val:.1f}", ha="center", va="bottom",
                    color=PALETTE["text"], fontsize=7)

        fig.tight_layout()
        return _fig_to_b64(fig)
    except Exception:
        return None


# ── Agente principal ──────────────────────────────────────────────────────────

def run_prediction_agent(
    df_clean: pd.DataFrame,
    df_original: pd.DataFrame,
    target_col: str,
) -> dict[str, Any]:
    """
    Entrena y evalúa dos modelos predictivos.

    Parámetros
    ----------
    df_clean   : DataFrame limpio y codificado (salida del agente 2).
    df_original: DataFrame original para visualizaciones por categoría.
    target_col : Nombre de la columna objetivo.

    Retorna
    -------
    dict con claves:
        - results          : dict modelo → {rmse, r2, rmse_cv, r2_cv}
        - best_model_name  : str
        - predictions_df   : pd.DataFrame con y_real / y_pred del mejor modelo
        - comparison_b64   : imagen comparación de modelos
        - scatter_b64      : scatter predicciones vs reales
        - importance_b64   : importancia de features (puede ser None)
        - category_b64     : predicciones por categoría (puede ser None)
        - messages         : lista de mensajes
        - feature_cols     : lista de columnas usadas como features
    """
    messages: list[str] = []

    # ── Validar target ────────────────────────────────────────────────────────
    if target_col not in df_clean.columns:
        # Intentar detectar de nuevo en el dataset limpio
        from utils.data_utils import detect_target_column
        target_col = detect_target_column(df_clean)
        if target_col is None:
            raise ValueError("No se encontró columna objetivo para predicción.")
        messages.append(f"⚠️ Target redirigido a: **{target_col}**")

    # ── Separar X e y ─────────────────────────────────────────────────────────
    feature_cols = [c for c in df_clean.columns if c != target_col]
    X = df_clean[feature_cols].select_dtypes(include=[np.number])
    feature_cols = X.columns.tolist()

    if X.empty or len(feature_cols) == 0:
        raise ValueError("No hay features numéricas disponibles para el modelo.")

    y = df_clean[target_col].values.astype(float)

    # Eliminar filas con NaN en X o y
    mask = ~(np.isnan(X.values).any(axis=1) | np.isnan(y))
    X = X[mask]; y = y[mask]

    if len(X) < 10:
        raise ValueError(
            f"Datos insuficientes después de limpiar NaN: {len(X)} filas. "
            "Se necesitan al menos 10 filas."
        )

    messages.append(f"📐 Features utilizadas: **{len(feature_cols)}** columnas, "
                    f"**{len(X)}** filas válidas.")

    # ── Train/Test split ──────────────────────────────────────────────────────
    test_size = min(0.2, max(0.1, 50 / len(X)))  # adaptativo
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # ── Modelos ───────────────────────────────────────────────────────────────
    models_def = {
        "Regresión Lineal": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  LinearRegression()),
        ]),
        "Árbol de Decisión": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  DecisionTreeRegressor(
                max_depth=6,
                min_samples_leaf=max(2, len(X_train) // 50),
                random_state=42,
            )),
        ]),
    }

    results: dict[str, dict] = {}
    cv_folds = min(5, max(2, len(X_train) // 5))

    for name, pipeline in models_def.items():
        pipeline.fit(X_train, y_train)
        y_pred_test = pipeline.predict(X_test)

        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))
        r2   = float(r2_score(y_test, y_pred_test))

        # Validación cruzada
        try:
            cv_rmse_scores = cross_val_score(
                pipeline, X, y,
                cv=cv_folds,
                scoring="neg_root_mean_squared_error",
            )
            cv_r2_scores = cross_val_score(
                pipeline, X, y,
                cv=cv_folds,
                scoring="r2",
            )
            rmse_cv = float(-cv_rmse_scores.mean())
            r2_cv   = float(cv_r2_scores.mean())
        except Exception:
            rmse_cv = rmse
            r2_cv   = r2

        results[name] = {
            "rmse":    round(rmse, 6),
            "r2":      round(r2, 6),
            "rmse_cv": round(rmse_cv, 6),
            "r2_cv":   round(r2_cv, 6),
            "pipeline": pipeline,
            "y_pred":   y_pred_test,
        }

        messages.append(
            f"📈 **{name}** — RMSE: {rmse:.4f} | R²: {r2:.4f} "
            f"| RMSE-CV ({cv_folds}-fold): {rmse_cv:.4f}"
        )

    # ── Selección del mejor modelo ────────────────────────────────────────────
    best_name = min(results, key=lambda k: results[k]["rmse"])
    best = results[best_name]
    messages.append(
        f"🏆 Mejor modelo: **{best_name}** (RMSE: {best['rmse']:.4f})"
    )

    best_pipeline = best["pipeline"]
    best_pred     = best["y_pred"]

    # ── Rangos de features para el predictor manual ───────────────────────────
    feature_ranges: dict[str, dict] = {
        col: {
            "min":    round(float(X[col].min()), 4),
            "max":    round(float(X[col].max()), 4),
            "median": round(float(X[col].median()), 4),
        }
        for col in feature_cols
    }

    # ── DataFrame de predicciones ─────────────────────────────────────────────
    predictions_df = pd.DataFrame({
        "y_real": y_test,
        "y_pred": best_pred,
        "error":  y_test - best_pred,
    }).round(4)

    # ── Visualizaciones ───────────────────────────────────────────────────────
    results_for_plot = {
        k: {"rmse": v["rmse"], "r2": v["r2"]}
        for k, v in results.items()
    }
    comparison_b64 = _plot_model_comparison(results_for_plot)
    scatter_b64    = _plot_predictions_vs_actual(y_test, best_pred, best_name)

    # Feature importance (extraer modelo del pipeline)
    inner_model = best_pipeline.named_steps["model"]
    importance_b64 = _plot_feature_importance(inner_model, feature_cols, best_name)

    # Predicciones por categoría
    category_b64 = _plot_category_predictions(
        df_original, target_col,
        inner_model, best_pipeline.named_steps["scaler"],
        feature_cols,
    )

    # ── Limpiar pipelines del resultado (no serializables para tabla) ────────
    clean_results = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("pipeline", "y_pred")}
        for k, v in results.items()
    }

    messages.append("✅ Modelado predictivo completado.")

    return {
        "results":         clean_results,
        "best_model_name": best_name,
        "best_pipeline":   best_pipeline,      # Pipeline sklearn para predicciones manuales
        "feature_ranges":  feature_ranges,     # Rangos por feature para el formulario
        "predictions_df":  predictions_df,
        "comparison_b64":  comparison_b64,
        "scatter_b64":     scatter_b64,
        "importance_b64":  importance_b64,
        "category_b64":    category_b64,
        "messages":        messages,
        "feature_cols":    feature_cols,
        "target_col":      target_col,
    }
