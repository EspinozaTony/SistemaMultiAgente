"""
Agente 1 – Análisis Exploratorio de Datos (EDA)

Responsabilidades:
  - Calcular estadísticas descriptivas (media, mediana, desv. estándar,
    valores nulos, duplicados, distribución de ventas).
  - Generar un histograma de la columna objetivo.
  - Generar una matriz de correlación entre variables numéricas.

Los gráficos se retornan como imágenes en formato base64 para ser
renderizados directamente en la interfaz Streamlit.
"""

import io
import base64
import warnings
from typing import Any

import matplotlib
matplotlib.use("Agg")  # sin GUI, compatible con Streamlit
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
import pandas as pd

from utils.data_utils import detect_target_column, detect_numeric_columns

warnings.filterwarnings("ignore")

# ── Paleta de colores ────────────────────────────────────────────────────────
PALETTE = {
    "primary":  "#6C63FF",
    "secondary":"#48CFB2",
    "bg":       "#1E1E2E",
    "surface":  "#2A2A3E",
    "text":     "#E0E0F0",
    "grid":     "#3A3A5C",
}


def _fig_to_base64(fig: plt.Figure) -> str:
    """Convierte una figura Matplotlib a cadena base64 PNG."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded


def _apply_dark_theme(ax: plt.Axes, fig: plt.Figure) -> None:
    """Aplica tema oscuro consistente a una figura."""
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])
    ax.tick_params(colors=PALETTE["text"], labelsize=9)
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])
    ax.title.set_color(PALETTE["text"])
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["grid"])
    ax.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.5, alpha=0.6)


# ── Visualización 1: Histograma ──────────────────────────────────────────────
def _plot_histogram(df: pd.DataFrame, target_col: str) -> str:
    """
    Genera un histograma con curva KDE de la columna objetivo.
    Maneja valores nulos y datos constantes.
    """
    series = df[target_col].dropna()
    if series.empty or series.nunique() < 2:
        # Sin suficiente variación, gráfico informativo
        fig, ax = plt.subplots(figsize=(7, 4))
        _apply_dark_theme(ax, fig)
        ax.text(0.5, 0.5, "Datos insuficientes para histograma",
                ha="center", va="center", color=PALETTE["text"], fontsize=12)
        ax.set_title(f"Distribución de '{target_col}'", fontsize=14, fontweight="bold")
        return _fig_to_base64(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    _apply_dark_theme(ax, fig)

    # Número de bins automático (Sturges) con máximo razonable
    n_bins = min(max(int(np.sqrt(len(series))), 10), 60)

    ax.hist(series, bins=n_bins, color=PALETTE["primary"],
            alpha=0.75, edgecolor=PALETTE["bg"], linewidth=0.6)

    # KDE superpuesta
    try:
        from scipy.stats import gaussian_kde
        kde_x = np.linspace(series.min(), series.max(), 300)
        kde = gaussian_kde(series)
        ax2 = ax.twinx()
        ax2.plot(kde_x, kde(kde_x), color=PALETTE["secondary"], linewidth=2.5, label="KDE")
        ax2.set_ylabel("Densidad", color=PALETTE["text"], fontsize=9)
        ax2.tick_params(colors=PALETTE["text"])
        ax2.set_facecolor(PALETTE["surface"])
        ax2.spines["right"].set_edgecolor(PALETTE["grid"])
        ax2.spines["top"].set_edgecolor(PALETTE["grid"])
        ax2.spines["left"].set_edgecolor(PALETTE["grid"])
        ax2.spines["bottom"].set_edgecolor(PALETTE["grid"])
    except ImportError:
        pass

    # Líneas de media y mediana
    ax.axvline(series.mean(), color="#FF6B6B", linestyle="--",
               linewidth=1.8, label=f"Media: {series.mean():.2f}")
    ax.axvline(series.median(), color="#FFD93D", linestyle=":",
               linewidth=1.8, label=f"Mediana: {series.median():.2f}")

    ax.set_xlabel(target_col, fontsize=10)
    ax.set_ylabel("Frecuencia", fontsize=10)
    ax.set_title(f"Distribución de '{target_col}'", fontsize=14, fontweight="bold",
                 pad=12)
    ax.legend(facecolor=PALETTE["surface"], edgecolor=PALETTE["grid"],
              labelcolor=PALETTE["text"], fontsize=8)

    fig.tight_layout()
    return _fig_to_base64(fig)


# ── Visualización 2: Matriz de Correlación ───────────────────────────────────
def _plot_correlation_matrix(df: pd.DataFrame) -> str:
    """
    Genera un mapa de calor de correlaciones entre variables numéricas.
    Maneja datasets con pocas columnas numéricas.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(num_cols) < 2:
        fig, ax = plt.subplots(figsize=(5, 3))
        _apply_dark_theme(ax, fig)
        ax.text(0.5, 0.5,
                "Se necesitan ≥ 2 columnas numéricas\npara la matriz de correlación",
                ha="center", va="center", color=PALETTE["text"], fontsize=11)
        ax.set_title("Matriz de Correlación", fontsize=14, fontweight="bold")
        return _fig_to_base64(fig)

    # Limitar a 20 columnas para legibilidad
    if len(num_cols) > 20:
        num_cols = num_cols[:20]

    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))  # solo triángulo inferior

    fig_size = max(6, min(len(num_cols) * 0.9, 14))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.82))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])

    cmap = sns.diverging_palette(245, 10, s=85, l=45, as_cmap=True)
    sns.heatmap(
        corr, mask=mask, cmap=cmap,
        vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f",
        annot_kws={"size": max(6, 10 - len(num_cols) // 3), "color": PALETTE["text"]},
        linewidths=0.5, linecolor=PALETTE["bg"],
        ax=ax,
        cbar_kws={"shrink": 0.75},
        square=True,
    )

    ax.set_title("Matriz de Correlación", fontsize=14, fontweight="bold",
                 color=PALETTE["text"], pad=14)
    ax.tick_params(colors=PALETTE["text"], labelsize=8)

    # Colorbar estilo oscuro
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(colors=PALETTE["text"])
    cbar.ax.yaxis.label.set_color(PALETTE["text"])

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)

    fig.tight_layout()
    return _fig_to_base64(fig)


# ── Agente principal ─────────────────────────────────────────────────────────
def run_eda_agent(df: pd.DataFrame) -> dict[str, Any]:
    """
    Ejecuta el análisis exploratorio completo sobre el DataFrame.

    Parámetros
    ----------
    df : pd.DataFrame
        Dataset original cargado desde el archivo del usuario.

    Retorna
    -------
    dict con claves:
        - stats         : dict de estadísticas descriptivas
        - null_info     : dict columna → cantidad de nulos
        - histogram_b64 : str base64 del histograma PNG
        - corr_b64      : str base64 de la matriz de correlación PNG
        - target_col    : nombre de la columna objetivo detectada
        - messages      : lista de mensajes informativos
    """
    messages = []
    result: dict[str, Any] = {}

    # ── 1. Detección de columna objetivo ─────────────────────────────────────
    target_col = detect_target_column(df)
    if target_col:
        messages.append(f"✅ Columna objetivo detectada: **{target_col}**")
    else:
        messages.append("⚠️ No se detectó columna objetivo; usando primera numérica disponible.")
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        target_col = num_cols[0] if num_cols else df.columns[0]

    result["target_col"] = target_col

    # ── 2. Estadísticas descriptivas ─────────────────────────────────────────
    num_df = df.select_dtypes(include=[np.number])
    desc = num_df.describe().T  # filas = columnas del df

    stats: dict[str, Any] = {
        "filas":        int(df.shape[0]),
        "columnas":     int(df.shape[1]),
        "duplicados":   int(df.duplicated().sum()),
        "total_nulos":  int(df.isnull().sum().sum()),
        "columnas_num": len(num_df.columns),
        "columnas_cat": int(df.shape[1] - len(num_df.columns)),
    }

    # Estadísticas del target
    if target_col in num_df.columns:
        s = df[target_col].dropna()
        stats["target"] = {
            "media":    round(float(s.mean()), 4),
            "mediana":  round(float(s.median()), 4),
            "std":      round(float(s.std()), 4),
            "min":      round(float(s.min()), 4),
            "max":      round(float(s.max()), 4),
            "q25":      round(float(s.quantile(0.25)), 4),
            "q75":      round(float(s.quantile(0.75)), 4),
            "skewness": round(float(s.skew()), 4),
            "kurtosis": round(float(s.kurtosis()), 4),
        }

    # Tabla completa de describe (serializable)
    if not desc.empty:
        stats["describe"] = desc.round(4).reset_index().rename(
            columns={"index": "columna"}
        ).to_dict(orient="records")

    result["stats"] = stats

    # ── 3. Valores nulos por columna ──────────────────────────────────────────
    null_counts = df.isnull().sum()
    result["null_info"] = {
        col: int(cnt)
        for col, cnt in null_counts.items()
        if cnt > 0
    }
    if not result["null_info"]:
        messages.append("✅ No se encontraron valores nulos.")
    else:
        total = sum(result["null_info"].values())
        messages.append(f"⚠️ Se encontraron **{total}** valores nulos en "
                        f"{len(result['null_info'])} columnas.")

    if stats["duplicados"] > 0:
        messages.append(f"⚠️ Se detectaron **{stats['duplicados']}** filas duplicadas.")
    else:
        messages.append("✅ No se encontraron filas duplicadas.")

    # ── 4. Visualizaciones ────────────────────────────────────────────────────
    messages.append("📊 Generando histograma...")
    result["histogram_b64"] = _plot_histogram(df, target_col)

    messages.append("📊 Generando matriz de correlación...")
    result["corr_b64"] = _plot_correlation_matrix(df)

    messages.append("✅ Análisis EDA completado exitosamente.")
    result["messages"] = messages
    return result
