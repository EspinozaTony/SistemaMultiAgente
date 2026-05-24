"""
app.py — Interfaz Streamlit para el Sistema Multiagente de Análisis de Ventas

Permite:
  1. Cargar un archivo CSV o XLSX
  2. Ejecutar el pipeline de agentes (EDA → Limpieza → Predicción)
  3. Visualizar los resultados de cada agente en pestañas independientes
"""

import base64
import sys
import os

import streamlit as st
import pandas as pd
import numpy as np

# ── Agregar raíz del proyecto al path ─────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.data_utils import load_dataframe, safe_sample
from agents.orchestrator import run_pipeline

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN DE PÁGINA
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="RetailAI — Sistema Multiagente",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# CSS PERSONALIZADO
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Fuente y fondo global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Fondo oscuro */
.stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    min-height: 100vh;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: rgba(30, 30, 50, 0.95) !important;
    border-right: 1px solid rgba(108, 99, 255, 0.3);
}

/* ── Tarjetas de métricas ── */
[data-testid="metric-container"] {
    background: rgba(42, 42, 62, 0.8);
    border: 1px solid rgba(108, 99, 255, 0.4);
    border-radius: 12px;
    padding: 12px 16px;
    backdrop-filter: blur(10px);
}

[data-testid="stMetricValue"] {
    color: #6C63FF !important;
    font-weight: 700 !important;
    font-size: 1.6rem !important;
}

[data-testid="stMetricLabel"] {
    color: #A0A0C0 !important;
    font-size: 0.8rem !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(30, 30, 50, 0.8);
    border-radius: 12px;
    padding: 4px;
    border: 1px solid rgba(108, 99, 255, 0.2);
    gap: 4px;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px;
    color: #A0A0C0;
    font-weight: 500;
    font-size: 0.88rem;
    padding: 8px 16px;
    border: none;
    transition: all 0.2s ease;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6C63FF, #48CFB2) !important;
    color: white !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 15px rgba(108, 99, 255, 0.4);
}

/* ── Botón principal ── */
.stButton > button {
    background: linear-gradient(135deg, #6C63FF 0%, #48CFB2 100%);
    color: white;
    font-weight: 600;
    border: none;
    border-radius: 12px;
    padding: 14px 32px;
    font-size: 1rem;
    letter-spacing: 0.03em;
    transition: all 0.3s ease;
    box-shadow: 0 4px 20px rgba(108, 99, 255, 0.4);
    width: 100%;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 30px rgba(108, 99, 255, 0.6);
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: rgba(42, 42, 62, 0.6);
    border: 2px dashed rgba(108, 99, 255, 0.5);
    border-radius: 16px;
    padding: 8px;
    transition: border-color 0.3s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: rgba(108, 99, 255, 0.9);
}

/* ── DataFrames ── */
[data-testid="stDataFrame"] {
    border-radius: 10px;
    border: 1px solid rgba(108, 99, 255, 0.2);
    overflow: hidden;
}

/* ── Expander ── */
details {
    background: rgba(42, 42, 62, 0.5);
    border: 1px solid rgba(108, 99, 255, 0.2);
    border-radius: 10px;
    padding: 4px 8px;
}

/* ── Alert / Info boxes ── */
.stAlert {
    border-radius: 10px;
    border: none;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #1a1a2e; }
::-webkit-scrollbar-thumb { background: #6C63FF; border-radius: 3px; }

/* ── Status badges ── */
.badge-ok    { color: #48CFB2; font-weight: 600; }
.badge-error { color: #FF6B6B; font-weight: 600; }
.badge-wait  { color: #FFD93D; font-weight: 600; }

/* ── Section headers ── */
.section-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: #E0E0F0;
    border-left: 3px solid #6C63FF;
    padding-left: 10px;
    margin: 16px 0 8px 0;
}

/* ── Hero title ── */
.hero-title {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6C63FF, #48CFB2);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
}
.hero-sub {
    color: #8888AA;
    font-size: 1rem;
    margin-top: 4px;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def show_b64_image(b64_str: str | None, caption: str = "") -> None:
    """Muestra una imagen base64 en Streamlit."""
    if b64_str:
        st.markdown(
            f'<img src="data:image/png;base64,{b64_str}" '
            f'style="width:100%;border-radius:12px;border:1px solid rgba(108,99,255,0.2);" '
            f'alt="{caption}"/>',
            unsafe_allow_html=True,
        )
        if caption:
            st.caption(caption)
    else:
        st.info(f"ℹ️ Visualización no disponible: {caption}")


def render_messages(messages: list) -> None:
    """Renderiza los mensajes del agente."""
    for msg in messages:
        if msg.startswith("✅"):
            st.success(msg)
        elif msg.startswith("⚠️"):
            st.warning(msg)
        elif msg.startswith("❌"):
            st.error(msg)
        elif msg.startswith("🏆"):
            st.success(msg)
        else:
            st.info(msg)


def render_status_badge(status: str) -> str:
    icons = {"ok": "✅ Completado", "error": "❌ Error", "pendiente": "⏳ Pendiente"}
    return icons.get(status, status)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 20px 0 10px 0;">
        <span style="font-size:3rem;">🛒</span>
        <h2 style="color:#6C63FF; margin:8px 0 4px 0; font-size:1.3rem;">RetailAI</h2>
        <p style="color:#8888AA; font-size:0.8rem; margin:0;">Sistema Multiagente</p>
    </div>
    <hr style="border-color:rgba(108,99,255,0.3); margin: 10px 0 20px 0;"/>
    """, unsafe_allow_html=True)

    st.markdown("### 📁 Cargar Dataset")
    uploaded_file = st.file_uploader(
        "Arrastra o selecciona un archivo",
        type=["csv", "xlsx", "xls"],
        help="Soporta CSV (con cualquier separador) y Excel (XLSX/XLS).",
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("""
    <div style="color:#8888AA; font-size:0.78rem;">
    <b style="color:#6C63FF;">Pipeline de Agentes</b><br><br>
    <span>🔍 <b>Agente 1</b> — EDA</span><br>
    <span style="margin-left:12px;">Estadísticas descriptivas<br>
    Histograma + Matriz correlación</span><br><br>
    <span>🧹 <b>Agente 2</b> — Limpieza</span><br>
    <span style="margin-left:12px;">Imputación nulos<br>
    Encoding de categorías</span><br><br>
    <span>🤖 <b>Agente 3</b> — Predicción</span><br>
    <span style="margin-left:12px;">Reg. Lineal vs Árbol<br>
    Mejor modelo por RMSE</span><br><br>
    <span>🎯 <b>Orquestador</b></span><br>
    <span style="margin-left:12px;">Coordinación secuencial</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        '<p style="color:#555577; font-size:0.72rem; text-align:center;">'
        'Powered by Google ADK · Streamlit · scikit-learn</p>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# ENCABEZADO PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="hero-title">Sistema Multiagente de Análisis de Ventas</div>
<div class="hero-sub">Pipeline automatizado: EDA → Limpieza → Predicción · Retail Intelligence</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# ESTADO DE SESIÓN
# ══════════════════════════════════════════════════════════════════════════════

if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None
if "df_raw" not in st.session_state:
    st.session_state.df_raw = None


# ══════════════════════════════════════════════════════════════════════════════
# CARGA DEL ARCHIVO
# ══════════════════════════════════════════════════════════════════════════════

if uploaded_file is not None:
    try:
        with st.spinner("⏳ Leyendo archivo..."):
            df_raw = load_dataframe(uploaded_file, uploaded_file.name)
        st.session_state.df_raw = df_raw

        # Vista previa en contenedor colapsable
        with st.expander(
            f"📋 Vista previa: **{uploaded_file.name}** "
            f"({df_raw.shape[0]:,} filas × {df_raw.shape[1]} columnas)",
            expanded=True,
        ):
            col_info1, col_info2, col_info3, col_info4 = st.columns(4)
            col_info1.metric("Filas", f"{df_raw.shape[0]:,}")
            col_info2.metric("Columnas", str(df_raw.shape[1]))
            col_info3.metric("Nulos", f"{df_raw.isnull().sum().sum():,}")
            col_info4.metric("Duplicados", f"{df_raw.duplicated().sum():,}")
            st.dataframe(safe_sample(df_raw, 8), use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Botón de ejecución
        col_btn, _ = st.columns([1, 2])
        with col_btn:
            run_clicked = st.button("🚀 Ejecutar Pipeline de Agentes", type="primary")

        if run_clicked:
            progress_bar = st.progress(0, text="Iniciando pipeline...")
            status_text  = st.empty()

            def update_progress(msg: str, pct: int) -> None:
                progress_bar.progress(pct, text=msg)
                status_text.markdown(
                    f'<p style="color:#8888AA; font-size:0.85rem;">{msg}</p>',
                    unsafe_allow_html=True,
                )

            with st.spinner("🔄 Ejecutando agentes..."):
                result = run_pipeline(df_raw, progress_callback=update_progress)

            st.session_state.pipeline_result = result
            progress_bar.progress(100, text="✅ Pipeline completado.")
            status_text.empty()

            if result.is_complete():
                st.success("🎉 Pipeline ejecutado exitosamente.")
            else:
                errors = [f"**{k}**: {v}" for k, v in result.errors.items()]
                st.warning(
                    "⚠️ Pipeline completado con errores en: " + ", ".join(result.errors.keys())
                )
                for e in errors:
                    st.error(e)

    except Exception as e:
        st.error(f"❌ Error al leer el archivo: {e}")
        st.info("💡 Asegúrate de que el archivo sea un CSV o Excel válido.")

else:
    # Pantalla de bienvenida
    st.markdown("""
    <div style="
        background: rgba(42,42,62,0.5);
        border: 1px dashed rgba(108,99,255,0.4);
        border-radius: 20px;
        padding: 48px 32px;
        text-align: center;
        margin: 20px 0;
    ">
        <div style="font-size:4rem; margin-bottom:16px;">📊</div>
        <h3 style="color:#E0E0F0; font-weight:600; margin-bottom:8px;">
            Carga tu dataset para comenzar
        </h3>
        <p style="color:#8888AA; font-size:0.9rem; max-width:420px; margin:0 auto;">
            Sube un archivo <b style="color:#6C63FF">CSV</b> o 
            <b style="color:#48CFB2">Excel</b> con datos de retail.
            El sistema detectará automáticamente la columna de ventas
            y ejecutará el pipeline completo.
        </p>
        <br>
        <p style="color:#666688; font-size:0.8rem;">
            ← Usa el panel izquierdo para cargar tu archivo
        </p>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# RESULTADOS — TABS POR AGENTE
# ══════════════════════════════════════════════════════════════════════════════

result = st.session_state.pipeline_result

if result is not None:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div class="section-header">📊 Resultados del Pipeline</div>',
        unsafe_allow_html=True,
    )

    tab_eda, tab_clean, tab_pred, tab_summary, tab_log, tab_predictor = st.tabs([
        "🔍 Agente 1 — EDA",
        "🧹 Agente 2 — Limpieza",
        "🤖 Agente 3 — Predicción",
        "🎯 Resumen del Pipeline",
        "📜 Log del Pipeline",
        "🔮 Predictor Manual",
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — EDA
    # ══════════════════════════════════════════════════════════════════════════
    with tab_eda:
        eda = result.eda or {}

        if result.status["eda"] == "error":
            st.error(f"❌ {result.errors.get('eda', 'Error desconocido en EDA')}")
        else:
            render_messages(eda.get("messages", []))
            stats = eda.get("stats", {})

            if stats:
                st.markdown('<div class="section-header">📈 Métricas Generales del Dataset</div>',
                            unsafe_allow_html=True)
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Filas",          f"{stats.get('filas', 0):,}")
                c2.metric("Columnas",       str(stats.get('columnas', 0)))
                c3.metric("Nulos",          f"{stats.get('total_nulos', 0):,}")
                c4.metric("Duplicados",     f"{stats.get('duplicados', 0):,}")
                c5.metric("Cols. Numéricas",str(stats.get('columnas_num', 0)))

                target_stats = stats.get("target", {})
                if target_stats:
                    st.markdown(
                        f'<div class="section-header">🎯 Estadísticas: '
                        f'<span style="color:#6C63FF">{eda.get("target_col","")}</span></div>',
                        unsafe_allow_html=True,
                    )
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric("Media",   f"{target_stats.get('media', 0):,.4f}")
                        st.metric("Mínimo",  f"{target_stats.get('min',  0):,.4f}")
                        st.metric("Sesgo",   f"{target_stats.get('skewness', 0):.4f}")
                    with col_b:
                        st.metric("Mediana", f"{target_stats.get('mediana', 0):,.4f}")
                        st.metric("Máximo",  f"{target_stats.get('max',  0):,.4f}")
                        st.metric("Curtosis",f"{target_stats.get('kurtosis', 0):.4f}")
                    with col_c:
                        st.metric("Desv. Est.", f"{target_stats.get('std', 0):,.4f}")
                        st.metric("Q25",        f"{target_stats.get('q25', 0):,.4f}")
                        st.metric("Q75",        f"{target_stats.get('q75', 0):,.4f}")

                # Tabla describe completa
                describe_data = stats.get("describe", [])
                if describe_data:
                    with st.expander("📋 Estadísticas descriptivas completas (todas las columnas)"):
                        st.dataframe(
                            pd.DataFrame(describe_data).set_index("columna").round(4),
                            use_container_width=True,
                        )

            # Valores nulos
            null_info = eda.get("null_info", {})
            if null_info:
                with st.expander(f"⚠️ Valores nulos por columna ({len(null_info)} columnas afectadas)"):
                    null_df = pd.DataFrame(
                        list(null_info.items()), columns=["Columna", "Nulos"]
                    ).sort_values("Nulos", ascending=False)
                    st.dataframe(null_df, use_container_width=True)

            # Visualizaciones
            st.markdown('<div class="section-header">📊 Visualizaciones</div>',
                        unsafe_allow_html=True)
            viz_col1, viz_col2 = st.columns(2)
            with viz_col1:
                st.markdown(
                    f'<p style="color:#A0A0C0; font-size:0.85rem; text-align:center;">'
                    f'Histograma · {eda.get("target_col","")}</p>',
                    unsafe_allow_html=True,
                )
                show_b64_image(eda.get("histogram_b64"), "Histograma de distribución")
            with viz_col2:
                st.markdown(
                    '<p style="color:#A0A0C0; font-size:0.85rem; text-align:center;">'
                    'Matriz de Correlación</p>',
                    unsafe_allow_html=True,
                )
                show_b64_image(eda.get("corr_b64"), "Matriz de correlación")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — LIMPIEZA
    # ══════════════════════════════════════════════════════════════════════════
    with tab_clean:
        cleaning = result.cleaning or {}

        if result.status["cleaning"] == "error":
            st.error(f"❌ {result.errors.get('cleaning', 'Error desconocido en limpieza')}")
        else:
            render_messages(cleaning.get("messages", []))
            report = cleaning.get("report", {})

            if report:
                st.markdown('<div class="section-header">📊 Cambios Aplicados</div>',
                            unsafe_allow_html=True)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Filas iniciales", f"{report.get('shape_inicial', [0,0])[0]:,}")
                m2.metric("Filas finales",   f"{report.get('filas_finales', 0):,}")
                m3.metric("Cols. finales",   str(report.get('cols_finales', 0)))
                m4.metric("Duplicados elim.", f"{report.get('duplicados_eliminados', 0):,}")

                # Imputaciones
                imp = report.get("imputacion", {})
                if imp:
                    st.markdown(
                        '<div class="section-header">🔧 Imputaciones Realizadas</div>',
                        unsafe_allow_html=True,
                    )
                    imp_df = pd.DataFrame([
                        {"Columna": col, "Tipo": v["tipo"],
                         "Valor Imputado": v["valor"],
                         "Nulos Imputados": v["nulos_imputados"]}
                        for col, v in imp.items()
                    ])
                    st.dataframe(imp_df, use_container_width=True)

                # Encodings
                encodings = cleaning.get("encodings", {})
                if encodings:
                    st.markdown(
                        '<div class="section-header">🔡 Encoding de Variables Categóricas</div>',
                        unsafe_allow_html=True,
                    )
                    enc_df = pd.DataFrame([
                        {"Columna": col, "Método": método}
                        for col, método in encodings.items()
                    ])
                    st.dataframe(enc_df, use_container_width=True)

                # Fechas convertidas
                date_cols = report.get("columnas_fecha_convertidas", [])
                if date_cols:
                    st.info(f"📅 Columnas de fecha descompuestas: **{', '.join(date_cols)}**")

            # Vista previa del dataset limpio
            df_clean = cleaning.get("df_clean")
            if df_clean is not None:
                with st.expander(
                    f"📋 Dataset limpio — {df_clean.shape[0]:,} filas × {df_clean.shape[1]} columnas",
                    expanded=False,
                ):
                    st.dataframe(safe_sample(df_clean, 10), use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3 — PREDICCIÓN
    # ══════════════════════════════════════════════════════════════════════════
    with tab_pred:
        pred = result.prediction or {}

        if result.status["prediction"] == "error":
            st.error(f"❌ {result.errors.get('prediction', 'Error desconocido en predicción')}")
        else:
            render_messages(pred.get("messages", []))

            model_results = pred.get("results", {})
            best_name     = pred.get("best_model_name")
            target_col    = pred.get("target_col", "")

            if model_results:
                st.markdown(
                    f'<div class="section-header">🏆 Mejor Modelo: '
                    f'<span style="color:#48CFB2">{best_name}</span></div>',
                    unsafe_allow_html=True,
                )

                # Tabla comparativa
                rows = []
                for name, metrics in model_results.items():
                    rows.append({
                        "Modelo":   name,
                        "RMSE":     f"{metrics.get('rmse', 0):.6f}",
                        "R²":       f"{metrics.get('r2', 0):.6f}",
                        "RMSE-CV":  f"{metrics.get('rmse_cv', 0):.6f}",
                        "R²-CV":    f"{metrics.get('r2_cv', 0):.6f}",
                        "Ganador":  "🏆" if name == best_name else "",
                    })
                st.dataframe(
                    pd.DataFrame(rows).set_index("Modelo"),
                    use_container_width=True,
                )

                # Features utilizadas
                feats = pred.get("feature_cols", [])
                if feats:
                    st.info(f"📐 **{len(feats)}** features utilizadas para predicción de **{target_col}**")

            # Visualizaciones
            st.markdown('<div class="section-header">📊 Visualizaciones del Modelo</div>',
                        unsafe_allow_html=True)

            viz_c1, viz_c2 = st.columns(2)
            with viz_c1:
                show_b64_image(pred.get("comparison_b64"), "Comparación RMSE y R² entre modelos")
            with viz_c2:
                show_b64_image(pred.get("scatter_b64"), "Predicciones vs Valores Reales")

            imp_b64 = pred.get("importance_b64")
            cat_b64 = pred.get("category_b64")

            if imp_b64 or cat_b64:
                viz_c3, viz_c4 = st.columns(2)
                with viz_c3:
                    if imp_b64:
                        show_b64_image(imp_b64, "Importancia de características")
                with viz_c4:
                    if cat_b64:
                        show_b64_image(cat_b64, "Predicciones por categoría")

            # Tabla de predicciones
            pred_df = pred.get("predictions_df")
            if pred_df is not None and not pred_df.empty:
                with st.expander("📋 Muestra de predicciones (primeras 50 filas)"):
                    display_pred = pred_df.head(50).copy()
                    display_pred.columns = ["Valor Real", "Predicción", "Error"]
                    st.dataframe(display_pred.round(4), use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 4 — RESUMEN DEL PIPELINE
    # ══════════════════════════════════════════════════════════════════════════
    with tab_summary:
        st.markdown('<div class="section-header">🎯 Estado del Pipeline</div>',
                    unsafe_allow_html=True)

        s1, s2, s3 = st.columns(3)
        statuses = result.status

        def _status_card(col, title: str, stage: str):
            status = statuses.get(stage, "pendiente")
            icon = {"ok": "✅", "error": "❌", "pendiente": "⏳"}[status]
            color = {"ok": "#48CFB2", "error": "#FF6B6B", "pendiente": "#FFD93D"}[status]
            col.markdown(
                f"""
                <div style="
                    background:rgba(42,42,62,0.8);
                    border:1px solid {color}55;
                    border-radius:14px;
                    padding:18px;
                    text-align:center;
                ">
                    <div style="font-size:2rem;">{icon}</div>
                    <div style="color:#E0E0F0; font-weight:600; margin:6px 0 2px 0;">{title}</div>
                    <div style="color:{color}; font-size:0.82rem; font-weight:500;">{status.upper()}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        _status_card(s1, "Agente 1 — EDA",        "eda")
        _status_card(s2, "Agente 2 — Limpieza",   "cleaning")
        _status_card(s3, "Agente 3 — Predicción", "prediction")

        st.markdown("<br>", unsafe_allow_html=True)

        # Resumen consolidado
        st.markdown('<div class="section-header">📋 Reporte Consolidado</div>',
                    unsafe_allow_html=True)

        eda     = result.eda     or {}
        cleaning= result.cleaning or {}
        pred    = result.prediction or {}

        # Datos clave del pipeline
        summary_data = {
            "Dataset": {
                "Filas originales":    eda.get("stats", {}).get("filas", "—"),
                "Columnas originales": eda.get("stats", {}).get("columnas", "—"),
                "Valores nulos":       eda.get("stats", {}).get("total_nulos", "—"),
                "Duplicados":          eda.get("stats", {}).get("duplicados", "—"),
            },
            "Limpieza": {
                "Filas finales":         cleaning.get("report", {}).get("filas_finales", "—"),
                "Columnas finales":      cleaning.get("report", {}).get("cols_finales", "—"),
                "Duplicados eliminados": cleaning.get("report", {}).get("duplicados_eliminados", "—"),
                "Columnas imputadas":    len(cleaning.get("report", {}).get("imputacion", {})),
                "Columnas codificadas":  len(cleaning.get("encodings", {})),
            },
            "Predicción": {
                "Columna objetivo":  pred.get("target_col", "—"),
                "Features usadas":   len(pred.get("feature_cols", [])),
                "Mejor modelo":      pred.get("best_model_name", "—"),
            },
        }

        # Agregar métricas del mejor modelo
        bm = pred.get("best_model_name")
        model_results = pred.get("results", {})
        if bm and bm in model_results:
            summary_data["Predicción"]["RMSE (mejor modelo)"] = model_results[bm].get("rmse", "—")
            summary_data["Predicción"]["R² (mejor modelo)"]   = model_results[bm].get("r2",   "—")

        for section, items in summary_data.items():
            with st.expander(f"📌 {section}", expanded=True):
                df_summary = pd.DataFrame(
                    list(items.items()), columns=["Métrica", "Valor"]
                )
                st.dataframe(df_summary, use_container_width=True, hide_index=True)

        # Mensajes de todos los agentes
        with st.expander("📋 Mensajes del pipeline (formato simple)"):
            all_msgs = []
            for stage, data in [("EDA", eda), ("Limpieza", cleaning), ("Predicción", pred)]:
                msgs = (data or {}).get("messages", [])
                for m in msgs:
                    all_msgs.append(f"**[{stage}]** {m}")
            for m in all_msgs:
                st.markdown(f"- {m}")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 5 — LOG DEL PIPELINE
    # ══════════════════════════════════════════════════════════════════════════
    with tab_log:
        st.markdown('<div class="section-header">📜 Log Detallado del Pipeline</div>',
                    unsafe_allow_html=True)

        log_entries = result.logger.entries if result.logger else []

        if not log_entries:
            st.info("No hay entradas de log disponibles. Ejecuta el pipeline primero.")
        else:
            # ── Controles de filtro ────────────────────────────────────────────
            fc1, fc2, fc3 = st.columns([2, 2, 1])
            with fc1:
                all_agents = ["Todos"] + list(dict.fromkeys(e["agent"] for e in log_entries))
                sel_agent = st.selectbox("Filtrar por Agente", all_agents, key="log_agent")
            with fc2:
                all_levels = ["Todos", "START", "END", "SUCCESS", "DATA", "INFO", "WARNING", "ERROR"]
                sel_level = st.selectbox("Filtrar por Nivel", all_levels, key="log_level")
            with fc3:
                st.markdown("<br>", unsafe_allow_html=True)
                show_all = st.checkbox("Expandir todo", value=True, key="log_expand")

            # ── Filtrado ───────────────────────────────────────────────────────
            filtered = log_entries
            if sel_agent != "Todos":
                filtered = [e for e in filtered if e["agent"] == sel_agent]
            if sel_level != "Todos":
                filtered = [e for e in filtered if e["level"] == sel_level]

            st.caption(f"Mostrando {len(filtered)} de {len(log_entries)} entradas de log")

            # ── Colores ────────────────────────────────────────────────────────
            _AGENT_COLORS = {
                "Orquestador": "#6C63FF",
                "EDA":         "#48CFB2",
                "Limpieza":    "#FFD93D",
                "Predicción":  "#FF9F43",
            }
            _LEVEL_COLORS = {
                "START":   "#6C63FF",
                "END":     "#B2BEC3",
                "SUCCESS": "#48CFB2",
                "DATA":    "#74B9FF",
                "INFO":    "#A0A0C0",
                "WARNING": "#FFD93D",
                "ERROR":   "#FF6B6B",
            }
            _LEVEL_BG = {
                "START":   "rgba(108,99,255,0.15)",
                "END":     "rgba(178,190,195,0.08)",
                "SUCCESS": "rgba(72,207,178,0.1)",
                "DATA":    "rgba(116,185,255,0.1)",
                "INFO":    "rgba(160,160,192,0.06)",
                "WARNING": "rgba(255,217,61,0.1)",
                "ERROR":   "rgba(255,107,107,0.15)",
            }

            # ── Renderizado del log ────────────────────────────────────────────
            rows_html = ""
            for e in filtered:
                ac  = _AGENT_COLORS.get(e["agent"], "#A0A0C0")
                lc  = _LEVEL_COLORS.get(e["level"], "#A0A0C0")
                lbg = _LEVEL_BG.get(e["level"], "transparent")
                rows_html += (
                    f'<div style="padding:5px 8px; margin:2px 0; border-radius:6px; '
                    f'background:{lbg}; border-left:3px solid {lc};" >'
                    f'<span style="color:#444466;font-family:monospace;font-size:0.75rem;">[{e["ts"]}]</span> '
                    f'<span style="color:{ac};font-weight:700;font-size:0.75rem;'
                    f'background:rgba(0,0,0,0.25);padding:1px 7px;border-radius:4px;'
                    f'margin:0 6px 0 4px;">{e["agent"]}</span>'
                    f'<span style="color:{lc};font-size:0.72rem;font-weight:600;'
                    f'letter-spacing:0.05em;margin-right:8px;">[{e["level"]}]</span>'
                    f'<span style="color:#D0D0E0;font-size:0.82rem;">{e["msg"]}</span>'
                    f'</div>'
                )

            st.markdown(
                f'<div style="'
                f'background:#07071a; '
                f'border:1px solid rgba(108,99,255,0.25); '
                f'border-radius:14px; '
                f'padding:14px; '
                f'font-family:\'Courier New\',monospace; '
                f'max-height:{"9999px" if show_all else "550px"}; '
                f'overflow-y:auto; '
                f'line-height:1.5;">'
                f'{rows_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

            # ── Estadísticas del log ───────────────────────────────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("📊 Estadísticas del log"):
                from collections import Counter
                agent_counts = Counter(e["agent"] for e in log_entries)
                level_counts = Counter(e["level"] for e in log_entries)
                lc1, lc2 = st.columns(2)
                with lc1:
                    st.markdown("**Por agente:**")
                    st.dataframe(
                        pd.DataFrame(list(agent_counts.items()), columns=["Agente", "Entradas"])
                          .sort_values("Entradas", ascending=False),
                        use_container_width=True, hide_index=True,
                    )
                with lc2:
                    st.markdown("**Por nivel:**")
                    st.dataframe(
                        pd.DataFrame(list(level_counts.items()), columns=["Nivel", "Entradas"])
                          .sort_values("Entradas", ascending=False),
                        use_container_width=True, hide_index=True,
                    )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 6 — PREDICTOR MANUAL
    # ══════════════════════════════════════════════════════════════════════════
    with tab_predictor:
        st.markdown('<div class="section-header">🔮 Predictor Manual</div>',
                    unsafe_allow_html=True)

        _pred       = result.prediction or {}
        _cleaning   = result.cleaning   or {}
        best_pl     = _pred.get("best_pipeline")
        feature_cols= _pred.get("feature_cols", [])
        target_col  = _pred.get("target_col", "Valor objetivo")
        feat_meta   = _cleaning.get("feature_metadata", {})
        feat_ranges = _pred.get("feature_ranges", {})
        best_nm     = _pred.get("best_model_name", "—")
        model_res   = _pred.get("results", {})

        if not best_pl or not feature_cols:
            st.warning("Ejecuta el pipeline completo primero para habilitar el predictor.")
        else:
            best_rmse = model_res.get(best_nm, {}).get("rmse", None)

            st.markdown(
                f'<p style="color:#8888AA;font-size:0.9rem;margin-bottom:16px;">'
                f'Ingresa los valores de las variables y el modelo '
                f'<b style="color:#48CFB2">{best_nm}</b> '
                f'estimará el valor de <b style="color:#6C63FF">{target_col}</b>. '
                f'Los campos se adaptan automáticamente a tu dataset.</p>',
                unsafe_allow_html=True,
            )

            # Identificar columnas de partes de fecha (no están en feat_meta)
            date_part_cols = [
                c for c in feature_cols
                if any(c.endswith(s) for s in ("_year", "_month", "_day"))
                and c not in feat_meta
            ]
            # Columnas numéricas puras en feature_cols que tampoco están en feat_meta
            extra_num_cols = [
                c for c in feature_cols
                if c not in feat_meta and c not in date_part_cols
            ]

            # ── Formulario ─────────────────────────────────────────────────────
            with st.form("manual_pred_form"):
                user_vals: dict = {}

                # Ordenar: numéricos primero, luego categóricos
                sorted_meta = sorted(
                    feat_meta.items(),
                    key=lambda x: (x[1]["type"] != "numeric", x[0])
                )

                col_left, col_right = st.columns(2)
                field_idx = 0

                # ── Campos desde feature_metadata ─────────────────────────────
                for orig_col, meta in sorted_meta:
                    cur = col_left if field_idx % 2 == 0 else col_right
                    field_idx += 1

                    with cur:
                        if meta["type"] == "numeric":
                            rng_min = float(meta.get("min", 0))
                            rng_max = float(meta.get("max", 1))
                            rng_med = float(meta.get("median", (rng_min + rng_max) / 2))
                            step    = max((rng_max - rng_min) / 200, 0.0001) if rng_max > rng_min else 0.01
                            user_vals[orig_col] = st.number_input(
                                label   = orig_col,
                                min_value = rng_min - abs(rng_min) * 0.5 - 1,
                                max_value = rng_max + abs(rng_max) * 0.5 + 1,
                                value   = rng_med,
                                step    = step,
                                format  = "%.4f",
                                help    = f"Rango en datos: [{rng_min:.4f}, {rng_max:.4f}] | Mediana: {rng_med:.4f}",
                                key     = f"pf_{orig_col}",
                            )
                        elif meta["type"] in ("ohe", "label"):
                            cats = meta.get("categories", ["(sin categorías)"])
                            user_vals[orig_col] = st.selectbox(
                                label   = orig_col,
                                options = cats,
                                help    = f"Tipo: {meta['type'].upper()} · {len(cats)} categorías",
                                key     = f"pf_{orig_col}",
                            )

                # ── Campos de partes de fecha ──────────────────────────────────
                if date_part_cols:
                    st.markdown("---")
                    st.markdown('<p style="color:#8888AA;font-size:0.82rem;">Columnas de fecha detectadas:</p>',
                                unsafe_allow_html=True)
                    date_cols_l, date_cols_r = st.columns(2)
                    for dc in date_part_cols:
                        cur = date_cols_l if field_idx % 2 == 0 else date_cols_r
                        field_idx += 1
                        rng = feat_ranges.get(dc, {})
                        _min = int(rng.get("min", 2020))
                        _max = int(rng.get("max", 2025))
                        _med = int(rng.get("median", 2022))
                        with cur:
                            user_vals[dc] = st.number_input(
                                label     = dc,
                                min_value = _min,
                                max_value = _max,
                                value     = _med,
                                step      = 1,
                                key       = f"pf_{dc}",
                            )

                # ── Columnas extra sin metadata ────────────────────────────────
                for ec in extra_num_cols:
                    cur = col_left if field_idx % 2 == 0 else col_right
                    field_idx += 1
                    rng = feat_ranges.get(ec, {})
                    rng_min = float(rng.get("min", 0))
                    rng_max = float(rng.get("max", 1))
                    rng_med = float(rng.get("median", (rng_min + rng_max) / 2))
                    with cur:
                        user_vals[ec] = st.number_input(
                            label     = ec,
                            value     = rng_med,
                            key       = f"pf_{ec}",
                        )

                st.markdown("<br>", unsafe_allow_html=True)
                predict_btn = st.form_submit_button(
                    f"Predecir {target_col}",
                    type="primary",
                    use_container_width=True,
                )

            # ── Inferencia ─────────────────────────────────────────────────────
            if predict_btn:
                try:
                    # Reconstruir fila en el espacio de features del modelo
                    row: dict = {}

                    for orig_col, meta in feat_meta.items():
                        if meta["type"] == "numeric":
                            row[orig_col] = float(user_vals.get(orig_col, meta.get("median", 0)))

                        elif meta["type"] == "ohe":
                            # Todas las columnas OHE a 0
                            for ohe_col in meta.get("ohe_cols", []):
                                row[ohe_col] = 0.0
                            # Activar la columna seleccionada
                            selected = str(user_vals.get(orig_col, ""))
                            ohe_col_name = f"{orig_col}_{selected}"
                            if ohe_col_name in meta.get("ohe_cols", []):
                                row[ohe_col_name] = 1.0
                            elif meta.get("ohe_cols"):
                                row[meta["ohe_cols"][0]] = 1.0  # fallback

                        elif meta["type"] == "label":
                            le_map = meta.get("le_mapping", {})
                            selected = str(user_vals.get(orig_col, ""))
                            row[orig_col] = float(le_map.get(selected, 0))

                    # Partes de fecha y extras
                    for dc in date_part_cols + extra_num_cols:
                        row[dc] = float(user_vals.get(dc, 0))

                    # DataFrame con el orden exacto de features del modelo
                    row_df = pd.DataFrame([{c: row.get(c, 0.0) for c in feature_cols}])

                    prediction = float(best_pl.predict(row_df)[0])

                    # ── Resultado visual ───────────────────────────────────────
                    st.markdown(
                        f'<div style="'
                        f'background:linear-gradient(135deg,rgba(108,99,255,0.2),rgba(72,207,178,0.15));'
                        f'border:1px solid rgba(108,99,255,0.5);'
                        f'border-radius:16px;padding:24px 32px;margin:16px 0;text-align:center;">'
                        f'<p style="color:#A0A0C0;font-size:0.85rem;margin:0 0 8px 0;">'
                        f'Resultado de la predicción ({best_nm})</p>'
                        f'<p style="color:#6C63FF;font-size:2.8rem;font-weight:700;margin:0;">'
                        f'{prediction:,.4f}</p>'
                        f'<p style="color:#48CFB2;font-size:1rem;margin:8px 0 0 0;font-weight:600;">'
                        f'{target_col}</p>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    # Métricas del modelo usado
                    rm1, rm2, rm3 = st.columns(3)
                    rm1.metric("Predicción",   f"{prediction:,.4f}")
                    rm2.metric("Modelo",        best_nm)
                    rm3.metric("RMSE del modelo",
                               f"{best_rmse:.4f}" if best_rmse is not None else "—")

                    # Tabla de valores ingresados
                    with st.expander("Ver valores ingresados"):
                        inputs_display = []
                        for orig_col, meta in feat_meta.items():
                            inputs_display.append({
                                "Variable":  orig_col,
                                "Tipo":      meta["type"].upper(),
                                "Ingresado": str(user_vals.get(orig_col, "—")),
                            })
                        for dc in date_part_cols + extra_num_cols:
                            inputs_display.append({
                                "Variable":  dc,
                                "Tipo":      "NUMERIC",
                                "Ingresado": str(user_vals.get(dc, "—")),
                            })
                        st.dataframe(
                            pd.DataFrame(inputs_display),
                            use_container_width=True, hide_index=True,
                        )

                except Exception as pred_err:
                    st.error(f"Error al generar la predicción: {pred_err}")
                    st.info("Revisa que los valores ingresados estén dentro de los rangos esperados.")

