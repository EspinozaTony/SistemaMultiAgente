"""
Agente Orquestador

Coordina la ejecución secuencial del pipeline:
    1. Agente EDA         → estadísticas + visualizaciones
    2. Agente Limpieza    → dataset limpio + reporte
    3. Agente Predicción  → modelos entrenados + comparativa

Incluye PipelineLogger para registro detallado con timestamps,
niveles y etiqueta de agente. Usable desde la interfaz Streamlit.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable

import pandas as pd

from agents.eda_agent import run_eda_agent
from agents.cleaning_agent import run_cleaning_agent
from agents.prediction_agent import run_prediction_agent


# ══════════════════════════════════════════════════════════════════════════════
# LOGGER DEL PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class PipelineLogger:
    """
    Registrador de eventos del pipeline con timestamps y niveles.
    Convierte los mensajes de cada agente en entradas estructuradas
    y añade eventos extra del orquestador.
    """

    LEVEL_ORDER = ["START", "END", "SUCCESS", "DATA", "INFO", "WARNING", "ERROR"]

    def __init__(self):
        self.entries: list[dict[str, str]] = []

    # ── Métodos de registro ───────────────────────────────────────────────────

    def log(self, agent: str, level: str, msg: str) -> None:
        self.entries.append({
            "ts":    datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "agent": agent,
            "level": level,
            "msg":   str(msg),
        })

    def info(self,    agent: str, msg: str) -> None: self.log(agent, "INFO",    msg)
    def success(self, agent: str, msg: str) -> None: self.log(agent, "SUCCESS", msg)
    def warning(self, agent: str, msg: str) -> None: self.log(agent, "WARNING", msg)
    def error(self,   agent: str, msg: str) -> None: self.log(agent, "ERROR",   msg)
    def start(self,   agent: str, msg: str) -> None: self.log(agent, "START",   msg)
    def end(self,     agent: str, msg: str) -> None: self.log(agent, "END",     msg)
    def data(self,    agent: str, msg: str) -> None: self.log(agent, "DATA",    msg)

    def from_messages(self, agent: str, messages: list[str]) -> None:
        """
        Convierte la lista de mensajes de un agente (con emojis de Streamlit)
        a entradas de log con nivel automático.
        """
        _emoji_map = {
            "✅": "SUCCESS", "[OK]": "SUCCESS",
            "⚠️": "WARNING", "⚠":   "WARNING",
            "❌": "ERROR",
            "🏆": "SUCCESS",
            "📊": "DATA", "📈": "DATA", "📐": "DATA", "◆": "DATA",
            "🔧": "INFO",  "🗑️": "INFO", "📅": "INFO",
            "🔡": "INFO",  "ℹ️": "INFO",
        }
        for raw in messages:
            level = "INFO"
            for emoji, lvl in _emoji_map.items():
                if raw.startswith(emoji):
                    level = lvl
                    break
            # Eliminar emojis y markdown bold para el log limpio
            clean = raw
            for ch in ["✅","⚠️","⚠","❌","📊","📈","📐","🔧","🗑️","📅","🔡","🏆","ℹ️","🤖","🧹","🔍"]:
                clean = clean.replace(ch, "")
            clean = clean.replace("**", "").strip()
            self.log(agent, level, clean)


# ══════════════════════════════════════════════════════════════════════════════
# RESULTADO DEL PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class PipelineResult:
    """Contenedor estructurado con los resultados de todos los agentes."""

    def __init__(self):
        self.eda:        dict[str, Any] | None = None
        self.cleaning:   dict[str, Any] | None = None
        self.prediction: dict[str, Any] | None = None
        self.errors:     dict[str, str]        = {}
        self.logger:     PipelineLogger        = PipelineLogger()
        self.status:     dict[str, str]        = {
            "eda":        "pendiente",
            "cleaning":   "pendiente",
            "prediction": "pendiente",
        }

    def is_complete(self) -> bool:
        return all(v == "ok" for v in self.status.values())

    def summary(self) -> str:
        lines = ["### Resumen del Pipeline"]
        icons = {"ok": "OK", "error": "ERROR", "pendiente": "PENDING"}
        for stage, st in self.status.items():
            lines.append(f"- [{icons.get(st,'?')}] {stage.upper()}: {st}")
        if self.errors:
            lines.append("\n### Errores")
            for stage, err in self.errors.items():
                lines.append(f"- {stage}: {err}")
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(
    df: pd.DataFrame,
    progress_callback: Callable[[str, int], None] | None = None,
) -> PipelineResult:
    """
    Ejecuta el pipeline completo de agentes de forma secuencial.

    Parámetros
    ----------
    df                : DataFrame cargado desde el archivo del usuario.
    progress_callback : Función opcional (mensaje: str, porcentaje: int) → None.

    Retorna
    -------
    PipelineResult con resultados de cada agente y log completo.
    """
    result = PipelineResult()
    log    = result.logger

    def _progress(msg: str, pct: int) -> None:
        if progress_callback:
            progress_callback(msg, pct)

    # ── Log inicial ───────────────────────────────────────────────────────────
    log.start("Orquestador", f"Pipeline iniciado · Dataset: {df.shape[0]} filas x {df.shape[1]} columnas")
    log.data("Orquestador", f"Columnas: {', '.join(df.columns.tolist())}")
    log.data("Orquestador", f"Tipos detectados: numéricas={df.select_dtypes(include='number').shape[1]}, "
             f"categóricas={df.select_dtypes(include=['object','category']).shape[1]}")
    log.data("Orquestador", f"Nulos totales: {int(df.isnull().sum().sum())} · "
             f"Duplicados: {int(df.duplicated().sum())}")
    log.info("Orquestador", "Iniciando ejecución secuencial: EDA → Limpieza → Predicción")

    # ════════════════════════════════════════════════════════════════════════
    # ETAPA 1 — EDA
    # ════════════════════════════════════════════════════════════════════════
    _progress("Ejecutando Agente 1: Análisis Exploratorio (EDA)...", 5)
    log.start("EDA", "Agente 1 iniciado · Análisis Exploratorio de Datos")
    log.info("EDA", f"Columnas numéricas disponibles: {df.select_dtypes(include='number').shape[1]}")
    log.info("EDA", f"Columnas categóricas disponibles: {df.select_dtypes(include=['object','category']).shape[1]}")

    try:
        eda_out = run_eda_agent(df)
        result.eda = eda_out
        result.status["eda"] = "ok"

        # Mensajes del agente
        log.from_messages("EDA", eda_out.get("messages", []))

        # Estadísticas clave
        stats = eda_out.get("stats", {})
        if stats:
            log.data("EDA", f"Shape: {stats.get('filas',0)} filas x {stats.get('columnas',0)} columnas")
            log.data("EDA", f"Nulos: {stats.get('total_nulos',0)} · Duplicados: {stats.get('duplicados',0)} · "
                     f"Cols. numéricas: {stats.get('columnas_num',0)} · Cols. cat.: {stats.get('columnas_cat',0)}")

            t = stats.get("target", {})
            if t:
                log.data("EDA", f"[Target '{eda_out.get('target_col','')}'] "
                         f"Media={t.get('media',0):.4f} · Mediana={t.get('mediana',0):.4f} · "
                         f"Std={t.get('std',0):.4f}")
                log.data("EDA", f"[Target] Min={t.get('min',0):.4f} · Max={t.get('max',0):.4f} · "
                         f"Q25={t.get('q25',0):.4f} · Q75={t.get('q75',0):.4f}")
                log.data("EDA", f"[Target] Sesgo={t.get('skewness',0):.4f} · Curtosis={t.get('kurtosis',0):.4f}")

        null_info = eda_out.get("null_info", {})
        if null_info:
            for col, cnt in null_info.items():
                log.warning("EDA", f"Columna '{col}': {cnt} valores nulos ({cnt/max(df.shape[0],1)*100:.1f}%)")
        else:
            log.success("EDA", "No se detectaron valores nulos en el dataset")

        log.success("EDA", f"Histograma generado para '{eda_out.get('target_col','')}'")
        log.success("EDA", "Matriz de correlación generada (triángulo inferior)")
        log.end("EDA", "Agente 1 finalizado correctamente")
        _progress("EDA completado.", 35)

    except Exception as e:
        result.status["eda"] = "error"
        result.errors["eda"] = str(e)
        log.error("EDA", f"Agente 1 falló: {e}")
        _progress(f"EDA falló: {e}", 35)
        result.eda = {
            "target_col": None, "stats": {}, "null_info": {},
            "histogram_b64": None, "corr_b64": None,
            "messages": [f"❌ Error en EDA: {e}"],
        }

    # ════════════════════════════════════════════════════════════════════════
    # ETAPA 2 — LIMPIEZA
    # ════════════════════════════════════════════════════════════════════════
    target_from_eda = (result.eda or {}).get("target_col")
    _progress("Ejecutando Agente 2: Limpieza de Datos...", 40)
    log.start("Limpieza", f"Agente 2 iniciado · Target detectado: '{target_from_eda or 'no detectado'}'")

    try:
        cleaning_out = run_cleaning_agent(df, target_col=target_from_eda)
        result.cleaning = cleaning_out
        result.status["cleaning"] = "ok"

        log.from_messages("Limpieza", cleaning_out.get("messages", []))

        rep = cleaning_out.get("report", {})
        if rep:
            log.data("Limpieza", f"Shape: {rep.get('shape_inicial')} → {rep.get('shape_final')}")
            log.data("Limpieza", f"Duplicados eliminados: {rep.get('duplicados_eliminados', 0)}")
            log.data("Limpieza", f"Nulos restantes tras imputación: {rep.get('nulos_restantes', 0)}")

            imp = rep.get("imputacion", {})
            for col, info in imp.items():
                log.info("Limpieza", f"Imputación '{col}': método={info['tipo']}, "
                         f"valor={info['valor']}, nulos={info['nulos_imputados']}")

        enc = cleaning_out.get("encodings", {})
        for col, method in enc.items():
            log.info("Limpieza", f"Encoding '{col}': {method}")

        fmeta = cleaning_out.get("feature_metadata", {})
        log.data("Limpieza", f"Feature metadata capturada: {len(fmeta)} columnas rastreadas para predictor manual")

        date_cols = (rep or {}).get("columnas_fecha_convertidas", [])
        for dc in date_cols:
            log.info("Limpieza", f"Columna fecha '{dc}' → descompuesta en year/month/day")

        log.end("Limpieza", "Agente 2 finalizado correctamente")
        _progress("Limpieza completada.", 65)

    except Exception as e:
        result.status["cleaning"] = "error"
        result.errors["cleaning"] = str(e)
        log.error("Limpieza", f"Agente 2 falló: {e}")
        _progress(f"Limpieza falló: {e}", 65)
        result.cleaning = {
            "df_clean": df.copy(), "report": {}, "encodings": {},
            "messages": [f"❌ Error en limpieza: {e}"],
            "target_col": target_from_eda, "feature_metadata": {},
        }

    # ════════════════════════════════════════════════════════════════════════
    # ETAPA 3 — PREDICCIÓN
    # ════════════════════════════════════════════════════════════════════════
    df_clean   = result.cleaning["df_clean"]
    target_col = result.cleaning.get("target_col") or target_from_eda
    _progress("Ejecutando Agente 3: Modelo Predictivo...", 70)
    log.start("Predicción", f"Agente 3 iniciado · Target: '{target_col}'")
    log.data("Predicción", f"Dataset limpio: {df_clean.shape[0]} filas x {df_clean.shape[1]} columnas")
    log.info("Predicción", "Modelos a entrenar: Regresión Lineal, Árbol de Decisión")

    try:
        prediction_out = run_prediction_agent(
            df_clean=df_clean,
            df_original=df,
            target_col=target_col,
        )
        result.prediction = prediction_out
        result.status["prediction"] = "ok"

        log.from_messages("Predicción", prediction_out.get("messages", []))

        model_results = prediction_out.get("results", {})
        for name, metrics in model_results.items():
            log.data("Predicción", f"[{name}] RMSE={metrics.get('rmse',0):.6f} · "
                     f"R²={metrics.get('r2',0):.6f} · RMSE-CV={metrics.get('rmse_cv',0):.6f} · "
                     f"R²-CV={metrics.get('r2_cv',0):.6f}")

        best = prediction_out.get("best_model_name", "")
        if best:
            bm = model_results.get(best, {})
            log.success("Predicción", f"GANADOR: '{best}' · RMSE={bm.get('rmse',0):.6f} · R²={bm.get('r2',0):.6f}")

        feats = prediction_out.get("feature_cols", [])
        log.data("Predicción", f"Features ({len(feats)}): {', '.join(feats[:15])}{'...' if len(feats)>15 else ''}")
        log.info("Predicción", "Pipeline sklearn almacenado para predicciones manuales")
        log.end("Predicción", "Agente 3 finalizado correctamente")
        _progress("Predicción completada.", 100)

    except Exception as e:
        result.status["prediction"] = "error"
        result.errors["prediction"] = str(e)
        log.error("Predicción", f"Agente 3 falló: {e}")
        _progress(f"Predicción falló: {e}", 100)
        result.prediction = {
            "results": {}, "best_model_name": None,
            "best_pipeline": None, "feature_ranges": {},
            "predictions_df": None,
            "comparison_b64": None, "scatter_b64": None,
            "importance_b64": None, "category_b64": None,
            "messages": [f"❌ Error en predicción: {e}"],
            "feature_cols": [], "target_col": target_col,
        }

    # ── Log final ─────────────────────────────────────────────────────────────
    n_ok = sum(1 for v in result.status.values() if v == "ok")
    log.end("Orquestador", f"Pipeline finalizado · {n_ok}/3 etapas OK · "
            f"Total entradas log: {len(log.entries)}")

    return result
