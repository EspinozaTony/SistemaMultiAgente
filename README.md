# 🛒 RetailAI — Sistema Multiagente de Análisis y Predicción de Ventas

Sistema multiagente que implementa un pipeline completo de análisis de datos de retail:
**EDA → Limpieza → Predicción**, expuesto mediante una interfaz web en Streamlit.

---

## 🏗️ Arquitectura

```
ProyectoMultiAgent/
├── app.py                      ← Interfaz Streamlit (punto de entrada)
├── requirements.txt
├── generate_sample_data.py     ← Genera un dataset de prueba
├── agents/
│   ├── eda_agent.py            ← Agente 1: Análisis Exploratorio
│   ├── cleaning_agent.py       ← Agente 2: Limpieza de Datos
│   ├── prediction_agent.py     ← Agente 3: Modelo Predictivo
│   └── orchestrator.py         ← Orquestador secuencial
└── utils/
    └── data_utils.py           ← Utilidades compartidas
```

---

## 🤖 Agentes

| Agente | Responsabilidad |
|--------|----------------|
| **Agente 1 — EDA** | Estadísticas descriptivas (media, mediana, nulos, duplicados) + histograma + matriz de correlación |
| **Agente 2 — Limpieza** | Imputación de nulos (mediana/moda), eliminación de duplicados, encoding categórico (OHE / Label) |
| **Agente 3 — Predicción** | Entrena Regresión Lineal y Árbol de Decisión, evalúa con RMSE y R², selecciona el mejor modelo |
| **Orquestador** | Coordina la ejecución secuencial y pasa resultados entre agentes |

---

## 🚀 Instalación y Ejecución

### 1. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 2. (Opcional) Generar dataset de prueba
```bash
python generate_sample_data.py
```

### 3. Lanzar la aplicación
```bash
streamlit run app.py
```

---

## 📊 Características de la Interfaz

- **Carga de archivos**: CSV (cualquier separador/encoding) y Excel (XLSX/XLS)
- **Detección automática** de la columna objetivo de ventas
- **4 pestañas**: EDA | Limpieza | Predicción | Resumen del Pipeline
- **Visualizaciones en tiempo real**: histograma, correlación, scatter, importancia de features
- **Log completo** del pipeline en la pestaña de resumen

---

## 🔧 Adaptabilidad a Diferentes Datasets

El sistema se adapta automáticamente a cualquier dataset mediante:
- **Detección de columna objetivo**: busca nombres como `ventas`, `sales`, `price`, `revenue`, `total`, etc.
- **Detección automática de tipos**: numérico, categórico, fecha
- **Encoding adaptativo**: One-Hot para baja cardinalidad (≤10 categorías), Label Encoding para alta cardinalidad
- **Manejo de encodings**: detección automática con `chardet`, fallback a `latin-1` y `cp1252`
- **Separadores CSV**: detecta `,`, `;`, `\t`, `|` automáticamente
