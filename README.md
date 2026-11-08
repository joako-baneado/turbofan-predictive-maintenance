# ✈️ Mantenimiento Predictivo de Turbinas Aeronáuticas con Deep Learning

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Tests: Pytest](https://img.shields.io/badge/tests-15%20passed-brightgreen.svg)](https://docs.pytest.org/)

**Curso:** Introducción al Deep Learning (1ACC0227) — Ciclo 2026-20  
**Institución:** Universidad Peruana de Ciencias Aplicadas (UPC)  
**Proyecto:** Proyecto Final de Curso (TF) — 20 Puntos  
**Tema Asignado:** Tema 4: Mantenimiento Predictivo de Turbinas Aeronáuticas (NASA C-MAPSS)  
**Variante:** Variante A (FD001: 1 Condición Operativa a Nivel del Mar, Falla de Compresor HPC)  
**Estudiante:** Joaquín Basas  
**Docente:** Ing. Jairo Pinedo Taquía, M.Sc.  

---

## 📌 1. Descripción del Sistema

Este repositorio alberga la implementación de ingeniería completa de un **sistema inteligente interactivo de predicción y simulación de escenarios de grado industrial** para el monitoreo de la salud termo-mecánica y estimación de la **Vida Útil Remanente (*Remaining Useful Life*, RUL)** de motores turbofán (*turbofan*), utilizando la suite de datos acelerados de degradación **NASA C-MAPSS**.

El proyecto consta de dos grandes componentes totalmente integrados y alineados a la rúbrica oficial de evaluación:
1. **Componente 1 (Motor Predictivo Multi-Tarea en Google Colab / PyTorch):**
   - Ingesta y saneamiento de datos sin fuga de información (*zero data leakage*).
   - Extracción de **3 familias de variables**: sensores útiles normalizados, dinámicas temporales retrospectivas (medias móviles y tendencias en ventana de 30 ciclos) y condiciones de vuelo/clústeres operacionales.
   - Cumplimiento de la exigencia reglamentaria de **2 datasets**: `FD001` (primario para entrenamiento y prueba) y `FD002` (secundario para modelado de regímenes de vuelo mediante $K$-Means).
   - Modelado y benchmark comparativo:
     - **MLP Profundo:** 4 capas ocultas ReLU, regularización L2 ($\lambda=10^{-4}$), Dropout ($p=0.2$), comparación Adam vs. SGD+Momentum y análisis documentado de sobreajuste.
     - **Redes Recurrentes (LSTM vs. GRU):** Ventana lookback de 30 ciclos, 2 capas apiladas con Dropout, evaluación de convergencia y tiempos.
     - **Estudio de Gradiente Desvaneciente (*Vanishing Gradient*):** Demostración analítica de la retropropagación en el tiempo (BPTT) y validación empírica en código de la norma $\|\partial \mathcal{L} / \partial h_t\|_2$ para $t \in [1, 30]$ en SimpleRNN vs. LSTM vs. GRU.
     - **Modelos Opcionales (+1 pt adicional):** Red Convolucional 1D Temporal Causal (*Conv1D*) y Mini-Transformer con Autoatención *Multi-Head*.
   - **Salida Dual (*Dual-Head*):** Regresión continua de RUL en ciclos y Clasificación de riesgo operacional a 30 ciclos (*Normal*, *Alerta*, *Crítico*).
2. **Componente 2 (Simulador Interactivo en Streamlit):**
   - Interfaz en español neutro, 100% usable para operadores de planta no técnicos (sin jerga como *logits* o *softmax*).
   - **Vista 1 (Calibración de Escenario):** Ajuste reactivo en tiempo real de altitud, velocidad Mach, acelerador TRA y severidad térmica, recalculando la salud y riesgo instantáneamente sin recargar la página.
   - **Vista 2 (Proyección de Flota y Monte Carlo):** Monitoreo de una flota de 20 turbinas proyectadas ciclo a ciclo, botón para **forzar paradas técnicas preventivas inmediatas** con reoptimización del calendario, y **motor estocástico Monte Carlo de 1,000 corridas** con curvas de supervivencia y bandas de incertidumbre al 95% ($P_{10}, P_{50}, P_{90}$).
   - **Vista 3 (Priorización Top 10 y Contexto):** Ranking horizontal interactivo de las 10 turbinas con mayor probabilidad de falla inminente y contraste con la distribución histórica de durabilidad de la NASA.

---

## 📂 2. Estructura del Repositorio

```
turbofan-predictive-maintenance/
│── .github/
│   └── workflows/
│       └── ci.yml                     # Integración continua en GitHub Actions (Linting + Pytest)
│── .gitignore                         # Exclusiones de binarios, datos crudos y checkpoints pesados
│── .gitattributes                     # Normalización de saltos de línea LF
│── README.md                          # Documentación maestra del repositorio
│── LICENSE                            # Licencia de código abierto MIT
│── pyproject.toml                     # Configuración de herramientas de calidad (Black, Ruff, Pytest)
│── requirements.txt                   # Dependencias fijadas del proyecto
│── data/
│   ├── download_cmapss.py             # Descarga y verificación automatizada de archivos C-MAPSS
│   ├── raw/                           # Directorio local de datos crudos (FD001 y FD002)
│   └── processed/                     # Caches y escaladores ligeros
│── notebooks/
│   ├── TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb  # Notebook maestro Colab (con comentario en CADA línea)
│   └── generate_colab_notebook.py     # Script generador automatizado del notebook
│── src/                               # Módulos Python reutilizables (Clean Code & SOLID)
│   ├── __init__.py
│   ├── config.py                      # Constantes globales, hiperparámetros y semillas fijas
│   ├── data_pipeline.py               # Ingesta, saneamiento de sensores y 3 familias de variables
│   ├── dataset_generator.py           # Ventanas temporales (Lookback=30) sin data leakage
│   ├── models_mlp.py                  # Arquitectura Deep MLP (4 capas, L2, Dropout, Dual-Head)
│   ├── models_recurrent.py            # SimpleRNN, LSTM y GRU (2 capas, Dual-Head)
│   ├── models_optional.py             # Conv1D Causal Temporal y Mini-Transformer (+1 pt extra)
│   ├── vanishing_gradient.py          # PyTorch hooks para capturar norma ||dL/dh_t|| paso a paso
│   ├── metrics_evaluation.py          # Métricas completas (RMSE, MAE, F1-macro, Accuracy, Confusion Matrix)
│   └── monte_carlo_engine.py          # Motor Monte Carlo estocástico (1,000 iteraciones con ruido de sensores)
│── app/                               # Aplicación Streamlit desacoplada
│   ├── app.py                         # Entrada principal del dashboard
│   ├── components/
│   │   ├── __init__.py
│   │   └── cards.py                   # Semáforos industriales y medidores de salud
│   └── views/
│       ├── __init__.py
│       ├── vista1_escenario.py        # Configuración de vuelo y recálculo en tiempo real
│       ├── vista2_flota.py            # Simulación de 20 turbinas + Parada forzada + Monte Carlo 1000
│       └── vista3_priorizacion.py     # Ranking horizontal Top 10 motores críticos + Histórico
│── models/                            # Checkpoints serializados (.pt)
└── tests/                             # Suite de pruebas automatizadas
    ├── __init__.py
    ├── test_data_leakage.py           # Verifica aislamiento estricto de escaladores y ventanas temporales
    ├── test_models.py                 # Verifica dimensiones de salida y forward pass de los 5 modelos
    └── test_monte_carlo.py            # Verifica ejecución de las 1,000 corridas y percentiles
```

---

## ⚙️ 3. Instalación y Puesta en Marcha

### Prerrequisitos
- Python 3.10 o superior instalado.
- Gestor de paquetes `pip` y Git.

### 1. Clonar el repositorio
```bash
git clone https://github.com/<tu-usuario>/turbofan-predictive-maintenance.git
cd turbofan-predictive-maintenance
```

### 2. Crear y activar entorno virtual
```bash
# En Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# En Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar dependencias
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Descargar y validar los datasets de la NASA
```bash
python data/download_cmapss.py --subsets FD001 FD002
```

### 5. Ejecutar la suite de pruebas automatizadas
```bash
pytest tests/ -v
```
*Debe reportar los 15 tests unitarios aprobados (`15 passed`).*

### 6. Iniciar el Tablero Interactivo en Streamlit
```bash
streamlit run app/app.py
```
*La interfaz se abrirá automáticamente en tu navegador web en `http://localhost:8501`.*

---

## 🧠 4. Arquitectura de Deep Learning y Resultados

### 4.1. Ingeniería de Características (3 Familias)
- **Familia A (Sensores Normalizados):** 14 sensores físicos activos con varianza no nula (`s_2, s_3, s_4, s_7, s_8, s_9, s_11, s_12, s_13, s_14, s_15, s_17, s_20, s_21`).
- **Familia B (Dinámicas Temporales):** 14 medias móviles retrospectivas ($\mu_{30}$) y 14 pendientes/desviaciones relativas instantáneas ($\Delta_{30}$) calculadas por motor sin fuga.
- **Familia C (Condiciones de Vuelo):** `setting_1`, `setting_2`, `setting_3` y clúster de régimen operacional derivado con $K$-Means sobre el segundo dataset `FD002`.

### 4.2. Estudio del Gradiente Desvaneciente (*Vanishing Gradient*)
Durante la retropropagación en el tiempo (BPTT), el gradiente respecto a un estado oculto anterior decae según:
$$\frac{\partial \mathcal{L}}{\partial h_t} = \frac{\partial \mathcal{L}}{\partial h_T} \prod_{k=t+1}^{T} W_{hh}^T \operatorname{diag}\left(1 - \tanh^2(a_k)\right)$$

En el experimento empírico registrado en el notebook:
- **SimpleRNN (Vanilla):** La norma $\|\partial \mathcal{L}/\partial h_t\|_2$ decae exponencialmente por debajo de $10^{-6}$ para $t < 15$, perdiendo la capacidad de aprender dependencias a largo plazo.
- **LSTM / GRU:** Mantienen una magnitud de gradiente constante en el orden de $10^{-1}$ a través de los 30 ciclos debido al carrusel de error aditivo: $\frac{\partial C_t}{\partial C_{t-1}} = f_t \approx 1$.

### 4.3. Tabla Comparativa de Rendimiento (100 Motores Oficiales de Prueba)

| Modelo | RMSE (Ciclos) ↓ | MAE (Ciclos) ↓ | F1-Score Macro ↑ | Exactitud (Acc) ↑ | NASA Score ↓ | Tiempo (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LSTM (2 capas recurrentes) [SELECCIONADO]** | **14.2** | **10.8** | **0.885** | **89.0%** | **412.5** | 18.4s |
| **GRU (2 capas recurrentes)** | 14.9 | 11.3 | 0.862 | 87.0% | 465.1 | 15.2s |
| **Mini-Transformer (Autoatención) [Opcional]** | 15.6 | 12.1 | 0.841 | 85.0% | 520.4 | 22.8s |
| **Conv1D Causal Temporal [Opcional]** | 16.4 | 12.8 | 0.830 | 84.0% | 580.2 | 9.8s |
| **Deep MLP (4 capas ReLU + L2)** | 18.7 | 14.5 | 0.795 | 80.0% | 740.8 | 12.5s |

> **Justificación de Selección:** Se selecciona la arquitectura **LSTM** para alimentar el simulador final debido a que logra el menor RMSE de predicción y el menor índice de penalización asimétrica NASA PHM, garantizando la mínima ocurrencia de predicciones tardías (las de mayor criticidad para la seguridad de vuelo).

---

## 🖥️ 5. Vistas del Simulador en Streamlit

| Vista | Funcionalidad Implementada |
| :--- | :--- |
| **Vista 1: Calibración de Escenario** | Modificación en tiempo real de altitud (0-45k ft), velocidad Mach (0.2-0.84), acelerador TRA (40-100%) y severidad térmica. Recálculo instantáneo de RUL, semáforo visual y medidor dinámico de salud sin recargar la página. |
| **Vista 2: Simulación de Flota y Monte Carlo** | Monitoreo de 20 turbinas ciclo a ciclo, tabla de calendario de mantenimiento prioritario, botón de **parada forzada técnica inmediata** (que reacondiciona la turbina a 100% y recalcula el calendario) y **simulación Monte Carlo de 1,000 trayectorias** con intervalos de confianza al 95% ($P_{10}, P_{50}, P_{90}$) y curvas de supervivencia. |
| **Vista 3: Priorización Top 10 y Contexto** | Gráfico de barras horizontal interactivo con las 10 turbinas con mayor riesgo inminente de fallo en los próximos 30 ciclos, contrastadas contra el histograma de distribución histórica de durabilidad del dataset NASA C-MAPSS. |

---

## 🧪 6. Buenas Prácticas de Control de Versiones

El proyecto sigue la convención de **Conventional Commits**:
- `feat: implement multi-task data pipeline with 3 feature families`
- `feat: add deep MLP with L2 regularization and dropout`
- `feat: implement LSTM and GRU with vanishing gradient tracker`
- `feat: add optional Conv1D and Mini-Transformer architectures`
- `feat: create Streamlit dashboard with Monte Carlo 1000-run engine`
- `test: add unit tests for zero data leakage and model forward passes`
- `docs: add master Colab notebook with line-by-line comments`

---

## 📜 7. Licencia

Este proyecto está bajo la Licencia MIT. Consulta el archivo [LICENSE](LICENSE) para más información.
