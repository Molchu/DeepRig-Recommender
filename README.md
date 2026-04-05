# NeuralRig-Architect

NeuralRig-Architect es un motor de recomendación de builds de PC basado en Deep Learning.  
En lugar de reglas rígidas de compatibilidad, usa una arquitectura **Two-Tower (TFRS)** para aprender sinergias entre requerimientos de usuario y perfiles técnicos de hardware.

## Objetivo

- Recomendar configuraciones balanceadas por presupuesto y carga de trabajo.
- Reducir cuellos de botella CPU/GPU.
- Priorizar estabilidad térmica en configuraciones de alto TDP.
- Integrar señal de NLP mediante `vrm_sentiment_score` (sentimiento de reviews).

## Stack

- `TensorFlow 2.15+`
- `TensorFlow Recommenders (TFRS)`
- `Pandas`, `NumPy`, `scikit-learn`
- `Streamlit` para demo visual
- `TensorBoard` para monitoreo de entrenamiento

## Arquitectura Two-Tower

### Query Tower (User Intent)

Procesa:
- `budget_max`
- `workload_type` (`gaming_4k`, `deep_learning`, `video_editing`)
- `preferred_brand`
- `noise_level`
- `thermal_priority`

### Candidate Tower (Hardware Profile)

Procesa:
- Categóricas: `cpu_brand`, `gpu_brand`, `cooling_type`, `psu_efficiency`
- Numéricas: `cpu/gpu perf`, `TDP`, `RAM/VRAM`, `PSU`, `precio`, `vrm_sentiment_score`

### Retrieval + Ranking

- Retrieval con `tfrs.tasks.Retrieval` (softmax implícito en sampled softmax).
- Ranking auxiliar con regresión sobre `observed_score`.
- Pérdida física personalizada:
  - `thermal_penalty`: penaliza rigs con enfriamiento insuficiente para su TDP.
  - `bottleneck_penalty`: penaliza disparidad CPU/GPU > 15%.

## Estructura

```text
.
├── app/
│   └── streamlit_app.py
├── neuralrig/
│   ├── config.py
│   ├── physics.py
│   ├── data/
│   │   └── synthetic.py
│   ├── models/
│   │   └── two_tower.py
│   └── training/
│       └── pipeline.py
├── scripts/
│   ├── generate_synthetic_data.py
│   └── train_model.py
└── tests/
    └── test_physics.py
```

## Quickstart

1. Crear entorno e instalar dependencias

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Generar dataset sintético

```bash
python scripts/generate_synthetic_data.py --n-candidates 1400 --n-interactions 9000
```

3. Entrenar y exportar índice de recuperación

```bash
python scripts/train_model.py --epochs 8 --batch-size 256
```

4. Lanzar demo en Streamlit

```bash
streamlit run app/streamlit_app.py
```

5. Visualizar entrenamiento en TensorBoard (opcional)

```bash
tensorboard --logdir=models/latest/tb
```

6. Ejecutar con Docker (opcional)

```bash
docker build -t neuralrig-architect .
docker run -p 8501:8501 neuralrig-architect
```

## Cómo extender a producción

- Reemplazar dataset sintético por datos reales (PCPartPicker, foros, benchmarks).
- Añadir pipeline de scraping + limpieza + validación.
- Usar `ScaNN` en lugar de `BruteForce` para retrieval a gran escala.
- Versionar datasets/modelos (DVC o MLflow).
- Exponer API con `FastAPI + Docker`.

## Nota

Este repo está listo como base técnica para portafolio de Ingeniería de Sistemas: combina fundamentos de hardware (térmica y bottlenecks) con arquitectura moderna de recomendación neuronal.
