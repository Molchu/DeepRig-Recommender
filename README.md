# NeuralRig-Architect

NeuralRig-Architect is a deep learning recommendation engine for high-performance PC builds.  
Instead of rigid rule-based compatibility checks, it uses a **Two-Tower architecture (TFRS)** to learn synergies between user needs and hardware technical profiles.

## Objective

- Recommend balanced configurations by budget and workload.
- Reduce CPU/GPU bottlenecks.
- Prioritize thermal stability in high-TDP setups.
- Integrate NLP signal through `vrm_sentiment_score` (user review sentiment).

## Stack

- `TensorFlow 2.15+`
- `TensorFlow Recommenders (TFRS)`
- `Pandas`, `NumPy`, `scikit-learn`
- `Streamlit` for visual demo
- `TensorBoard` for training monitoring

## Two-Tower Architecture

### Query Tower (User Intent)

Processes:
- `budget_max`
- `workload_type` (`gaming_4k`, `deep_learning`, `video_editing`)
- `preferred_brand`
- `noise_level`
- `thermal_priority`

### Candidate Tower (Hardware Profile)

Processes:
- Categorical: `cpu_brand`, `gpu_brand`, `cooling_type`, `psu_efficiency`
- Numeric: `cpu/gpu perf`, `TDP`, `RAM/VRAM`, `PSU`, `price`, `vrm_sentiment_score`

### Retrieval + Ranking

- Retrieval with `tfrs.tasks.Retrieval` (sampled softmax objective).
- Auxiliary ranking head with regression on `observed_score`.
- Custom physics-aware loss:
  - `thermal_penalty`: penalizes rigs with insufficient cooling for their TDP.
  - `bottleneck_penalty`: penalizes CPU/GPU performance gap above 15%.

## Project Structure

```text
.
|-- app/
|   `-- streamlit_app.py
|-- neuralrig/
|   |-- config.py
|   |-- physics.py
|   |-- data/
|   |   `-- synthetic.py
|   |-- models/
|   |   `-- two_tower.py
|   `-- training/
|       `-- pipeline.py
|-- scripts/
|   |-- generate_synthetic_data.py
|   `-- train_model.py
`-- tests/
    `-- test_physics.py
```

## Quickstart

1. Create environment and install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Generate synthetic dataset

```bash
python scripts/generate_synthetic_data.py --n-candidates 1400 --n-interactions 9000
```

3. Train and export retrieval index

```bash
python scripts/train_model.py --epochs 8 --batch-size 256
```

4. Launch Streamlit demo

```bash
streamlit run app/streamlit_app.py
```

5. Visualize training in TensorBoard (optional)

```bash
tensorboard --logdir=models/latest/tb
```

6. Run with Docker (optional)

```bash
docker build -t neuralrig-architect .
docker run -p 8501:8501 neuralrig-architect
```

## Production Extensions

- Replace synthetic data with real data (PCPartPicker, forums, benchmarks).
- Add scraping + cleaning + validation pipeline.
- Use `ScaNN` instead of `BruteForce` for large-scale retrieval.
- Version datasets/models (DVC or MLflow).
- Expose an API with `FastAPI + Docker`.
