from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import tensorflow as tf


MODEL_DIR = Path("models/latest/retrieval_index")
CANDIDATES_CSV = Path("data/raw/candidates.csv")


@st.cache_resource
def load_index(model_path: Path):
    return tf.saved_model.load(str(model_path))


@st.cache_data
def load_candidates(csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def decode_candidate_id(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def build_query_tensor(
    budget_max: float,
    workload_type: str,
    preferred_brand: str,
    noise_level: str,
    thermal_priority: float,
) -> dict[str, tf.Tensor]:
    return {
        "budget_max": tf.constant([budget_max], dtype=tf.float32),
        "workload_type": tf.constant([workload_type]),
        "preferred_brand": tf.constant([preferred_brand]),
        "noise_level": tf.constant([noise_level]),
        "thermal_priority": tf.constant([thermal_priority], dtype=tf.float32),
    }


st.set_page_config(page_title="NeuralRig-Architect", layout="wide")
st.title("NeuralRig-Architect")
st.caption("Motor de recomendación Two-Tower para builds de alto rendimiento.")

if not MODEL_DIR.exists():
    st.error(
        "No existe el índice de retrieval. Ejecuta primero:\n"
        "`python scripts/generate_synthetic_data.py` y luego `python scripts/train_model.py`."
    )
    st.stop()

if not CANDIDATES_CSV.exists():
    st.error("No existe `data/raw/candidates.csv`.")
    st.stop()

index = load_index(MODEL_DIR)
candidates_df = load_candidates(CANDIDATES_CSV)

with st.sidebar:
    st.header("Preferencias")
    budget = st.slider("Budget max (USD)", min_value=800, max_value=6000, value=2500, step=50)
    workload = st.selectbox("Workload", ["gaming_4k", "deep_learning", "video_editing"])
    preferred_brand = st.selectbox("Preferred GPU brand", ["no_preference", "NVIDIA", "AMD"])
    noise_level = st.selectbox("Noise level", ["silent", "balanced", "max_performance"])
    thermal_priority = st.slider("Thermal priority", min_value=0.2, max_value=1.0, value=0.7, step=0.05)
    k = st.slider("Top-K recommendations", min_value=3, max_value=20, value=8, step=1)
    run = st.button("Recommend")

if run:
    query = build_query_tensor(
        budget_max=float(budget),
        workload_type=workload,
        preferred_brand=preferred_brand,
        noise_level=noise_level,
        thermal_priority=float(thermal_priority),
    )
    scores, ids = index(query, k=tf.constant(k))
    decoded_ids = [decode_candidate_id(v) for v in ids[0].numpy().tolist()]
    retrieval_scores = scores[0].numpy().tolist()

    recs = pd.DataFrame({"candidate_id": decoded_ids, "retrieval_score": retrieval_scores})
    recs = recs.merge(candidates_df, on="candidate_id", how="left")
    recs["bottleneck_gap_pct"] = (
        (recs["cpu_perf_score"] - recs["gpu_perf_score"]).abs()
        / recs[["cpu_perf_score", "gpu_perf_score"]].max(axis=1)
        * 100.0
    )
    recs["thermal_margin"] = recs["cooling_capacity"] - (recs["total_tdp"] / 500.0)

    st.subheader("Top recommendations")
    st.dataframe(
        recs[
            [
                "candidate_id",
                "retrieval_score",
                "price_usd",
                "cpu_brand",
                "gpu_brand",
                "cpu_perf_score",
                "gpu_perf_score",
                "total_tdp",
                "cooling_type",
                "thermal_margin",
                "bottleneck_gap_pct",
                "vrm_sentiment_score",
            ]
        ],
        use_container_width=True,
    )

    st.subheader("Quick diagnostics")
    st.metric("Avg bottleneck gap (%)", f"{recs['bottleneck_gap_pct'].mean():.2f}")
    st.metric("Avg thermal margin", f"{recs['thermal_margin'].mean():.3f}")
