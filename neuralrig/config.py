from dataclasses import dataclass
from pathlib import Path

QUERY_STRING_FEATURES = [
    "workload_type",
    "preferred_brand",
    "noise_level",
]

QUERY_NUMERIC_FEATURES = [
    "budget_max",
    "thermal_priority",
]

CANDIDATE_STRING_FEATURES = [
    "candidate_id",
    "cpu_brand",
    "gpu_brand",
    "cooling_type",
    "psu_efficiency",
]

CANDIDATE_NUMERIC_FEATURES = [
    "cpu_perf_score",
    "gpu_perf_score",
    "cpu_tdp",
    "gpu_tdp",
    "total_tdp",
    "ram_gb",
    "vram_gb",
    "psu_watts",
    "cooling_capacity",
    "price_usd",
    "vrm_sentiment_score",
]

LABEL_COLUMN = "observed_score"


@dataclass(frozen=True)
class TrainConfig:
    data_dir: Path = Path("data/raw")
    model_dir: Path = Path("models/latest")
    epochs: int = 8
    batch_size: int = 256
    learning_rate: float = 0.08
    embedding_dim: int = 32
    ranking_weight: float = 0.3
    thermal_weight: float = 0.8
    bottleneck_weight: float = 0.8
    validation_split: float = 0.2
    random_seed: int = 42
