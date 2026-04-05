from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from neuralrig.physics import bottleneck_penalty_np, thermal_penalty_np


CPU_BRANDS = ["AMD", "Intel"]
GPU_BRANDS = ["NVIDIA", "AMD"]
COOLING_TYPES = ["air_tower", "aio_240", "aio_360", "custom_loop"]
PSU_EFF = ["bronze", "silver", "gold", "platinum"]
WORKLOADS = ["gaming_4k", "deep_learning", "video_editing"]
NOISE_LEVELS = ["silent", "balanced", "max_performance"]
PREFERRED_BRANDS = ["NVIDIA", "AMD", "no_preference"]

COOLING_CAPACITY = {
    "air_tower": 0.72,
    "aio_240": 0.95,
    "aio_360": 1.18,
    "custom_loop": 1.35,
}

VRM_SENTIMENT_PRIOR = {
    "excellent": 0.7,
    "good": 0.3,
    "average": 0.0,
    "weak": -0.45,
}


@dataclass(frozen=True)
class SyntheticConfig:
    n_candidates: int = 1400
    n_interactions: int = 9000
    seed: int = 42


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_candidates(n_candidates: int, rng: np.random.Generator) -> pd.DataFrame:
    cpu_perf = rng.integers(95, 330, size=n_candidates)
    gpu_perf = rng.integers(100, 410, size=n_candidates)
    ram_gb = rng.choice([16, 32, 48, 64, 96, 128], size=n_candidates, p=[0.2, 0.35, 0.1, 0.25, 0.05, 0.05])
    vram_gb = rng.choice([8, 10, 12, 16, 20, 24], size=n_candidates, p=[0.15, 0.1, 0.25, 0.25, 0.1, 0.15])

    cpu_tdp = (cpu_perf * 0.72 + rng.normal(0, 10, size=n_candidates) + 35).clip(55, 280)
    gpu_tdp = (gpu_perf * 0.95 + rng.normal(0, 16, size=n_candidates) + 20).clip(90, 520)
    total_tdp = cpu_tdp + gpu_tdp + 45

    cpu_brand = rng.choice(CPU_BRANDS, size=n_candidates, p=[0.53, 0.47])
    gpu_brand = rng.choice(GPU_BRANDS, size=n_candidates, p=[0.64, 0.36])
    cooling_type = rng.choice(COOLING_TYPES, size=n_candidates, p=[0.42, 0.24, 0.22, 0.12])
    psu_efficiency = rng.choice(PSU_EFF, size=n_candidates, p=[0.16, 0.18, 0.42, 0.24])
    psu_watts = rng.choice([550, 650, 750, 850, 1000, 1200], size=n_candidates, p=[0.15, 0.2, 0.25, 0.2, 0.14, 0.06])

    vrm_quality_bucket = rng.choice(
        ["excellent", "good", "average", "weak"],
        size=n_candidates,
        p=[0.2, 0.34, 0.33, 0.13],
    )
    sentiment_prior = np.vectorize(VRM_SENTIMENT_PRIOR.get)(vrm_quality_bucket)
    vrm_sentiment = np.clip(sentiment_prior + rng.normal(0, 0.18, size=n_candidates), -1.0, 1.0)

    cooling_capacity = np.vectorize(COOLING_CAPACITY.get)(cooling_type)

    base_price = (
        cpu_perf * 1.9
        + gpu_perf * 2.7
        + ram_gb * 2.8
        + vram_gb * 6.2
        + psu_watts * 0.38
        + np.abs(vrm_sentiment) * 95
    )
    price_usd = np.clip(base_price + rng.normal(0, 120, size=n_candidates), 650, 6200)

    candidates = pd.DataFrame(
        {
            "candidate_id": [f"rig-{idx:05d}" for idx in range(n_candidates)],
            "cpu_brand": cpu_brand,
            "gpu_brand": gpu_brand,
            "cooling_type": cooling_type,
            "psu_efficiency": psu_efficiency,
            "cpu_perf_score": cpu_perf.astype(float),
            "gpu_perf_score": gpu_perf.astype(float),
            "cpu_tdp": cpu_tdp.astype(float),
            "gpu_tdp": gpu_tdp.astype(float),
            "total_tdp": total_tdp.astype(float),
            "ram_gb": ram_gb.astype(float),
            "vram_gb": vram_gb.astype(float),
            "psu_watts": psu_watts.astype(float),
            "cooling_capacity": cooling_capacity.astype(float),
            "price_usd": price_usd.astype(float),
            "vrm_sentiment_score": vrm_sentiment.astype(float),
        }
    )
    return candidates


def _workload_fitness(df: pd.DataFrame, workload: str) -> np.ndarray:
    if workload == "gaming_4k":
        raw = 0.68 * df["gpu_perf_score"] + 0.22 * df["cpu_perf_score"] + 5.0 * df["vram_gb"]
    elif workload == "deep_learning":
        raw = 0.55 * df["gpu_perf_score"] + 0.20 * df["cpu_perf_score"] + 7.0 * df["vram_gb"] + 0.7 * df["ram_gb"]
    else:
        raw = 0.42 * df["gpu_perf_score"] + 0.42 * df["cpu_perf_score"] + 0.9 * df["ram_gb"]
    return raw.to_numpy(dtype=float)


def _noise_alignment(cooling_type: np.ndarray, noise_level: str) -> np.ndarray:
    noise_index = {
        "air_tower": 0.75,
        "aio_240": 0.55,
        "aio_360": 0.42,
        "custom_loop": 0.58,
    }
    rig_noise = np.vectorize(noise_index.get)(cooling_type)
    target = {
        "silent": 0.30,
        "balanced": 0.55,
        "max_performance": 0.80,
    }[noise_level]
    return 1.0 - np.abs(rig_noise - target)


def generate_interactions(
    candidates: pd.DataFrame,
    n_interactions: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    records = []
    subset_size = min(220, len(candidates))

    for idx in range(n_interactions):
        budget_max = float(rng.uniform(900, 5500))
        thermal_priority = float(rng.uniform(0.2, 1.0))
        workload_type = str(rng.choice(WORKLOADS))
        preferred_brand = str(rng.choice(PREFERRED_BRANDS, p=[0.35, 0.35, 0.30]))
        noise_level = str(rng.choice(NOISE_LEVELS, p=[0.33, 0.45, 0.22]))

        sample_idx = rng.choice(len(candidates), size=subset_size, replace=False)
        pool = candidates.iloc[sample_idx].copy()

        workload_score = _workload_fitness(pool, workload_type)
        workload_score = (workload_score - workload_score.min()) / (workload_score.max() - workload_score.min() + 1e-6)

        budget_fit = np.where(
            pool["price_usd"] <= budget_max,
            1.0 - ((budget_max - pool["price_usd"]) / max(budget_max, 1.0) * 0.2),
            -((pool["price_usd"] - budget_max) / max(budget_max, 1.0)),
        )

        if preferred_brand == "no_preference":
            brand_fit = np.ones(len(pool), dtype=float) * 0.55
        else:
            brand_fit = np.where(pool["gpu_brand"] == preferred_brand, 1.0, 0.0)

        thermal_pen = thermal_penalty_np(
            pool["total_tdp"].to_numpy(dtype=float),
            pool["cooling_capacity"].to_numpy(dtype=float),
        )
        bottleneck_pen = bottleneck_penalty_np(
            pool["cpu_perf_score"].to_numpy(dtype=float),
            pool["gpu_perf_score"].to_numpy(dtype=float),
        )
        sentiment = (pool["vrm_sentiment_score"].to_numpy(dtype=float) + 1.0) / 2.0
        noise_fit = _noise_alignment(pool["cooling_type"].to_numpy(), noise_level)

        utility = (
            0.36 * workload_score
            + 0.22 * budget_fit
            + 0.12 * brand_fit
            + 0.10 * sentiment
            + 0.08 * noise_fit
            - 0.30 * thermal_priority * thermal_pen
            - 0.22 * bottleneck_pen
            + rng.normal(0.0, 0.035, size=len(pool))
        )

        chosen_idx = int(np.argmax(utility))
        chosen_row = pool.iloc[chosen_idx]
        chosen_utility = float(utility[chosen_idx])
        observed_score = float(np.clip(_sigmoid(np.array([2.9 * chosen_utility]))[0], 0.0, 1.0))

        records.append(
            {
                "interaction_id": f"int-{idx:07d}",
                "budget_max": budget_max,
                "workload_type": workload_type,
                "preferred_brand": preferred_brand,
                "noise_level": noise_level,
                "thermal_priority": thermal_priority,
                "observed_score": observed_score,
                **chosen_row.to_dict(),
            }
        )

    return pd.DataFrame.from_records(records)


def create_synthetic_dataset(config: SyntheticConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(config.seed)
    candidates = generate_candidates(config.n_candidates, rng)
    interactions = generate_interactions(candidates, config.n_interactions, rng)
    return candidates, interactions


def save_synthetic_dataset(
    output_dir: Path,
    config: SyntheticConfig,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates, interactions = create_synthetic_dataset(config)
    candidates_path = output_dir / "candidates.csv"
    interactions_path = output_dir / "interactions.csv"
    candidates.to_csv(candidates_path, index=False)
    interactions.to_csv(interactions_path, index=False)
    return candidates_path, interactions_path
