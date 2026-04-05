from __future__ import annotations

import numpy as np
import tensorflow as tf


def bottleneck_gap_np(cpu_perf: np.ndarray, gpu_perf: np.ndarray) -> np.ndarray:
    denom = np.maximum(np.maximum(cpu_perf, gpu_perf), 1e-6)
    return np.abs(cpu_perf - gpu_perf) / denom


def bottleneck_penalty_np(
    cpu_perf: np.ndarray,
    gpu_perf: np.ndarray,
    threshold: float = 0.15,
) -> np.ndarray:
    gap = bottleneck_gap_np(cpu_perf, gpu_perf)
    return np.maximum(gap - threshold, 0.0)


def thermal_penalty_np(
    total_tdp: np.ndarray,
    cooling_capacity: np.ndarray,
    scaling_tdp: float = 500.0,
) -> np.ndarray:
    required_cooling = total_tdp / scaling_tdp
    return np.maximum(required_cooling - cooling_capacity, 0.0)


def bottleneck_penalty_tf(
    cpu_perf: tf.Tensor,
    gpu_perf: tf.Tensor,
    threshold: float = 0.15,
) -> tf.Tensor:
    cpu_perf = tf.cast(cpu_perf, tf.float32)
    gpu_perf = tf.cast(gpu_perf, tf.float32)
    denom = tf.maximum(tf.maximum(cpu_perf, gpu_perf), 1e-6)
    gap = tf.abs(cpu_perf - gpu_perf) / denom
    return tf.nn.relu(gap - threshold)


def thermal_penalty_tf(
    total_tdp: tf.Tensor,
    cooling_capacity: tf.Tensor,
    scaling_tdp: float = 500.0,
) -> tf.Tensor:
    total_tdp = tf.cast(total_tdp, tf.float32)
    cooling_capacity = tf.cast(cooling_capacity, tf.float32)
    required_cooling = total_tdp / scaling_tdp
    return tf.nn.relu(required_cooling - cooling_capacity)
