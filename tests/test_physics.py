import numpy as np

from neuralrig.physics import bottleneck_penalty_np, thermal_penalty_np


def test_bottleneck_penalty_respects_threshold():
    cpu = np.array([200.0, 200.0])
    gpu = np.array([210.0, 300.0])
    penalties = bottleneck_penalty_np(cpu, gpu, threshold=0.15)
    assert penalties[0] == 0.0
    assert penalties[1] > 0.0


def test_thermal_penalty_increases_when_capacity_is_insufficient():
    total_tdp = np.array([400.0, 700.0])
    cooling_capacity = np.array([1.0, 0.9])
    penalties = thermal_penalty_np(total_tdp, cooling_capacity, scaling_tdp=500.0)
    assert penalties[0] == 0.0
    assert penalties[1] > 0.0
