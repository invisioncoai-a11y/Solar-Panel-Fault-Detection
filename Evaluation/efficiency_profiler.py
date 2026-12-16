"""Latency, memory, model size, and analytical PyTorch MACs/FLOPs profiler."""

from __future__ import annotations

import os
from pathlib import Path
import platform
import time
from typing import Any, Callable, Tuple
import numpy as np

from Contracts.experiment_contracts import RuntimeProfile


def profile_predict_latency(
    predict_fn: Callable[[np.ndarray], Any],
    X_sample: np.ndarray,
    batch_size_64: int = 64,
    n_b1_runs: int = 100,
    n_b64_runs: int = 20,
) -> Tuple[float, float]:
    """Measure warmup-excluded batch=1 and batch=64 inference latency in ms/image."""
    n = len(X_sample)
    if n == 0:
        return 0.0, 0.0
    x1 = X_sample[:1]
    # Warmup
    for _ in range(5):
        predict_fn(x1)

    t0 = time.perf_counter()
    for i in range(n_b1_runs):
        idx = i % n
        predict_fn(X_sample[idx : idx + 1])
    b1_ms = ((time.perf_counter() - t0) * 1000.0) / float(n_b1_runs)

    bs = min(batch_size_64, n)
    xb = X_sample[:bs]
    for _ in range(3):
        predict_fn(xb)
    t1 = time.perf_counter()
    for _ in range(n_b64_runs):
        predict_fn(xb)
    b64_ms = ((time.perf_counter() - t1) * 1000.0) / float(n_b64_runs * bs)
    return float(round(b1_ms, 5)), float(round(b64_ms, 5))


def estimate_torch_macs_and_params(model: Any, input_shape: Tuple[int, ...]) -> Tuple[int, int, int]:
    """Compute exact total_params, trainable_params, and analytical Conv2d/Linear MACs."""
    import torch
    import torch.nn as nn

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    macs = 0
    hooks = []

    def _conv_hook(mod: nn.Conv2d, _inp: Any, out: torch.Tensor) -> None:
        nonlocal macs
        _, c_out, h_out, w_out = out.shape
        k_h, k_w = mod.kernel_size
        c_in = mod.in_channels // mod.groups
        macs += int(c_out * h_out * w_out * c_in * k_h * k_w)

    def _linear_hook(mod: nn.Linear, _inp: Any, _out: torch.Tensor) -> None:
        nonlocal macs
        macs += int(mod.in_features * mod.out_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(_conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(_linear_hook))

    was_training = model.training
    model.eval()
    dev = next(model.parameters(), torch.zeros(1)).device
    with torch.no_grad():
        dummy = torch.zeros((1, *input_shape), dtype=torch.float32, device=dev)
        model(dummy)
    if was_training:
        model.train()
    for h in hooks:
        h.remove()
    return int(total_params), int(trainable_params), int(macs)


def build_runtime_profile(
    feature_extract_ms_per_img: float = 0.0,
    preprocess_ms_per_img: float = 0.0,
    train_wall_time_sec: float = 0.0,
    infer_b1_ms_per_img: float = 0.0,
    infer_b64_ms_per_img: float = 0.0,
    device_descriptor: str = "",
    peak_memory_mb: float = 0.0,
) -> RuntimeProfile:
    desc = device_descriptor or f"CPU ({platform.processor() or platform.machine()}, {os.cpu_count()} threads)"
    return RuntimeProfile(
        feature_extract_ms_per_img=float(round(feature_extract_ms_per_img, 5)),
        preprocess_ms_per_img=float(round(preprocess_ms_per_img, 5)),
        train_wall_time_sec=float(round(train_wall_time_sec, 4)),
        infer_b1_ms_per_img=float(round(infer_b1_ms_per_img, 5)),
        infer_b64_ms_per_img=float(round(infer_b64_ms_per_img, 5)),
        device_descriptor=desc,
        peak_memory_mb=float(round(peak_memory_mb, 3)),
    )


def artifact_size_mb(path: Path) -> float:
    p = Path(path)
    if not p.exists():
        return 0.0
    return float(round(p.stat().st_size / (1024.0 * 1024.0), 4))
