"""Cross-platform hardware detection, CUDA validation, and CPU thread configuration."""

from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
from typing import Any, Dict, Optional

from Utilities.io_utils import load_yaml_dict


def detect_hardware_capabilities(project_root: Optional[Path] = None) -> Dict[str, Any]:
    """Detect CPU, RAM, disk, PyTorch, and NVIDIA CUDA capabilities without starting training."""
    root = Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parents[1]
    cpu_logical = os.cpu_count() or 1
    cpu_physical: Optional[int] = None
    ram_gb: Optional[float] = None
    try:
        import psutil
        cpu_physical = psutil.cpu_count(logical=False)
        ram_gb = round(psutil.virtual_memory().total / (1024.0 ** 3), 2)
    except Exception:
        pass

    disk_free_gb = round(shutil.disk_usage(root).free / (1024.0 ** 3), 2)

    torch_ver = "not_installed"
    cuda_available = False
    cuda_version = None
    gpu_count = 0
    gpu_name = None
    vram_gb = None
    amp_fp16_supported = False
    amp_bf16_supported = False
    try:
        import torch
        torch_ver = str(torch.__version__)
        cuda_available = bool(torch.cuda.is_available())
        cuda_version = getattr(torch.version, "cuda", None)
        if cuda_available:
            gpu_count = int(torch.cuda.device_count())
            props = torch.cuda.get_device_properties(0)
            gpu_name = str(props.name)
            vram_gb = round(float(props.total_memory) / (1024.0 ** 3), 2)
            amp_fp16_supported = True
            amp_bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    except Exception:
        pass

    recommended_profile = "training_cuda" if cuda_available else "training_cpu"
    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_model": platform.processor() or platform.machine(),
        "cpu_logical_count": cpu_logical,
        "cpu_physical_count": cpu_physical,
        "ram_total_gb": ram_gb,
        "workspace_disk_free_gb": disk_free_gb,
        "pytorch_version": torch_ver,
        "cuda_available": cuda_available,
        "cuda_runtime_version": cuda_version,
        "gpu_count": gpu_count,
        "gpu_model": gpu_name,
        "gpu_vram_gb": vram_gb,
        "amp_fp16_supported": amp_fp16_supported,
        "amp_bf16_supported": amp_bf16_supported,
        "recommended_training_profile": recommended_profile,
    }


def load_hardware_profile(profile_name_or_path: str | Path, project_root: Optional[Path] = None) -> Dict[str, Any]:
    root = Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parents[1]
    cand = Path(profile_name_or_path)
    if not cand.is_file():
        name = str(profile_name_or_path).strip()
        if not name.endswith(".yaml"):
            name += ".yaml"
        cand = root / "Configuration" / "Hardware_Profiles" / name
    if not cand.is_file():
        raise FileNotFoundError(f"Hardware profile not found: '{profile_name_or_path}' (resolved '{cand}').")
    return load_yaml_dict(cand.resolve())


def resolve_effective_execution_settings(
    profile_name_or_path: str | Path = "development_cpu",
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Resolve hardware profile + live hardware detection; fail fast if CUDA required but absent."""
    profile = load_hardware_profile(profile_name_or_path, project_root=project_root)
    hw = detect_hardware_capabilities(project_root=project_root)
    req_device = str(profile.get("device", "cpu")).lower()
    require_cuda = bool(profile.get("require_cuda", False))

    if req_device == "cuda" or require_cuda:
        if not hw["cuda_available"]:
            raise RuntimeError(
                f"Hardware profile '{profile.get('profile_name')}' requires CUDA GPU, "
                f"but torch.cuda.is_available() is False (pytorch={hw['pytorch_version']}). "
                "Refusing silent CPU fallback; install CUDA-enabled PyTorch or select 'training_cpu'."
            )
        eff_device = "cuda"
    elif req_device == "auto":
        eff_device = "cuda" if hw["cuda_available"] else "cpu"
    else:
        eff_device = "cpu"

    eff = dict(profile)
    eff["effective_device"] = eff_device
    eff["effective_amp"] = bool(profile.get("amp_mixed_precision", False)) and (eff_device == "cuda")
    eff["effective_pin_memory"] = bool(profile.get("pin_memory", False)) and (eff_device == "cuda")
    eff["hardware"] = hw
    return eff


def configure_cpu_parallelism(blas_threads: Optional[int] = None) -> None:
    """Bound BLAS/OpenMP threads to prevent nested worker oversubscription."""
    if blas_threads is not None and int(blas_threads) > 0:
        t = str(int(blas_threads))
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(var, t)
        try:
            import torch
            torch.set_num_threads(int(blas_threads))
        except Exception:
            pass


def verify_cuda_environment(project_root: Optional[Path] = None) -> Dict[str, Any]:
    """Lightweight environment & synthetic tensor/Conv2d check without running training."""
    hw = detect_hardware_capabilities(project_root=project_root)
    result: Dict[str, Any] = {"hardware": hw, "cpu_tensor_check": False, "cuda_tensor_check": False}
    import torch
    import torch.nn as nn

    x_cpu = torch.zeros((2, 1, 40, 24), dtype=torch.float32)
    conv_cpu = nn.Conv2d(1, 4, kernel_size=3, padding=1)
    y_cpu = conv_cpu(x_cpu)
    result["cpu_tensor_check"] = tuple(y_cpu.shape) == (2, 4, 40, 24)

    if hw["cuda_available"]:
        x_gpu = x_cpu.to("cuda")
        conv_gpu = conv_cpu.to("cuda")
        y_gpu = conv_gpu(x_gpu)
        result["cuda_tensor_check"] = tuple(y_gpu.shape) == (2, 4, 40, 24)
    return result
