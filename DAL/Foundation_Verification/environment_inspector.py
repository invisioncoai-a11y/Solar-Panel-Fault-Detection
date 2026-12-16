"""Runtime and hardware determinism environment manifest collector for Phase 4.9."""

import importlib.metadata
import os
import platform
import sys
from typing import Any, Dict


def _pkg_version(dist_name: str) -> Dict[str, Any]:
    try:
        ver = importlib.metadata.version(dist_name)
        return {"installed": True, "version": ver}
    except importlib.metadata.PackageNotFoundError:
        return {"installed": False, "version": None}


def collect_environment_manifest() -> Dict[str, Any]:
    """Inspect OS, Python, CPU/GPU visibility, and library versions without mutating state."""
    torch_info = _pkg_version("torch")
    cuda_available = False
    if torch_info["installed"]:
        try:
            import torch  # type: ignore

            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False

    packages = {
        "numpy": _pkg_version("numpy"),
        "scipy": _pkg_version("scipy"),
        "scikit-learn": _pkg_version("scikit-learn"),
        "opencv-python": _pkg_version("opencv-python"),
        "Pillow": _pkg_version("Pillow"),
        "PyYAML": _pkg_version("PyYAML"),
        "matplotlib": _pkg_version("matplotlib"),
        "networkx": _pkg_version("networkx"),
        "scikit-image": _pkg_version("scikit-image"),
        "torch": torch_info,
    }

    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "gpu_cuda_available": cuda_available,
        "execution_device": "cuda" if cuda_available else "cpu",
        "packages": packages,
    }
