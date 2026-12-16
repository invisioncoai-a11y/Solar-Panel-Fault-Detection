"""Phase 5.4 independent native denoising; imports remain lazy to avoid cycles."""

from Utilities.phase_guard import assert_phase_approved


def execute_locked_placeholder() -> None:
    """Legacy placeholder; actual denoising runs through the existing Core."""
    assert_phase_approved("5.4")
    raise NotImplementedError("Use PreprocessingCore.execute_noise_reduction for Phase 5.4.")
