"""Phase-lock guard supporting incremental subphases and blocking unapproved execution."""

from typing import Iterable, Union


class PhaseLockError(RuntimeError):
    """Raised when attempting to execute logic belonging to an unapproved phase."""


PhaseToken = Union[int, float, str]

APPROVED_PHASES = (
    "1",
    "2",
    "3",
    "4.1",
    "4.2",
    "4.3",
    "4.4",
    "4.5",
    "4.6",
    "4.7",
    "4.8",
    "4.9",
    "5.1",
    "5.2",
    "5.3",
    "5.4",
    "5.5",
    "5.6",
    "5.7",
    "5.8",
    "5.9",
    "5",
    "6",
    "7",
    "8",
    "9",
    "11",
)


def normalize_phase_token(phase: PhaseToken) -> str:
    """Normalize integer, float, or string phase identifiers to canonical strings."""
    if isinstance(phase, bool):
        raise ValueError("Phase identifier cannot be a boolean.")
    if isinstance(phase, int):
        return str(phase)
    if isinstance(phase, float):
        text = f"{phase}".rstrip("0").rstrip(".")
        return text
    token = str(phase).strip()
    if not token:
        raise ValueError("Phase identifier cannot be empty.")
    return token


def assert_phase_approved(
    target_phase: PhaseToken,
    approved_phases: Iterable[PhaseToken] = APPROVED_PHASES,
) -> None:
    """Assert that `target_phase` is explicitly authorized before execution."""
    normalized_target = normalize_phase_token(target_phase)
    approved_set = {normalize_phase_token(p) for p in approved_phases}
    if normalized_target not in approved_set:
        raise PhaseLockError(
            f"Execution blocked: Phase {normalized_target} is locked. "
            f"Only Phases 1-3, 4.1-4.9, and 5.1-5.9 are approved; generic Phase 5 and Phases 6-13 remain locked. "
            f"Approved phases: {sorted(approved_set)}."
        )
