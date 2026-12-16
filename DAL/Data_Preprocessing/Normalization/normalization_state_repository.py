"""Atomic persistence & incompatible-overwrite protection for stateful fitted normalization states."""

from dataclasses import asdict
import json
from pathlib import Path
from typing import List

from Contracts.feature_contracts import FittedNormalizationState
from Utilities.io_utils import atomic_write_json
from Utilities.hashing import compute_canonical_json_sha256


def persist_fitted_state(
    pipeline_dir: Path,
    filename: str,
    state: FittedNormalizationState,
    allow_incompatible_overwrite: bool = False,
) -> Path:
    """Write `fitted_states/<filename>` atomically, blocking incompatible silent overwrites."""
    states_dir = Path(pipeline_dir).resolve() / "fitted_states"
    states_dir.mkdir(parents=True, exist_ok=True)
    target = states_dir / filename

    if not allow_incompatible_overwrite and target.is_file():
        prev = json.loads(target.read_text(encoding="utf-8"))
        payload = dict(prev)
        recorded_fp = payload.pop('fitted_state_fingerprint', None)
        if compute_canonical_json_sha256(payload) != recorded_fp:
            raise RuntimeError(f"Corrupt existing fitted state '{target}'. Refusing silent overwrite.")
        mismatches: List[str] = []
        for k, expected in (
            ("pipeline_id", state.pipeline_id),
            ("fit_scope", state.fit_scope),
            ("fitted_state_fingerprint", state.fitted_state_fingerprint),
        ):
            old_v = prev.get(k)
            if old_v is not None and str(old_v) != str(expected):
                mismatches.append(f"{k}: existing='{old_v}' != current='{expected}'")
        if mismatches:
            raise RuntimeError(
                f"Incompatible existing fitted state '{target}' ({'; '.join(mismatches)}). "
                "Refusing silent overwrite."
            )
        if prev == asdict(state):
            return target

    atomic_write_json(target, asdict(state))
    return target
