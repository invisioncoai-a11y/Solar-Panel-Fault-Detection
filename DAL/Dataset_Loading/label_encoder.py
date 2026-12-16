"""Deterministic immutable multiclass and binary ground-truth label encoder."""

from typing import Dict

IMMUTABLE_CLASS_MAPPING: Dict[str, int] = {
    "Cell": 0,
    "Cell-Multi": 1,
    "Cracking": 2,
    "Hot-Spot": 3,
    "Hot-Spot-Multi": 4,
    "Shadowing": 5,
    "Diode": 6,
    "Diode-Multi": 7,
    "Vegetation": 8,
    "Soiling": 9,
    "Offline-Module": 10,
    "No-Anomaly": 11,
}

ID_TO_CLASS_NAME: Dict[int, str] = {v: k for k, v in IMMUTABLE_CLASS_MAPPING.items()}
NORMAL_CLASS_NAME = "No-Anomaly"
BINARY_CLASS_MAPPING: Dict[str, int] = {"Normal": 0, "Anomaly": 1}


def encode_multiclass_label(class_name: str) -> int:
    """Map an original string class label to its deterministic integer ID (0..11)."""
    if class_name not in IMMUTABLE_CLASS_MAPPING:
        raise ValueError(f"Unknown original class name: '{class_name}'.")
    return IMMUTABLE_CLASS_MAPPING[class_name]


def encode_binary_label(class_name: str) -> int:
    """Map an original string class label deterministically to Normal (0) or Anomaly (1)."""
    if class_name not in IMMUTABLE_CLASS_MAPPING:
        raise ValueError(f"Unknown original class name: '{class_name}'.")
    return 0 if class_name == NORMAL_CLASS_NAME else 1


def export_class_mapping_metadata(label_mapping_version: str) -> Dict[str, object]:
    """Return serializable metadata describing immutable multiclass and binary encodings."""
    return {
        "label_mapping_version": label_mapping_version,
        "encoding_origin": "Project-defined deterministic encoding; not native numeric IDs in raw JSON.",
        "multiclass_name_to_id": dict(IMMUTABLE_CLASS_MAPPING),
        "multiclass_id_to_name": {str(k): v for k, v in ID_TO_CLASS_NAME.items()},
        "binary_mapping": {
            "Normal": 0,
            "Anomaly": 1,
            "rule": "No-Anomaly -> 0 (Normal); all other 11 original classes -> 1 (Anomaly)",
        },
    }
