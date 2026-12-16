"""Feature group catalog, canonical feature set definitions (379/411/960 dims), and multi-group extractor."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np

from Contracts.feature_contracts import FeatureMatrix, FeatureSchema
from Feature_Engineering.base_extractor import BaseFeatureExtractor
from Feature_Engineering.frequency_features import FrequencyFeaturesExtractor
from Feature_Engineering.global_hist_features import (
    GlobalStatsExtractor,
    HistogramFeaturesExtractor,
    RawPixelExtractor,
)
from Feature_Engineering.gradient_hog_features import GradientHogExtractor
from Feature_Engineering.spatial_zoning_features import SpatialZoningExtractor
from Feature_Engineering.texture_features import TextureFeaturesExtractor
from Feature_Engineering.thermal_blob_features import ThermalBlobExtractor
from Utilities.hashing import compute_bytes_sha256
from Utilities.io_utils import load_yaml_dict

CORE_FEATURE_GROUPS: List[str] = [
    "F2_global_stats",
    "F3_hist_features",
    "F4_spatial_zoning",
    "F5_texture",
    "F6_gradient_hog",
    "F7_thermal_blob",
]


class FeatureRegistry:
    """Authoritative catalog mapping group names and canonical sets to extractors."""

    def __init__(self, config_path: Optional[Path] = None) -> None:
        root = Path(__file__).resolve().parents[1]
        self.config_path = Path(config_path) if config_path is not None else (root / "Configuration" / "feature_sets.yaml")
        self.config = load_yaml_dict(self.config_path.resolve())
        self._extractors: Dict[str, BaseFeatureExtractor] = {
            "F1_raw_960": RawPixelExtractor(),
            "F2_global_stats": GlobalStatsExtractor(),
            "F3_hist_features": HistogramFeaturesExtractor(
                nbins=int(self.config["feature_groups"]["F3_hist_features"].get("nbins", 16))
            ),
            "F4_spatial_zoning": SpatialZoningExtractor(),
            "F5_texture": TextureFeaturesExtractor(
                glcm_levels=int(self.config["feature_groups"]["F5_texture"].get("glcm_levels", 16))
            ),
            "F6_gradient_hog": GradientHogExtractor(
                orientations=int(self.config["feature_groups"]["F6_gradient_hog"].get("hog_orientations", 6))
            ),
            "F7_thermal_blob": ThermalBlobExtractor(),
            "F8_frequency_optional": FrequencyFeaturesExtractor(),
        }

    def list_group_ids(self) -> List[str]:
        return list(self._extractors.keys())

    def get_extractor(self, group_id: str) -> BaseFeatureExtractor:
        if group_id not in self._extractors:
            raise KeyError(f"Unknown feature group '{group_id}'.")
        return self._extractors[group_id]

    def resolve_groups(self, feature_set_id: str) -> List[str]:
        key = str(feature_set_id).strip()
        if key == "F_all_core":
            groups = list(self.config["canonical_sets"]["F_all_core"]["groups"])
            return groups
        if key == "F_all_plus_freq":
            return list(self.config["canonical_sets"]["F_all_core"]["groups"]) + ["F8_frequency_optional"]
        if key in self._extractors:
            return [key]
        raise KeyError(f"Unknown feature set or group '{feature_set_id}'.")

    def build_schema(self, feature_set_id: str, preprocessing_id: str = "P1") -> FeatureSchema:
        groups = self.resolve_groups(feature_set_id)
        feature_names: List[str] = []
        group_map: Dict[str, List[str]] = {}
        for gid in groups:
            ext = self.get_extractor(gid)
            names = list(ext.feature_names)
            group_map[gid] = names
            feature_names.extend(names)
        return FeatureSchema(
            feature_set_id=feature_set_id,
            feature_names=feature_names,
            group_map=group_map,
            total_dim=len(feature_names),
            preprocessing_id=preprocessing_id,
            extractor_version="1.0.0",
        )

    def extract_feature_set(
        self,
        images: Sequence[np.ndarray],
        feature_set_id: str = "F_all_core",
        split_role: str = "train",
        image_ids: Optional[Sequence[str]] = None,
        y_12: Optional[np.ndarray] = None,
        y_bin: Optional[np.ndarray] = None,
        group_ids: Optional[Sequence[str]] = None,
        preprocessing_id: str = "P1",
    ) -> FeatureMatrix:
        groups = self.resolve_groups(feature_set_id)
        schema = self.build_schema(feature_set_id, preprocessing_id=preprocessing_id)
        n = len(images)
        mats: List[np.ndarray] = []
        for gid in groups:
            ext = self.get_extractor(gid)
            sub_fm = ext.extract_batch(
                images=images,
                split_role=split_role,
                image_ids=image_ids,
                y_12=y_12,
                y_bin=y_bin,
                group_ids=group_ids,
                preprocessing_id=preprocessing_id,
            )
            mats.append(sub_fm.X)
        full_X = np.hstack(mats).astype(np.float32, copy=False) if mats else np.empty((n, 0), dtype=np.float32)
        if full_X.shape != (n, schema.total_dim):
            raise ValueError(f"Expected ({n}, {schema.total_dim}), got {full_X.shape}.")
        if not np.all(np.isfinite(full_X)):
            raise ValueError(f"Non-finite feature matrix produced for '{feature_set_id}'.")
        ids = list(image_ids) if image_ids is not None else [str(i) for i in range(n)]
        gids = list(group_ids) if group_ids is not None else [f"g_{i}" for i in range(n)]
        return FeatureMatrix(
            split_role=split_role,
            image_ids=ids,
            X=full_X,
            y_12=y_12,
            y_bin=y_bin,
            group_ids=gids,
            schema=schema,
            matrix_sha256=compute_bytes_sha256(np.ascontiguousarray(full_X).tobytes()),
        )
