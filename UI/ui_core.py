"""UICore — Safe read-only artifact explorer, preprocessing/feature viewer, and saved-model inference."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
from PIL import Image
import torch

from DAL.Data_Preprocessing.Pipeline_Integration.composed_pipeline import (
    ComposedPreprocessingPipeline,
    load_integrated_pipeline_registry,
)
from DAL.Data_Preprocessing.Resolution_Transformation.resolution_operations import resize_float
from Evaluation.classification_metrics import BINARY_CLASS_NAMES, MULTICLASS_12_NAMES
from Feature_Engineering.feature_registry import FeatureRegistry
from Models.models_core import ModelsCore
from Utilities.io_utils import resolve_portable_path
from Utilities.phase_guard import assert_phase_approved


class UICore:
    """Facade exposing saved artifacts, preprocessing previews, feature inspection, and saved inference."""

    TARGET_PHASE = "11"

    def __init__(self, project_root: Optional[Path] = None) -> None:
        self.root = (
            Path(project_root).resolve()
            if project_root is not None
            else Path(__file__).resolve().parents[1]
        )

    def load_dataset_summary(self) -> Dict[str, Any]:
        assert_phase_approved(self.TARGET_PHASE)
        clean_path = self.root / "dataset" / "processed" / "clean_19972" / "dataset_summary.json"
        split_path = (
            self.root
            / "dataset"
            / "processed"
            / "splits"
            / "clean_19972_group_stratified_70_15_15_seed42_v1"
            / "split_summary.json"
        )
        cls_csv = self.root / "dataset" / "processed" / "clean_19972" / "class_distribution.csv"
        cls_rows: List[Dict[str, str]] = []
        if cls_csv.is_file():
            with cls_csv.open("r", encoding="utf-8", newline="") as handle:
                cls_rows = list(csv.DictReader(handle))
        return {
            "clean": json.loads(clean_path.read_text(encoding="utf-8")) if clean_path.is_file() else {},
            "split": json.loads(split_path.read_text(encoding="utf-8")) if split_path.is_file() else {},
            "class_distribution": cls_rows,
        }

    def list_available_preprocessing_pipelines(self) -> List[Dict[str, Any]]:
        assert_phase_approved(self.TARGET_PHASE)
        reg = load_integrated_pipeline_registry(self.root / "Configuration" / "integrated_pipelines.yaml")
        aliases = reg.get("research_aliases", {})
        inv_aliases = {v: k for k, v in aliases.items()}
        items: List[Dict[str, Any]] = []
        for pid, spec in reg.get("integrated_pipelines", {}).items():
            items.append(
                {
                    "pipeline_id": pid,
                    "alias": inv_aliases.get(pid, pid),
                    "fit_scope": spec.get("fit_scope", "stateless"),
                    "output_shape": spec.get("output_shape", [40, 24]),
                    "description": spec.get("description", ""),
                }
            )
        return items

    def load_feature_inventory(self) -> List[Dict[str, Any]]:
        assert_phase_approved(self.TARGET_PHASE)
        reg = FeatureRegistry(self.root / "Configuration" / "feature_sets.yaml")
        cache_dir = self.root / "dataset" / "processed" / "features" / "clean_19972"
        cached = sorted(p.name for p in cache_dir.glob("*__train_val.npz")) if cache_dir.is_dir() else []
        rows: List[Dict[str, Any]] = []
        for gid in reg.list_group_ids() + ["F_all_core", "F_all_plus_freq"]:
            schema = reg.build_schema(gid)
            rows.append(
                {
                    "feature_set_id": gid,
                    "dimensions": schema.total_dim,
                    "groups": ", ".join(schema.group_map.keys()),
                    "cached_files_count": len(cached),
                }
            )
        return rows

    def load_cached_feature_sample(self, limit: int = 500) -> Dict[str, Any]:
        assert_phase_approved(self.TARGET_PHASE)
        cache_dir = self.root / "dataset" / "processed" / "features" / "clean_19972"
        npz_path = cache_dir / "P1__F_all_plus_freq__train_val.npz"
        schema_path = cache_dir / "P1__F_all_plus_freq__schema.json"
        if not npz_path.is_file():
            return {"available": False}
        data = np.load(npz_path)
        schema = json.loads(schema_path.read_text(encoding="utf-8")) if schema_path.is_file() else {}
        X_tr = data["X_train"][:limit]
        y_tr = data["y12_train"][:limit]
        return {
            "available": True,
            "X_sample": X_tr,
            "y12_sample": y_tr,
            "total_train_rows": int(data["X_train"].shape[0]),
            "total_val_rows": int(data["X_val"].shape[0]),
            "dim": int(data["X_train"].shape[1]),
            "feature_names": schema.get("feature_names", []),
        }

    def load_registry_rows(self) -> List[Dict[str, str]]:
        assert_phase_approved(self.TARGET_PHASE)
        p = self.root / "Results" / "experiments" / "experiment_registry.csv"
        if not p.is_file():
            return []
        with p.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        # Filter cleanly to rows whose checkpoints actually exist
        valid_rows: List[Dict[str, str]] = []
        for r in rows:
            cp = r.get("checkpoint_path", "")
            if cp:
                resolved = resolve_portable_path(cp, self.root)
                r["checkpoint_exists"] = str(resolved.is_file())
            else:
                r["checkpoint_exists"] = "False"
            valid_rows.append(r)
        return valid_rows

    def load_final_test_results(self) -> Dict[str, Any]:
        assert_phase_approved(self.TARGET_PHASE)
        p = self.root / "Results" / "experiments" / "E8_final_test_evaluation" / "final_test_evaluation.json"
        if not p.is_file():
            return {}
        return json.loads(p.read_text(encoding="utf-8"))

    def list_authorized_samples(self, split: str = "validation", limit: int = 120) -> List[Dict[str, str]]:
        assert_phase_approved(self.TARGET_PHASE)
        if split not in ("train", "validation"):
            raise ValueError("UI explorer allows only 'train' or 'validation'; test remains locked.")
        manifest_name = "train_manifest.csv" if split == "train" else "validation_manifest.csv"
        csv_path = (
            self.root
            / "dataset"
            / "processed"
            / "splits"
            / "clean_19972_group_stratified_70_15_15_seed42_v1"
            / manifest_name
        )
        if not csv_path.is_file():
            return []
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        by_cls: Dict[str, List[Dict[str, str]]] = {}
        for r in rows:
            by_cls.setdefault(r["original_class_name"], []).append(r)
        picked: List[Dict[str, str]] = []
        per_cls = max(1, limit // max(1, len(by_cls)))
        for cname in sorted(by_cls):
            picked.extend(by_cls[cname][:per_cls])
        return picked[:limit]

    def load_native_image_from_path(self, rel_or_abs_path: str | Path) -> np.ndarray:
        p = Path(rel_or_abs_path)
        if not p.is_absolute():
            p = self.root / "dataset" / "InfraredSolarModules" / "extracted" / "InfraredSolarModules" / p
        with Image.open(p) as im:
            gray = im.convert("L")
            if gray.size != (24, 40):
                gray = gray.resize((24, 40), Image.Resampling.BILINEAR)
            return np.asarray(gray, dtype=np.uint8)

    def _load_pipeline_for_ui(self, pipeline_alias_or_id: str) -> ComposedPreprocessingPipeline:
        int_reg = load_integrated_pipeline_registry(self.root / "Configuration" / "integrated_pipelines.yaml")
        aliases = int_reg["research_aliases"]
        resolved_pid = aliases.get(pipeline_alias_or_id, pipeline_alias_or_id)
        if resolved_pid in ("P5_warp", "P5_aspect_pad") or pipeline_alias_or_id in ("P5_warp", "P5_aspect_pad"):
            resolved_pid = aliases["P5_warp"] if "warp" in str(pipeline_alias_or_id) else aliases["P5_aspect_pad"]
        state_file = (
            self.root
            / "dataset"
            / "processed"
            / "preprocessing"
            / "clean_19972"
            / "pipeline_integration"
            / "states"
            / f"{resolved_pid}__outer_train.json"
        )
        spec = int_reg["integrated_pipelines"][resolved_pid]
        if state_file.is_file():
            return ComposedPreprocessingPipeline.from_state_dict(
                spec, json.loads(state_file.read_text(encoding="utf-8"))
            )
        if spec.get("fit_scope") == "stateless":
            return ComposedPreprocessingPipeline(resolved_pid, spec)
        raise FileNotFoundError(f"Missing outer_train fitted state for '{resolved_pid}' at {state_file}.")

    def preview_preprocessing(self, raw_uint8: np.ndarray, pipeline_alias_or_id: str) -> Dict[str, Any]:
        assert_phase_approved(self.TARGET_PHASE)
        pipe = self._load_pipeline_for_ui(pipeline_alias_or_id)
        proc = pipe.transform(raw_uint8)
        plane = proc[0] if proc.ndim == 3 else proc
        diff = np.abs(plane.astype(np.float64) - raw_uint8.astype(np.float64)) if plane.shape == (40, 24) else None
        return {
            "pipeline_id": pipe.pipeline_id,
            "output_shape": list(proc.shape),
            "output_dtype": str(proc.dtype),
            "min": float(np.min(proc)),
            "max": float(np.max(proc)),
            "mean": float(np.mean(proc)),
            "std": float(np.std(proc)),
            "visual_plane": plane,
            "diff_map": diff,
        }

    def predict_single_image(
        self,
        raw_uint8: np.ndarray,
        registry_row: Dict[str, str],
    ) -> Dict[str, Any]:
        assert_phase_approved(self.TARGET_PHASE)
        pid = registry_row["preprocessing_id"]
        fsid = registry_row["feature_set_id"]
        paradigm = registry_row["paradigm"]
        model_id = registry_row["model_id"]
        task_type = registry_row["task_type"]
        ckpt_path = resolve_portable_path(registry_row["checkpoint_path"], self.root)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint unavailable: {ckpt_path}")

        pipe_key = "P1" if pid in ("P5_warp", "P5_aspect_pad") else pid
        pipe = self._load_pipeline_for_ui(pipe_key)
        proc_arr = pipe.transform(raw_uint8)
        class_names = BINARY_CLASS_NAMES if task_type == "binary" else MULTICLASS_12_NAMES
        num_classes = len(class_names)

        if paradigm == "classical":
            reg = FeatureRegistry(self.root / "Configuration" / "feature_sets.yaml")
            fm = reg.extract_feature_set([proc_arr], feature_set_id=fsid, split_role="inference")
            rpath = Path(str(ckpt_path).replace("_model.joblib", "_reducer.joblib"))
            obj = joblib.load(ckpt_path)
            red = joblib.load(rpath)
            X_red = red.transform(fm.X)
            probs = np.asarray(obj["estimator"].predict_proba(X_red)[0], dtype=np.float64)
            visual_plane = proc_arr[0] if proc_arr.ndim == 3 else proc_arr
        else:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            in_shape = tuple(ckpt["input_shape"])
            in_ch = int(in_shape[0])
            arr = proc_arr
            if pid == "P5_warp":
                arr = resize_float(arr.astype(np.float32), (224, 224), "bilinear", padded=False)
            elif pid == "P5_aspect_pad":
                arr = resize_float(arr.astype(np.float32), (224, 224), "bilinear", padded=True)
            visual_plane = arr[0] if arr.ndim == 3 else arr
            if arr.ndim == 2:
                arr = arr[None, :, :]
            if in_ch == 3 and arr.shape[0] == 1:
                s01 = np.clip((arr + 3.0) / 6.0, 0.0, 1.0).astype(np.float32)
                rgb = np.repeat(s01, 3, axis=0)
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
                arr = (rgb - mean) / std
            net, _ = ModelsCore().create_deep_model(model_id, num_classes=num_classes, in_channels=in_ch, pretrained=False)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            with torch.no_grad():
                logits = net(torch.from_numpy(arr[None, ...].astype(np.float32)))
                probs = torch.softmax(logits, dim=1).numpy()[0]

        pred_idx = int(np.argmax(probs))
        ranked = sorted(
            [{"class_name": class_names[i], "probability": float(probs[i])} for i in range(num_classes)],
            key=lambda d: d["probability"],
            reverse=True,
        )
        return {
            "predicted_class": class_names[pred_idx],
            "confidence": float(probs[pred_idx]),
            "top_probabilities": ranked,
            "preprocessed_visual": visual_plane,
        }
