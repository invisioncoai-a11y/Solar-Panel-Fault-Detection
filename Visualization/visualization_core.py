"""VisualizationCore — Render publication-quality charts from persisted data artifacts.

Authorized in Phases 4.3-4.6 (EDA, Exact Duplicate Audit, Exact Resolution, Near-Duplicate Audit).
Locked until Phase 10: Model evaluation, confusion matrix, ROC/PR, and Pareto charts.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from Utilities.phase_guard import assert_phase_approved
from Visualization.data_and_feature_plots import (
    generate_phase43_eda_suite,
    generate_phase44_duplicate_suite,
    generate_phase45_resolution_suite,
    generate_phase46_near_duplicate_suite,
)


class VisualizationCore:
    """Core layer facade for EDA, preprocessing and evaluation chart generation."""

    def render_phase5_4_noise_visualizations(self,out_dir,payloads,reference,image_ids,settings):
        """Render separated training and synthetic denoising diagnostics."""
        assert_phase_approved('5.4')
        from Visualization.noise_reduction_plots import generate_noise_suite
        return generate_noise_suite(out_dir,payloads,reference,image_ids,settings)

    def render_phase5_3_contrast_visualizations(self,out_dir,payloads,reference,image_ids,settings):
        """Render Phase 5.3 diagnostics from training-only payloads."""
        assert_phase_approved('5.3')
        from Visualization.contrast_plots import generate_contrast_suite
        return generate_contrast_suite(out_dir,payloads,reference,image_ids,settings)

    TARGET_PHASE = 10

    def __init__(self) -> None:
        self._phase_target = 10

    def render_phase4_3_eda_visualizations(
        self,
        inspection_dir: Path,
        manifest_csv: Path,
        extracted_root: Path,
        random_seed: int = 42,
        viz_settings: Optional[Dict[str, object]] = None,
    ) -> List[str]:
        """Execute strictly Phase 4.3 read-only EDA plotting from persisted artifacts."""
        assert_phase_approved("4.3")
        return generate_phase43_eda_suite(
            inspection_dir=inspection_dir,
            manifest_csv=manifest_csv,
            extracted_root=extracted_root,
            random_seed=random_seed,
            viz_settings=viz_settings,
        )

    def render_phase4_4_duplicate_visualizations(
        self,
        audit_dir: Path,
        extracted_root: Path,
        viz_settings: Optional[Dict[str, object]] = None,
    ) -> List[str]:
        """Execute strictly Phase 4.4 read-only exact duplicate audit charts."""
        assert_phase_approved("4.4")
        return generate_phase44_duplicate_suite(
            audit_dir=audit_dir,
            extracted_root=extracted_root,
            viz_settings=viz_settings,
        )

    def render_phase4_5_resolution_visualizations(
        self,
        summary_dict: Dict[str, Any],
        class_reconciliation_rows: List[Dict[str, Any]],
        selection_rows: List[Dict[str, Any]],
        ambiguous_rows: List[Dict[str, Any]],
        out_dir: Path,
        dpi: int = 150,
        style: str = "seaborn-v0_8-whitegrid",
    ) -> List[str]:
        """Execute strictly Phase 4.5 resolution decision and reconciliation charts."""
        assert_phase_approved("4.5")
        return generate_phase45_resolution_suite(
            summary_dict=summary_dict,
            class_reconciliation_rows=class_reconciliation_rows,
            selection_rows=selection_rows,
            ambiguous_rows=ambiguous_rows,
            out_dir=out_dir,
            dpi=dpi,
            style=style,
        )

    def render_phase4_6_near_duplicate_visualizations(
        self,
        out_dir: Path,
        extracted_root: Path,
        rmse_thresholds: List[float],
        verification_rows: List[Dict[str, Any]],
        sensitivity_rows: List[Dict[str, Any]],
        policy_comparison_rows: List[Dict[str, Any]],
        group_rows: List[Dict[str, Any]],
        chaining_rows: List[Dict[str, Any]],
        minority_rows: List[Dict[str, Any]],
        edge_rows: List[Dict[str, Any]],
        dpi: int = 150,
        style: str = "seaborn-v0_8-whitegrid",
    ) -> List[str]:
        """Execute strictly Phase 4.6 read-only near-duplicate & grouping charts."""
        assert_phase_approved("4.6")
        return generate_phase46_near_duplicate_suite(
            out_dir=out_dir,
            extracted_root=extracted_root,
            rmse_thresholds=rmse_thresholds,
            verification_rows=verification_rows,
            sensitivity_rows=sensitivity_rows,
            policy_comparison_rows=policy_comparison_rows,
            group_rows=group_rows,
            chaining_rows=chaining_rows,
            minority_rows=minority_rows,
            edge_rows=edge_rows,
            dpi=dpi,
            style=style,
        )

    def render_phase4_8_splitting_visualizations(
        self,
        out_dir: Path,
        partition_counts: Dict[str, int],
        targets: Dict[str, int],
        class_rows: List[Dict[str, Any]],
        binary_rows: List[Dict[str, Any]],
        group_rows: List[Dict[str, Any]],
        cv_dist_rows: List[Dict[str, Any]],
        residual_rows: List[Dict[str, Any]],
        dpi: int = 150,
        style: str = "seaborn-v0_8-whitegrid",
    ) -> List[str]:
        """Render decoupled Phase 4.8 dataset splitting and CV visualizations."""
        assert_phase_approved("4.8")
        from Visualization.data_and_feature_plots import generate_phase48_splitting_suite

        return generate_phase48_splitting_suite(
            out_dir=out_dir,
            partition_counts=partition_counts,
            targets=targets,
            class_rows=class_rows,
            binary_rows=binary_rows,
            group_rows=group_rows,
            cv_dist_rows=cv_dist_rows,
            residual_rows=residual_rows,
            dpi=dpi,
            style=style,
        )

    def render_phase5_1_baseline_visualizations(
        self,
        out_dir: Path,
        representative_train_samples: Dict[str, Dict[str, Any]],
        train_histogram_256: List[int],
        train_stats: Dict[str, float],
        shape_distribution: Dict[str, int],
        channel_distribution: Dict[str, int],
        dpi: int = 150,
        style: str = "seaborn-v0_8-whitegrid",
    ) -> List[str]:
        """Render decoupled Phase 5.1 training-only raw-baseline visualizations."""
        assert_phase_approved("5.1")
        from Visualization.data_and_feature_plots import generate_phase51_raw_baseline_suite

        return generate_phase51_raw_baseline_suite(
            out_dir=out_dir,
            representative_train_samples=representative_train_samples,
            train_histogram_256=train_histogram_256,
            train_stats=train_stats,
            shape_distribution=shape_distribution,
            channel_distribution=channel_distribution,
            dpi=dpi,
            style=style,
        )

    def render_phase5_2_normalization_visualizations(
        self,
        out_dir: Path,
        rep_idx_by_class: Dict[str, int],
        visual_sample_arrays: Dict[str, Dict[str, Any]],
        raw_hist_u8: Any,
        norm_hist_samples: Dict[str, Any],
        normal_vs_anom_samples: Dict[str, Dict[str, Any]],
        fitted_param_rows: List[Dict[str, Any]],
        clipping_rows: List[Dict[str, Any]],
        info_rows: List[Dict[str, Any]],
        rep_image_ids: Dict[str, str],
        low_contrast_id: str,
        high_intensity_id: str,
        dpi: int = 150,
        style: str = "seaborn-v0_8-whitegrid",
    ) -> List[str]:
        """Render decoupled Phase 5.2 training-only normalization comparison visualizations."""
        assert_phase_approved("5.2")
        from Visualization.data_and_feature_plots import generate_phase52_normalization_suite

        return generate_phase52_normalization_suite(
            out_dir=out_dir,
            rep_idx_by_class=rep_idx_by_class,
            visual_sample_arrays=visual_sample_arrays,
            raw_hist_u8=raw_hist_u8,
            norm_hist_samples=norm_hist_samples,
            normal_vs_anom_samples=normal_vs_anom_samples,
            fitted_param_rows=fitted_param_rows,
            clipping_rows=clipping_rows,
            info_rows=info_rows,
            rep_image_ids=rep_image_ids,
            low_contrast_id=low_contrast_id,
            high_intensity_id=high_intensity_id,
            dpi=dpi,
            style=style,
        )

    def render_phase5_5_background_visualizations(self,out_dir,payloads,settings):
        assert_phase_approved('5.5')
        from Visualization.background_plots import generate_background_suite
        return generate_background_suite(out_dir,payloads,settings)

    def execute_placeholder(self) -> None:
        """Guard Phase 10 evaluation plots until authorized."""
        assert_phase_approved(self.TARGET_PHASE)
        raise NotImplementedError("Evaluation plots in VisualizationCore are scheduled for Phase 10.")

    def render_phase5_7_resolution_visualizations(self,out_dir,payloads,settings):
        assert_phase_approved('5.7')
        from Visualization.resolution_plots import generate_resolution_suite
        return generate_resolution_suite(out_dir,payloads,settings)

    def render_phase5_6_candidate_visualizations(self,out_dir,payloads,settings):
        assert_phase_approved('5.6')
        from Visualization.candidate_plots import generate_candidate_suite
        return generate_candidate_suite(out_dir,payloads,settings)

    def render_experiment_figures(self, root: Path, dpi: int = 150) -> List[str]:
        """Generate summary figures from completed E0..E8 artifacts under Results/figures/."""
        import json
        from Evaluation.classification_metrics import BINARY_CLASS_NAMES, MULTICLASS_12_NAMES
        from Visualization.comparison_plots import (
            plot_ablation_bar,
            plot_pareto_latency_vs_macro_f1,
            plot_top_features,
        )
        from Visualization.evaluation_plots import (
            plot_confusion_matrix,
            plot_per_class_f1_comparison,
        )

        root = Path(root).resolve()
        fig_dir = root / "Results" / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        generated: List[str] = []

        e4_path = root / "Results" / "experiments" / "E4_feature_ablation" / "e4_summary.json"
        if e4_path.is_file():
            e4 = json.loads(e4_path.read_text(encoding="utf-8"))
            if e4.get("top_features"):
                generated.append(plot_top_features(e4["top_features"], fig_dir / "e4_top15_features.png", dpi=dpi))

        e8_path = root / "Results" / "experiments" / "E8_final_test_evaluation" / "final_test_evaluation.json"
        if e8_path.is_file():
            e8 = json.loads(e8_path.read_text(encoding="utf-8"))
            lb = e8.get("leaderboard", [])
            for task_type in ("binary", "multiclass_12"):
                p = plot_pareto_latency_vs_macro_f1(lb, task_type, fig_dir / f"e8_pareto_{task_type}.png", dpi=dpi)
                if p:
                    generated.append(p)
                det = e8.get("detailed", {}).get(task_type, [])
                if det:
                    best = max(det, key=lambda d: float(d["summary"]["test_macro_f1"]))
                    cnames = BINARY_CLASS_NAMES if task_type == "binary" else MULTICLASS_12_NAMES
                    generated.append(
                        plot_confusion_matrix(
                            best["confusion_matrix"],
                            cnames,
                            f"Best {task_type}: {best['summary']['model_id']}",
                            fig_dir / f"e8_cm_{task_type}.png",
                            dpi=dpi,
                        )
                    )
                    if task_type == "multiclass_12":
                        generated.append(
                            plot_per_class_f1_comparison(det[:4], fig_dir / "e8_per_class_f1.png", dpi=dpi)
                        )
        return [g for g in generated if g]
