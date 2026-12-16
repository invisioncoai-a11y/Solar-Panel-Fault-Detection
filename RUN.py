"""Unified CLI Entrypoint for the Photovoltaic Fault Pattern Recognition System.

Current Project State: Phases 4.1-4.9 and 5.1-5.9 Authorized
(Acquisition, Loading, Inspection & EDA, Exact Duplicate Audit, Exact Resolution, Near-Duplicate Audit,
Dataset Versioning, Leakage-Aware Splitting & Train-Only CV, and Complete DAL Foundation Verification).
Phases 6-13 and generic complete-project execution remain locked.
"""

import argparse
from pathlib import Path
import sys

from Configuration.schema_validator import ConfigurationError
from DAL.Data_Acquisition.acquisition_status_reporter import format_acquisition_summary
from DAL.Data_Cleaning.Exact_Duplicate_Detection.exact_duplicate_service import (
    format_exact_duplicate_summary,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.resolution_service import (
    format_resolution_summary_console,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.near_duplicate_service import (
    format_near_duplicate_summary_console,
)
from DAL.Data_Preprocessing.Normalization.normalization_service import (
    format_normalization_summary_console,
)
from DAL.Data_Preprocessing.preprocessing_core import format_preprocessing_summary_console
from DAL.Data_Splitting.splitting_service import format_splitting_summary_console
from DAL.Dataset_Inspection_and_Validation.inspection_service import format_inspection_summary
from DAL.Dataset_Loading.loading_status_reporter import format_loading_summary
from DAL.Dataset_Versioning.versioning_service import format_versioning_summary_console
from DAL.Foundation_Verification.foundation_audit_service import (
    format_foundation_summary_console,
)
from DAL.dal_core import DALCore
from Utilities.phase_guard import APPROVED_PHASES, PhaseLockError, assert_phase_approved

MODE_TO_REQUIRED_PHASE = {
    "status": "3",
    "verify-design": "3",
    "verify-acquisition": "4.1",
    "load-dataset": "4.2",
    "inspect-dataset": "4.3",
    "detect-exact-duplicates": "4.4",
    "resolve-exact-duplicates": "4.5",
    "detect-near-duplicates": "4.6",
    "materialize-dataset": "4.7",
    "split-dataset": "4.8",
    "verify-dal": "4.9",
    "prepare-data-foundation": "4.9",
    "preprocess-baseline": "5.1",
    "preprocess-normalization": "5.2",
    "preprocess-contrast": "5.3",
    "preprocess-denoising": "5.4",
    "preprocess-background": "5.5",
    "preprocess-anomaly-regions": "5.6",
    "preprocess-resolution": "5.7",
    "integrate-preprocessing": "5.8",
    "verify-preprocessing": "5.9",
    "prepare-data": "5",
    "extract-features": "6",
    "prepare-features": "6",
    "check-environment": "3",
    "verify-transfer": "4.1",
    "experiment": "7",
    "visualize": "9",
    "ui": "11",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Leakage-Aware PV Infrared Fault Pattern Recognition CLI"
    )
    parser.add_argument(
        "--mode",
        choices=list(MODE_TO_REQUIRED_PHASE.keys()),
        default="status",
        help="Execution mode (Phases 6-13 remain locked).",
    )
    parser.add_argument("--experiment", default=None, help="Experiment ID (E0..E9).")
    parser.add_argument(
        "--pipeline",
        default=None,
        help="Optional single pipeline ID (preprocessing or feature extraction).",
    )
    parser.add_argument(
        "--feature-set",
        default="F_all_core",
        help="Feature set ID for --mode extract-features (e.g. F1_raw_960, F_all_core, F_all_plus_freq).",
    )
    parser.add_argument(
        "--config",
        default="Configuration/base_config.yaml",
        help="YAML config path (relative to project root or absolute).",
    )
    parser.add_argument(
        "--project-root",
        default=None,
        help="Optional explicit project root path override.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument(
        "--profile",
        default="development_cpu",
        help="Hardware profile under Configuration/Hardware_Profiles/ (default: development_cpu).",
    )
    parser.add_argument(
        "--authorize-training",
        action="store_true",
        help="Required explicit flag to run production feature extraction, training, or experiments.",
    )
    parser.add_argument(
        "--authorize-final-evaluation",
        action="store_true",
        help="Required explicit flag (after all 9 gates pass) for Phase 10 E8 locked test evaluation.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable resuming from existing checkpoints/completed runs.",
    )
    return parser


def _print_progress(prefix: str, done: int, total: int) -> None:
    print(f"[{prefix}] Inspected {done}/{total} images...", flush=True)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    required_phase = MODE_TO_REQUIRED_PHASE[args.mode]
    try:
        assert_phase_approved(required_phase)
    except PhaseLockError as exc:
        print(f"[PHASE GUARD] {exc}", file=sys.stderr)
        return 2

    if args.mode == "status":
        print(f"Project Phase Guard Active | Approved phases: {list(APPROVED_PHASES)}")
        print("Phases 4.1-4.9 and 5.1-5.9 authorized; remaining preprocessing stages execute sequentially. Generic Phase 5 and Phases 6-13 remain locked.")
        return 0

    if args.mode == "verify-design":
        print("Run `python -m unittest discover -s Tests` to execute architecture and DAL verification tests.")
        return 0

    root_override = Path(args.project_root) if args.project_root else None

    if args.mode == "verify-acquisition":
        try:
            dal = DALCore(project_root=root_override)
            result = dal.run_acquisition(config_path=Path(args.config))
        except (PhaseLockError, ConfigurationError) as exc:
            print(f"[ACQUISITION ERROR] {exc}", file=sys.stderr)
            return 2

        print(format_acquisition_summary(result))
        return 0 if (result.dataset_availability_status == "AVAILABLE_AND_VERIFIED" and not result.errors) else 1

    if args.mode == "load-dataset":
        try:
            dal = DALCore(project_root=root_override)
            result = dal.run_dataset_loading(
                config_path=Path(args.config),
                progress_callback=lambda d, t: _print_progress("Phase 4.2 Progress", d, t),
            )
        except (PhaseLockError, ConfigurationError) as exc:
            print(f"[DATASET LOADING ERROR] {exc}", file=sys.stderr)
            return 2

        print(format_loading_summary(result))
        return 0 if (result.status == "COMPLETED_AND_VERIFIED" and not result.errors) else 1

    if args.mode == "inspect-dataset":
        try:
            dal = DALCore(project_root=root_override)
            result = dal.run_dataset_inspection(
                config_path=Path(args.config),
                progress_callback=lambda d, t: _print_progress("Phase 4.3 Progress", d, t),
            )
        except (PhaseLockError, ConfigurationError) as exc:
            print(f"[DATASET INSPECTION ERROR] {exc}", file=sys.stderr)
            return 2

        print(format_inspection_summary(result))
        return 0 if (result.status == "COMPLETED_AND_VERIFIED" and not result.errors) else 1

    if args.mode == "detect-exact-duplicates":
        try:
            dal = DALCore(project_root=root_override)
            result = dal.run_exact_duplicate_detection(
                config_path=Path(args.config),
                progress_callback=lambda msg: print(f"[Phase 4.4] {msg}", flush=True),
            )
        except (PhaseLockError, ConfigurationError) as exc:
            print(f"[EXACT DUPLICATE AUDIT ERROR] {exc}", file=sys.stderr)
            return 2

        print(format_exact_duplicate_summary(result))
        return 0 if (result.status == "COMPLETED_AND_VERIFIED" and not result.errors) else 1

    if args.mode == "resolve-exact-duplicates":
        try:
            dal = DALCore(project_root=root_override)
            result = dal.run_exact_duplicate_resolution(
                config_path=Path(args.config),
                progress_callback=lambda msg: print(f"[Phase 4.5] {msg}", flush=True),
            )
        except (PhaseLockError, ConfigurationError) as exc:
            print(f"[EXACT DUPLICATE RESOLUTION ERROR] {exc}", file=sys.stderr)
            return 2

        print(format_resolution_summary_console(result))
        return 0 if (result.status == "COMPLETED" and not result.errors) else 1

    if args.mode == "detect-near-duplicates":
        try:
            dal = DALCore(project_root=root_override)
            result = dal.run_near_duplicate_detection(
                config_path=Path(args.config),
                progress_callback=lambda msg: print(f"[Phase 4.6] {msg}", flush=True),
            )
        except (PhaseLockError, ConfigurationError) as exc:
            print(f"[NEAR DUPLICATE AUDIT ERROR] {exc}", file=sys.stderr)
            return 2

        print(format_near_duplicate_summary_console(result))
        return 0 if (result.status == "COMPLETED" and not result.errors) else 1

    if args.mode == "materialize-dataset":
        try:
            dal = DALCore(project_root=root_override)
            result = dal.run_dataset_versioning(
                config_path=Path(args.config),
                progress_callback=lambda msg: print(f"[Phase 4.7] {msg}", flush=True),
            )
        except (PhaseLockError, ConfigurationError, RuntimeError) as exc:
            print(f"[DATASET VERSIONING ERROR] {exc}", file=sys.stderr)
            return 2

        print(format_versioning_summary_console(result))
        return 0 if (result.status in ("COMPLETED", "COMPLETED_AND_VERIFIED") and not result.errors) else 1

    if args.mode == "split-dataset":
        try:
            dal = DALCore(project_root=root_override)
            result = dal.run_dataset_splitting(
                config_path=Path(args.config),
                progress_callback=lambda msg: print(f"[Phase 4.8] {msg}", flush=True),
            )
        except (PhaseLockError, ConfigurationError, RuntimeError) as exc:
            print(f"[DATASET SPLITTING ERROR] {exc}", file=sys.stderr)
            return 2

        print(format_splitting_summary_console(result))
        return 0 if (result.status in ("COMPLETED", "COMPLETED_AND_VERIFIED") and not result.errors) else 1

    if args.mode == "verify-dal":
        try:
            dal = DALCore(project_root=root_override)
            result = dal.run_foundation_verification(
                config_path=Path(args.config),
                progress_callback=lambda msg: print(f"[Phase 4.9] {msg}", flush=True),
            )
        except (PhaseLockError, ConfigurationError, FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"[DAL VERIFICATION ERROR] {exc}", file=sys.stderr)
            return 2

        print(format_foundation_summary_console(result))
        return 0 if (result.status == "COMPLETED_AND_VERIFIED" and not result.errors) else 1

    if args.mode == "prepare-data-foundation":
        try:
            dal = DALCore(project_root=root_override)
            result = dal.run_data_foundation(
                config_path=Path(args.config),
                progress_callback=lambda msg: print(f"[Phase 4.9] {msg}", flush=True),
            )
        except (PhaseLockError, ConfigurationError, FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"[DAL FOUNDATION ERROR] {exc}", file=sys.stderr)
            return 2

        print(format_foundation_summary_console(result))
        return 0 if (result.status == "COMPLETED_AND_VERIFIED" and not result.errors) else 1

    if args.mode == "preprocess-baseline":
        try:
            dal = DALCore(project_root=root_override)
            result = dal.run_preprocessing_baseline(
                config_path=Path(args.config),
                progress_callback=lambda msg: print(f"[Phase 5.1] {msg}", flush=True),
            )
        except (PhaseLockError, ConfigurationError, PermissionError, ValueError, RuntimeError) as exc:
            print(f"[PREPROCESSING BASELINE ERROR] {exc}", file=sys.stderr)
            return 2

        print(format_preprocessing_summary_console(result))
        return 0 if (result.status == "COMPLETED_AND_VERIFIED" and not result.errors) else 1

    if args.mode == "preprocess-resolution":
        from dataclasses import asdict
        import json
        try:
            result=DALCore(project_root=root_override).run_resolution(
                config_path=Path(args.config),target_pipelines=[args.pipeline.strip()] if args.pipeline else None,
                progress_callback=lambda message:print('[Phase 5.7] '+message,flush=True))
        except (PhaseLockError,ConfigurationError,PermissionError,ValueError,KeyError,RuntimeError) as exc:
            print('[RESOLUTION ERROR] '+str(exc),file=sys.stderr);return 2
        print(json.dumps({k:v for k,v in asdict(result).items() if k!='pipeline_results'},indent=2))
        return 0 if result.status=='COMPLETED_AND_VERIFIED' and not result.errors else 1

    if args.mode == "integrate-preprocessing":
        from DAL.Data_Preprocessing.Pipeline_Integration.integration_service import (
            format_integration_summary_console,
        )
        try:
            targets = [args.pipeline.strip()] if args.pipeline else None
            result = DALCore(project_root=root_override).run_pipeline_integration(
                config_path=Path(args.config),
                target_pipelines=targets,
                progress_callback=lambda msg: print(f"[Phase 5.8] {msg}", flush=True),
            )
        except (PhaseLockError, ConfigurationError, PermissionError, ValueError, KeyError, RuntimeError) as exc:
            print(f"[INTEGRATION ERROR] {exc}", file=sys.stderr)
            return 2
        print(format_integration_summary_console(result))
        return 0 if result.status == "COMPLETED_AND_VERIFIED" and not result.errors else 1

    if args.mode == "verify-preprocessing":
        from DAL.Data_Preprocessing.Final_Verification.final_verification_service import (
            format_final_verification_summary_console,
        )
        try:
            result = DALCore(project_root=root_override).run_final_preprocessing_verification(
                config_path=Path(args.config),
                progress_callback=lambda msg: print(f"[Phase 5.9] {msg}", flush=True),
            )
        except (PhaseLockError, ConfigurationError, PermissionError, ValueError, KeyError, RuntimeError) as exc:
            print(f"[FINAL PREPROCESSING VERIFICATION ERROR] {exc}", file=sys.stderr)
            return 2
        print(format_final_verification_summary_console(result))
        return 0 if result.get("status") == "COMPLETED_AND_VERIFIED" else 1

    if args.mode == "preprocess-anomaly-regions":
        from dataclasses import asdict
        import json
        try:
            result=DALCore(project_root=root_override).run_anomaly_regions(
                config_path=Path(args.config),target_pipelines=[args.pipeline.strip()] if args.pipeline else None,
                progress_callback=lambda message:print('[Phase 5.6] '+message,flush=True))
        except (PhaseLockError,ConfigurationError,PermissionError,ValueError,KeyError,RuntimeError) as exc:
            print('[CANDIDATE ERROR] '+str(exc),file=sys.stderr);return 2
        print(json.dumps({k:v for k,v in asdict(result).items() if k!='pipeline_results'},indent=2))
        return 0 if result.status=='COMPLETED_AND_VERIFIED' and not result.errors else 1

    if args.mode == "preprocess-background":
        from DAL.Data_Preprocessing.Background_Correction.background_service import format_background_summary
        try:
            result=DALCore(project_root=root_override).run_background(
                config_path=Path(args.config),target_pipelines=[args.pipeline.strip()] if args.pipeline else None,
                progress_callback=lambda message: print(f"[Phase 5.5] {message}",flush=True))
        except (PhaseLockError,ConfigurationError,PermissionError,ValueError,KeyError,RuntimeError) as exc:
            print(f"[BACKGROUND ERROR] {exc}",file=sys.stderr)
            return 2
        print(format_background_summary(result))
        return 0 if result.status=='COMPLETED_AND_VERIFIED' and not result.errors else 1

    if args.mode == "preprocess-denoising":
        from DAL.Data_Preprocessing.Noise_Reduction.noise_reduction_service import format_noise_summary
        try:
            result=DALCore(project_root=root_override).run_noise_reduction(
                config_path=Path(args.config),target_pipelines=[args.pipeline.strip()] if args.pipeline else None,
                progress_callback=lambda message: print(f"[Phase 5.4] {message}",flush=True))
        except (PhaseLockError,ConfigurationError,PermissionError,ValueError,KeyError,RuntimeError) as exc:
            print(f"[DENOISING ERROR] {exc}",file=sys.stderr)
            return 2
        print(format_noise_summary(result))
        return 0 if result.status=='COMPLETED_AND_VERIFIED' and not result.errors else 1

    if args.mode == "preprocess-contrast":
        from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_service import format_contrast_summary_console
        try:
            result=DALCore(project_root=root_override).run_contrast(
                config_path=Path(args.config),target_pipelines=[args.pipeline.strip()] if args.pipeline else None,
                progress_callback=lambda message: print(f"[Phase 5.3] {message}",flush=True))
        except (PhaseLockError,ConfigurationError,PermissionError,ValueError,KeyError,RuntimeError) as exc:
            print(f"[CONTRAST ERROR] {exc}",file=sys.stderr)
            return 2
        print(format_contrast_summary_console(result))
        return 0 if result.status=='COMPLETED_AND_VERIFIED' and not result.errors else 1

    if args.mode == "preprocess-normalization":
        try:
            dal = DALCore(project_root=root_override)
            targets = [args.pipeline.strip()] if args.pipeline else None
            result = dal.run_normalization(
                config_path=Path(args.config),
                target_pipelines=targets,
                progress_callback=lambda msg: print(f"[Phase 5.2] {msg}", flush=True),
            )
        except (PhaseLockError, ConfigurationError, PermissionError, ValueError, KeyError, RuntimeError) as exc:
            print(f"[NORMALIZATION ERROR] {exc}", file=sys.stderr)
            return 2

        print(format_normalization_summary_console(result))
        return 0 if (result.status == "COMPLETED_AND_VERIFIED" and not result.errors) else 1

    if args.mode == "check-environment":
        import json
        from Utilities.hardware_detector import resolve_effective_execution_settings, verify_cuda_environment

        root = root_override or Path(__file__).resolve().parent
        env_check = verify_cuda_environment(project_root=root)
        try:
            eff = resolve_effective_execution_settings(args.profile, project_root=root)
            profile_status = {
                "profile_name": eff.get("profile_name"),
                "effective_device": eff.get("effective_device"),
                "production_training_enabled": eff.get("production_training_enabled"),
                "effective_amp": eff.get("effective_amp"),
            }
        except Exception as exc:
            profile_status = {"profile_error": str(exc)}
        print(json.dumps({**env_check, "profile_resolution": profile_status}, indent=2))
        return 0 if "profile_error" not in profile_status else 1

    if args.mode == "verify-transfer":
        import csv
        from Utilities.hashing import compute_file_sha256

        root = root_override or Path(__file__).resolve().parent
        manifest = root / "Results" / "training_handover" / "transfer_manifest.csv"
        if not manifest.is_file():
            print(f"[TRANSFER ERROR] Missing transfer manifest: {manifest}", file=sys.stderr)
            return 2
        with manifest.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        missing_f = []
        mismatch_f = []
        for r in rows:
            rel = r["relative_path"]
            p = root / rel
            if not p.is_file():
                missing_f.append(rel)
            elif r.get("sha256"):
                actual = compute_file_sha256(p)
                if actual != r["sha256"]:
                    mismatch_f.append(rel)
        print(f"[TRANSFER AUDIT] Checked {len(rows)} files | missing={len(missing_f)} | hash_mismatch={len(mismatch_f)}")
        if missing_f or mismatch_f:
            print(f"Missing sample: {missing_f[:5]} | Mismatch sample: {mismatch_f[:5]}", file=sys.stderr)
            return 1
        return 0

    if args.mode in ("extract-features", "prepare-features"):
        from Configuration.schema_validator import ConfigurationValidator
        from Feature_Engineering.feature_engineering_core import FeatureEngineeringCore
        from Utilities.training_guard import TrainingAuthorizationError, assert_production_training_authorized

        try:
            root = root_override or Path(__file__).resolve().parent
            assert_production_training_authorized(
                profile_name=args.profile,
                explicit_authorize=bool(args.authorize_training),
                project_root=root,
            )
            validator = ConfigurationValidator(project_root=root)
            acq = validator.load_acquisition_config(config_path=Path(args.config))
            pre = validator.load_preprocessing_config(config_path=Path(args.config))
            core = FeatureEngineeringCore(project_root=root)
            cache_dir = root / "dataset" / "processed" / "features" / "clean_19972"
            if args.mode == "extract-features":
                targets = [(args.pipeline.strip() if args.pipeline else "P1", args.feature_set.strip())]
            else:
                targets = [
                    ("P1", "F_all_plus_freq"),
                    ("P1", "F1_raw_960"),
                    ("P0_unit", "F_all_core"),
                    ("P2", "F_all_core"),
                    ("P3", "F_all_core"),
                    ("P4", "F_all_core"),
                ]
            for pid, fsid in targets:
                schema_file = cache_dir / f"{pid}__{fsid}__schema.json"
                npz_file = cache_dir / f"{pid}__{fsid}__train_val.npz"
                if (not args.no_resume) and schema_file.is_file() and npz_file.is_file():
                    print(f"[Phase 6] Reusing verified feature cache: {pid}__{fsid}", flush=True)
                    continue
                res = core.build_train_val_feature_matrices(
                    acq_config=acq,
                    pre_config=pre,
                    preprocessing_id=pid,
                    feature_set_id=fsid,
                    cache_dir=cache_dir,
                )
                print(
                    f"[Phase 6] Extracted {fsid} (dim={res['train'].schema.total_dim}) for {pid}: "
                    f"train={res['train'].X.shape}, val={res['validation'].X.shape}, "
                    f"ms/img={res['ms_per_img_train']:.3f}, test=0",
                    flush=True,
                )
            return 0
        except (PhaseLockError, TrainingAuthorizationError, ConfigurationError, PermissionError, ValueError, KeyError, RuntimeError) as exc:
            print(f"[FEATURE EXTRACTION ERROR] {exc}", file=sys.stderr)
            return 2

    if args.mode == "experiment":
        from Experiments.experiments_core import ExperimentsCore
        from Utilities.training_guard import TrainingAuthorizationError
        import json

        if not args.experiment:
            print("[EXPERIMENT ERROR] Provide --experiment E0..E9 (or FREEZE_E8).", file=sys.stderr)
            return 2
        try:
            root = root_override or Path(__file__).resolve().parent
            core = ExperimentsCore(project_root=root, config_path=Path(args.config))
            res = core.run_experiment(
                args.experiment,
                seed=int(args.seed),
                profile_name=args.profile,
                authorize_training=bool(args.authorize_training),
                authorize_final_evaluation=bool(args.authorize_final_evaluation),
                resume=(not bool(args.no_resume)),
            )
            print(json.dumps({k: v for k, v in res.items() if k not in ("detailed", "y_true", "y_pred")}, indent=2))
            return 0
        except (PhaseLockError, TrainingAuthorizationError, ConfigurationError, PermissionError, ValueError, KeyError, RuntimeError) as exc:
            print(f"[EXPERIMENT ERROR] {exc}", file=sys.stderr)
            return 2

    if args.mode == "visualize":
        import json
        from Visualization.visualization_core import VisualizationCore

        root = root_override or Path(__file__).resolve().parent
        figs = VisualizationCore().render_experiment_figures(root=root)
        print(json.dumps({"generated_figures": figs, "count": len(figs)}, indent=2))
        return 0

    if args.mode == "ui":
        import subprocess
        root = root_override or Path(__file__).resolve().parent
        app = root / "UI" / "dashboard_app.py"
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)], cwd=root)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
