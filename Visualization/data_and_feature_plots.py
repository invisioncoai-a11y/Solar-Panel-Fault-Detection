"""Phase 4.3 Exploratory Data Analysis visualization renderers (decoupled from DAL).

All plots consume persisted CSV/JSON/NPZ inspection summaries and read-only native
24x40 grayscale JPEGs directly. Display enlargement uses nearest-neighbor interpolation
exclusively for visual inspection and never modifies or saves transformed training data.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

_CLASS_ORDER = [
    "Cell", "Cell-Multi", "Cracking", "Hot-Spot", "Hot-Spot-Multi",
    "Shadowing", "Diode", "Diode-Multi", "Vegetation", "Soiling",
    "Offline-Module", "No-Anomaly",
]


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_gray_uint8(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img)


def generate_phase43_eda_suite(
    inspection_dir: Path,
    manifest_csv: Path,
    extracted_root: Path,
    random_seed: int = 42,
    viz_settings: Optional[Dict[str, object]] = None,
) -> List[str]:
    """Generate all 18 required Phase 4.3 EDA figures deterministically."""
    viz_cfg = viz_settings or {}
    dpi = int(viz_cfg.get("figure_dpi", 150))
    n_var = int(viz_cfg.get("variability_samples_per_class", 6))
    n_inter = int(viz_cfg.get("interclass_samples_per_class", 3))
    rng = np.random.default_rng(random_seed)

    insp_path = Path(inspection_dir).resolve()
    viz_out = insp_path / "visualizations"
    viz_out.mkdir(parents=True, exist_ok=True)
    ext_root = Path(extracted_root).resolve()

    class_dist_rows = _read_csv_rows(insp_path / "class_distribution.csv")
    img_stat_rows = _read_csv_rows(insp_path / "image_statistics.csv")
    manifest_rows = _read_csv_rows(manifest_csv)
    id_range_rows = _read_csv_rows(insp_path / "class_id_ranges.csv")
    dstats = json.loads((insp_path / "dataset_statistics.json").read_text(encoding="utf-8"))
    spatial_json = json.loads((insp_path / "spatial_statistics" / "spatial_summary.json").read_text(encoding="utf-8"))
    with np.load(insp_path / "spatial_statistics" / "spatial_maps_40x24.npz") as npz_handle:
        spatial_npz = {k: npz_handle[k] for k in npz_handle.files}

    manifest_by_id = {r["sample_id"]: r for r in manifest_rows}
    by_class_samples: Dict[str, List[Dict[str, str]]] = {c: [] for c in _CLASS_ORDER}
    for r in manifest_rows:
        by_class_samples.setdefault(r["original_class_name"], []).append(r)

    stats_by_class: Dict[str, List[Dict[str, str]]] = {c: [] for c in _CLASS_ORDER}
    for r in img_stat_rows:
        stats_by_class.setdefault(r["original_class_name"], []).append(r)

    present_classes = [c for c in _CLASS_ORDER if any(r["original_class_name"] == c and int(r["count"]) > 0 for r in class_dist_rows)]
    if not present_classes:
        present_classes = _CLASS_ORDER

    saved: List[str] = []

    def _save(fig: plt.Figure, filename: str) -> None:
        out_f = viz_out / filename
        fig.savefig(out_f, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(out_f))

    # 1. Original 12-class distribution
    names_12 = [r["original_class_name"] for r in class_dist_rows]
    counts_12 = [int(r["count"]) for r in class_dist_rows]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.barh(names_12[::-1], counts_12[::-1], color="#3b4d63")
    for idx, val in enumerate(counts_12[::-1]):
        ax.text(val + max(1, max(counts_12) * 0.01), idx, f"{val:,}", va="center", fontsize=8)
    ax.set_title("01. Original 12-Class Distribution (original_20000)")
    ax.set_xlabel("Sample Count")
    _save(fig, "01_class_distribution_12class.png")

    # 2. Binary class distribution
    normal_cnt = sum(int(r["count"]) for r in class_dist_rows if r["original_class_name"] == "No-Anomaly")
    anomaly_cnt = sum(int(r["count"]) for r in class_dist_rows if r["original_class_name"] != "No-Anomaly")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(["Normal (No-Anomaly, 0)", "Anomaly (All 11 Faults, 1)"], [normal_cnt, anomaly_cnt], color=["#4c78a8", "#e45756"])
    ax.set_title("02. Binary Class Distribution")
    ax.set_ylabel("Sample Count")
    for i, v in enumerate([normal_cnt, anomaly_cnt]):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    _save(fig, "02_binary_class_distribution.png")

    # 3. Anomaly-only class distribution
    anom_rows = [r for r in class_dist_rows if r["original_class_name"] != "No-Anomaly"]
    anom_names = [r["original_class_name"] for r in anom_rows]
    anom_counts = [int(r["count"]) for r in anom_rows]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.barh(anom_names[::-1], anom_counts[::-1], color="#7c4d5a")
    for idx, val in enumerate(anom_counts[::-1]):
        ax.text(val + max(1, max(anom_counts) * 0.01), idx, f"{val:,}", va="center", fontsize=8)
    ax.set_title("03. Anomaly-Only 11-Class Distribution")
    ax.set_xlabel("Sample Count")
    _save(fig, "03_anomaly_only_class_distribution.png")

    # 4. Image resolution distribution
    res_dist = dstats.get("structure", {}).get("resolution_distribution", {})
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.bar(list(res_dist.keys()), list(res_dist.values()), color="#54a24b")
    ax.set_title("04. Native Image Resolution Distribution (W x H)")
    ax.set_ylabel("Image Count")
    _save(fig, "04_image_resolution_distribution.png")

    # 5. Image file-size distribution
    sizes = [int(r["file_size_bytes"]) for r in manifest_rows]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.hist(sizes, bins=min(40, max(5, len(set(sizes)))), color="#4c78a8", edgecolor="white")
    ax.set_title("05. Image File-Size Distribution (Bytes)")
    ax.set_xlabel("File Size (bytes)")
    ax.set_ylabel("Image Count")
    _save(fig, "05_image_file_size_distribution.png")

    # 6. Global pixel intensity histogram
    hist_256 = dstats.get("pixel_statistics", {}).get("global_histogram_256", [0] * 256)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(np.arange(256), hist_256, width=1.0, color="#333333")
    ax.set_title("06. Global Pixel Intensity Histogram (Non-Radiometric 8-bit DN [0-255])")
    ax.set_xlabel("Grayscale Intensity (0-255 DN, NOT Celsius)")
    ax.set_ylabel("Total Pixel Count")
    _save(fig, "06_global_pixel_intensity_histogram.png")

    # Helper for per-class boxplots (7..11)
    def _class_boxplot(col_key: str, title: str, ylabel: str, fname: str) -> None:
        data = [
            [float(r[col_key]) for r in stats_by_class[c]] or [0.0]
            for c in present_classes
        ]
        fig, ax = plt.subplots(figsize=(10.5, 4.5))
        ax.boxplot(data, tick_labels=present_classes, showfliers=False)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=35)
        _save(fig, fname)

    _class_boxplot("mean_intensity", "07. Per-Image Mean Intensity by Class (DN [0-255])", "Mean Intensity", "07_mean_intensity_by_class.png")
    _class_boxplot("std_intensity", "08. Per-Image Standard Deviation by Class", "Std Dev (DN)", "08_std_intensity_by_class.png")
    _class_boxplot("michelson_contrast", "09. Michelson Contrast Distribution by Class", "Michelson Contrast", "09_contrast_by_class.png")
    _class_boxplot("dynamic_range", "10. Dynamic Range (Max - Min) by Class", "Dynamic Range (DN)", "10_dynamic_range_by_class.png")

    # 11. Saturation (zero + 255 clipping proportion) distribution by class
    sat_data = [
        [float(r["zero_proportion"]) + float(r["max255_proportion"]) for r in stats_by_class[c]] or [0.0]
        for c in present_classes
    ]
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    ax.boxplot(sat_data, tick_labels=present_classes, showfliers=True)
    ax.set_title("11. Boundary Saturation Proportion (0 or 255) by Class")
    ax.set_ylabel("Saturated Pixel Fraction")
    ax.tick_params(axis="x", rotation=35)
    _save(fig, "11_saturation_by_class.png")

    # 12. Representative grayscale images per class (seed=42, median-closest or deterministic pick)
    ncols = 4
    nrows = 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(8.5, 9.5))
    for i, cls_name in enumerate(_CLASS_ORDER):
        ax = axes.flat[i]
        c_rows = by_class_samples.get(cls_name, [])
        if c_rows:
            pick = c_rows[int(rng.integers(0, len(c_rows)))]
            arr = _load_gray_uint8(ext_root / pick["relative_image_path"])
            ax.imshow(arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest", aspect="equal")
            ax.set_title(f"{cls_name}\nID: {pick['original_image_id']}", fontsize=8)
        else:
            ax.set_title(f"{cls_name}\n(0 samples)", fontsize=8)
        ax.axis("off")
    fig.suptitle(
        "12. Representative Native Grayscale Samples per Class (seed=42)\n"
        "[Nearest-neighbor display enlargement only; raw data unchanged 24x40]",
        fontsize=10,
    )
    _save(fig, "12_representative_samples_per_class.png")

    # 13. Intraclass variability contact sheets (12 classes x n_var samples)
    fig, axes = plt.subplots(len(_CLASS_ORDER), n_var, figsize=(n_var * 1.4, len(_CLASS_ORDER) * 1.4), squeeze=False)
    for r_idx, cls_name in enumerate(_CLASS_ORDER):
        c_rows = by_class_samples.get(cls_name, [])
        chosen = []
        if c_rows:
            idxs = rng.choice(len(c_rows), size=min(n_var, len(c_rows)), replace=False)
            chosen = [c_rows[int(k)] for k in sorted(idxs)]
        for c_idx in range(n_var):
            ax = axes[r_idx, c_idx]
            if c_idx < len(chosen):
                row = chosen[c_idx]
                arr = _load_gray_uint8(ext_root / row["relative_image_path"])
                ax.imshow(arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest", aspect="equal")
                ax.set_title(f"ID {row['original_image_id']}", fontsize=6.5, pad=2)
            if c_idx == 0:
                ax.set_ylabel(cls_name, fontsize=7.5, rotation=0, labelpad=38, va="center")
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.axis("off")
    fig.suptitle(
        "13. Intraclass Variability Contact Sheet (seed=42)\n"
        "[Nearest-neighbor display enlargement only; raw data unchanged 24x40]",
        fontsize=10,
    )
    _save(fig, "13_intraclass_variability_contact_sheet.png")

    # 14. Interclass visual comparison contact sheet
    fig, axes = plt.subplots(n_inter, len(_CLASS_ORDER), figsize=(len(_CLASS_ORDER) * 1.25, n_inter * 1.9), squeeze=False)
    for c_idx, cls_name in enumerate(_CLASS_ORDER):
        c_rows = by_class_samples.get(cls_name, [])
        chosen = []
        if c_rows:
            idxs = rng.choice(len(c_rows), size=min(n_inter, len(c_rows)), replace=False)
            chosen = [c_rows[int(k)] for k in sorted(idxs)]
        for r_idx in range(n_inter):
            ax = axes[r_idx, c_idx]
            if r_idx < len(chosen):
                row = chosen[r_idx]
                arr = _load_gray_uint8(ext_root / row["relative_image_path"])
                ax.imshow(arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest", aspect="equal")
                ax.set_xlabel(f"ID {row['original_image_id']}", fontsize=6.5, labelpad=2)
            if r_idx == 0:
                ax.set_title(cls_name, fontsize=7.5)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(
        "14. Interclass Visual Comparison Sheet (seed=42)\n"
        "[Nearest-neighbor display enlargement only; raw data unchanged 24x40]",
        fontsize=10,
    )
    _save(fig, "14_interclass_comparison_contact_sheet.png")

    # 15. Per-class average intensity maps
    fig, axes = plt.subplots(3, 4, figsize=(8.5, 9.5))
    for i, cls_name in enumerate(_CLASS_ORDER):
        ax = axes.flat[i]
        m_map = spatial_npz[f"mean_{cls_name.replace('-', '_')}"]
        im = ax.imshow(m_map, cmap="gray", vmin=0, vmax=255, interpolation="nearest", aspect="equal")
        ax.set_title(f"{cls_name}\nmean=[{m_map.min():.1f}, {m_map.max():.1f}]", fontsize=8)
        ax.axis("off")
    fig.suptitle("15. Per-Class Mean Spatial Intensity Maps (DN [0-255], Nearest-Neighbor Display)", fontsize=10)
    _save(fig, "15_per_class_average_intensity_maps.png")

    # 16. Per-class spatial standard deviation maps
    fig, axes = plt.subplots(3, 4, figsize=(8.5, 9.5))
    max_std = max(float(spatial_npz[f"std_{c.replace('-', '_')}"].max()) for c in _CLASS_ORDER)
    for i, cls_name in enumerate(_CLASS_ORDER):
        ax = axes.flat[i]
        s_map = spatial_npz[f"std_{cls_name.replace('-', '_')}"]
        ax.imshow(s_map, cmap="gray", vmin=0, vmax=max(1.0, max_std), interpolation="nearest", aspect="equal")
        ax.set_title(f"{cls_name}\nstd=[{s_map.min():.1f}, {s_map.max():.1f}]", fontsize=8)
        ax.axis("off")
    fig.suptitle("16. Per-Class Spatial Standard Deviation Maps (DN, Nearest-Neighbor Display)", fontsize=10)
    _save(fig, "16_per_class_spatial_std_maps.png")

    # 17. Horizontal and vertical intensity profiles
    h_prof = spatial_json.get("horizontal_profiles", {})
    v_prof = spatial_json.get("vertical_profiles", {})
    fig, (ax_h, ax_v) = plt.subplots(1, 2, figsize=(12, 4.5))
    for cls_name in present_classes:
        if cls_name in h_prof:
            ax_h.plot(np.arange(len(h_prof[cls_name])), h_prof[cls_name], label=cls_name, linewidth=1.3)
        if cls_name in v_prof:
            ax_v.plot(np.arange(len(v_prof[cls_name])), v_prof[cls_name], label=cls_name, linewidth=1.3)
    ax_h.set_title("17a. Mean Horizontal Intensity Profile (Cols 0..23)")
    ax_h.set_xlabel("Column X (px)")
    ax_h.set_ylabel("Mean Intensity (DN)")
    ax_v.set_title("17b. Mean Vertical Intensity Profile (Rows 0..39)")
    ax_v.set_xlabel("Row Y (px)")
    ax_v.legend(fontsize=7, ncol=2, loc="lower right")
    _save(fig, "17_horizontal_vertical_intensity_profiles.png")

    # 18. Numeric image ID ranges by class
    fig, ax = plt.subplots(figsize=(10, 4.5))
    r_names = [r["original_class_name"] for r in id_range_rows]
    mins = [int(r["min_id"]) for r in id_range_rows]
    spans = [int(r["span"]) for r in id_range_rows]
    ax.barh(r_names[::-1], spans[::-1], left=mins[::-1], color="#4c78a8", height=0.6)
    ax.set_title("18. Numeric Image ID Contiguous Blocks by Class")
    ax.set_xlabel("Numeric Image ID Range")
    _save(fig, "18_numeric_image_id_ranges_by_class.png")

    return saved


def generate_phase44_duplicate_suite(
    audit_dir: Path,
    extracted_root: Path,
    viz_settings: Optional[Dict[str, object]] = None,
) -> List[str]:
    """Generate all 8 required Phase 4.4 exact-duplicate audit figures (read-only)."""
    cfg = viz_settings or {}
    dpi = int(cfg.get("figure_dpi", 150))
    same_limit = int(cfg.get("same_class_examples_limit", 6))

    out_root = Path(audit_dir).resolve()
    viz_out = out_root / "visualizations"
    viz_out.mkdir(parents=True, exist_ok=True)
    ext_root = Path(extracted_root).resolve()

    summary = json.loads((out_root / "exact_duplicate_summary.json").read_text(encoding="utf-8"))
    policy_sum = json.loads((out_root / "duplicate_policy_preview_summary.json").read_text(encoding="utf-8"))
    unified_rows = _read_csv_rows(out_root / "unified_duplicate_groups.csv")
    member_rows = _read_csv_rows(out_root / "duplicate_group_members.csv")
    per_class_rows = _read_csv_rows(out_root / "per_class_duplicate_distribution.csv")
    matrix_rows = _read_csv_rows(out_root / "class_conflict_matrix.csv")

    members_by_ugid: Dict[str, List[Dict[str, str]]] = {}
    for m in member_rows:
        members_by_ugid.setdefault(m["unified_group_id"], []).append(m)

    saved: List[str] = []

    def _save(fig: plt.Figure, fname: str) -> None:
        out_f = viz_out / fname
        fig.savefig(out_f, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(out_f))

    # 1. Exact duplicate group distribution (Binary, Pixel, Unified & Group Size)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    cats = ["Binary Groups", "Pixel Groups", "Unified Groups", "Images Involved", "Exact Pairs", "Excess Copies"]
    vals = [
        int(summary.get("binary_duplicate_groups", 0)),
        int(summary.get("pixel_duplicate_groups", 0)),
        int(summary.get("unified_exact_duplicate_groups", 0)),
        int(summary.get("images_involved_in_duplicates", 0)),
        int(summary.get("exact_duplicate_pairs", 0)),
        int(summary.get("excess_duplicate_copies", 0)),
    ]
    ax1.bar(cats, vals, color="#4c78a8")
    ax1.tick_params(axis="x", rotation=25)
    ax1.set_title("01a. Exact Duplicate Group & Volume Counts")
    for i, v in enumerate(vals):
        ax1.text(i, v, str(v), ha="center", va="bottom", fontsize=8)

    gsize = summary.get("group_size_distribution", {}) or {"0": 0}
    ax2.bar([f"Size {k}" for k in gsize.keys()], [int(v) for v in gsize.values()], color="#54a24b")
    ax2.set_title("01b. Duplicate Group Size Distribution")
    ax2.set_ylabel("Group Count")
    _save(fig, "01_exact_duplicate_group_distribution.png")

    # 2. Same-class vs cross-class duplicate groups
    fig, ax = plt.subplots(figsize=(7, 4))
    lbls = ["Category A\n(Same-Class)", "Category B\n(Cross-Class, Same-Bin)", "Category C\n(Cross-Class, Cross-Bin)"]
    g_cnts = [
        int(summary.get("same_class_groups", 0)),
        int(summary.get("cross_class_same_binary_groups", 0)),
        int(summary.get("cross_class_cross_binary_groups", 0)),
    ]
    ax.bar(lbls, g_cnts, color=["#4c78a8", "#f58518", "#e45756"])
    ax.set_title("02. Same-Class vs. Cross-Class Exact Duplicate Groups")
    ax.set_ylabel("Group Count")
    for i, v in enumerate(g_cnts):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    _save(fig, "02_same_vs_cross_class_groups.png")

    # 3. Number of duplicate records by original class
    c_names = [r["original_class_name"] for r in per_class_rows]
    c_dups = [int(r["duplicate_records_involved"]) for r in per_class_rows]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.barh(c_names[::-1], c_dups[::-1], color="#7c4d5a")
    for idx, val in enumerate(c_dups[::-1]):
        ax.text(val + 0.15, idx, str(val), va="center", fontsize=8)
    ax.set_title("03. Duplicate Records Involved by Original Class")
    ax.set_xlabel("Duplicate Image Record Count")
    _save(fig, "03_duplicate_records_by_class.png")

    # 4. Multiclass duplicate conflict matrix
    cls_cols = [c for c in _CLASS_ORDER if matrix_rows and c in matrix_rows[0]]
    mat_arr = np.zeros((len(cls_cols), len(cls_cols)), dtype=np.int64)
    row_map = {r["class_name"]: r for r in matrix_rows}
    for i, c1 in enumerate(cls_cols):
        for j, c2 in enumerate(cls_cols):
            mat_arr[i, j] = int(row_map.get(c1, {}).get(c2, 0))
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(mat_arr, cmap="Blues", aspect="equal")
    ax.set_xticks(np.arange(len(cls_cols)))
    ax.set_yticks(np.arange(len(cls_cols)))
    ax.set_xticklabels(cls_cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(cls_cols, fontsize=8)
    for i in range(len(cls_cols)):
        for j in range(len(cls_cols)):
            if mat_arr[i, j] > 0:
                ax.text(j, i, str(mat_arr[i, j]), ha="center", va="center", color="black", fontsize=8)
    ax.set_title("04. Multiclass Exact-Duplicate Pair Matrix (Off-Diagonal = Conflicts)")
    fig.colorbar(im, ax=ax, shrink=0.75)
    _save(fig, "04_multiclass_duplicate_conflict_matrix.png")

    # 5. Binary label consistency distribution
    bin_ok = int(summary.get("same_class_groups", 0)) + int(summary.get("cross_class_same_binary_groups", 0))
    bin_bad = int(summary.get("cross_class_cross_binary_groups", 0))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Binary Label Consistent\n(Cat A + Cat B)", "Binary Label Conflicting\n(Cat C)"], [bin_ok, bin_bad], color=["#54a24b", "#e45756"])
    ax.set_title("05. Binary Task Label Consistency Across Duplicate Groups")
    ax.set_ylabel("Group Count")
    for i, v in enumerate([bin_ok, bin_bad]):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    _save(fig, "05_binary_label_consistency_distribution.png")

    def _render_pair_gallery(rows: List[Dict[str, str]], title: str, fname: str, is_conflict: bool) -> None:
        if not rows:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.text(0.5, 0.5, f"No records in category for:\n{title}", ha="center", va="center")
            ax.axis("off")
            _save(fig, fname)
            return
        max_cols = max(len(members_by_ugid.get(r["unified_group_id"], [])) for r in rows)
        fig, axes = plt.subplots(len(rows), max_cols, figsize=(max_cols * 2.3, max(2.8, len(rows) * 2.2)), squeeze=False)
        for r_idx, ug in enumerate(rows):
            mems = members_by_ugid.get(ug["unified_group_id"], [])
            for c_idx in range(max_cols):
                ax = axes[r_idx, c_idx]
                if c_idx < len(mems):
                    m = mems[c_idx]
                    arr = _load_gray_uint8(ext_root / m["relative_image_path"])
                    ax.imshow(arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest", aspect="equal")
                    badge = "[CONFLICT] " if is_conflict else ""
                    ax.set_title(
                        f"{badge}ID {m['original_image_id']}\n{m['original_class_name']} (bin={m['binary_label_id']})\n{ug['verification_status']}",
                        fontsize=7.2,
                        color="#b30000" if is_conflict else "black",
                    )
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(f"{title}\n[Nearest-neighbor display enlargement only; raw 24x40 grayscale unchanged]", fontsize=9.5)
        _save(fig, fname)

    # 6. Representative same-class duplicate examples
    same_rows = [r for r in unified_rows if r["conflict_category"] == "Category_A_Same_Class"][:same_limit]
    _render_pair_gallery(same_rows, "06. Representative Same-Class Exact Duplicate Groups", "06_representative_same_class_duplicates.png", False)

    # 7. All verified cross-class duplicate examples
    cross_rows = [r for r in unified_rows if r["conflict_category"] != "Category_A_Same_Class"]
    _render_pair_gallery(cross_rows, "07. All Cross-Class Exact Duplicate Conflicts", "07_all_cross_class_duplicate_conflicts.png", True)

    # 8. Duplicate handling policy preview comparison
    shared_rem = int(policy_sum["shared_multiclass_binary_policy"]["hypothetical_remaining_count"])
    bin_rem = int(policy_sum["binary_specific_alternative_policy"]["hypothetical_remaining_count"])
    orig_cnt = int(policy_sum["original_sample_count"])
    fig, ax = plt.subplots(figsize=(7.5, 4))
    p_lbls = ["Original Manifest\n(original_20000)", "Shared Multiclass+Binary\nPreview Policy", "Binary-Alternative\nPreview Policy"]
    p_vals = [orig_cnt, shared_rem, bin_rem]
    ax.bar(p_lbls, p_vals, color=["#6c757d", "#4c78a8", "#54a24b"])
    ax.set_ylim(max(0, min(p_vals) - max(10, int(orig_cnt * 0.01))), orig_cnt + max(5, int(orig_cnt * 0.002)))
    ax.set_title("08. Non-Executable Cleaning Policy Preview Comparison")
    ax.set_ylabel("Hypothetical Retained Samples")
    for i, v in enumerate(p_vals):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    _save(fig, "08_duplicate_policy_preview_comparison.png")

    return saved


def generate_phase45_resolution_suite(
    summary_dict: Dict[str, Any],
    class_reconciliation_rows: List[Dict[str, Any]],
    selection_rows: List[Dict[str, Any]],
    ambiguous_rows: List[Dict[str, Any]],
    out_dir: Path,
    dpi: int = 150,
    style: str = "seaborn-v0_8-whitegrid",
) -> List[str]:
    """Generate 8 publication-quality PNG figures for Phase 4.5 resolution decisions without DAL imports."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        plt.style.use(style)
    except OSError:
        plt.style.use("default")
    saved: List[str] = []

    def _save(fig: plt.Figure, fname: str) -> None:
        dest = out_dir / fname
        fig.tight_layout()
        fig.savefig(dest, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(dest))

    orig_total = int(summary_dict.get("original_samples", 0))
    elig_total = int(summary_dict.get("total_eligible_retained", 0))
    excl_total = int(summary_dict.get("total_excluded", 0))

    # 1. Original vs Eligible Retained vs Excluded
    fig, ax = plt.subplots(figsize=(7, 4.2))
    labels1 = ["Original Immutable\n(original_20000)", "Eligible Retained\n(Decision Manifest)", "Logically Excluded\n(Redundant + Conflict)"]
    vals1 = [orig_total, elig_total, excl_total]
    colors1 = ["#6c757d", "#2a9d8f", "#e76f51"]
    ax.bar(labels1, vals1, color=colors1)
    for i, v in enumerate(vals1):
        pct = (v / orig_total * 100.0) if orig_total else 0.0
        ax.text(i, v, f"{v:,}\n({pct:.2f}%)", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, max(vals1 + [1]) * 1.15)
    ax.set_title("01. Original vs Eligible Sample Count Reconciliation")
    ax.set_ylabel("Sample Count")
    _save(fig, "01_original_vs_eligible_sample_count.png")

    # 2. Resolution Outcome Breakdown
    unaff = int(summary_dict.get("unaffected_retained", 0))
    reps = int(summary_dict.get("same_class_representatives_retained", 0))
    redun = int(summary_dict.get("redundant_exact_copies_excluded", 0))
    mc_conf = int(summary_dict.get("multiclass_conflict_samples_quarantined", 0))
    bin_conf = int(summary_dict.get("binary_conflict_samples_quarantined", 0))
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    cat_labels = [
        "Unaffected\nRetained",
        "Same-Class\nRep. Retained",
        "Redundant Copies\nExcluded",
        "Multiclass Conflict\nQuarantined",
        "Binary Conflict\nQuarantined",
    ]
    cat_vals = [unaff, reps, redun, mc_conf, bin_conf]
    cat_cols = ["#4c78a8", "#54a24b", "#f58518", "#e45756", "#b279a2"]
    ax.bar(cat_labels, cat_vals, color=cat_cols)
    ax.set_yscale("symlog", linthresh=10)
    for i, v in enumerate(cat_vals):
        ax.text(i, max(v, 0.2), f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax.set_title("02. Phase 4.5 Sample Disposition Breakdown (SymLog Scale)")
    ax.set_ylabel("Sample Count")
    _save(fig, "02_resolution_outcome_breakdown.png")

    # 3. Exclusion Reason Distribution
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ex_labels = [
        "Redundant Exact Copy\n(EXCLUDE_REDUNDANT_EXACT_COPY)",
        "Multiclass Label Conflict\n(EXCLUDE_MULTICLASS_LABEL_CONFLICT)",
        "Binary Label Conflict\n(EXCLUDE_BINARY_LABEL_CONFLICT)",
    ]
    ex_vals = [redun, mc_conf, bin_conf]
    ax.barh(ex_labels[::-1], ex_vals[::-1], color=["#b279a2", "#e45756", "#f58518"])
    for idx, val in enumerate(ex_vals[::-1]):
        ax.text(val + max(ex_vals + [1]) * 0.02, idx, f"{val:,}", va="center", fontsize=9)
    ax.set_xlim(0, max(ex_vals + [1]) * 1.18)
    ax.set_title("03. Logical Exclusion Counts by Policy Reason Code")
    ax.set_xlabel("Excluded Sample Count")
    _save(fig, "03_exclusion_reason_distribution.png")

    # 4. Same-Class Representative Selection Map
    if selection_rows:
        ordered_sel = sorted(selection_rows, key=lambda r: int(r["representative_image_id"]))
        fig, ax = plt.subplots(figsize=(8.8, max(3.6, len(ordered_sel) * 0.34)))
        y_pos = np.arange(len(ordered_sel))
        for idx, srow in enumerate(ordered_sel):
            rep_num = int(srow["representative_image_id"])
            excl_nums = [int(x) for x in srow.get("excluded_image_ids", [])]
            for ex_num in excl_nums:
                ax.plot([rep_num, ex_num], [idx, idx], color="#adb5bd", linewidth=1.5, zorder=1)
                ax.scatter([ex_num], [idx], color="#f58518", s=45, zorder=2, label="Excluded Copy" if idx == 0 else "")
            ax.scatter([rep_num], [idx], color="#2a9d8f", s=55, zorder=3, label="Retained Lowest ID" if idx == 0 else "")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{r['original_class_name']} ({r['unified_group_id'][:10]})" for r in ordered_sel], fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlabel("Original Numeric Image ID")
        ax.set_title("04. Category A Representative Retention vs Excluded Copy IDs")
        handles, lbls = ax.get_legend_handles_labels()
        if handles:
            by_lbl = dict(zip(lbls, handles))
            ax.legend(by_lbl.values(), by_lbl.keys(), loc="lower right", fontsize=8)
        _save(fig, "04_same_class_representative_selection_map.png")
    else:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No Category A Same-Class Duplicate Groups", ha="center", va="center")
        ax.axis("off")
        _save(fig, "04_same_class_representative_selection_map.png")

    # 5. Quarantined Conflict Groups Overview
    if ambiguous_rows:
        groups_seen: Dict[str, List[Dict[str, Any]]] = {}
        for row in ambiguous_rows:
            groups_seen.setdefault(str(row["duplicate_group_id"]), []).append(row)
        g_ids = sorted(groups_seen.keys())
        fig, ax = plt.subplots(figsize=(8.6, max(3.5, len(g_ids) * 0.55)))
        ax.axis("off")
        table_rows = []
        for gid in g_ids:
            mems = sorted(groups_seen[gid], key=lambda r: int(r["original_image_id"]))
            ids_str = " vs ".join(str(m["original_image_id"]) for m in mems)
            cls_str = " vs ".join(str(m["original_class_name"]) for m in mems)
            ctype = mems[0]["conflict_type"]
            status = mems[0]["semantic_resolution_status"]
            table_rows.append([gid, ids_str, cls_str, ctype, f"Quarantined ({len(mems)}): {status}"])
        tbl = ax.table(
            cellText=table_rows,
            colLabels=["Group ID", "Image IDs", "Conflicting Original Classes", "Conflict Type", "Quarantine Status"],
            loc="center",
            cellLoc="left",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.5)
        tbl.scale(1.0, 1.45)
        ax.set_title("05. Quarantined Cross-Class / Cross-Binary Ambiguous Groups", pad=12)
        _save(fig, "05_quarantined_conflict_groups_overview.png")
    else:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "Zero Conflicting-Label Groups Quarantined", ha="center", va="center")
        ax.axis("off")
        _save(fig, "05_quarantined_conflict_groups_overview.png")

    # 6. Class Distribution Before vs After
    cls_rows_sorted = sorted(class_reconciliation_rows, key=lambda r: int(r["class_id"]))
    c_names = [str(r["original_class_name"]) for r in cls_rows_sorted]
    c_orig = [int(r["original_count"]) for r in cls_rows_sorted]
    c_elig = [int(r["eligible_count"]) for r in cls_rows_sorted]
    x = np.arange(len(c_names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x - w / 2, c_orig, width=w, label="Original (original_20000)", color="#6c757d")
    ax.bar(x + w / 2, c_elig, width=w, label="Eligible Retained (clean)", color="#2a9d8f")
    ax.set_xticks(x)
    ax.set_xticklabels(c_names, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Sample Count")
    ax.set_title("06. 12-Class Distribution: Original vs Eligible Retained")
    ax.legend(fontsize=8.5)
    _save(fig, "06_class_distribution_before_after.png")

    # 7. Class Exclusion Impact
    c_same_ex = [int(r["same_class_excluded"]) for r in cls_rows_sorted]
    c_conf_ex = [int(r["conflict_excluded"]) for r in cls_rows_sorted]
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    y = np.arange(len(c_names))
    ax.barh(y, c_same_ex, color="#f58518", label="Same-Class Redundant Copies Excluded")
    ax.barh(y, c_conf_ex, left=c_same_ex, color="#e45756", label="Conflicting Labels Quarantined")
    ax.set_yticks(y)
    ax.set_yticklabels(c_names, fontsize=8.5)
    ax.invert_yaxis()
    max_ex = max([a + b for a, b in zip(c_same_ex, c_conf_ex)] + [1])
    for idx, (s_v, c_v, r_pct) in enumerate(zip(c_same_ex, c_conf_ex, [float(r["retention_percentage"]) for r in cls_rows_sorted])):
        tot = s_v + c_v
        ax.text(tot + max_ex * 0.02, idx, f"-{tot} ({r_pct:.2f}% kept)", va="center", fontsize=8)
    ax.set_xlim(0, max_ex * 1.35)
    ax.set_xlabel("Excluded Samples per Class")
    ax.set_title("07. Per-Class Exact Duplicate Exclusion Breakdown")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, "07_class_exclusion_impact.png")

    # 8. Binary Distribution Before vs After
    orig_bin = summary_dict.get("original_binary_distribution", {})
    elig_bin = summary_dict.get("eligible_binary_distribution", {})
    b_labels = ["Normal (0)", "Anomaly (1)"]
    b_orig = [int(orig_bin.get("Normal", 0)), int(orig_bin.get("Anomaly", 0))]
    b_elig = [int(elig_bin.get("Normal", 0)), int(elig_bin.get("Anomaly", 0))]
    xb = np.arange(2)
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.bar(xb - 0.18, b_orig, width=0.35, color="#6c757d", label="Original Manifest")
    ax.bar(xb + 0.18, b_elig, width=0.35, color="#4c78a8", label="Eligible Retained")
    for idx in range(2):
        ax.text(xb[idx] - 0.18, b_orig[idx], f"{b_orig[idx]:,}", ha="center", va="bottom", fontsize=8.5)
        ax.text(xb[idx] + 0.18, b_elig[idx], f"{b_elig[idx]:,}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xb)
    ax.set_xticklabels(b_labels)
    ax.set_ylim(0, max(b_orig + b_elig + [1]) * 1.15)
    ax.set_ylabel("Sample Count")
    ax.set_title("08. Binary Task Distribution: Original vs Eligible Retained")
    ax.legend(fontsize=8.5)
    _save(fig, "08_binary_distribution_before_after.png")

    return saved


def generate_phase46_near_duplicate_suite(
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
    """Generate 18 decoupled Phase 4.6 diagnostic near-duplicate & grouping figures."""
    import networkx as nx

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_root = Path(extracted_root).resolve()
    try:
        plt.style.use(style)
    except OSError:
        plt.style.use("default")
    saved: List[str] = []

    def _save(fig: plt.Figure, fname: str) -> None:
        dest = out_dir / fname
        fig.tight_layout()
        fig.savefig(dest, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(dest))

    elig_rows = [r for r in verification_rows if bool(r.get("both_eligible", False))]
    orig_rows = verification_rows

    # 1. RMSE threshold vs candidate pair count
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    orig_cnts = [sum(1 for r in orig_rows if float(r["rmse"]) <= t) for t in rmse_thresholds]
    elig_cnts = [sum(1 for r in elig_rows if float(r["rmse"]) <= t) for t in rmse_thresholds]
    ax.plot(rmse_thresholds, orig_cnts, marker="o", linewidth=2, color="#6c757d", label="Original Pop (20,000, non-exact)")
    ax.plot(rmse_thresholds, elig_cnts, marker="s", linewidth=2, color="#2a9d8f", label="Eligible Pop (19,972)")
    ax.set_yscale("symlog", linthresh=5)
    for t, eo in zip(rmse_thresholds, elig_cnts):
        ax.annotate(f"{eo:,}", (t, eo), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5)
    ax.set_title("01. Exhaustive Non-Exact Candidate Pairs vs RMSE Threshold")
    ax.set_xlabel("Pixel RMSE Threshold (uint8 0-255 scale)")
    ax.set_ylabel("Cumulative Pair Count (SymLog)")
    ax.legend(fontsize=8)
    _save(fig, "01_rmse_threshold_vs_candidate_pairs.png")

    # 2. SSIM distribution
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ssims = [float(r["ssim"]) for r in elig_rows]
    if ssims:
        ax.hist(ssims, bins=min(40, max(10, len(ssims) // 25)), color="#4c78a8", edgecolor="white")
        ax.axvline(0.98, color="#e45756", linestyle="--", linewidth=1.5, label="Tier 1 Gate (SSIM >= 0.98)")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No Eligible Candidate Pairs", ha="center", va="center")
    ax.set_title("02. SSIM Distribution Across Eligible Candidate Pairs (RMSE <= 5.0)")
    ax.set_xlabel("SSIM (win_size=7, data_range=255)")
    ax.set_ylabel("Pair Count")
    _save(fig, "02_ssim_distribution.png")

    # 3. RMSE vs SSIM scatter
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    tier_palette = {
        "TIER_1_HIGH_CONFIDENCE_NEAR_IDENTITY": ("#2a9d8f", "Tier 1: High-Confidence"),
        "TIER_2_PROBABLE_SIMILARITY": ("#f58518", "Tier 2: Probable"),
        "TIER_3_AMBIGUOUS_SIMILARITY": ("#8c8c8c", "Tier 3: Ambiguous"),
    }
    if elig_rows:
        for tkey, (col, lbl) in tier_palette.items():
            pts = [r for r in elig_rows if r["similarity_tier"] == tkey]
            if pts:
                ax.scatter(
                    [float(p["rmse"]) for p in pts],
                    [float(p["ssim"]) for p in pts],
                    s=14 if "TIER_3" in tkey else 28,
                    alpha=0.45 if "TIER_3" in tkey else 0.85,
                    color=col,
                    label=f"{lbl} ({len(pts)})",
                )
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No Eligible Candidate Pairs", ha="center", va="center")
    ax.set_title("03. Pixel RMSE vs SSIM Multi-Signal Stratification")
    ax.set_xlabel("Pixel RMSE")
    ax.set_ylabel("SSIM")
    _save(fig, "03_rmse_vs_ssim_scatter.png")

    # 4. RMSE vs perceptual hash distance
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    if elig_rows:
        for tkey, (col, lbl) in tier_palette.items():
            pts = [r for r in elig_rows if r["similarity_tier"] == tkey]
            if pts:
                ax.scatter(
                    [float(p["rmse"]) for p in pts],
                    [int(p["min_hamming"]) for p in pts],
                    s=14 if "TIER_3" in tkey else 28,
                    alpha=0.45 if "TIER_3" in tkey else 0.85,
                    color=col,
                    label=f"{lbl} ({len(pts)})",
                )
        ax.axhline(2, color="#e45756", linestyle="--", linewidth=1.2, label="min_hash <= 2 Gate")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No Eligible Candidate Pairs", ha="center", va="center")
    ax.set_title("04. Pixel RMSE vs Minimum 64-Bit Perceptual Hash Distance")
    ax.set_xlabel("Pixel RMSE")
    ax.set_ylabel("min(aHash, dHash, pHash) Hamming Distance")
    _save(fig, "04_rmse_vs_perceptual_hash_distance.png")

    # 5. Same-class vs cross-class similarity
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    sc_cnt = sum(1 for r in elig_rows if r["label_relationship"] == "SAME_MULTICLASS")
    cc_bin_cnt = sum(1 for r in elig_rows if r["label_relationship"] == "CROSS_CLASS_SAME_BINARY")
    cb_cnt = sum(1 for r in elig_rows if r["label_relationship"] == "CROSS_BINARY")
    cats5 = ["Same Multiclass\nLabel", "Cross-Class\nSame Binary", "Cross-Binary\n(Normal vs Anomaly)"]
    vals5 = [sc_cnt, cc_bin_cnt, cb_cnt]
    ax.bar(cats5, vals5, color=["#4c78a8", "#f58518", "#e45756"])
    ax.set_yscale("symlog", linthresh=5)
    for i, v in enumerate(vals5):
        ax.text(i, max(v, 0.2), f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax.set_title("05. Label Relationships Across Eligible Candidate Pairs")
    ax.set_ylabel("Pair Count (SymLog)")
    _save(fig, "05_same_class_vs_cross_class_similarity.png")

    # 6. Cross-binary similarity distribution
    cb_rows = [r for r in elig_rows if bool(r["is_cross_binary"])]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    if cb_rows:
        ax.scatter(
            [float(r["rmse"]) for r in cb_rows],
            [int(r["min_hamming"]) for r in cb_rows],
            c=["#e45756" if "TIER_1" in r["similarity_tier"] else "#6c757d" for r in cb_rows],
            s=30,
            alpha=0.8,
        )
        ax.axvline(2.0, color="#2a9d8f", linestyle="--", linewidth=1.2, label="RMSE = 2.0")
        ax.axhline(2, color="#f58518", linestyle="--", linewidth=1.2, label="min_hash = 2")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No Cross-Binary Candidate Pairs Found", ha="center", va="center")
    ax.set_title(f"06. Cross-Binary (Normal vs Anomaly) Candidate Pairs (N={len(cb_rows)})")
    ax.set_xlabel("Pixel RMSE")
    ax.set_ylabel("min(aHash, dHash, pHash) Hamming Distance")
    _save(fig, "06_cross_binary_similarity_distribution.png")

    def _pair_gallery(sub_rows: List[Dict[str, Any]], title: str, fname: str, limit: int = 6) -> None:
        chosen = sub_rows[:limit]
        if not chosen:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.text(0.5, 0.5, f"No pairs in category:\n{title}", ha="center", va="center")
            ax.axis("off")
            _save(fig, fname)
            return
        fig, axes = plt.subplots(len(chosen), 3, figsize=(7.6, max(2.8, len(chosen) * 2.15)), squeeze=False)
        for r_idx, row in enumerate(chosen):
            arr_a = _load_gray_uint8(ext_root / str(row["filepath_a"]))
            arr_b = _load_gray_uint8(ext_root / str(row["filepath_b"]))
            abs_diff = np.abs(arr_a.astype(np.int16) - arr_b.astype(np.int16))

            ax0, ax1, ax2 = axes[r_idx, 0], axes[r_idx, 1], axes[r_idx, 2]
            ax0.imshow(arr_a, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax0.set_title(f"ID {row['image_id_a']}\n{row['class_name_a']} (b={row['binary_label_a']})", fontsize=7.5)
            ax1.imshow(arr_b, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax1.set_title(f"ID {row['image_id_b']}\n{row['class_name_b']} (b={row['binary_label_b']})", fontsize=7.5)
            im2 = ax2.imshow(abs_diff, cmap="inferno", vmin=0, vmax=max(5, int(np.max(abs_diff))), interpolation="nearest")
            ax2.set_title(
                f"|Diff| RMSE={float(row['rmse']):.3f}\nSSIM={float(row['ssim']):.4f} h={row['min_hamming']}",
                fontsize=7.3,
            )
            for ax_i in (ax0, ax1, ax2):
                ax_i.set_xticks([])
                ax_i.set_yticks([])
        fig.suptitle(f"{title}\n[Nearest-neighbor enlargement only; |Diff| highlighted right]", fontsize=9.2)
        _save(fig, fname)

    # 7. High-confidence near-duplicate examples
    t1_elig = [r for r in elig_rows if r["similarity_tier"] == "TIER_1_HIGH_CONFIDENCE_NEAR_IDENTITY"]
    _pair_gallery(t1_elig, "07. Tier 1 High-Confidence Near-Duplicate Examples", "07_high_confidence_near_duplicate_examples.png")

    # 8. Ambiguous similarity examples
    t3_elig = [r for r in elig_rows if r["similarity_tier"] == "TIER_3_AMBIGUOUS_SIMILARITY"]
    _pair_gallery(t3_elig, "08. Tier 3 Ambiguous Low-Contrast Similarity Examples", "08_ambiguous_similarity_examples.png")

    # 9. Cross-class similarity examples
    cc_elig = [r for r in elig_rows if bool(r["is_cross_class"])]
    _pair_gallery(cc_elig, "09. Cross-Class Near-Duplicate Examples (Original Labels Preserved)", "09_cross_class_similarity_examples.png")

    # 10. All high-confidence Normal vs Anomaly candidates
    t1_cb = [r for r in cb_rows if r["similarity_tier"] in {"TIER_1_HIGH_CONFIDENCE_NEAR_IDENTITY", "TIER_2_PROBABLE_SIMILARITY"}]
    _pair_gallery(t1_cb if t1_cb else cb_rows, "10. High-Confidence Normal vs Anomaly Conflict Candidates", "10_high_confidence_normal_vs_anomaly_candidates.png", limit=10)

    # 11. Similarity group size distribution
    non_sing_grps = [g for g in group_rows if not bool(g["is_singleton"])]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    if non_sing_grps:
        size_counts: Dict[int, int] = {}
        for g in non_sing_grps:
            sz = int(g["member_count"])
            size_counts[sz] = size_counts.get(sz, 0) + 1
        szs = sorted(size_counts.keys())
        ax.bar([str(s) for s in szs], [size_counts[s] for s in szs], color="#2a9d8f")
        for idx, s in enumerate(szs):
            ax.text(idx, size_counts[s], str(size_counts[s]), ha="center", va="bottom", fontsize=8.5)
        ax.set_xlabel("Non-Singleton Connected-Component Size")
        ax.set_ylabel("Component Count")
    else:
        ax.text(0.5, 0.5, "All Eligible Samples Assigned to Singleton Groups", ha="center", va="center")
    ax.set_title("11. Primary Policy Non-Singleton Similarity Group Size Distribution")
    _save(fig, "11_similarity_group_size_distribution.png")

    # 12. Largest similarity group visualization
    fig_done = False
    if non_sing_grps:
        largest_g = max(non_sing_grps, key=lambda g: (int(g["member_count"]), -int(g["original_image_ids"][0])))
        show_n = min(12, len(largest_g["original_image_ids"]))
        cols = min(4, show_n)
        rows_n = (show_n + cols - 1) // cols
        fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 2.1, rows_n * 2.4), squeeze=False)
        for idx in range(rows_n * cols):
            ax = axes[idx // cols, idx % cols]
            if idx < show_n:
                arr = _load_gray_uint8(ext_root / str(largest_g["filepaths"][idx]))
                ax.imshow(arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                ax.set_title(
                    f"ID {largest_g['original_image_ids'][idx]}\n{largest_g['original_class_labels'][idx]}",
                    fontsize=7.5,
                )
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(
            f"12. Largest Primary Component {largest_g['similarity_group_id']} "
            f"(size={largest_g['member_count']}, density={largest_g['graph_density']})",
            fontsize=9.2,
        )
        _save(fig, "12_largest_similarity_group_visualization.png")
        fig_done = True
    if not fig_done:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No Multi-Member Groups Under Current Policy", ha="center", va="center")
        ax.axis("off")
        _save(fig, "12_largest_similarity_group_visualization.png")

    # 13. Connected-component chaining examples
    chain_cands = [r for r in chaining_rows if int(r["member_count"]) >= 3]
    fig, ax = plt.subplots(figsize=(8.6, max(3.6, min(12, len(chain_cands)) * 0.45 + 1.5)))
    ax.axis("off")
    if chain_cands:
        top_c = chain_cands[:10]
        tbl_rows = [
            [
                str(r["similarity_group_id"]),
                str(r["member_count"]),
                f"{r['accepted_edge_count']}/{r['complete_graph_edges']}",
                f"{float(r['graph_density']):.3f}",
                str(r["graph_diameter"]),
                str(r["bridge_edge_count"]),
                str(r["chaining_risk_level"]),
                str(r["class_composition"])[:42],
            ]
            for r in top_c
        ]
        tbl = ax.table(
            cellText=tbl_rows,
            colLabels=["Group ID", "Size", "Edges/Clique", "Density", "Diam", "Bridges", "Chaining Risk", "Classes"],
            loc="center",
            cellLoc="left",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.2)
        tbl.scale(1.0, 1.35)
    else:
        ax.text(0.5, 0.5, "No Components >= 3 Members (Zero Transitive Chaining)", ha="center", va="center")
    ax.set_title("13. Connected-Component Chaining & Graph Topology Audit", pad=12)
    _save(fig, "13_connected_component_chaining_examples.png")

    # 14. Grouping policy comparison
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    if policy_comparison_rows:
        pnames = [str(r["policy_name"]) for r in policy_comparison_rows]
        edges_v = [int(r["accepted_edge_count"]) for r in policy_comparison_rows]
        max_sz_v = [int(r["largest_group_size"]) for r in policy_comparison_rows]
        x14 = np.arange(len(pnames))
        ax.bar(x14 - 0.18, edges_v, width=0.35, color="#4c78a8", label="Accepted Similarity Edges")
        ax.bar(x14 + 0.18, max_sz_v, width=0.35, color="#e45756", label="Largest Group Size")
        ax.set_yscale("symlog", linthresh=5)
        ax.set_xticks(x14)
        ax.set_xticklabels(pnames, rotation=22, ha="right", fontsize=8)
        for i, (ev, mv) in enumerate(zip(edges_v, max_sz_v)):
            ax.text(x14[i] - 0.18, max(ev, 0.3), f"{ev:,}", ha="center", va="bottom", fontsize=7.2)
            ax.text(x14[i] + 0.18, max(mv, 0.3), f"{mv:,}", ha="center", va="bottom", fontsize=7.2)
        ax.legend(fontsize=8)
    ax.set_title("14. Grouping Policy Comparison: Accepted Edges vs Largest Component Size (SymLog)")
    ax.set_ylabel("Count (SymLog)")
    _save(fig, "14_grouping_policy_comparison.png")

    # 15. Minority-class grouping impact
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    if minority_rows:
        m_sorted = sorted(minority_rows, key=lambda r: int(r["class_id"]))
        cnames15 = [str(r["original_class_name"]) for r in m_sorted]
        red_pcts = [float(r["effective_independent_group_reduction_pct"]) for r in m_sorted]
        cols15 = ["#e45756" if bool(r["is_priority_minority"]) else "#4c78a8" for r in m_sorted]
        ax.barh(cnames15[::-1], red_pcts[::-1], color=cols15[::-1])
        for idx, (rp, rrow) in enumerate(zip(red_pcts[::-1], m_sorted[::-1])):
            ax.text(
                rp + max(red_pcts + [1.0]) * 0.02,
                idx,
                f"{rp:.2f}% ({rrow['distinct_similarity_groups']}/{rrow['eligible_sample_count']} grps)",
                va="center",
                fontsize=7.5,
            )
        ax.set_xlim(0, max(red_pcts + [1.0]) * 1.45)
    ax.set_title("15. Per-Class Reduction in Effectively Independent Split Groups (Red = Priority Minorities)")
    ax.set_xlabel("Group Count Reduction Relative to Eligible Sample Count (%)")
    _save(fig, "15_minority_class_grouping_impact.png")

    # 16. Original vs Eligible population comparison across sensitivity thresholds
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    orig_s = [r for r in sensitivity_rows if r["policy_family"] == "1_RMSE_Only_Sweep_OriginalPop"]
    elig_s = [r for r in sensitivity_rows if r["policy_family"] == "1_RMSE_Only_Sweep"]
    if orig_s and elig_s:
        t_lbls = [str(r["rule_description"]).replace("RMSE <= ", "") for r in elig_s]
        x16 = np.arange(len(t_lbls))
        ax.bar(x16 - 0.18, [int(r["accepted_edge_count"]) for r in orig_s], width=0.35, color="#6c757d", label="Original (20,000, non-exact)")
        ax.bar(x16 + 0.18, [int(r["accepted_edge_count"]) for r in elig_s], width=0.35, color="#2a9d8f", label="Eligible (19,972)")
        ax.set_yscale("symlog", linthresh=5)
        ax.set_xticks(x16)
        ax.set_xticklabels([f"RMSE<={tl}" for tl in t_lbls], rotation=20, ha="right", fontsize=8)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "Sensitivity Comparison Unavailable", ha="center", va="center")
    ax.set_title("16. Original vs Eligible Population Candidate Edge Counts Across RMSE Thresholds")
    ax.set_ylabel("Accepted Pair Count (SymLog)")
    _save(fig, "16_original_vs_eligible_population_comparison.png")

    # 17. Example absolute pixel-difference maps (Top 4 tightest Tier 1/candidate pairs)
    _pair_gallery(
        elig_rows,
        "17. Pixel-Wise Absolute Difference Maps (Top Eligible Near-Duplicates)",
        "17_example_absolute_pixel_difference_maps.png",
        limit=4,
    )

    # 18. Similarity graph visualization for representative non-singleton components
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    if edge_rows and non_sing_grps:
        g_nx = nx.Graph()
        rep_grps = non_sing_grps[:8]
        keep_imgs = {iid for g in rep_grps for iid in g["original_image_ids"]}
        for g in rep_grps:
            for iid, cname in zip(g["original_image_ids"], g["original_class_labels"]):
                g_nx.add_node(iid, cls_name=cname)
        for erow in edge_rows:
            if str(erow["image_id_a"]) in keep_imgs and str(erow["image_id_b"]) in keep_imgs:
                g_nx.add_edge(str(erow["image_id_a"]), str(erow["image_id_b"]), cross=bool(erow["is_cross_class"]))
        pos = nx.spring_layout(g_nx, seed=42, k=0.6)
        node_cols = [
            "#e45756" if g_nx.nodes[n]["cls_name"] == "No-Anomaly" else "#4c78a8"
            for n in g_nx.nodes
        ]
        edge_cols = ["#e45756" if g_nx.edges[u, v]["cross"] else "#555555" for u, v in g_nx.edges]
        nx.draw_networkx(
            g_nx,
            pos=pos,
            ax=ax,
            node_color=node_cols,
            edge_color=edge_cols,
            node_size=340,
            font_size=7,
            width=1.5,
        )
        ax.set_title("18. Similarity Graph of Top Representative Components (Blue=Anomaly, RedNode=Normal, RedEdge=Cross-Class)")
    else:
        ax.text(0.5, 0.5, "No Multi-Member Graph Edges to Render", ha="center", va="center")
        ax.set_title("18. Representative Similarity Graph Components")
    ax.axis("off")
    _save(fig, "18_similarity_graph_representative_components.png")

    return saved


def generate_phase48_splitting_suite(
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
    """Generate 10 decoupled Phase 4.8 dataset splitting & CV diagnostic figures."""
    import numpy as np

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        plt.style.use(style)
    except OSError:
        plt.style.use("default")
    saved: List[str] = []

    def _save(fig: plt.Figure, fname: str) -> None:
        dest = out_dir / fname
        fig.tight_layout()
        fig.savefig(dest, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(dest))

    parts = ["train", "validation", "test"]
    part_colors = {"train": "#2a9d8f", "validation": "#e9c46a", "test": "#e76f51"}

    # 1. Partition sample counts actual vs target
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    x = np.arange(len(parts))
    w = 0.35
    actual_vals = [int(partition_counts.get(p, 0)) for p in parts]
    target_vals = [int(targets.get(p, 0)) for p in parts]
    b1 = ax.bar(x - w / 2, actual_vals, width=w, color="#2a9d8f", label="Actual")
    b2 = ax.bar(x + w / 2, target_vals, width=w, color="#6c757d", alpha=0.8, label="Exact 70/15/15 Target")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.annotate(f"{int(h):,}", (rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([p.title() for p in parts])
    ax.set_ylabel("Sample Count")
    ax.set_title("01. Outer Partition Sample Counts (Actual vs Exact 70/15/15 Target)")
    ax.legend(fontsize=8)
    _save(fig, "01_partition_sample_counts_actual_vs_target.png")

    # 2. Multiclass counts per partition
    sorted_cls = sorted(class_rows, key=lambda r: int(r["class_id"]))
    cls_names = [str(r["original_class_name"]) for r in sorted_cls]
    xc = np.arange(len(cls_names))
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    cw = 0.27
    ax.bar(xc - cw, [int(r["train_actual"]) for r in sorted_cls], width=cw, color=part_colors["train"], label="Train")
    ax.bar(xc, [int(r["validation_actual"]) for r in sorted_cls], width=cw, color=part_colors["validation"], label="Validation")
    ax.bar(xc + cw, [int(r["test_actual"]) for r in sorted_cls], width=cw, color=part_colors["test"], label="Test")
    ax.set_yscale("symlog", linthresh=25)
    ax.set_xticks(xc)
    ax.set_xticklabels(cls_names, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Sample Count (SymLog)")
    ax.set_title("02. 12-Class Sample Counts Across Train, Validation, and Test Partitions")
    ax.legend(fontsize=8)
    _save(fig, "02_multiclass_counts_per_partition.png")

    # 3. Multiclass proportions per partition (%)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    train_pcts = [100.0 * int(r["train_actual"]) / max(1, int(r["total"])) for r in sorted_cls]
    val_pcts = [100.0 * int(r["validation_actual"]) / max(1, int(r["total"])) for r in sorted_cls]
    test_pcts = [100.0 * int(r["test_actual"]) / max(1, int(r["total"])) for r in sorted_cls]
    ax.bar(xc, train_pcts, color=part_colors["train"], label="Train (~70%)")
    ax.bar(xc, val_pcts, bottom=train_pcts, color=part_colors["validation"], label="Validation (~15%)")
    bottom_t = [a + b for a, b in zip(train_pcts, val_pcts)]
    ax.bar(xc, test_pcts, bottom=bottom_t, color=part_colors["test"], label="Test (~15%)")
    ax.axhline(70.0, color="#1d3557", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axhline(85.0, color="#1d3557", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xticks(xc)
    ax.set_xticklabels(cls_names, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Class Split Share (%)")
    ax.set_ylim(0, 102)
    ax.set_title("03. Per-Class Split Proportions (Leakage-Aware Group Stratification)")
    ax.legend(fontsize=8, loc="upper right")
    _save(fig, "03_multiclass_proportions_per_partition.png")

    # 4. Binary class balance per partition
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    xb = np.arange(len(binary_rows)) if binary_rows else np.arange(2)
    if binary_rows:
        bn = [str(r["binary_class_name"]) for r in binary_rows]
        ax.bar(xb - 0.25, [float(r["train_pct"]) for r in binary_rows], width=0.25, color=part_colors["train"], label="Train")
        ax.bar(xb, [float(r["validation_pct"]) for r in binary_rows], width=0.25, color=part_colors["validation"], label="Validation")
        ax.bar(xb + 0.25, [float(r["test_pct"]) for r in binary_rows], width=0.25, color=part_colors["test"], label="Test")
        ax.set_xticks(xb)
        ax.set_xticklabels(bn)
        ax.axhline(50.0, color="#6c757d", linestyle="--", linewidth=1.0)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No Binary Rows Available", ha="center", va="center")
    ax.set_ylabel("Within-Partition Share (%)")
    ax.set_ylim(0, 62)
    ax.set_title("04. Binary Fault vs Normal Balance Across Partitions")
    _save(fig, "04_binary_class_balance_per_partition.png")

    # 5. Stratification deviation by class
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    devs = [float(r["max_proportion_deviation"]) * 100.0 for r in sorted_cls]
    colors_dev = ["#2a9d8f" if d <= 1.5 else "#e76f51" for d in devs]
    bars = ax.bar(xc, devs, color=colors_dev)
    ax.axhline(1.5, color="#e63946", linestyle="--", linewidth=1.5, label="Protocol Tolerance (1.50%)")
    for rect, d in zip(bars, devs):
        ax.annotate(f"{d:.2f}%", (rect.get_x() + rect.get_width() / 2, d), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(cls_names, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Max Proportion Deviation (%)")
    ax.set_title("05. Per-Class Max Proportion Deviation vs Exact Target Ratio")
    ax.legend(fontsize=8)
    _save(fig, "05_stratification_deviation_by_class.png")

    # 6. Group distribution and multi-member group placement
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    if group_rows:
        gmap = {str(r["partition"]): r for r in group_rows}
        xg = np.arange(len(parts))
        multi_vals = [int(gmap.get(p, {}).get("multi_member_groups", 0)) for p in parts]
        mixed_vals = [int(gmap.get(p, {}).get("mixed_class_groups", 0)) for p in parts]
        b1 = ax.bar(xg - 0.18, multi_vals, width=0.36, color="#457b9d", label="Multi-Member Groups")
        b2 = ax.bar(xg + 0.18, mixed_vals, width=0.36, color="#f4a261", label="Mixed-Label Groups")
        for rect in list(b1) + list(b2):
            h = rect.get_height()
            ax.annotate(f"{int(h)}", (rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(xg)
        ax.set_xticklabels([f"{p.title()}\n(Total: {int(gmap.get(p, {}).get('total_groups', 0)):,})" for p in parts])
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No Group Rows Available", ha="center", va="center")
    ax.set_ylabel("Group Count")
    ax.set_title("06. Atomic Similarity Group & Mixed-Label Group Assignment")
    _save(fig, "06_group_distribution_and_multimember_summary.png")

    # 7. Cross-validation fold sample sizes
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    fold_ids = sorted({str(r["cv_fold_id"]) for r in cv_dist_rows})
    if fold_ids:
        fold_totals: Dict[str, Tuple[int, int]] = {}
        for fid in fold_ids:
            sub = [r for r in cv_dist_rows if str(r["cv_fold_id"]) == fid]
            fold_totals[fid] = (int(sub[0]["fold_train_total"]), int(sub[0]["fold_val_total"]))
        xf = np.arange(len(fold_ids))
        tr_vals = [fold_totals[f][0] for f in fold_ids]
        va_vals = [fold_totals[f][1] for f in fold_ids]
        ax.bar(xf - 0.18, tr_vals, width=0.36, color="#2a9d8f", label="Fold Train")
        ax.bar(xf + 0.18, va_vals, width=0.36, color="#e9c46a", label="Fold Validation")
        for i, (trv, vav) in enumerate(zip(tr_vals, va_vals)):
            ax.annotate(f"{trv:,}", (xf[i] - 0.18, trv), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)
            ax.annotate(f"{vav:,}", (xf[i] + 0.18, vav), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)
        ax.set_xticks(xf)
        ax.set_xticklabels(fold_ids)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No CV Fold Rows Available", ha="center", va="center")
    ax.set_ylabel("Samples (Train Pool Only)")
    ax.set_title("07. 5-Fold Train-Only StratifiedGroupKFold Sample Counts")
    _save(fig, "07_cross_validation_fold_sample_sizes.png")

    # 8. Cross-validation validation class counts heatmap
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    if fold_ids and sorted_cls:
        mat = np.zeros((len(fold_ids), len(sorted_cls)), dtype=float)
        lookup = {(str(r["cv_fold_id"]), int(r["class_id"])): int(r["fold_val_class_count"]) for r in cv_dist_rows}
        for fi, fid in enumerate(fold_ids):
            for ci, cr in enumerate(sorted_cls):
                mat[fi, ci] = float(lookup.get((fid, int(cr["class_id"])), 0))
        im = ax.imshow(np.log1p(mat), aspect="auto", cmap="YlGnBu")
        for fi in range(len(fold_ids)):
            for ci in range(len(sorted_cls)):
                val = int(mat[fi, ci])
                ax.text(ci, fi, f"{val}", ha="center", va="center", fontsize=7.5, color="white" if np.log1p(val) > 4.5 else "black")
        ax.set_yticks(np.arange(len(fold_ids)))
        ax.set_yticklabels(fold_ids)
        ax.set_xticks(np.arange(len(sorted_cls)))
        ax.set_xticklabels(cls_names, rotation=32, ha="right", fontsize=8)
        fig.colorbar(im, ax=ax, label="log(1 + Fold Validation Count)")
    else:
        ax.text(0.5, 0.5, "No CV Matrix Data Available", ha="center", va="center")
    ax.set_title("08. Per-Fold Validation Class Counts Inside 5-Fold Train CV")
    _save(fig, "08_cross_validation_fold_class_counts.png")

    # 9. Residual near-duplicate cross-partition diagnostics
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    if residual_rows:
        xr = np.arange(len(residual_rows))
        policies = [str(r["diagnostic_policy"]).replace("_", "\n") for r in residual_rows]
        same_vals = [int(r["same_partition_pairs"]) for r in residual_rows]
        cross_vals = [int(r["cross_partition_pairs"]) for r in residual_rows]
        ax.bar(xr - 0.18, same_vals, width=0.36, color="#2a9d8f", label="Same-Partition Pairs")
        ax.bar(xr + 0.18, cross_vals, width=0.36, color="#e76f51", label="Cross-Partition Pairs (Diagnostic)")
        for i, (sv, cv) in enumerate(zip(same_vals, cross_vals)):
            ax.annotate(f"{sv}", (xr[i] - 0.18, sv), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
            ax.annotate(f"{cv}", (xr[i] + 0.18, cv), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(xr)
        ax.set_xticklabels(policies, fontsize=7.5)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No Residual Diagnostic Rows", ha="center", va="center")
    ax.set_ylabel("Pair Count")
    ax.set_title("09. Residual Similarity Policy Diagnostics Across Final Split")
    _save(fig, "09_residual_near_duplicate_cross_partition_diagnostics.png")

    # 10. Partition and CV leakage-isolation overview
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    ax.axis("off")
    total_elig = sum(int(partition_counts.get(p, 0)) for p in parts)
    tr_c = int(partition_counts.get("train", 0))
    va_c = int(partition_counts.get("validation", 0))
    te_c = int(partition_counts.get("test", 0))
    blocks = [
        (0.05, 0.55, 0.22, 0.28, "#457b9d", f"clean_19972\n{total_elig:,} samples"),
        (0.35, 0.68, 0.23, 0.22, "#2a9d8f", f"Train Pool\n{tr_c:,} ({100.0*tr_c/max(1,total_elig):.2f}%)"),
        (0.35, 0.39, 0.23, 0.22, "#e9c46a", f"Validation\n{va_c:,} ({100.0*va_c/max(1,total_elig):.2f}%)"),
        (0.35, 0.10, 0.23, 0.22, "#e76f51", f"Locked Test\n{te_c:,} ({100.0*te_c/max(1,total_elig):.2f}%)"),
        (0.67, 0.68, 0.28, 0.22, "#1d3557", "5-Fold Train SGKF\nVal/Test Excluded"),
        (0.67, 0.10, 0.28, 0.22, "#b5179e", "TestSetLock Active\nEvaluation-Only"),
    ]
    for bx, by, bw, bh, bcol, btxt in blocks:
        rect = plt.Rectangle((bx, by), bw, bh, facecolor=bcol, edgecolor="#222222", alpha=0.88)
        ax.add_patch(rect)
        txt_col = "black" if bcol == "#e9c46a" else "white"
        ax.text(bx + bw / 2, by + bh / 2, btxt, ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
    ax.annotate("", xy=(0.35, 0.79), xytext=(0.27, 0.69), arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    ax.annotate("", xy=(0.35, 0.50), xytext=(0.27, 0.67), arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    ax.annotate("", xy=(0.35, 0.21), xytext=(0.27, 0.65), arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    ax.annotate("", xy=(0.67, 0.79), xytext=(0.58, 0.79), arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    ax.annotate("", xy=(0.67, 0.21), xytext=(0.58, 0.21), arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("10. Leakage-Aware Splitting & Test-Set Isolation Lineage")
    _save(fig, "10_partition_and_cv_lineage_overview.png")

    return saved


def generate_phase51_raw_baseline_suite(
    out_dir: Path,
    representative_train_samples: Dict[str, Dict[str, Any]],
    train_histogram_256: List[int],
    train_stats: Dict[str, float],
    shape_distribution: Dict[str, int],
    channel_distribution: Dict[str, int],
    dpi: int = 150,
    style: str = "seaborn-v0_8-whitegrid",
) -> List[str]:
    """Generate 5 training-only Phase 5.1 raw-baseline diagnostic figures (grayscale, DN 0-255)."""
    import numpy as np

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        plt.style.use(style)
    except OSError:
        plt.style.use("default")
    saved: List[str] = []

    def _save(fig: plt.Figure, fname: str) -> None:
        dest = out_dir / fname
        fig.tight_layout()
        fig.savefig(dest, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(dest))

    ordered_classes = [
        "Cell", "Cell-Multi", "Cracking", "Hot-Spot",
        "Hot-Spot-Multi", "Shadowing", "Diode", "Diode-Multi",
        "Vegetation", "Soiling", "Offline-Module", "No-Anomaly",
    ]

    # 1. Representative raw images from all 12 training classes
    fig, axes = plt.subplots(2, 6, figsize=(11.5, 5.2))
    for idx, cls_name in enumerate(ordered_classes):
        ax = axes[idx // 6, idx % 6]
        rec = representative_train_samples.get(cls_name)
        if rec is not None:
            arr = rec["raw_uint8"]
            ax.imshow(arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(f"{cls_name}\nID {rec['original_image_id']}", fontsize=8)
        else:
            ax.text(0.5, 0.5, f"{cls_name}\n(N/A)", ha="center", va="center", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "01. Representative Training Raw Images (24x40, 1ch uint8, DN 0-255; Enlarged Display Only)",
        fontsize=10.5,
    )
    _save(fig, "01_representative_raw_images_12_classes.png")

    # Pick up to 3 representative training panels for representation & diff comparisons
    sample_keys = [k for k in ("Cell", "Hot-Spot", "No-Anomaly") if k in representative_train_samples]
    if not sample_keys:
        sample_keys = list(representative_train_samples.keys())[:3]

    # 2. Original uint8 versus float32 baseline representation
    n_cols = max(1, len(sample_keys))
    fig, axes = plt.subplots(2, n_cols, figsize=(3.4 * n_cols, 5.2), squeeze=False)
    for ci, k in enumerate(sample_keys):
        rec = representative_train_samples[k]
        raw_u8 = rec["raw_uint8"]
        base_f32 = rec["baseline_out"]
        axes[0, ci].imshow(raw_u8, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[0, ci].set_title(f"Original uint8: {k}\n[{int(raw_u8.min())}, {int(raw_u8.max())}]", fontsize=8)
        axes[1, ci].imshow(base_f32, cmap="gray", vmin=0.0, vmax=255.0, interpolation="nearest")
        axes[1, ci].set_title(
            f"P0 {base_f32.dtype}: {k}\n[{float(base_f32.min()):.1f}, {float(base_f32.max()):.1f}]",
            fontsize=8,
        )
        axes[0, ci].set_xticks([]); axes[0, ci].set_yticks([])
        axes[1, ci].set_xticks([]); axes[1, ci].set_yticks([])
    fig.suptitle("02. Original uint8 vs P0 Baseline Representation (0-255 DN Scale; Display Enlarged)", fontsize=10)
    _save(fig, "02_uint8_vs_float32_representation.png")

    # 3. Original versus baseline pixel-difference maps
    fig, axes = plt.subplots(1, n_cols, figsize=(3.4 * n_cols, 3.3), squeeze=False)
    for ci, k in enumerate(sample_keys):
        rec = representative_train_samples[k]
        diff = np.abs(rec["baseline_out"].astype(np.float64) - rec["raw_uint8"].astype(np.float64))
        im = axes[0, ci].imshow(diff, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        axes[0, ci].set_title(f"|P0 - Raw|: {k}\nMaxAbsDiff={float(diff.max()):.1f}", fontsize=8)
        axes[0, ci].set_xticks([]); axes[0, ci].set_yticks([])
    fig.colorbar(im, ax=axes[0, -1], fraction=0.046, label="Abs Diff (DN)")
    fig.suptitle("03. Exact Pixel Preservation Difference Maps (All Zeros; Display Enlarged)", fontsize=10)
    _save(fig, "03_original_vs_baseline_pixel_difference_maps.png")

    # 4. Training-set raw intensity histogram
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    bins = np.arange(256)
    counts = np.asarray(train_histogram_256, dtype=np.int64)
    ax.bar(bins, counts, width=1.0, color="#495057", edgecolor="none")
    mean_v = float(train_stats.get("mean", 0.0))
    std_v = float(train_stats.get("std", 0.0))
    ax.axvline(mean_v, color="#e63946", linestyle="--", linewidth=1.4, label=f"Train Mean = {mean_v:.2f} DN")
    ax.axvline(max(0.0, mean_v - std_v), color="#457b9d", linestyle=":", linewidth=1.2, label=f"Train Std = {std_v:.2f} DN")
    ax.axvline(min(255.0, mean_v + std_v), color="#457b9d", linestyle=":", linewidth=1.2)
    ax.set_xlim(-1, 256)
    ax.set_xlabel("Relative Infrared Intensity (8-bit Digital Number, 0-255; Non-Radiometric)")
    ax.set_ylabel("Training Pixel Frequency")
    ax.set_title("04. Training Partition Raw Intensity Histogram (P0 Baseline; Train Split Only)")
    ax.legend(fontsize=8)
    _save(fig, "04_training_raw_intensity_histogram.png")

    # 5. Native image geometry and channel verification
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.8))
    sh_keys = list(shape_distribution.keys()) or ["40x24"]
    sh_vals = [int(shape_distribution[k]) for k in sh_keys]
    b1 = ax1.bar(sh_keys, sh_vals, color="#2a9d8f")
    for r in b1:
        h = r.get_height()
        ax1.annotate(f"{int(h):,}", (r.get_x() + r.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax1.set_title("Native Spatial Geometry (H x W)")
    ax1.set_ylabel("Authorized Sample Count")

    ch_keys = [f"{k} ch" for k in channel_distribution.keys()] or ["1 ch"]
    ch_vals = [int(v) for v in channel_distribution.values()] or [0]
    b2 = ax2.bar(ch_keys, ch_vals, color="#457b9d")
    for r in b2:
        h = r.get_height()
        ax2.annotate(f"{int(h):,}", (r.get_x() + r.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax2.set_title("Native Grayscale Channel Verification")
    ax2.set_ylabel("Authorized Sample Count")
    fig.suptitle("05. P0 Geometry & Single-Channel Integrity (Train + Validation Authorized Pools)", fontsize=10)
    _save(fig, "05_native_geometry_and_channel_verification.png")

    return saved


def generate_phase52_normalization_suite(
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
    """Generate 12 training-only Phase 5.2 normalization comparison figures (zero DAL imports)."""
    import numpy as np

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        plt.style.use(style)
    except OSError:
        plt.style.use("default")
    saved: List[str] = []

    def _save(fig: plt.Figure, fname: str) -> None:
        dest = out_dir / fname
        # Reserve headroom above the tall grid so the shared title does not overlap column labels.
        fig.tight_layout(rect=(0, 0, 1, 0.965) if fname == "02_representative_12_classes_normalized_grid.png" else (0, 0, 1, 1))
        fig.savefig(dest, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(dest))

    ordered_keys = ["P0_raw_baseline"] + [k for k in visual_sample_arrays if k != "P0_raw_baseline"]

    def _fixed_vlim(pid: str) -> tuple[float, float, str]:
        if pid == "P0_raw_baseline":
            return 0.0, 255.0, "DN [0, 255]"
        if pid in ("N1_fixed_scale", "N2_image_minmax", "N6_global_percentile", "N7_image_percentile"):
            return 0.0, 1.0, "Scaled [0, 1]"
        if pid == "N5_global_robust":
            return -3.0, 3.0, "(DN-median)/IQR; display [-3,3]"
        return -3.0, 3.0, "Z-score; display [-3,3]"

    # 1. P0 versus all normalization algorithms on representative Hot-Spot (or first class)
    ref_cls = "Hot-Spot" if "Hot-Spot" in rep_idx_by_class else sorted(rep_idx_by_class.keys())[0]
    n_algos = len(ordered_keys)
    fig, axes = plt.subplots(1, n_algos, figsize=(2.4 * n_algos, 3.6), squeeze=False)
    for idx, pid in enumerate(ordered_keys):
        arr = visual_sample_arrays[pid]["rep_12"][ref_cls]
        vmin, vmax, scale_lbl = _fixed_vlim(pid)
        im = axes[0, idx].imshow(arr, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        axes[0, idx].set_title(f"{pid.replace('_', ' ')}\n({scale_lbl})", fontsize=7.5)
        axes[0, idx].set_xticks([]); axes[0, idx].set_yticks([])
        fig.colorbar(im, ax=axes[0, idx], fraction=0.055, pad=0.03)
    fig.suptitle(
        f"01. P0 vs Normalizations on Train {ref_cls} (ID {rep_image_ids.get(ref_cls, '')}; Explicit Fixed Display Scales)",
        fontsize=9.5,
    )
    _save(fig, "01_p0_vs_all_seven_normalizations.png")

    # 2. Every class under every independent pipeline; fixed scales per column.
    n_keys = [k for k in ordered_keys if k != "P0_raw_baseline"]
    ordered_classes = sorted(rep_idx_by_class)
    fig, axes = plt.subplots(len(ordered_classes), n_algos,
                             figsize=(2.1 * n_algos, 2.0 * len(ordered_classes)), squeeze=False)
    for ri, cname in enumerate(ordered_classes):
        for ci, pid in enumerate(ordered_keys):
            arr = visual_sample_arrays[pid]["rep_12"][cname]
            lo, hi, label = _fixed_vlim(pid)
            ax = axes[ri, ci]
            ax.imshow(arr, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if ri == 0:
                ax.set_title(f"{pid}\n{label}", fontsize=7)
            if ci == 0:
                ax.set_ylabel(f"{cname}\nID {rep_image_ids[cname]}", fontsize=8)
    fig.suptitle("02. All 12 Training Classes: P0 and Independent N1-N7 (Fixed Display Scales)", fontsize=12)
    _save(fig, "02_representative_12_classes_normalized_grid.png")

    # 3. Original and normalized intensity histograms
    n_h = 1 + len(n_keys)
    ncols_h = min(4, n_h)
    nrows_h = int(np.ceil(n_h / ncols_h))
    fig, axes = plt.subplots(nrows_h, ncols_h, figsize=(3.4 * ncols_h, 2.9 * nrows_h), squeeze=False)
    for idx, pid in enumerate(["P0_raw_baseline"] + n_keys):
        ax = axes[idx // ncols_h, idx % ncols_h]
        if pid == "P0_raw_baseline":
            ax.bar(np.arange(256), raw_hist_u8 / np.sum(raw_hist_u8), width=1.0, color="#495057")
            ax.set_xlabel("Raw DN [0, 255]", fontsize=7.5)
        else:
            vals = norm_hist_samples.get(pid, np.zeros(1))
            vmin, vmax, slbl = _fixed_vlim(pid)
            ax.hist(vals, bins=60, density=True, color="#2a9d8f", edgecolor="white", linewidth=0.3)
            ax.set_xlabel(slbl.split("; display")[0], fontsize=7.5)
        ax.set_title(pid, fontsize=8)
        ax.tick_params(labelsize=7)
    for j in range(n_h, nrows_h * ncols_h):
        axes[j // ncols_h, j % ncols_h].axis("off")
    fig.suptitle("03. Training Pixel Densities (P0 Exact; N1-N7 Deterministic Stride Samples; Full Sample Range)", fontsize=10)
    _save(fig, "03_original_vs_normalized_intensity_histograms.png")

    # 4. Low-contrast sample comparison
    fig, axes = plt.subplots(1, n_algos, figsize=(2.4 * n_algos, 3.6), squeeze=False)
    for idx, pid in enumerate(ordered_keys):
        arr = visual_sample_arrays[pid]["low_contrast"]
        vmin, vmax, _ = _fixed_vlim(pid)
        im = axes[0, idx].imshow(arr, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        axes[0, idx].set_title(f"{pid}\nstd={float(arr.std()):.3f}", fontsize=7.5)
        axes[0, idx].set_xticks([]); axes[0, idx].set_yticks([])
        fig.colorbar(im, ax=axes[0, idx], fraction=0.055, pad=0.03)
    fig.suptitle(f"04. Lowest-Contrast Training Image (ID {low_contrast_id}): Global vs Per-Image Contrast Behavior", fontsize=9.5)
    _save(fig, "04_low_contrast_sample_comparison.png")

    # 5. High-intensity sample comparison
    fig, axes = plt.subplots(1, n_algos, figsize=(2.4 * n_algos, 3.6), squeeze=False)
    for idx, pid in enumerate(ordered_keys):
        arr = visual_sample_arrays[pid]["high_intensity"]
        vmin, vmax, _ = _fixed_vlim(pid)
        im = axes[0, idx].imshow(arr, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        axes[0, idx].set_title(f"{pid}\nmean={float(arr.mean()):.3f}", fontsize=7.5)
        axes[0, idx].set_xticks([]); axes[0, idx].set_yticks([])
        fig.colorbar(im, ax=axes[0, idx], fraction=0.055, pad=0.03)
    fig.suptitle(f"05. Highest-Intensity Training Image (ID {high_intensity_id}) Across Normalizations", fontsize=9.5)
    _save(fig, "05_high_intensity_sample_comparison.png")

    # 6. Separate scales prevent comparing incompatible normalized units on one axis.
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6.0), squeeze=False)
    for i, pid in enumerate(n_keys):
        ax = axes.flat[i]
        data = normal_vs_anom_samples[pid]
        for key, label, color in (("normal_sample_vals", "Normal", "#457b9d"),
                                  ("anomaly_sample_vals", "Anomaly", "#e76f51")):
            ax.hist(data[key], bins=40, density=True, histtype="step", label=label, color=color)
        ax.set_title(pid, fontsize=8)
        ax.set_xlabel(_fixed_vlim(pid)[2].split("; display")[0], fontsize=7)
        ax.set_ylabel("Density"); ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(n_keys):]:
        ax.axis("off")
    fig.suptitle("06. Normal vs Anomaly Training Pixel Densities (Deterministic Samples, up to 4,000 per Group)")
    _save(fig, "06_normal_vs_anomaly_intensity_distribution.png")

    # 7 & 8. Local bright-region and dark-region preservation (Top-5% and Bottom-5% Jaccard IoU)
    all_info_pids = [r["pipeline_id"] for r in info_rows]
    xi = np.arange(len(all_info_pids))
    for num, key_col, ttl, fname in (
        ("07", "bright_top5pct_jaccard_mean", "07. Local Top-5% Bright Region Localization Preservation (Jaccard IoU)", "07_local_bright_region_preservation.png"),
        ("08", "dark_bottom5pct_jaccard_mean", "08. Local Bottom-5% Dark Region Localization Preservation (Jaccard IoU)", "08_local_dark_region_preservation.png"),
    ):
        fig, ax = plt.subplots(figsize=(9.5, 4.3))
        vals = [float(r[key_col]) for r in info_rows]
        bars = ax.bar(xi, vals, color="#2a9d8f" if num == "07" else "#264653")
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(xi); ax.set_xticklabels(all_info_pids, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Mean Top-5% / Bottom-5% Pixel Overlap IoU")
        ax.set_title(ttl)
        _save(fig, fname)

    # 9. Horizontal and vertical intensity profiles
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.2))
    for pid in ordered_keys:
        arr = visual_sample_arrays[pid]["rep_12"][ref_cls].astype(np.float64)
        # Scale each profile visually onto [0, 1] inside profile plot with explicit disclosure
        h_prof = np.mean(arr, axis=0)
        v_prof = np.mean(arr, axis=1)
        h_rng = max(1e-8, float(h_prof.max() - h_prof.min()))
        v_rng = max(1e-8, float(v_prof.max() - v_prof.min()))
        ax1.plot((h_prof - h_prof.min()) / h_rng, label=pid, linewidth=1.4)
        ax2.plot((v_prof - v_prof.min()) / v_rng, label=pid, linewidth=1.4)
    ax1.set_title("Horizontal Profile Shape (Cols 0-23; Min-Max Normalized)")
    ax1.set_xlabel("Column Index (Width=24)")
    ax2.set_title("Vertical Profile Shape (Rows 0-39; Min-Max Normalized)")
    ax2.set_xlabel("Row Index (Height=40)")
    ax2.legend(fontsize=6.8, loc="best")
    fig.suptitle(f"09. Spatial Intensity Profile Shape Preservation ({ref_cls} Panel)", fontsize=10)
    _save(fig, "09_horizontal_and_vertical_intensity_profiles.png")

    # 10. Exploration uses training samples only; validation remains in audit tables.
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    rows = [r for r in clipping_rows if r["partition"] == "train"]
    x = np.arange(len(rows))
    values = [float(r["clipped_pixel_pct"]) for r in rows]
    ax.bar(x, values, color="#e76f51")
    for i, value in enumerate(values):
        ax.annotate(f"{value:.2f}%", (i, value), xytext=(0,3), textcoords="offset points", ha="center")
    ax.set_xticks(x); ax.set_xticklabels([r["pipeline_id"] for r in rows], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Training Pixels Strictly Outside Percentile Bounds (%)")
    ax.set_title("10. Training-Only Percentile Clipping Information Loss")
    _save(fig, "10_clipping_information_loss_comparison.png")

    # 11. Fitted global parameter comparison (Outer Train across N4/N5/N6)
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    outer_rows = [r for r in fitted_param_rows if r.get("cv_fold_id") == "outer"]
    if outer_rows:
        labels_p = []
        vals_p = []
        for r in outer_rows:
            pid = r["pipeline_id"]
            if "train_mean" in r:
                labels_p.extend([f"{pid}\nmean", f"{pid}\nstd"])
                vals_p.extend([float(r["train_mean"]), float(r["train_std"])])
            if "train_median" in r:
                labels_p.extend([f"{pid}\nmedian", f"{pid}\nIQR"])
                vals_p.extend([float(r["train_median"]), float(r["train_iqr"])])
            if "train_p_low_value" in r:
                labels_p.extend([f"{pid}\nP2", f"{pid}\nP98"])
                vals_p.extend([float(r["train_p_low_value"]), float(r["train_p_high_value"])])
        xp = np.arange(len(labels_p))
        b = ax.bar(xp, vals_p, color="#457b9d")
        for rect, v in zip(b, vals_p):
            ax.annotate(f"{v:.2f}", (rect.get_x() + rect.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)
        ax.set_xticks(xp); ax.set_xticklabels(labels_p, fontsize=8)
    else:
        ax.text(0.5, 0.5, "No Stateful Outer Parameters Fitted", ha="center", va="center")
    ax.set_ylabel("Fitted Raw Intensity Statistic (0-255 DN)")
    ax.set_title("11. Outer-Training Fitted Parameters (N4 Global Z-Score, N5 Robust, N6 Percentile)")
    _save(fig, "11_fitted_global_parameter_comparison.png")

    # 12. CV fold-specific fitted parameter stability
    cv_rows = [r for r in fitted_param_rows if str(r.get("cv_fold_id", "")).startswith("fold_")]
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    if cv_rows:
        folds = sorted({str(r["cv_fold_id"]) for r in cv_rows})
        xf = np.arange(len(folds))
        for pid, key_k, col, lbl in (
            ("N4_global_zscore", "train_mean", "#2a9d8f", "N4 Mean"),
            ("N4_global_zscore", "train_std", "#264653", "N4 Std"),
            ("N5_global_robust", "train_median", "#e9c46a", "N5 Median"),
            ("N5_global_robust", "train_iqr", "#f4a261", "N5 IQR"),
            ("N6_global_percentile", "train_p_low_value", "#e76f51", "N6 P2"),
            ("N6_global_percentile", "train_p_high_value", "#9b5de5", "N6 P98"),
        ):
            sub = [r for r in cv_rows if r["pipeline_id"] == pid and key_k in r]
            if sub:
                fmap = {str(r["cv_fold_id"]): float(r[key_k]) for r in sub}
                ax.plot(xf, [fmap.get(f, 0.0) for f in folds], marker="o", color=col, label=lbl, linewidth=1.8)
        ax.set_xticks(xf); ax.set_xticklabels(folds)
        ax.legend(fontsize=7.5, ncol=3)
    else:
        ax.text(0.5, 0.5, "No CV Stateful Fold Parameters Fitted", ha="center", va="center")
    ax.set_ylabel("Fitted Parameter Value (0-255 DN)")
    ax.set_title("12. Cross-Validation Fold-Specific Fitted Parameter Stability Across 5 Folds")
    _save(fig, "12_cv_fold_fitted_parameter_stability.png")

    return saved
