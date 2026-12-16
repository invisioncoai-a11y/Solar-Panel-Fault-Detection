"""Interactive Streamlit Application for PV Infrared Fault Pattern Recognition (Phase 11)."""

from __future__ import annotations

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Evaluation.classification_metrics import MULTICLASS_12_NAMES
from UI.ui_core import UICore

st.set_page_config(
    page_title="PV Infrared Fault Pattern Recognition — Yarmouk University MSc",
    layout="wide",
)

core = UICore(ROOT)

st.title("Leakage-Aware PV Infrared Fault Pattern Recognition")
st.caption(
    "Yarmouk University MSc Pattern Recognition Project | InfraredSolarModules (`clean_19972`) | "
    "24x40 non-radiometric 8-bit grayscale IR (intensities are DN [0-255], not physical temperature °C)."
)

tabs = st.tabs(
    [
        "1. Dashboard",
        "2. Dataset Explorer",
        "3. Preprocessing Explorer",
        "4. Feature Explorer",
        "5. Classification",
        "6. Results",
    ]
)

reg_rows = core.load_registry_rows()
trained_rows = [r for r in reg_rows if r.get("checkpoint_exists") == "True"]
final_res = core.load_final_test_results()
ds_info = core.load_dataset_summary()
preproc_list = core.list_available_preprocessing_pipelines()

with tabs[0]:
    st.subheader("Project & Pipeline Status")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Eligible Dataset (clean_19972)", "19,972", delta="-28 duplicates/conflicts")
    c2.metric("Verified Preprocessing Pipelines", "49 (Phases 5.1-5.8)")
    c3.metric("Trained Model Checkpoints", str(len(trained_rows)))
    c4.metric(
        "Final Test Evaluation (E8)",
        "COMPLETE" if final_res else "PENDING (Test Locked)",
    )

    if ds_info.get("class_distribution"):
        st.write("**Class Distribution (`clean_19972`)**")
        st.dataframe(pd.DataFrame(ds_info["class_distribution"]), use_container_width=True)

    st.write("**Available Integrated Preprocessing Pipelines**")
    st.dataframe(pd.DataFrame(preproc_list), use_container_width=True)

with tabs[1]:
    st.subheader("Authorized Dataset Explorer (Train / Validation Only; Test Locked)")
    split_pick = st.radio("Partition", ["validation", "train"], horizontal=True)
    samples = core.list_authorized_samples(split=split_pick, limit=120)
    if not samples:
        st.warning("Authorized split manifests not found.")
    else:
        classes = sorted({s["original_class_name"] for s in samples})
        cls_filter = st.selectbox("Filter Class", ["All"] + classes)
        view_samples = [s for s in samples if cls_filter == "All" or s["original_class_name"] == cls_filter]
        idx = st.selectbox(
            "Sample ID",
            range(len(view_samples)),
            format_func=lambda i: f"{view_samples[i]['original_sample_id']} — {view_samples[i]['original_class_name']}",
        )
        rec = view_samples[idx]
        arr = core.load_native_image_from_path(rec["original_filepath"])
        col_a, col_b = st.columns([1, 2])
        with col_a:
            st.image(arr, caption=f"{rec['original_sample_id']} ({rec['original_class_name']})", width=200, clamp=True)
        with col_b:
            st.json(
                {
                    "original_sample_id": rec["original_sample_id"],
                    "original_class_name": rec["original_class_name"],
                    "partition": rec["partition"],
                    "similarity_group_id": rec.get("similarity_group_id"),
                    "min_dn": int(arr.min()),
                    "max_dn": int(arr.max()),
                    "mean_dn": round(float(arr.mean()), 2),
                }
            )

with tabs[2]:
    st.subheader("Preprocessing Explorer")
    samples_pre = core.list_authorized_samples(split="validation", limit=60)
    if not samples_pre:
        st.warning("Validation samples unavailable.")
    else:
        c_p1, c_p2 = st.columns([1, 2])
        with c_p1:
            s_i = st.selectbox(
                "Sample",
                range(len(samples_pre)),
                format_func=lambda i: f"{samples_pre[i]['original_sample_id']} ({samples_pre[i]['original_class_name']})",
                key="pre_sample",
            )
            pipe_choice = st.selectbox(
                "Preprocessing Pipeline",
                [p["alias"] for p in preproc_list],
            )
        raw_p = core.load_native_image_from_path(samples_pre[s_i]["original_filepath"])
        prev = core.preview_preprocessing(raw_p, pipe_choice)
        with c_p2:
            m1, m2, m3 = st.columns(3)
            m1.image(raw_p, caption="Original (40x24 uint8)", width=180, clamp=True)
            vis = prev["visual_plane"]
            vis_n = np.clip((vis - vis.min()) / max(1e-6, vis.max() - vis.min()), 0.0, 1.0)
            m2.image(vis_n, caption=f"{prev['pipeline_id']} {prev['output_shape']}", width=180, clamp=True)
            if prev["diff_map"] is not None:
                d = prev["diff_map"]
                dn = np.clip((d - d.min()) / max(1e-6, d.max() - d.min()), 0.0, 1.0)
                m3.image(dn, caption="Abs Difference Map", width=180, clamp=True)
            else:
                m3.info("Difference map shown for native 40x24 pipelines.")
            st.json({k: v for k, v in prev.items() if k not in ("visual_plane", "diff_map")})

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.2))
        ax1.hist(raw_p.ravel(), bins=32, color="#2b5c8f")
        ax1.set_title("Original Intensity Histogram (DN)")
        ax2.hist(prev["visual_plane"].ravel(), bins=32, color="#1b9e77")
        ax2.set_title(f"Processed Histogram ({pipe_choice})")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with tabs[3]:
    st.subheader("Feature Engineering Explorer")
    finv = core.load_feature_inventory()
    st.dataframe(pd.DataFrame(finv), use_container_width=True)
    fcache = core.load_cached_feature_sample(limit=600)
    if fcache.get("available"):
        st.success(
            f"Verified `P1` cache loaded: {fcache['total_train_rows']:,} Train + "
            f"{fcache['total_val_rows']:,} Validation x {fcache['dim']} dims."
        )
        X_s = StandardScaler().fit_transform(fcache["X_sample"])
        Z_2d = PCA(n_components=2, random_state=42).fit_transform(X_s)
        y_s = fcache["y12_sample"]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for cid, cname in enumerate(MULTICLASS_12_NAMES):
            m = y_s == cid
            if np.any(m):
                ax.scatter(Z_2d[m, 0], Z_2d[m, 1], s=14, alpha=0.7, label=cname)
        ax.set_title("2D PCA Projection (Train Subset, P1 F_all_plus_freq)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=7, ncol=3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Cached feature matrices not materialized yet; run feature preparation on the training machine.")

with tabs[4]:
    st.subheader("Single-Module Fault Classification (Real Saved Checkpoints Only)")
    if not trained_rows:
        st.warning("Training pending — no saved model checkpoints available locally. Classification disabled.")
    else:
        col_l, col_r = st.columns([1, 2])
        with col_l:
            task_choice = st.selectbox("Task", sorted({r["task_type"] for r in trained_rows}), key="cls_task")
            filtered = sorted(
                [r for r in trained_rows if r["task_type"] == task_choice],
                key=lambda r: float(r.get("val_macro_f1") or 0.0),
                reverse=True,
            )
            m_idx = st.selectbox(
                "Trained Model",
                range(len(filtered)),
                format_func=lambda i: f"{filtered[i]['run_id']} (Val Macro-F1={filtered[i]['val_macro_f1']})",
            )
            chosen_row = filtered[m_idx]
            src_mode = st.radio("Input Source", ["Authorized Validation Sample", "Upload Custom Image"])
            raw_img = None
            true_label = "Unknown (User Upload)"
            if src_mode == "Authorized Validation Sample":
                samples_c = core.list_authorized_samples("validation", limit=120)
                if samples_c:
                    si = st.selectbox(
                        "Validation Sample",
                        range(len(samples_c)),
                        format_func=lambda i: f"{samples_c[i]['original_sample_id']} ({samples_c[i]['original_class_name']})",
                        key="cls_samp",
                    )
                    raw_img = core.load_native_image_from_path(samples_c[si]["original_filepath"])
                    true_label = samples_c[si]["original_class_name"]
            else:
                up = st.file_uploader("Upload grayscale/IR image (resized to 24x40)", type=["jpg", "jpeg", "png"])
                if up is not None:
                    with Image.open(up) as im:
                        raw_img = np.asarray(im.convert("L").resize((24, 40)), dtype=np.uint8)

        with col_r:
            if raw_img is not None:
                pred = core.predict_single_image(raw_img, chosen_row)
                v1, v2, v3 = st.columns(3)
                v1.image(raw_img, caption="Native Input (40x24 uint8)", width=170, clamp=True)
                pvis = pred["preprocessed_visual"]
                pnorm = np.clip((pvis - pvis.min()) / max(1e-6, pvis.max() - pvis.min()), 0.0, 1.0)
                v2.image(pnorm, caption=f"Preprocessed ({chosen_row['preprocessing_id']})", width=170, clamp=True)
                v3.metric("Prediction", pred["predicted_class"], delta=f"{pred['confidence']*100:.1f}%")
                v3.write(f"**True Label:** {true_label}")
                df_probs = pd.DataFrame(pred["top_probabilities"][:5])
                st.bar_chart(df_probs.set_index("class_name")["probability"])

with tabs[5]:
    st.subheader("Experiment & Evaluation Results")
    if final_res and final_res.get("leaderboard"):
        st.success("Phase 10 Final Locked Test Evaluation Available (N=3,002)")
        st.dataframe(pd.DataFrame(final_res["leaderboard"]), use_container_width=True)
    else:
        st.info(
            "Final Test Evaluation (Phase 10 / E8) is PENDING execution on the designated training machine. "
            "Held-out 3,002 test images remain strictly locked."
        )
    if reg_rows:
        st.write("**Completed Validation Runs (`experiment_registry.csv`)**")
        st.dataframe(pd.DataFrame(reg_rows), use_container_width=True)
    else:
        st.info("No training experiments completed yet.")

    fig_dir = ROOT / "Results" / "figures"
    pngs = sorted(fig_dir.glob("*.png")) if fig_dir.is_dir() else []
    if pngs:
        st.write("**Evaluation Figures**")
        for p in pngs:
            st.image(str(p), caption=p.name, use_container_width=True)
    else:
        st.info("Evaluation charts pending Phase 10 execution on training server.")
