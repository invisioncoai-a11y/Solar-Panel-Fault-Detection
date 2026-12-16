"""Read-only Phase 5.2 verification of source artifacts, labels and fit populations.

Test JPEG bytes are hashed administratively; test pixels are never decoded here.
Canonical fingerprint algorithms are reused from the existing DAL layers.
"""

import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from DAL.Dataset_Versioning.version_fingerprint import compute_dataset_version_fingerprint
from DAL.Dataset_Loading.manifest_builder import compute_manifest_fingerprint
from DAL.Data_Splitting.split_fingerprint import compute_split_fingerprint, compute_cv_fingerprint
from Utilities.hashing import compute_canonical_json_sha256, compute_file_sha256


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise RuntimeError(f"Normalization integrity: {message}")


def verify_normalization_sources(acq, cfg, registry):
    """Fail before fitting or transforming if any upstream provenance has changed."""
    root = Path(cfg.project_root)
    vdir, sdir, cvdir, bdir = map(Path, (
        cfg.source_version_dir, cfg.source_split_dir, cfg.source_cv_dir, cfg.source_baseline_dir))
    archive_sha = compute_file_sha256(root / acq.archive_path)
    require(archive_sha == acq.expected_archive_sha256, "original archive SHA-256 mismatch")
    annotation_path = root / acq.annotation_file_path
    annotation_sha = compute_file_sha256(annotation_path)
    annotation = read_json(annotation_path)
    original_dir = root / "dataset/processed/manifests/original_20000"
    original = read_rows(original_dir / "dataset_manifest.csv")
    original = [{**r, 'original_sample_id': r['sample_id'], 'original_filepath': r['relative_image_path']}
                for r in original]
    original_summary = read_json(original_dir / 'dataset_summary.json')
    original_records = []
    for row in original:
        typed = dict(row)
        for key in ('multiclass_label_id','binary_label_id','width','height','channels','bit_depth','file_size_bytes'):
            typed[key] = int(typed[key])
        for key in ('image_valid','annotation_valid'):
            typed[key] = typed[key] == 'True'
        original_records.append(SimpleNamespace(**typed))
    original_fp = compute_manifest_fingerprint(**{k: original_summary[k] for k in (
        'dataset_name','dataset_version','repository_url','archive_sha256','annotation_file_sha256',
        'label_mapping_version','manifest_schema_version','config_fingerprint')}, samples=original_records)
    require(original_summary['archive_sha256'] == archive_sha and
            original_summary['annotation_file_sha256'] == annotation_sha, 'original manifest source mismatch')
    original_by_id = {r["original_sample_id"]: r for r in original}
    # Use archive metadata as the immutable annotation authority, without decoding images.
    import zipfile
    with zipfile.ZipFile(root / acq.archive_path) as zf:
        names = [n for n in zf.namelist() if n.endswith("/module_metadata.json") or n == "module_metadata.json"]
        require(len(names) == 1, "archive annotation member is ambiguous")
        archived_annotation = zf.read(names[0])
        require(json.loads(archived_annotation) == annotation, "original annotation content changed")
        require(hashlib.sha256(archived_annotation).hexdigest() == annotation_sha,
                "original annotation bytes differ from archive")
    require(len(original) == len(original_by_id) == len(annotation) == acq.expected_image_count,
            "original image / annotation coverage mismatch")
    extracted = (root / acq.extracted_dataset_path).resolve()
    for r in original:
        path = (extracted / r["original_filepath"]).resolve()
        require(path.is_relative_to(extracted), "source path escaped extracted dataset")
        require(compute_file_sha256(path) == r["file_sha256"], f"source JPEG changed: {r['original_sample_id']}")
        ann = annotation[r["original_image_id"]]
        require(ann["anomaly_class"] == r["original_class_name"] and
                ann["image_filepath"] == r["original_filepath"], "original labels or identity changed")

    clean = read_rows(vdir / "dataset_manifest.csv")
    clean_by_id = {r["original_sample_id"]: r for r in clean}
    require(len(clean_by_id) == len(clean), "duplicate clean sample IDs")
    identity_keys = ("original_sample_id", "original_image_id", "original_filepath", "original_class_name",
                     "multiclass_label_id", "binary_label_id", "file_sha256", "pixel_sha256",
                     "width", "height", "channels", "dtype")
    for r in clean:
        require(r["original_sample_id"] in original_by_id, "unknown clean sample")
        require(all(r[k] == original_by_id[r["original_sample_id"]][k] for k in identity_keys),
                "clean labels / source identity mismatch")
        require((r["width"], r["height"], r["channels"], r["dtype"]) == ("24", "40", "1", "uint8"),
                "non-native clean representation")
    require(len({r['file_sha256'] for r in clean}) == len(clean) and
            len({r['pixel_sha256'] for r in clean}) == len(clean), "remaining exact duplicates")
    vm = read_json(vdir / "dataset_version_metadata.json")
    sources = read_json(vdir / "source_artifact_fingerprints.json")
    require(original_fp == sources['manifest_fingerprint'], 'recomputed original manifest mismatch')
    records = []
    for r in clean:
        typed = dict(r)
        for key in ("multiclass_label_id", "binary_label_id"):
            typed[key] = int(typed[key])
        records.append(SimpleNamespace(**typed))
    version_fp = compute_dataset_version_fingerprint(
        target_dataset_version=vm["target_dataset_version"], source_dataset_version=vm["source_dataset_version"],
        approved_grouping_policy_name=vm["approved_grouping_policy_name"], **sources,
        clean_records=records, exclusion_lineage=read_rows(vdir / "exclusion_lineage.csv"),
        accepted_edge_rows=read_rows(vdir / "accepted_similarity_edges.csv"))
    require(version_fp == cfg.expected_dataset_version_fingerprint, "recomputed dataset version mismatch")

    partitions = {p: read_rows(sdir / f"{p}_manifest.csv") for p in ("train", "validation", "test")}
    combined = [r for rows in partitions.values() for r in rows]
    require(len(combined) == len(clean) and {r['original_sample_id'] for r in combined} == set(clean_by_id),
            "partition coverage or duplicate assignment mismatch")
    groups = {}
    for part, rows in partitions.items():
        for r in rows:
            sid = r["original_sample_id"]
            require(r["partition"] == part, "partition field mismatch")
            require(all(r[k] == clean_by_id[sid][k] for k in identity_keys + ("similarity_group_id",)),
                    "partition labels / source identity mismatch")
            group = r["similarity_group_id"]
            require(group not in groups or groups[group] == part, "similarity group crosses partitions")
            groups[group] = part
    sm = read_json(sdir / "split_metadata.json")
    split_fp = compute_split_fingerprint(sm["split_version"], sm["source_dataset_version"], version_fp,
        sm["approved_grouping_policy_name"], sm["split_algorithm"], sm["random_seed"], combined)
    require(split_fp == cfg.expected_split_fingerprint, "recomputed split mismatch")
    cv = read_rows(cvdir / "cv_fold_assignments.csv")
    cm = read_json(cvdir / "cv_integrity_validation.json")
    cv_fp = compute_cv_fingerprint(sm["split_version"], cm["cv_n_splits"], cm["cv_random_seed"], cv)
    require(cv_fp == cfg.expected_cv_fingerprint, "recomputed CV mismatch")
    train = {r["original_sample_id"]: r for r in partitions["train"]}
    require(len(cv) == len(train) and {r['original_sample_id'] for r in cv} == set(train), "CV coverage mismatch")
    require({int(r['cv_fold_id']) for r in cv} == set(range(1, 6)), "five CV folds required")
    for fid in range(1, 6):
        val_ids = {r['original_sample_id'] for r in cv if int(r['cv_fold_id']) == fid}
        train_ids = set(train) - val_ids
        for role, ids in (("train", train_ids), ("val", val_ids)):
            rows = read_rows(cvdir / f"fold_{fid:02d}" / f"fold_{role}_manifest.csv")
            require(len(rows) == len(ids) and {r['original_sample_id'] for r in rows} == ids,
                    f"CV fold {fid} {role} differs from canonical assignments")
            require(all(all(r[k] == train[r['original_sample_id']][k] for k in identity_keys + ('similarity_group_id',))
                        for r in rows), f"CV fold {fid} labels / identity changed")
        require(not ({train[s]['similarity_group_id'] for s in train_ids} &
                     {train[s]['similarity_group_id'] for s in val_ids}), f"CV fold {fid} group leakage")

    lock = read_json(sdir / "test_set_lock.json")
    lock_hash = compute_canonical_json_sha256({'test_sample_ids': sorted(r['original_sample_id'] for r in partitions['test'])})
    require(lock['locked'] and lock['test_sample_ids_sha256'] == lock_hash and
            lock['test_sample_count'] == len(partitions['test']), "test lock invalid")
    foundation_payload = {'archive_sha256': archive_sha, **sources, 'dataset_version_fingerprint': version_fp,
        'split_fingerprint': split_fp, 'cv_fingerprint': cv_fp, 'test_sample_ids_sha256': lock_hash,
        'all_checks_passed': True}
    foundation_fp = hashlib.sha256(json.dumps(foundation_payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    require(foundation_fp == cfg.expected_foundation_fingerprint, "recomputed foundation mismatch")
    p0 = registry.get('P0')
    require(p0.pipeline_fingerprint == cfg.expected_p0_pipeline_fingerprint, "P0 pipeline definition changed")
    p0_records = read_rows(bdir / 'numerical_validation.csv')
    refs = partitions['train'] + partitions['validation']
    p0_man = read_rows(bdir / 'preprocessing_manifest.csv')
    require(len(p0_records) == len(p0_man) == len(refs), "P0 sample coverage mismatch")
    for r, m, ref in zip(p0_records, p0_man, refs):
        require(all(m[k] == ref[k] for k in identity_keys if k not in ('width','height','channels','dtype')),
                "P0 source identity mismatch")
        require(r['original_sample_id'] == ref['original_sample_id'] and r['partition'] == ref['partition'] and
                r['passed'] == 'True' and all(float(r[k]) == 0 for k in ('mae','rmse','max_abs_diff')) and
                float(r['exact_pixel_equality_ratio']) == 1, "P0 numerical validation mismatch")
    upstream = dict(dataset_version_fingerprint=version_fp, split_fingerprint=split_fp,
                    cv_fingerprint=cv_fp, foundation_fingerprint=foundation_fp)
    p0_fp = compute_canonical_json_sha256(dict(dataset_version=cfg.dataset_version, split_version=cfg.split_version,
        pipeline_id='P0', pipeline_fingerprint=p0.pipeline_fingerprint, source_fingerprints=upstream,
        output_dtype='float32', records=[[r['partition'], r['original_sample_id'], float(r['mae']), float(r['rmse']),
            float(r['max_abs_diff']), float(r['exact_pixel_equality_ratio']), r['passed']=='True'] for r in p0_records]))
    require(p0_fp == cfg.expected_p0_preprocessing_fingerprint, "recomputed P0 preprocessing mismatch")
    return {**upstream, 'original_archive_sha256': archive_sha, 'original_annotation_sha256': annotation_sha,
            'source_images_verified_administratively': len(original), 'source_images_modified': 0,
            'original_labels_modified': 0, 'test_pixels_decoded': 0, 'p0_pipeline_fingerprint': p0.pipeline_fingerprint,
            'p0_preprocessing_fingerprint': p0_fp, 'passed': True}
