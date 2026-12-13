"""Chaquopy inference module for visit-level dehydration detection (v7).

Copy to Android Studio: app/src/main/python/visit_inference_v7.py
Copy bundle: app/src/main/assets/visit_deploy_bundle_v7.pkl
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

import cv2
import numpy as np
from scipy import ndimage

IMG_SIZE = 128
N_FEATS = 30
MODALITIES = ["left_dorsal", "right_dorsal", "left_wrist", "right_wrist"]
DORSAL_MODS = ["left_dorsal", "right_dorsal"]
MOD_GROUP = {m: "dorsal" for m in DORSAL_MODS}
MOD_GROUP.update({m: "wrist" for m in ["left_wrist", "right_wrist"]})


def skeleton_backend() -> str:
    """Report which skeleton path is active (must match Kaggle training: ximgproc.thinning)."""
    version = getattr(cv2, "__version__", "unknown")
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return f"ximgproc.thinning (cv2 {version})"
    return f"morphological_fallback (cv2 {version})"


SKELETON_BACKEND = skeleton_backend()


def _skeletonize(binary_uint8: np.ndarray) -> np.ndarray:
    try:
        return cv2.ximgproc.thinning(binary_uint8 * 255)
    except AttributeError:
        img = binary_uint8.copy()
        skel = np.zeros_like(img)
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        for _ in range(40):
            eroded = cv2.erode(img, kernel)
            temp = cv2.subtract(img, cv2.dilate(eroded, kernel))
            skel = cv2.bitwise_or(skel, temp)
            img = eroded
            if not cv2.countNonZero(img):
                break
        return skel


def _groups_for_indices(feat_indices: Set[int]) -> Dict[str, bool]:
    """Map selected feature indices to the morphology sub-pipelines they require."""
    return {
        "cc": bool(feat_indices & {2, 3, 4, 5, 6}),
        "skeleton": bool(feat_indices & {7, 8, 9, 10, 11, 12}),
        "dt": bool(feat_indices & {13, 14, 15, 16, 17, 18, 21}),
        "topology": bool(feat_indices & {19, 20}),
        "spatial": bool(feat_indices & {22, 23, 24, 25}),
        "hull": 26 in feat_indices,
        "contour": bool(feat_indices & {27, 28}),
        "fractal": 29 in feat_indices,
    }


def _box_count(arr: np.ndarray, box_size: int) -> int:
    r, c = arr.shape
    n = 0
    for i in range(0, r - box_size + 1, box_size):
        for j in range(0, c - box_size + 1, box_size):
            if arr[i : i + box_size, j : j + box_size].any():
                n += 1
    return n


def extract_features(
    img_np_bin: np.ndarray,
    size: int = IMG_SIZE,
    feat_indices: Optional[List[int]] = None,
) -> np.ndarray:
    """Extract morphology features from a binary vein mask.

    When feat_indices is omitted, returns all 30 features (training / parity).
    When feat_indices is provided, only required groups are computed and a
    compact vector of len(feat_indices) is returned in that index order.
    """
    if feat_indices is None:
        selected = set(range(N_FEATS))
        return_order: Optional[List[int]] = None
    else:
        return_order = [int(i) for i in feat_indices]
        selected = set(return_order)
    need = _groups_for_indices(selected)

    if img_np_bin.shape[0] != size or img_np_bin.shape[1] != size:
        img_np_bin = cv2.resize(img_np_bin, (size, size), interpolation=cv2.INTER_NEAREST)

    h, w = img_np_bin.shape
    area = float(h * w)
    binary = (img_np_bin > 127).astype(np.uint8)
    n_px = int(binary.sum())
    norm = float(min(h, w)) / 2.0 + 1e-8

    out = np.zeros(N_FEATS, dtype=np.float32)

    if selected & {0, 1}:
        vein_density = n_px / area
        if 0 in selected:
            out[0] = vein_density
        if 1 in selected:
            out[1] = float(np.log1p(vein_density * 100)) / np.log1p(100)

    if need["cc"]:
        n_comp, _, stats_cc, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        n_comp -= 1
        if n_comp > 0:
            cc_areas = stats_cc[1:, cv2.CC_STAT_AREA].astype(float)
            cc_norm = cc_areas / area
            mean_comp = cc_norm.mean()
            large_comp = cc_norm.max()
            comp_std = cc_norm.std()
            p = cc_norm / (cc_norm.sum() + 1e-8)
            comp_ent = float(-np.sum(p * np.log(p + 1e-8))) / np.log(max(n_comp, 2))
        else:
            mean_comp = large_comp = comp_std = comp_ent = 0.0

        if 2 in selected:
            out[2] = min(n_comp, 50) / 50.0
        if 3 in selected:
            out[3] = mean_comp
        if 4 in selected:
            out[4] = large_comp
        if 5 in selected:
            out[5] = comp_std
        if 6 in selected:
            out[6] = comp_ent

    skel_px = 0
    br_pts = 0
    end_pts = 0
    if need["skeleton"]:
        skel = _skeletonize(binary)
        skel_b = (skel > 0).astype(np.uint8)
        skel_px = int(skel_b.sum())

        needs_branch_stats = bool(selected & {8, 9, 10, 11, 12})
        if needs_branch_stats:
            nb_kernel = np.ones((3, 3), np.uint8)
            nb_kernel[1, 1] = 0
            nb = cv2.filter2D(skel_b.astype(np.float32), -1, nb_kernel.astype(np.float32))
            br_pts = int(((nb >= 3) & (skel_b == 1)).sum())
            end_pts = int(((nb == 1) & (skel_b == 1)).sum())

        if 7 in selected:
            out[7] = skel_px / area
        if 8 in selected:
            out[8] = (skel_px / max(1, br_pts + 1)) / area
        if 9 in selected:
            out[9] = min(br_pts, 100) / 100.0
        if 10 in selected:
            out[10] = min(end_pts, 100) / 100.0
        if 11 in selected:
            out[11] = skel_px / max(1, n_px)
        if 12 in selected:
            out[12] = min(br_pts, 100) / 100.0

    dist = None
    if need["dt"]:
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        if n_px > 0 and dist.max() > 0:
            vd = dist[binary == 1]
            dt_vals = {
                13: float(vd.mean()) / norm,
                14: float(vd.std()) / norm,
                15: float(vd.max()) / norm,
                16: float(np.percentile(vd, 10)) / norm,
                17: float(np.percentile(vd, 25)) / norm,
                18: float(np.percentile(vd, 75)) / norm,
            }
            for idx in selected & {13, 14, 15, 16, 17, 18}:
                out[idx] = dt_vals[idx]
        if 21 in selected:
            if dist is not None and n_px > 0:
                out[21] = float((dist[binary == 1] < 2.0).sum()) / max(1, n_px)
            else:
                out[21] = 0.0

    if need["topology"]:
        try:
            n_obj = ndimage.label(binary)[1]
            n_bg = ndimage.label(1 - binary)[1] - 1
            if 19 in selected:
                out[19] = np.clip((n_obj - n_bg) / 20.0, -1.0, 1.0)
            if 20 in selected:
                out[20] = min(n_bg, 50) / 50.0
        except Exception:
            pass

    if need["spatial"] and n_px > 0:
        ys, xs = np.where(binary == 1)
        if 22 in selected:
            out[22] = float(xs.mean()) / w
        if 23 in selected:
            out[23] = float(ys.mean()) / h
        if 24 in selected:
            out[24] = float(xs.std()) / w if len(xs) > 1 else 0.0
        if 25 in selected:
            out[25] = float(ys.std()) / h if len(ys) > 1 else 0.0

    if need["hull"] and n_px > 4:
        try:
            pts = np.column_stack(np.where(binary == 1)).astype(np.float32)
            hull = cv2.convexHull(pts)
            hull_a = cv2.contourArea(hull)
            hull_fill = float(n_px) / max(hull_a, 1.0) / (h * w / max(hull_a, 1.0))
            out[26] = min(hull_fill, 1.0)
        except Exception:
            pass

    if need["contour"]:
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perim = sum(cv2.arcLength(c, True) for c in contours)
        if 27 in selected:
            out[27] = min(perim / area, 1.0)
        if 28 in selected:
            out[28] = min((4 * math.pi * n_px) / (perim**2 + 1e-8), 1.0)

    if need["fractal"]:
        try:
            b4 = _box_count(binary, 4)
            b8 = _box_count(binary, 8)
            fractal_approx = float(np.log(b4 + 1) - np.log(b8 + 1)) / np.log(2) / 2.0
            out[29] = np.clip(fractal_approx, 0.0, 1.0)
        except Exception:
            pass

    if return_order is not None:
        return out[np.array(return_order, dtype=np.intp)].astype(np.float32)
    return out


def load_bundle(bundle_path: Union[str, Path]) -> Dict[str, Any]:
    """Load deploy bundle. Prefer NumPy .npz (Android-safe) over legacy joblib .pkl."""
    path = Path(bundle_path)
    npz_path = path if path.suffix == ".npz" else path.with_suffix(".npz")
    if npz_path.is_file():
        data = np.load(str(npz_path), allow_pickle=False)
        return {
            "sel_feat_d": data["sel_feat_d"].astype(int).tolist(),
            "sel_feat_w": data["sel_feat_w"].astype(int).tolist(),
            "scaler_d_mean": data["scaler_d_mean"].astype(np.float32),
            "scaler_d_scale": data["scaler_d_scale"].astype(np.float32),
            "scaler_w_mean": data["scaler_w_mean"].astype(np.float32),
            "scaler_w_scale": data["scaler_w_scale"].astype(np.float32),
            "visit_coef": data["visit_coef"].astype(np.float32),
            "visit_intercept": data["visit_intercept"].astype(np.float32),
            "deploy_t": float(data["deploy_t"]),
            "block_dim": int(data["block_dim"]),
        }

    import joblib

    return joblib.load(path)


def _scaler_transform(mean: np.ndarray, scale: np.ndarray, raw: np.ndarray) -> np.ndarray:
    return ((raw - mean) / scale).astype(np.float32)


def _modality_block(
    record,
    bundle: Dict[str, Any],
    block_dim: int,
):
    mean_feat = np.asarray(record["mean_feat"], dtype=np.float32)
    std_feat = np.asarray(record["std_feat"], dtype=np.float32)
    if len(mean_feat) == N_FEATS:
        fi = (
            bundle["sel_feat_d"]
            if record["mod_group"] == "dorsal"
            else bundle["sel_feat_w"]
        )
        raw = np.concatenate([mean_feat[fi], std_feat[fi]])
    else:
        raw = np.concatenate([mean_feat, std_feat])

    if "scaler_d_mean" in bundle:
        if record["mod_group"] == "dorsal":
            v = _scaler_transform(bundle["scaler_d_mean"], bundle["scaler_d_scale"], raw)
        else:
            v = _scaler_transform(bundle["scaler_w_mean"], bundle["scaler_w_scale"], raw)
    else:
        sc = bundle["scaler_d"] if record["mod_group"] == "dorsal" else bundle["scaler_w"]
        v = sc.transform(raw.reshape(1, -1)).flatten().astype(np.float32)

    out = np.zeros(block_dim, dtype=np.float32)
    n = min(block_dim, len(v))
    out[:n] = v[:n]
    return out


def _visit_feature_from_records(recs, bundle: Dict[str, Any]):
    block_dim = int(bundle["block_dim"])
    by_mod = {
        r["modality"]: _modality_block(r, bundle, block_dim)
        for r in recs
    }
    blocks = [by_mod.get(mod, np.zeros(block_dim, dtype=np.float32)) for mod in MODALITIES]
    m = np.stack(blocks)
    dorsal_mean = m[:2].mean(0)
    wrist_mean = m[2:].mean(0)
    diff = dorsal_mean - wrist_mean
    return np.concatenate([m.mean(0), m.std(0), m.min(0), m.max(0), diff]).astype(np.float32)


def _predict_dehydrated_prob(bundle: Dict[str, Any], x: np.ndarray) -> float:
    if "visit_coef" in bundle:
        z = x @ bundle["visit_coef"].T + bundle["visit_intercept"]
        return float(1.0 / (1.0 + np.exp(-z[0, 0])))
    return float(bundle["visit_clf"].predict_proba(x)[0, 1])


def _feat_indices_for_mod_group(
    mod_group: str,
    sel_feat_d: Optional[List[int]],
    sel_feat_w: Optional[List[int]],
) -> Optional[List[int]]:
    if sel_feat_d is None and sel_feat_w is None:
        return None
    return sel_feat_d if mod_group == "dorsal" else sel_feat_w


def records_from_modality_masks(
    modality_masks: Dict[str, List[np.ndarray]],
    sel_feat_d: Optional[List[int]] = None,
    sel_feat_w: Optional[List[int]] = None,
) -> List[dict]:
    """Build visit records from modality -> list of binary masks (128x128 uint8)."""
    records = []
    for modality, masks in modality_masks.items():
        if not masks:
            continue
        mod_group = MOD_GROUP[modality]
        feat_indices = _feat_indices_for_mod_group(mod_group, sel_feat_d, sel_feat_w)
        feats = [
            extract_features(np.asarray(m, dtype=np.uint8), feat_indices=feat_indices)
            for m in masks
        ]
        records.append(
            {
                "mean_feat": np.mean(feats, axis=0).astype(np.float32),
                "std_feat": np.std(feats, axis=0).astype(np.float32),
                "feat_indices": feat_indices,
                "modality": modality,
                "mod_group": mod_group,
            }
        )
    return records


def predict_visit_from_records(bundle: Dict[str, Any], visit_records: List[dict]) -> Dict[str, Any]:
    if len(visit_records) < 1:
        raise ValueError("Need at least one modality scan for this visit")

    threshold = float(bundle["deploy_t"])

    x = _visit_feature_from_records(visit_records, bundle).reshape(1, -1)
    prob = _predict_dehydrated_prob(bundle, x)
    label = int(prob >= threshold)
    return {
        "prob_dehydrated": prob,
        "label": label,
        "label_name": "dehydrated" if label == 1 else "hydrated",
        "n_modalities": len(visit_records),
        "threshold": threshold,
    }


def predict_from_modality_masks(bundle_path: str, modality_masks: Dict[str, List[np.ndarray]]) -> Dict[str, Any]:
    """Convenience entry point for Chaquopy calls from Kotlin."""
    bundle = load_bundle(bundle_path)
    records = records_from_modality_masks(
        modality_masks,
        sel_feat_d=bundle["sel_feat_d"],
        sel_feat_w=bundle["sel_feat_w"],
    )
    return predict_visit_from_records(bundle, records)


def _ensure_path_list(paths) -> List[str]:
    """Normalize Chaquopy Java ArrayList or Python list to a list of path strings."""
    if isinstance(paths, (list, tuple)):
        return [str(p) for p in paths if p]
    try:
        size = paths.size()
        return [str(paths.get(i)) for i in range(size) if paths.get(i)]
    except AttributeError:
        return [str(p) for p in paths if p]


def _load_modality_masks_from_paths(
    modality_mask_paths: Dict[str, List[str]],
) -> Dict[str, List[np.ndarray]]:
    """Load segmented vein masks from disk paths."""
    modality_masks: Dict[str, List[np.ndarray]] = {}
    for modality, paths in modality_mask_paths.items():
        masks = []
        for path in _ensure_path_list(paths):
            if not path:
                continue
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                masks.append(img)
        if masks:
            modality_masks[modality] = masks
    return modality_masks


def extract_visit_records_from_mask_paths(
    modality_mask_paths: Dict[str, List[str]],
    bundle_path: Optional[Union[str, Path]] = None,
) -> List[dict]:
    """Load masks and extract per-modality morphology features (Phase 4)."""
    modality_masks = _load_modality_masks_from_paths(modality_mask_paths)
    if not modality_masks:
        raise ValueError("No valid segmented mask images found for feature extraction")

    sel_feat_d = sel_feat_w = None
    if bundle_path is not None:
        bundle = load_bundle(bundle_path)
        sel_feat_d = bundle["sel_feat_d"]
        sel_feat_w = bundle["sel_feat_w"]

    return records_from_modality_masks(
        modality_masks,
        sel_feat_d=sel_feat_d,
        sel_feat_w=sel_feat_w,
    )


def predict_from_saved_visit_records(
    bundle_path: str, visit_records,
) -> Dict[str, Any]:
    """Run visit-level model inference on pre-computed records (Phase 5)."""
    bundle = load_bundle(bundle_path)
    return predict_visit_from_records(bundle, visit_records)


def predict_from_mask_paths(bundle_path: str, modality_mask_paths: Dict[str, List[str]]) -> Dict[str, Any]:
    """Load segmented vein masks from disk paths and run visit-level prediction."""
    visit_records = extract_visit_records_from_mask_paths(modality_mask_paths, bundle_path=bundle_path)
    return predict_from_saved_visit_records(bundle_path, visit_records)
