"""Export Android-compatible visit deploy bundle (NumPy-only, no sklearn objects).

Run on a desktop machine that can load the original joblib bundle:
    python export_android_bundle.py                       # converts the shipped bundle
    python export_android_bundle.py path/to/session_deploy_bundle.pkl   # converts a notebook export

Input:  ../assets/models/visit_deploy_bundle_v7.pkl (default), or the bundle path given
        as the first argument. Accepts both the current notebook keys (session_clf,
        session_feature_dim, from notebook section 7) and the older keys (visit_clf,
        visit_feature_dim).
Output: ../assets/models/visit_deploy_bundle_v7.npz (the file the app loads)
"""

import sys
from pathlib import Path

import joblib
import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "models"
SRC = ASSETS / "visit_deploy_bundle_v7.pkl"
DST = ASSETS / "visit_deploy_bundle_v7.npz"


def export_android_bundle(src: Path = SRC, dst: Path = DST) -> Path:
    bundle = joblib.load(src)
    # Notebook section 7 uses "session_*" keys; older bundles use "visit_*".
    clf = bundle["session_clf"] if "session_clf" in bundle else bundle["visit_clf"]
    feature_dim = bundle.get("session_feature_dim", bundle.get("visit_feature_dim"))
    scaler_d = bundle["scaler_d"]
    scaler_w = bundle["scaler_w"]

    np.savez_compressed(
        dst,
        scaler_d_mean=scaler_d.mean_.astype(np.float32),
        scaler_d_scale=scaler_d.scale_.astype(np.float32),
        scaler_w_mean=scaler_w.mean_.astype(np.float32),
        scaler_w_scale=scaler_w.scale_.astype(np.float32),
        visit_coef=clf.coef_.astype(np.float32),
        visit_intercept=clf.intercept_.astype(np.float32),
        sel_feat_d=np.asarray(bundle["sel_feat_d"], dtype=np.int32),
        sel_feat_w=np.asarray(bundle["sel_feat_w"], dtype=np.int32),
        deploy_t=np.float32(bundle["deploy_t"]),
        block_dim=np.int32(bundle["block_dim"]),
        visit_feature_dim=np.int32(feature_dim),
        img_size=np.int32(bundle.get("img_size", 128)),
    )
    print(f"Exported Android bundle: {dst} ({dst.stat().st_size} bytes)")
    return dst


if __name__ == "__main__":
    export_android_bundle(Path(sys.argv[1]) if len(sys.argv) > 1 else SRC)
