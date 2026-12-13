# HydraLite — Notebooks

Companion notebooks for the AAAI-27 paper (AI for Social Impact track) **HydraLite**. See the [top-level README](../README.md) for how the notebooks connect to the Android app.

## Contents

| File | Role |
|------|------|
| `hydralite_vein_mask_generation.ipynb` | Classical vein segmentation / Stage-7 mask generation (CLAHE → threshold → morphology → dot-noise cleanup) |
| `hydralite_evaluation_baselines_and_ablations.ipynb` | Morphology features, session fusion, GroupKFold evaluation, classical/deep baselines, paper ablations, deployment export |

## 1) Vein-mask notebook — how to run

1. Place ROI crops under `data/Processed_Dataset_v3` (or set `HYDRALITE_ROI_ROOT`):
   `<user_id>/{hydrated,dehydrated}/{left_dorsal,right_dorsal,left_wrist,right_wrist}/...`
2. Open `hydralite_vein_mask_generation.ipynb`.
3. Run top-to-bottom. Optional §4 diagnostics validate thresholds; §5 uses the paper defaults.
4. Masks are written to `outputs/Processed_Dataset_masks` (or `HYDRALITE_MASK_OUT`).

**Paper thresholds:** dorsal `min_area=50`, `min_ecc=0.70`; wrist `min_area=30`, `min_ecc=0.75` (large components ≥ 4× min area always kept).

## 2) Evaluation notebook — how to run

1. Point `HYDRALITE_DATA_ROOT` / `DATA_ROOT` at the generated masks (default `data/Processed_Dataset`).
2. Provide `users_list_final.csv` (`user_id` + demographics for weight/gender checks).
3. Open `hydralite_evaluation_baselines_and_ablations.ipynb` and run top-to-bottom.

**Sections:** §6 primary LR · §6b four-view · §6c feature ablations · §6d classical baselines · §6e deep baselines · §6f–§6g robustness · §7 deployment export · §8 visualizations

**Seed:** evaluation uses `SEED = 801` (also listed in the supplementary material); mask generation uses `SEED = 42` for sampling/plots.

## Notes

- Paths are relative placeholders; override them with the environment variables above.
- Feature selection, scaling, hyperparameter search, and Youden thresholds use **training users only**.
- Latency timings are measured on-device in the Android app (main paper), not in these notebooks.
- The dataset is not included in this repository; it is available upon request for research purposes.
