# HydraLite

Code for the AAAI-27 paper (AI for Social Impact track):

> **HydraLite: A Lightweight On-Device System for Early Dehydration Detection Using Hand Vein Imaging**
> Masnoon Muztahid\*, Md. Miraj Hasan\*, Tanzima Hashem, Mahbubur Rahman, Tausif Amim Shadly, Md Olid Hasan Bhuiyan, Md Mahedi Hasan Rigan, Towhidul Islam, Sabeena Ahmed
> (\* equal contribution)

HydraLite screens for early (mild) dehydration entirely on a smartphone, using near-infrared hand vein imaging from four views (left/right dorsal, left/right wrist), classical vein segmentation, morphology features, and a logistic-regression classifier.

## Repository layout

```
HydraLite/
├── notebooks/      Offline pipeline: vein-mask generation, evaluation, baselines, ablations, deployment export
└── android-app/    Android application (guided NIR capture + fully on-device inference)
```

| Part | What it contains | Details |
|------|------------------|---------|
| `notebooks/` | `hydralite_vein_mask_generation.ipynb`, `hydralite_evaluation_baselines_and_ablations.ipynb` | [notebooks/README.md](notebooks/README.md) |
| `android-app/` | Kotlin app (CameraX capture, YOLOv8-seg hand localization via LiteRT, Chaquopy Python vein pipeline + LR bundle) | [android-app/README.md](android-app/README.md) |

## How the parts connect

1. **Frame selection and hand-ROI extraction** run in the Android app (`DatasetCurator`), producing the top-5 frames and ROI crops per view.
2. **`notebooks/hydralite_vein_mask_generation.ipynb`** turns ROI crops into binary vein masks.
3. **`notebooks/hydralite_evaluation_baselines_and_ablations.ipynb`** extracts morphology features, runs the participant-grouped five-fold evaluation, baselines and ablations, and (§7) exports the deployment bundle.
4. The **Android app** loads the deployment bundle from `android-app/app/src/main/assets/models/` and runs the full pipeline on the phone.

## Dataset

The hand vein dataset (74 participants) is **not included** in this repository. It is available upon request for research purposes. The expected folder layout is described in [notebooks/README.md](notebooks/README.md) and in the supplementary material.

## License

Released under the [MIT License](LICENSE).

## Citation

If you use this code, please cite the paper (BibTeX will be added once the proceedings are published).
