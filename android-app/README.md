# HydraLite — Android App

On-device dehydration screening app used in the paper. It guides the user through four near-infrared (NIR) captures (left/right dorsal, left/right wrist), localizes the hand with YOLOv8-seg, segments veins, extracts morphology features, and classifies the session — all on the phone, with no network connection needed.

## Requirements

- Android Studio (AGP 8.11.2, Gradle 8.13 via the included wrapper, Kotlin 2.0.21, JVM target 11)
- Android device with **minSdk 28** (compileSdk/targetSdk 36), ABI `arm64-v8a` or `armeabi-v7a`
- A front-facing **NIR / IR camera** is required for real captures (accessed through the device's Camera2 IR path)
- Internet access on the first build: Chaquopy downloads its Python 3.8 runtime and pip packages (`numpy`, `scipy`, `opencv-contrib-python==4.5.1.48`, `scikit-image==0.18.3`)

## Build

1. Open the `android-app/` folder in Android Studio.
2. Let Gradle sync (Android Studio creates `local.properties` with your SDK path; it is git-ignored).
3. Run the `app` configuration on a connected device.

## Code map

| Path | Role |
|------|------|
| `app/src/main/java/com/example/myapplication/` | Kotlin UI and pipeline: guided capture (`CameraActivity`, `VideoRecorderActivity`, `HandDistanceGuidanceOverlay`, `FaceDetectionOverlay`), frame selection and ROI extraction (`DatasetCurator`, `VeinProcessingHelper`), results (`PredictionResultActivity`, `HydrationResultActivity`) |
| `app/src/main/python/vein_preprocessing.py` | Classical vein segmentation (same steps as the vein-mask notebook) |
| `app/src/main/python/visit_inference_v7.py` | Morphology features + four-view fusion + logistic-regression inference |
| `app/src/main/python/export_android_bundle.py` | Desktop helper: converts the joblib bundle (`.pkl`) into the NumPy-only bundle (`.npz`) the app loads |
| `app/src/main/assets/models/` | `dorsal_yolo_float32.tflite`, `wrist_yolo_float32.tflite` (YOLOv8-seg hand models from H2OPulse), `visit_deploy_bundle_v7.npz` / `.pkl` (trained LR coefficients, scalers, selected features, threshold) |

The shipped `.npz` bundle contains only model parameters (coefficients, scaler means/scales, selected feature indices, decision threshold) — no participant data.

## Updating the classifier bundle

The app loads only `app/src/main/assets/models/visit_deploy_bundle_v7.npz` (NumPy arrays, no scikit-learn needed on the phone). To deploy a retrained classifier:

1. Run §7 of `notebooks/hydralite_evaluation_baselines_and_ablations.ipynb`; it writes `session_deploy_bundle.pkl` to the notebook's `OUTPUT_DIR`.
2. On a desktop with `numpy`, `joblib` and `scikit-learn`, convert it:
   ```
   python app/src/main/python/export_android_bundle.py path/to/session_deploy_bundle.pkl
   ```
   This overwrites `app/src/main/assets/models/visit_deploy_bundle_v7.npz`. Run the script with no argument to rebuild the `.npz` from the shipped `visit_deploy_bundle_v7.pkl` instead.
3. Rebuild the app.
