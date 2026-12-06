# FaceVision AI model optimization report

## Summary

The original Keras model remains unchanged. The FastAPI backend now loads
`facevision_v2_lite.tflite` through LiteRT and no longer imports TensorFlow.
Existing routes and response schemas are retained.

The LiteRT Docker image built successfully and completed startup and one
`POST /predict` inside a local container capped at 512 MiB. Docker reported
107 MiB after startup and 114.3 MiB after the request. The container's
`memory.peak` was 142.9 MiB. This is a local container smoke test, not a
Render measurement.

One identical test image produced the same gender and ethnicity classes, but
the rounded age and confidence scores differed from the original Keras API.
This confirms the converted model is not numerically identical; no general
accuracy-equivalence claim is made.

## Inspected model and backend

| Property | Observed value |
|---|---|
| Original artifact | `backend/model/facevision_v2_final.keras` |
| Original file size | 236,504,543 bytes (225.55 MiB) |
| SHA-256 before/after experiments | `109DECF2EF063AAC440230F029A3E1852F639C30C4F23C275226874A837B22CD` |
| Architecture | Keras Functional model with ResNet50 backbone and three task outputs |
| Input shape | `(None, 224, 224, 3)` |
| Output shapes | Age `(None, 1)`, gender `(None, 1)`, ethnicity `(None, 5)` |
| Parameter count | 24,836,743 |
| Original backend loading | One model loaded in FastAPI lifespan with `compile=False` |
| LiteRT artifact | `facevision_v2_lite.tflite`, 25,204,952 bytes (about 24.03 MiB) |
| LiteRT input | Float32 `(1, 224, 224, 3)`, dynamic batch dimension |
| LiteRT output tensor order | Gender, age, ethnicity; backend maps to the existing age/gender/ethnicity order |
| Render blueprint | Now declares `plan: free` |

The local source file's SHA-256 matches the Hugging Face LFS object for
`vinayk2005/FaceVision-AI/facevision_model.keras`, confirming that the
experiments used the deployed repository artifact despite its different local
filename.

The original `.keras` artifact remains available in the Hugging Face repository.
The API uses the separate LiteRT file. `HF_TOKEN` is optional while the model
repository remains public.

## Experiments

### Original model memory

| Measurement | Result |
|---|---:|
| Original model load time during conversion run | 4.74 s |
| Peak working set sampled during model load | 872.34 MiB |
| Direct process working-set snapshot during original inference | approximately 514 MiB |

The first conversion run also measured a 14.30 s model load and 872.51 MiB
sampled peak; timings vary between runs. The benchmark script's original-model
multi-image run and a one-image run did not finish in a practical time, so no
complete latency or repeated-inference peak report is available. The process
was stopped; no completed benchmark JSON was produced.

### LiteRT deployment test

| Test | Result |
|---|---:|
| Docker image build with LiteRT dependencies | Passed |
| Container memory limit | 512 MiB |
| Memory reported after startup | 107 MiB |
| Memory reported after one `/predict` request | 114.3 MiB |
| Container cgroup high-water mark (`memory.peak`) | 142.9 MiB |
| `/health` after startup | HTTP 200; model loaded |
| `/predict` | HTTP 200 |
| Batch-2 direct interpreter check | Output shapes `(2,1)`, `(2,1)`, `(2,5)` |

This is a local Docker cgroup measurement, not a measurement from Render.
Monitor a Render deployment for cold-start and peak memory.

The OpenCV dependency is constrained to `opencv-python-headless<5`. An
unconstrained build installed OpenCV 5.1, where `cv2.CascadeClassifier` was
missing and the API failed at import. OpenCV 4.14 built and ran successfully.

### LiteRT output comparison

On one included test screenshot, the original Keras API returned age `81.0`,
gender confidence `0.9507`, and ethnicity confidence `0.8516`; LiteRT returned
age `82.0`, gender confidence `0.9617`, and ethnicity confidence `0.8134`.
The gender and ethnicity classes matched on this input. This one-image smoke
test is not a representative accuracy evaluation.

### FP16 candidate

| Property | Result |
|---|---:|
| Candidate path | `backend/model/facevision_model_fp16.keras` |
| Candidate file size | 48.24 MiB |
| Saved weight payload | 48.07 MiB |
| Parameter count / input / output shapes | Preserved by conversion checks |
| Floating variable dtypes | 120 FP16 variables, 216 FP32 variables |
| BatchNormalization | Kept in FP32 to avoid an observed FP16 overflow |

An initial all-FP16 conversion was rejected: one BatchNormalization variance
was 83,614.7, above the FP16 maximum finite value of 65,504. It overflowed when
cast to FP16. The retained candidate keeps BatchNormalization in FP32 and
avoids that specific conversion overflow.

The runtime emitted a oneDNN warning that FP16 is supported only with AVX-512
and otherwise falls back to Eigen where available. This means a smaller file
does not establish lower runtime memory or faster CPU inference.

### Separate FP16 Keras experiment

The separate `facevision_model_fp16.keras` experiment is not used by the API.
Its original-versus-FP16 comparison did not finish within the available test
runtime, so it remains unapproved and should not be deployed.

## Conclusion and deployment guidance

- **Render Free:** the current LiteRT image passes a local 512 MiB container
  smoke test, so it is a plausible Free-tier candidate. Actual Render cold
  start, peak memory, and health checks remain unverified.
- **Prediction fidelity:** output shapes, labels, and response schema are
  preserved, but one sample showed a one-year rounded age change and different
  confidence values. Test representative held-out images before claiming
  unchanged prediction quality.
- **Original Keras model:** do not use it for the Render Free deployment; its
  local loading/inference measurements exceeded or approached 512 MiB.
- The repository's `render.yaml` now selects the Free plan.

## Validation status

- `python -m py_compile backend/app.py`: passed.
- Import check: passed; `ai_edge_litert.interpreter.Interpreter` imports and
  TensorFlow is not imported by the updated app.
- Docker build and local 512 MiB startup/health/prediction test: passed.
- Dynamic batch inference check: passed for batch size 2.
- Full accuracy evaluation and actual Render deployment: **not performed**.
- Original model SHA-256 remained unchanged.
