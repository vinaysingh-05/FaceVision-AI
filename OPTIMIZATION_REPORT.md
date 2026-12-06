# FaceVision AI model optimization report

## Summary

The original model is preserved. No changes were made to `backend/app.py`,
`backend/requirements.txt`, prediction preprocessing, API routes, or response
schemas.

The original model has not been shown to fit Render Free's 512 MiB limit. On
this Windows workstation, loading the original model produced a measured peak
working set of 872.51 MiB in the conversion run. A separate live process
snapshot during original-model inference reached approximately 514 MiB. These
are workstation measurements, not Render measurements, but they do not support
claiming that the original model fits in 512 MiB.

An experimental FP16-weight copy was generated separately. Its file size is
much smaller, but prediction equivalence could not be completed within the
available test runtime. It is therefore **not approved for deployment** and is
not wired into the API.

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
| Backend loading | One model loaded in FastAPI lifespan with `compile=False` |
| Render blueprint | Currently declares `plan: standard`, not Free |

The local source file's SHA-256 matches the Hugging Face LFS object for
`vinayk2005/FaceVision-AI/facevision_model.keras`, confirming that the
experiments used the deployed repository artifact despite its different local
filename.

The FastAPI code already avoids loading optimizer/training state (`compile=False`)
and keeps one global model instance. There was no evidence that duplicate model
loading or compilation is the root cause.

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

### Prediction comparison

The comparison script was run on one included V1 prediction screenshot with
one repeat. It did not finish within more than ten minutes and was stopped.
Consequently, there are no measured age, gender-probability, or
ethnicity-probability differences, no class-parity result, and no acceptable
equivalence claim. The included screenshots are model-output images rather
than held-out source photos, so even a parity test on them would not establish
accuracy.

## Conclusion and deployment guidance

- **Render Free (512 MiB): not verified and not realistically supported by the
  available measurements.** Original-model load alone exceeded 512 MiB in the
  local measurement. Render's actual container/cgroup memory must be tested
  separately for a definitive deployment measurement.
- **FP16 candidate: experimental only.** Its smaller file is not proof of
  smaller peak RAM, unchanged predictions, or improved CPU latency. Do not
  point the API at it until equivalence and target-container memory tests pass.
- **Recommended safe action:** retain the current backend and original model;
  use a Render plan with memory above the measured requirement, or continue
  optimization only with representative held-out images and tests on the
  actual Render runtime.
- The repository's current `render.yaml` already selects `standard`; this work
  did not change that deployment setting.

## Validation status

- Diagnostic, conversion, comparison, and benchmark scripts passed syntax
  parsing and their command-line help checks before the final converter
  adjustment.
- The final FP16 conversion completed and verified matching parameter count
  and model input/output shapes.
- Original-versus-candidate prediction comparison: **incomplete**.
- Completed original-versus-candidate latency and target-container RAM
  benchmark: **unavailable**.
- Original model SHA-256 remained unchanged.
