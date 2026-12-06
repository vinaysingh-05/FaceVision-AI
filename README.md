<h1 align="center">
  <img src="assets/facevision-ai-logo.gif" alt="FaceVision AI animated logo" width="620">
</h1>

<p align="center">
  <img src="assets/project%20assets/end%20to%20end%20project%20workflow.png" alt="FaceVision AI end-to-end workflow" width="900">
</p>

<p align="center">
  <strong>One face. Three model estimates.</strong><br>
  A ResNet50 multi-task learning project with a FastAPI backend for image, video, and live-frame inference.
</p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-green.svg">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#project-details">Project details</a> ·
  <a href="#v1-vs-v2">V1 vs V2</a> ·
  <a href="#api">API</a> ·
  <a href="#deployment">Deploy</a>
</p>

> **Important:** These are estimates from a research model, not verified facts about a person. Do not use the predictions for identity verification, hiring, access control, healthcare, or other consequential decisions.

## What it does

FaceVision AI detects and crops a face, then uses one shared ResNet50 model to estimate:

- **Age** — regression output.
- **Gender** — binary probability mapped to Male/Female dataset labels.
- **Ethnicity** — one of five UTKFace dataset labels.

The backend downloads `facevision_model.keras` from [Hugging Face](https://huggingface.co/vinayk2005/FaceVision-AI) at startup. The model accepts `224 × 224 × 3` RGB images and returns three outputs: age `(None, 1)`, gender `(None, 1)`, and ethnicity probabilities `(None, 5)`.

## How it works

```mermaid
flowchart LR
    A[Image, video frame, or webcam frame] --> B[Validate and orient image]
    B --> C[Detect and crop face]
    C --> D[Resize to 224 × 224]
    D --> E[ResNet50 preprocess_input]
    E --> F[Shared ResNet50 backbone]
    F --> G[Age estimate]
    F --> H[Gender probability]
    F --> I[Five ethnicity probabilities]
```

<details>
<summary>View the model architecture</summary>

<p align="center">
  <img src="assets/project%20assets/ResNet50%20Multi-Task%20Learning%20Architecture.png" alt="ResNet50 multi-task architecture" width="560">
</p>

</details>

<details>
<summary>View the training pipeline</summary>

<p align="center">
  <img src="assets/project%20assets/Model%20Training%20Pipeline.png" alt="Model training pipeline" width="560">
</p>

</details>

<details>
<summary>View the image, video, and webcam workflow</summary>

<p align="center">
  <img src="assets/project%20assets/Image,%20Video%20and%20Live%20Webcam%20Prediction%20Workflow.png" alt="Image, video, and live webcam workflow" width="720">
</p>

</details>

## Project details

The sections below expand the training and implementation notes from [MODEL_INFO.md](MODEL_INFO.md) without making the main page difficult to scan.

<details>
<summary>Dataset, labels, and splits</summary>

The model was trained on **UTKFace**, a dataset of approximately 23,708 unique face images with age, gender, and ethnicity annotations. The notebook reads labels from filenames in the form `age_gender_ethnicity_timestamp.jpg`.

| Label | Project mapping |
|---|---|
| Gender `0` / `1` | Male / Female |
| Ethnicity `0` | White |
| Ethnicity `1` | Black |
| Ethnicity `2` | Asian |
| Ethnicity `3` | Indian |
| Ethnicity `4` | Others |

| Training version | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| V1 | 9,600 | 1,200 | 1,200 | 12,000 |
| V2 | ~18,966 | ~2,371 | ~2,371 | ~23,708 |

An earlier data-loading pass included multiple UTKFace folders and risked duplicate images. The revised training setup selected the main `UTKFace` folder to reduce duplicate leakage between splits. Check the dataset's own annotations if substituting another source.

</details>

<details>
<summary>Model architecture and training strategy</summary>

Both versions use an ImageNet-pretrained **ResNet50** backbone with `include_top=False`, followed by Global Average Pooling and a shared representation. Three task heads produce a continuous age estimate, a sigmoid gender score, and five ethnicity class probabilities.

| Component | V1 | V2 |
|---|---|---|
| Shared layers | Dense 512 + Dropout 0.3 | Dense 512 + Batch Normalization + Dropout 0.35 |
| Task-specific layers | Direct output heads | Dense 128 branch per task |
| Augmentation | None | Random flip, rotation, zoom, and contrast layers |
| Age loss | MAE | Huber loss (`delta=5`) |
| Training | Feature extraction, then fine-tuning | Feature extraction, then fine-tuning |

V2's recorded multi-task losses are Huber for age, binary cross-entropy for gender, and sparse categorical cross-entropy for ethnicity. The loss weights were `0.15`, `1.5`, and `1.5`, respectively. Fine-tuning used a lower learning rate (`2e-5`), unfroze the last 40 ResNet50 layers, and kept Batch Normalization layers frozen.

</details>

<details>
<summary>Image preprocessing and face handling</summary>

For single-image inference, the documented notebook-aligned steps are:

1. Apply EXIF orientation and convert to RGB.
2. Detect faces with OpenCV's Haar Cascade (`scaleFactor=1.1`, `minNeighbors=5`, `minSize=(60, 60)`).
3. Select the largest detected face and add 15% padding around its box.
4. Resize the crop to `224 × 224`.
5. Apply ResNet50 `preprocess_input`.

Do not add `/255.0` scaling to this pipeline; ResNet50 preprocessing is the normalization step expected by this model. Haar Cascades can miss profile, occluded, small, or poorly lit faces, so crop quality can affect predictions.

</details>

<details>
<summary>Training-stage results and class-level evaluation</summary>

| Stage | Age MAE | Age RMSE | Age R² | Gender accuracy | Ethnicity accuracy |
|---|---:|---:|---:|---:|---:|
| V1 feature extraction | 7.26 | 10.31 | 0.7315 | 88% | 76% |
| V1 fine-tuning | 6.82 | 9.56 | 0.7690 | 89% | 76% |

V2's final held-out test results and V1/V2 comparison are summarized in the section below. V2 class-level precision, recall, and F1 on its 2,371-image test set:

| Task / class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Gender — Male | 0.81 | 0.96 | 0.88 |
| Gender — Female | 0.95 | 0.76 | 0.84 |
| Ethnicity — White | 0.78 | 0.88 | 0.82 |
| Ethnicity — Black | 0.77 | 0.63 | 0.70 |
| Ethnicity — Asian | 0.76 | 0.65 | 0.70 |
| Ethnicity — Indian | 0.53 | 0.74 | 0.62 |
| Ethnicity — Others | 0.71 | **0.07** | 0.13 |

The severe miss rate for `Others` and the difference in gender recall are important limitations; overall accuracy alone does not describe model performance.

</details>

<details>
<summary>Model hosting, API status, and deployment notes</summary>

- The selected V2 artifact is hosted as `facevision_model.keras` in the [Hugging Face model repository](https://huggingface.co/vinayk2005/FaceVision-AI). The backend downloads it during application startup and loads it without compiling.
- The model input is `(None, 224, 224, 3)`. Its output shapes are `(None, 1)` for age, `(None, 1)` for gender, and `(None, 5)` for ethnicity.
- Image, video, live-frame, and WebSocket routes are present in `backend/app.py`. Video inference samples frames; its documented default is 1 FPS.
- Video/live per-frame batching and thread-pool processing have been added, but latency and prediction parity have not been benchmarked.
- Docker and Render configuration files are included. The Render Blueprint uses a paid Standard plan; cloud deployment has not been performed from this repository.

</details>

## V1 vs V2

The following are the recorded notebook test results. V2 improves age error, while V1 has higher reported gender and ethnicity accuracy.

| Metric | V1 | V2 |
|---|---:|---:|
| Training images | 12,000 | ~23,708 |
| Age MAE (years; lower is better) | 6.82 | **6.46** |
| Age RMSE (years; lower is better) | 9.56 | **9.22** |
| Age R² (higher is better) | 0.7690 | **0.7788** |
| Gender accuracy | **89%** | 86% |
| Ethnicity accuracy | **76%** | 72% |

<details>
<summary>Inspect the V1 and V2 training curves</summary>

| Version 1 | Version 2 |
|---|---|
| ![V1 training curves](assets/graphs/graphs%20v1.png) | ![V2 training curves](assets/graphs/graph%20v2.png) |

</details>

### Example predictions

The following screenshots show the notebook's predictions for the same three sample images. They are **examples, not ground-truth labels**; a prediction changing between versions does not by itself establish which version is correct.

<p align="center">
  <img src="assets/model-comparison.gif" alt="Animated V1 and V2 prediction examples" width="520">
</p>

| Sample | V1 output | V2 output |
|---|---|---|
| 1 | <a href="assets/test%20images/test%20image1%20-%20v1.png"><img src="assets/test%20images/test%20image1%20-%20v1.png" width="220" alt="Sample 1, V1 prediction"></a> | <a href="assets/test%20images/test%20image1%20-%20v2.png"><img src="assets/test%20images/test%20image1%20-%20v2.png" width="220" alt="Sample 1, V2 prediction"></a> |
| 2 | <a href="assets/test%20images/test%20image2%20-%20v1.png"><img src="assets/test%20images/test%20image2%20-%20v1.png" width="220" alt="Sample 2, V1 prediction"></a> | <a href="assets/test%20images/test%20image2%20-%20v2.png"><img src="assets/test%20images/test%20image2%20-%20v2.png" width="220" alt="Sample 2, V2 prediction"></a> |
| 3 | <a href="assets/test%20images/test%20image3%20-%20v1.png"><img src="assets/test%20images/test%20image3%20-%20v1.png" width="220" alt="Sample 3, V1 prediction"></a> | <a href="assets/test%20images/test%20image3%20-%20v2.png"><img src="assets/test%20images/test%20image3%20-%20v2.png" width="220" alt="Sample 3, V2 prediction"></a> |

<details>
<summary>See the main evaluation caveats</summary>

- V2 was evaluated on 2,371 held-out images. The notes do not report the V1 test-set size, so this is not a perfectly controlled comparison.
- V2's `Others` ethnicity class recall was only **7%**. Overall accuracy hides this weakness.
- V2 gender recall differed by class: Male 96%, Female 76%.
- The model learned labels and representation patterns from UTKFace. Performance can vary with demographics, lighting, pose, face detection, and image quality.
- The recorded results do not guarantee accuracy on new images or in real-world use.

</details>

## Quick start

### Run with Python

Requires Python 3.11 and internet access on first startup so the model can be fetched from Hugging Face.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies and start the API:

```bash
pip install -r requirements.txt
cd backend
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open the interactive API docs at [http://localhost:8000/docs](http://localhost:8000/docs).
If port `8000` is already in use, start Uvicorn with `--port 8001` and use
[http://localhost:8001/docs](http://localhost:8001/docs) instead.

### Run with Docker

```bash
docker compose up --build
```

The API is available at `http://localhost:8000`. Stop it with:

```bash
docker compose down
```

## API

| Method | Route | Description |
|---|---|---|
| `GET` | `/` | Welcome and API status |
| `GET` | `/health` | API and model health |
| `GET` | `/model-info` | Model metadata |
| `POST` | `/predict` | Predict from one JPEG, PNG, or WEBP image |
| `POST` | `/predict-video` | Analyze sampled video frames; default sampling is 1 FPS |
| `POST` | `/predict-live` | Predict from one webcam frame |
| `WebSocket` | `/ws/live` | Stream webcam frames and receive predictions |

Image uploads are limited to 10 MB and video uploads to 50 MB. Use `/docs` to try the endpoints and inspect request/response schemas.

### Local smoke test

The local API was checked with the root, health, model-info, and docs routes, plus
a single-image `POST /predict`. Each returned HTTP 200, and `/health` reported
the model as loaded. Port `8001` was used because port `8000` was occupied.
This confirms a local smoke test only; it does not establish prediction
accuracy, general performance, or successful cloud deployment.

## Deployment

`render.yaml` is configured to build the root `Dockerfile`, expose the API health check at `/health`, and use the Hugging Face-hosted model. Connect the GitHub repository to Render and deploy it as a Blueprint.

The Blueprint selects Render's **Standard** plan because TensorFlow plus the model may exceed the Free plan's memory. The Render environment also disables CUDA and limits TensorFlow/OpenMP thread pools to one thread to reduce CPU-only startup and inference overhead. These settings do not change model weights or prediction logic, but can reduce throughput.

The model artifact is about **225.5 MiB on disk** before TensorFlow loads its runtime, model tensors, and inference buffers. These optimizations are not a guarantee that the service will fit in a **512 MiB** instance. This plan is paid; review Render's current pricing and confirm that the live service is using the configured **Standard** plan. The configuration is provided, but the service has not been deployed from this repository.

<details>
<summary>Deployment architecture</summary>

<p align="center">
  <img src="assets/project%20assets/Deployment%20and%20Model%20Hosting%20Architecture.png" alt="Model deployment architecture" width="560">
</p>

</details>

## Project layout

```text
.
├── assets/
│   ├── graphs/
│   ├── project assets/
│   └── test images/
├── backend/
│   ├── app.py
│   └── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── requirements.txt
├── MODEL_INFO.md
└── LICENSE
```

The local model file is excluded from Git; the backend fetches the published model from Hugging Face when it starts.

## License

This project is released under the [MIT License](LICENSE). The model repository also declares MIT licensing.

## More details

See [MODEL_INFO.md](MODEL_INFO.md) for the full project notes, training history, architecture details, evaluation tables, API design, and limitations.
