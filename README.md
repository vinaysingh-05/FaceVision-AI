<h1 align="center">FaceVision AI</h1>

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
  <img src="assets/model-comparison.gif" alt="Animated V1 and V2 prediction examples" width="620">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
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

![ResNet50 multi-task architecture](assets/project%20assets/ResNet50%20Multi-Task%20Learning%20Architecture.png)

</details>

<details>
<summary>View the training pipeline</summary>

![Model training pipeline](assets/project%20assets/Model%20Training%20Pipeline.png)

</details>

<details>
<summary>View the image, video, and webcam workflow</summary>

![Image, video, and live webcam workflow](assets/project%20assets/Image,%20Video%20and%20Live%20Webcam%20Prediction%20Workflow.png)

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

## Deployment

`render.yaml` is configured to build the root `Dockerfile`, expose the API health check at `/health`, and use the Hugging Face-hosted model. Connect the GitHub repository to Render and deploy it as a Blueprint.

The Blueprint selects Render's **Standard** plan because TensorFlow plus the model may exceed the Free plan's memory. This plan is paid; review Render's current pricing before deploying. The configuration is provided, but the service has not been deployed from this repository.

<details>
<summary>Deployment architecture</summary>

![Model deployment architecture](assets/project%20assets/Deployment%20and%20Model%20Hosting%20Architecture.png)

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
